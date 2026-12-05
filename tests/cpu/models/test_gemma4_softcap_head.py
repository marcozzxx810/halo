"""Gemma 4 head installation and passthrough contracts, without GPU execution."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.model_loading.liger import gemma4_softcap_head


class Backbone(nn.Module):
    def forward(self, input_ids=None, **kwargs):
        pytest.fail("A passthrough must call the original head, not its backbone")


class CompositeConfig:
    def __init__(self):
        self.text_config = SimpleNamespace(final_logit_softcapping=30.0)

    def get_text_config(self):
        return self.text_config


class Gemma4ForConditionalGeneration(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = CompositeConfig()
        self.lm_head = nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)
        self.model = Backbone()
        self.calls = []
        self.result = object()

    def forward(self, input_ids=None, **kwargs):
        self.calls.append({"input_ids": input_ids, **kwargs})
        return self.result


class Gemma4ForCausalLM(Gemma4ForConditionalGeneration):
    pass


class OtherModel(Gemma4ForConditionalGeneration):
    pass


class CustomLinear(nn.Linear):
    pass


@pytest.fixture(params=[Gemma4ForConditionalGeneration, Gemma4ForCausalLM])
def model(request, monkeypatch):
    monkeypatch.setenv("HALO_FUSED_SOFTCAP_CE", "1")
    return request.param()


def test_kill_switch(model, monkeypatch):
    original = model.forward
    monkeypatch.setenv("HALO_FUSED_SOFTCAP_CE", "0")
    assert not gemma4_softcap_head.maybe_install_gemma4_softcap_head(model)
    assert model.forward == original


def test_other_model_rejected(monkeypatch):
    monkeypatch.setenv("HALO_FUSED_SOFTCAP_CE", "1")
    model = OtherModel()
    original = model.forward
    assert not gemma4_softcap_head.maybe_install_gemma4_softcap_head(model)
    assert model.forward == original


@pytest.mark.parametrize("kind", ["biased", "subclassed", "missing"])
def test_unsupported_head_rejected(model, kind):
    if kind == "missing":
        del model.lm_head
    elif kind == "biased":
        model.lm_head = nn.Linear(4, 8, bias=True)
    else:
        model.lm_head = CustomLinear(4, 8, bias=False)
    original = model.forward
    assert not gemma4_softcap_head.maybe_install_gemma4_softcap_head(model)
    assert model.forward == original


@pytest.mark.parametrize("softcap", [None, 0.0, -1.0])
def test_non_positive_or_missing_softcap_rejected(model, softcap):
    if softcap is None:
        del model.config.text_config.final_logit_softcapping
    else:
        model.config.text_config.final_logit_softcapping = softcap
    original = model.forward
    assert not gemma4_softcap_head.maybe_install_gemma4_softcap_head(model)
    assert model.forward == original


def test_installation_is_idempotent(model):
    original = type(model).forward
    assert gemma4_softcap_head.maybe_install_gemma4_softcap_head(model)
    installed = model.forward
    assert installed.__wrapped__ is original
    assert gemma4_softcap_head.maybe_install_gemma4_softcap_head(model)
    assert model.forward is installed
    assert type(model).forward is original


@pytest.mark.parametrize("mode", ["eval", "unlabelled", "disabled_after_install"])
def test_passthrough_preserves_arguments_and_result(model, monkeypatch, mode):
    assert gemma4_softcap_head.maybe_install_gemma4_softcap_head(model)
    # Make the device/dtype gate eligible so each tested guard is decisive on CPU.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    if mode == "eval":
        model.eval()
    else:
        model.train()
    if mode == "disabled_after_install":
        monkeypatch.setenv("HALO_FUSED_SOFTCAP_CE", "0")
    input_ids = torch.tensor([[1, 2]])
    labels = None if mode == "unlabelled" else input_ids.clone()
    mask = torch.ones_like(input_ids)
    cache = object()
    result = model(input_ids=input_ids, labels=labels, attention_mask=mask, past_key_values=cache, custom="kept")
    assert result is model.result
    assert len(model.calls) == 1
    call = model.calls[0]
    assert call["input_ids"] is input_ids
    assert call["labels"] is labels
    assert call["attention_mask"] is mask
    assert call["past_key_values"] is cache
    assert call["custom"] == "kept"


@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("denominator", [None, 7, 0, -1, 16777217, 3.25])
def test_denominator_read_precedes_backbone_with_identical_python_bits(model, monkeypatch, early, denominator):
    monkeypatch.setenv("HALO_SOFTCAP_ASYNC_DENOM", str(int(early)))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    events, resolved = [], []
    original_item = torch.Tensor.item

    def item(tensor, *args):
        events.append("item")
        return original_item(tensor, *args)

    class RecordingBackbone(nn.Module):
        def forward(self, **kwargs):
            events.append("backbone")
            return SimpleNamespace(
                last_hidden_state=torch.zeros(1, 4, 4), past_key_values=None, hidden_states=None, attentions=None
            )

    def loss(hidden, weight, labels, **kwargs):
        resolved.append(
            gemma4_softcap_head.resolve_softcap_denominator(
                labels, kwargs["shift_labels"], kwargs["num_items_in_batch"]
            )
        )
        return hidden.sum(), torch.tensor(0.0)

    model.model = RecordingBackbone()
    assert gemma4_softcap_head.maybe_install_gemma4_softcap_head(model)
    monkeypatch.setattr(torch.Tensor, "item", item)
    monkeypatch.setattr(gemma4_softcap_head, "fused_softcap_causal_lm_loss", loss)
    count = None if denominator is None else torch.tensor(denominator)
    labels = torch.tensor([[1, 2, -100, 4]])
    model(input_ids=labels, labels=labels, num_items_in_batch=count)
    assert events == (["item", "backbone"] if early else ["backbone", "item"])
    expected = 2.0 if denominator is None else float(denominator)
    assert resolved == [expected]
    if expected > 0:
        assert (1.0 / resolved[0]).hex() == (1.0 / expected).hex()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
