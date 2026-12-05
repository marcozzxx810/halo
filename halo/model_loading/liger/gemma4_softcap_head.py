"""Post-load fused softcap linear cross-entropy wrapper for Gemma4ForConditionalGeneration / Gemma4ForCausalLM."""

from __future__ import annotations

import functools
import inspect
import logging
from types import MethodType

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.kernels.fused_softcap_ce import (
    fused_softcap_causal_lm_loss,
    fused_softcap_ce_enabled,
    resolve_softcap_denominator,
)
from halo.models.introspection.config_access import get_config_field
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_GEMMA4_HEAD_CLASSES = frozenset({"Gemma4ForConditionalGeneration", "Gemma4ForCausalLM"})
_PATCHED_ATTR = "_halo_gemma4_softcap_head_patched"


def maybe_install_gemma4_softcap_head(model: nn.Module) -> bool:
    """Install in-place Triton softcap linear CE on Gemma 4 causal/multimodal heads when eligible.

    Engages only during CUDA bfloat16 training forwards that supply ``labels`` or ``shift_labels``
    and carry no ``lm_head.bias``. All eval, generation, and unlabelled (DPO/GRPO/reward) forwards
    pass through to the unmodified upstream ``forward``.
    """
    if not fused_softcap_ce_enabled():
        return False
    if getattr(model, _PATCHED_ATTR, False):
        return True
    if type(model).__name__ not in _GEMMA4_HEAD_CLASSES:
        return False
    lm_head = getattr(model, "lm_head", None)
    if type(lm_head) is not nn.Linear or lm_head.bias is not None:
        return False
    softcap = get_config_field(getattr(model, "config", None), "final_logit_softcapping")
    if softcap is None or float(softcap) <= 0.0:
        return False

    try:
        from transformers.models.gemma4.modeling_gemma4 import (  # noqa: PLC0415
            Gemma4CausalLMOutputWithPast as _OutputCls,
        )
    except ImportError:
        from transformers.modeling_outputs import CausalLMOutputWithPast as _OutputCls  # noqa: PLC0415

    orig_forward = type(model).forward
    backbone_params = set(inspect.signature(model.model.forward).parameters.keys())
    backbone_accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in inspect.signature(model.model.forward).parameters.values()
    )
    softcap_f = float(softcap)

    @functools.wraps(orig_forward)
    def fused_gemma4_forward(
        self,
        input_ids=None,
        pixel_values=None,
        input_features=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        token_type_ids=None,
        mm_token_type_ids=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        cache_position=None,
        logits_to_keep=0,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        has_labels = labels is not None or shift_labels is not None
        head_weight = self.lm_head.weight
        use_fused = (
            fused_softcap_ce_enabled()
            and self.training
            and has_labels
            and type(self.lm_head) is nn.Linear
            and head_weight.is_cuda
            and head_weight.dtype == torch.bfloat16
            and getattr(self.lm_head, "bias", None) is None
            and not kwargs.get("return_logits", False)
        )
        if not use_fused:
            return orig_forward(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                input_features=input_features,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                token_type_ids=token_type_ids,
                mm_token_type_ids=mm_token_type_ids,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                cache_position=cache_position,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        if not env_flag("HALO_SOFTCAP_DEVICE_DENOM", True) and env_flag("HALO_SOFTCAP_ASYNC_DENOM", True):
            num_items_in_batch = resolve_softcap_denominator(labels, shift_labels, num_items_in_batch)
        kwargs.pop("shift_labels", None)
        model_kwargs = {
            "input_ids": input_ids,
            "pixel_values": pixel_values,
            "input_features": input_features,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "past_key_values": past_key_values,
            "token_type_ids": token_type_ids,
            "mm_token_type_ids": mm_token_type_ids,
            "inputs_embeds": inputs_embeds,
            "use_cache": use_cache,
            "output_attentions": output_attentions,
            "output_hidden_states": output_hidden_states,
            "cache_position": cache_position,
            **kwargs,
        }
        if not backbone_accepts_var_kw:
            model_kwargs = {k: v for k, v in model_kwargs.items() if k in backbone_params}

        outputs = self.model(**model_kwargs)
        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden = hidden_states[:, slice_indices, :]
        loss, token_acc = fused_softcap_causal_lm_loss(
            kept_hidden,
            self.lm_head.weight,
            labels,
            softcap=softcap_f,
            shift_labels=shift_labels,
            num_items_in_batch=num_items_in_batch,
        )
        out = _OutputCls(
            loss=loss,
            logits=None,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
        out.token_accuracy = token_acc
        return out

    model.forward = MethodType(fused_gemma4_forward, model)
    setattr(model, _PATCHED_ATTR, True)
    if is_global_main_process():
        logger.info(
            "Installed in-place Triton fused softcap CE head on %s (softcap=%s)",
            type(model).__name__,
            softcap_f,
        )
    return True
