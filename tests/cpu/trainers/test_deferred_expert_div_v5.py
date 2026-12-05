"""EP sweep/clip handoff, exact norm scaling, fallback paths and collective grouping with real CPU gradients."""

from types import SimpleNamespace

import pytest
import torch
from torch.distributed.tensor import DTensor

from tests.common.adamw_bf16_cpu import load_definitions, load_optimizer


@pytest.fixture
def scope():
    namespace = load_optimizer()
    namespace.update(
        nn=torch.nn,
        DTensor=DTensor,
        current_device=lambda: "cpu",
        require_ep_config=lambda cfg: cfg,
        dist=SimpleNamespace(ReduceOp=SimpleNamespace(SUM="sum", AVG="avg")),
    )
    load_definitions("halo/trainers/parallelism/grad_clipping.py", namespace)
    load_definitions("halo/trainers/parallelism/grad_sync.py", namespace)
    return namespace


def _trainer(scope, divisor=2, dtype=torch.bfloat16, fused_qualified=True):
    class Trainer(scope["GradientSyncMixin"], scope["GradientClippingMixin"]):
        def __init__(self):
            self.expert = torch.nn.Parameter(torch.zeros(257, dtype=dtype))
            self.dense = torch.nn.Parameter(torch.zeros(17, dtype=dtype))
            self.params = [self.expert, self.dense]
            for p in self.params:
                p.grad = torch.linspace(-0.75, 0.9, p.numel()).to(dtype)
            self.optimizer = scope["AdamWBF16"]([{"params": self.params, "param_names": ["expert", "dense"]}])
            if fused_qualified:
                # Exercise the production handoff with CPU tensor arithmetic; CUDA eligibility is tested separately.
                self.optimizer.supports_deferred_expert_grad_div = lambda ps: all(
                    p.dtype == torch.bfloat16 and id(p) in {id(v) for v in self.params} for p in ps
                )
            self.state = SimpleNamespace(global_step=0)
            self._ep_config = SimpleNamespace(
                runs_post_backward_sweep=True,
                sweep_reduces_across_replicas=False,
                expert_replica_group=None,
                stage_world_size=divisor,
                expert_tp_size=1,
                expert_tp_group=None,
                dispatch_ep_group=None,
                fp32_grad_reduce=False,
            )
            self._device_mesh = self._pp_chain_group = self._pp_stage_group = None
            self._fsdp_wrapped = False
            self.parallelism_config = SimpleNamespace(is_tp_mode=False)
            self.args = SimpleNamespace(max_grad_norm=0)

        def _classify_deferred_params(self, cfg):
            return [self.expert], [self.dense], []

        def _get_sharded_expert_param_ids(self):
            return {id(self.expert)}

        def _tp_sharded_plain_param_ids(self):
            return set()

        def clip(self, max_norm, sync=None):
            clip = self._global_norm_clip(
                "Expert-parallel", sync or (lambda params: self._run_deferred_grad_sweep()), defer_to_optimizer=True
            )
            return clip(self.params, max_norm)

    return Trainer()


@pytest.mark.parametrize("divisor", [2, 4])
@pytest.mark.parametrize("max_norm", [0, -1, None, float("inf"), 0.3])
def test_deferred_norm_and_step_exactly_match_eager_sweep(scope, divisor, max_norm):
    reference = _trainer(scope, divisor)
    deferred = _trainer(scope, divisor)
    scope["flags"] = {"HALO_DEFER_EXPERT_GRAD_DIV": False}
    expected_norm = reference.clip(max_norm)
    raw = deferred.expert.grad.clone()
    scope["flags"]["HALO_DEFER_EXPERT_GRAD_DIV"] = True
    norm = deferred.clip(max_norm)
    assert torch.equal(norm, expected_norm)
    assert torch.equal(deferred.expert.grad, raw)
    assert deferred.optimizer._deferred_expert_scale == (frozenset({id(deferred.expert)}), 1 / divisor)
    assert deferred._pending_expert_grad_divisor is None
    assert deferred._expert_grad_div_optimizer is None
    reference.optimizer.step()
    deferred.optimizer.step()
    for a, b in zip(reference.params, deferred.params, strict=True):
        assert torch.equal(a, b)
        assert torch.equal(reference.optimizer.state[a]["exp_avg"], deferred.optimizer.state[b]["exp_avg"])
        assert torch.equal(reference.optimizer.state[a]["exp_avg_sq"], deferred.optimizer.state[b]["exp_avg_sq"])
    with pytest.raises(RuntimeError, match="ran twice"):
        deferred._run_deferred_grad_sweep()


@pytest.mark.parametrize(
    "reason",
    ["flag", "divisor_three", "cpu", "fp32", "use_triton_false", "unsupported", "subset", "missing_expert_scale"],
)
@pytest.mark.parametrize("max_norm", [0, 0.5])
def test_fallback_materializes_divide(scope, reason, max_norm):
    trainer = _trainer(
        scope,
        divisor=3 if reason == "divisor_three" else 2,
        dtype=torch.float32 if reason == "fp32" else torch.bfloat16,
        fused_qualified=reason not in {"cpu", "use_triton_false"},
    )
    if reason == "flag":
        scope["flags"] = {"HALO_DEFER_EXPERT_GRAD_DIV": False}
    if reason == "unsupported":
        trainer.optimizer = torch.optim.SGD(trainer.params, lr=0.1)
    if reason == "missing_expert_scale":
        trainer.optimizer = SimpleNamespace(
            param_groups=[{"params": trainer.params}], defer_grad_scale=lambda scale: None
        )
    if reason == "subset":
        extra = torch.nn.Parameter(torch.ones(1))
        extra.grad = torch.ones_like(extra)
        trainer.optimizer.add_param_group({"params": [extra], "param_names": ["extra"]})
    if reason == "use_triton_false":
        trainer.optimizer._use_triton = False
    expected = trainer.expert.grad.clone().div_(trainer._ep_config.stage_world_size)
    norm = trainer.clip(max_norm)
    if reason in {"unsupported", "subset"} and max_norm > 0:
        expected.mul_(scope["clip_coefficient"](max_norm, norm))
    assert torch.equal(trainer.expert.grad, expected)
    assert getattr(trainer.optimizer, "_deferred_expert_scale", None) is None
    assert trainer._pending_expert_grad_divisor is None


@pytest.mark.parametrize("where", ["sync", "norm", "handoff"])
def test_clip_failure_materializes_divide_and_clears_context(scope, where):
    trainer = _trainer(scope)
    expected = trainer.expert.grad.clone().div_(2)

    def fail(*args):
        raise RuntimeError("intentional clip failure")

    def sync(params):
        trainer._run_deferred_grad_sweep()
        if where == "sync":
            fail()

    if where == "norm":
        trainer._compute_global_grad_norm = fail
    if where == "handoff":
        trainer.optimizer.defer_grad_scale = fail
    with pytest.raises(RuntimeError, match="intentional clip failure"):
        trainer.clip(0.5, sync)
    assert torch.equal(trainer.expert.grad, expected)
    assert trainer._pending_expert_grad_divisor is None and trainer._expert_grad_div_optimizer is None
    assert trainer.optimizer._deferred_expert_scale is None


def test_post_sync_membership_change_falls_back_immediately(scope):
    trainer = _trainer(scope)
    expected = trainer.expert.grad.clone().div_(2)

    def sync(params):
        trainer._run_deferred_grad_sweep()
        other = torch.nn.Parameter(torch.ones(1))
        other.grad = torch.ones_like(other)
        trainer.optimizer.add_param_group({"params": [other], "param_names": ["other"]})

    trainer.clip(0, sync)
    assert torch.equal(trainer.expert.grad, expected)
    assert trainer.optimizer._deferred_expert_scale is None


def test_pre_step_hook_without_clip_always_divides_once(scope):
    trainer = _trainer(scope)
    expected = trainer.expert.grad.clone().div_(2)
    trainer._register_grad_sync_step_hooks()
    trainer._register_grad_sync_step_hooks()
    trainer.optimizer.step()
    assert torch.equal(trainer.expert.grad, expected)
    assert not getattr(trainer, "_pending_expert_grad_divisor", None)
    assert trainer.optimizer._deferred_expert_scale is None


def test_pre_step_hook_after_clip_does_not_divide_twice(scope):
    trainer = _trainer(scope)
    trainer._register_grad_sync_step_hooks()
    raw = trainer.expert.grad.clone()
    trainer.clip(0)
    trainer.optimizer.step()
    assert torch.equal(trainer.expert.grad, raw)


@pytest.mark.parametrize("same_group,etp", [(True, 1), (False, 1), (True, 2)])
def test_coalesced_reduction_only_for_identical_group_and_no_etp(scope, same_group, etp):
    trainer = _trainer(scope)
    group, dispatch, expert_tp = object(), object(), object()
    trainer._fsdp_wrapped = True
    trainer._grad_norm_fsdp_group = lambda: group
    trainer._ep_config.dispatch_ep_group = group if same_group else dispatch
    trainer._ep_config.expert_tp_size = etp
    trainer._ep_config.expert_tp_group = expert_tp if etp > 1 else None
    buckets = {key: [] for key in ("other", "expert", "fsdp_full", "tp1d", "tp2d", "dp")}
    buckets["expert"] = [torch.tensor([8.0])]
    buckets["fsdp_full"] = [torch.tensor([3.0])]
    buckets["other"] = [torch.tensor([4.0])]
    trainer._bucket_grad_shards = lambda params: buckets
    trainer._pending_expert_grad_divisor = (2, frozenset({id(trainer.expert)}))
    calls = []

    def reduce(tensor, op, group):
        calls.append((tensor.clone(), group))
        tensor.mul_(2)

    scope["dist"].all_reduce = reduce
    norm = trainer._compute_global_grad_norm(trainer.params)
    expected = torch.tensor(16 + 18 + (32 if etp == 1 else 64), dtype=torch.float32).sqrt()
    assert torch.equal(norm, expected)
    assert len(calls) == (1 if same_group and etp == 1 else 2 if etp == 1 else 3)
    if same_group and etp == 1:
        assert torch.equal(calls[0][0], torch.tensor([9.0, 16.0]))


def test_fsdp_group_lookup_cached_until_model_or_wrap_changes(scope):
    trainer = _trainer(scope)
    group = object()
    reads = []
    scope["DTensor"] = type("Shard", (), {})
    shard = scope["DTensor"]()
    shard.device_mesh = SimpleNamespace(ndim=1, get_group=lambda: group)

    def parameters():
        reads.append(True)
        return iter([shard])

    trainer.model = SimpleNamespace(parameters=parameters)
    trainer._top_level_model = lambda: trainer.model
    assert trainer._grad_norm_fsdp_group() is group
    assert trainer._grad_norm_fsdp_group() is group
    assert len(reads) == 1
    trainer.model = SimpleNamespace(parameters=parameters)
    assert trainer._grad_norm_fsdp_group() is group
    assert len(reads) == 2
    load_definitions("halo/trainers/parallelism/ep_layers.py", scope, {"EPLayersMixin"})
    trainer._param_id_caches = {}
    scope["EPLayersMixin"].invalidate_param_caches(trainer)
    assert trainer._grad_norm_fsdp_group() is group
    assert len(reads) == 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
