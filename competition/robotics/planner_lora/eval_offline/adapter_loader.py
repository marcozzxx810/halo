"""OFFLINE byte-identical General80 093 safe-load/merge extracts."""
import collections
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from frozen_contract import strict_json

FLAGS = dict(diagnostic_only=True, formal_eligible=False, official_image_qualified=False, final_review=False)
BASE_PIN = 'cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503'
SUITE_PIN = '26be3dd3a5859167200c43f73dca89dff20eda0d6c51c262bc28db3cf389c570'
GRADER_PIN = '700f35d7952db78d56e25356faf03a02f97d1f68f29c2628fb2965d040eb9325'
STOCK_PEFT_LAYER_SHA256 = '330c4c3ca13f25421097fb8f1d2f5cb73c1c92ca497a52c9399461f162e8ed1a'
CATEGORIES = ('instruction', 'math', 'knowledge', 'tool')
EXPECTED = {'base': dict(total=0, language=0, vision=0, projector=0),
            'llm_only': dict(total=516, language=516, vision=0, projector=0),
            'top8vision': dict(total=630, language=516, vision=112, projector=2)}
PART = r'(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj|fc1|fc2))'
LANGUAGE = r'language_model\.layers\.\d+\.' + PART
VISION = r'vision_tower\.encoder\.layers\.(?:[89]|1[0-5])\.' + PART + r'\.linear'
PROJECTOR = r'embed_vision\.embedding_projection'

CATEGORIES_TO_TENSORS = ('language', 'vision', 'projector')

def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(16 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def verify_hash(path, expected):
    require(isinstance(expected, str) and re.fullmatch('[0-9a-f]{64}', expected), 'Invalid required SHA256')
    actual = sha(path)
    require(actual == expected, 'SHA256 mismatch: ' + str(path))
    return actual


def tensor_category(module):
    # Anchor the complete saved/PEFT module name; no substring-based acceptance.
    prefix = r'base_model\.model\.model\.'
    for category, pattern in [('language', LANGUAGE), ('vision', VISION), ('projector', PROJECTOR)]:
        if re.fullmatch(prefix + pattern, module):
            return category
    raise ValueError('Unrecognized/out-of-scope module: ' + module)


def validate_header(header, scope, file_data_bytes=None, rank=128):
    require(scope in EXPECTED, 'Unknown scope')
    tensors = {k: v for k, v in header.items() if k != '__metadata__'}
    counts = dict(total=len(tensors), language=0, vision=0, projector=0)
    pairs, intervals, vision_layers = {}, [], collections.Counter()
    for name, info in tensors.items():
        match = re.fullmatch(r'(.+)\.lora_([AB])\.weight', name)
        require(match is not None, 'Unexpected non-LoRA tensor: ' + name)
        module, side = match.groups()
        cat = tensor_category(module)
        counts[cat] += 1
        if cat == 'vision':
            vision_layers[int(re.search(r'encoder.layers\.(\d+)', module).group(1))] += 1
        shape = info['shape']
        require(len(shape) == 2 and all(type(d) is int and d > 0 for d in shape), 'Bad tensor shape')
        require(shape[0 if side == 'A' else 1] == rank, 'Rank mismatch')
        pairs.setdefault(module, {})[side] = shape
        size = {'BF16': 2, 'F16': 2, 'F32': 4}.get(info['dtype'])
        require(size is not None, 'Unsupported tensor dtype')
        start, end = info['data_offsets']
        require(type(start) is int and type(end) is int and start >= 0 and end-start == math.prod(shape)*size,
                'Malformed tensor offsets')
        intervals.append((start, end))
    require(counts == EXPECTED[scope], 'Scope tensor count mismatch: ' + str(counts))
    for name, sides in pairs.items():
        require(set(sides) == {'A', 'B'}, 'Missing A/B pair: ' + name)
    if scope == 'top8vision':
        require(vision_layers == dict.fromkeys(range(8, 16), 14), 'Vision must have 14 tensors in each layer 8..15')
    intervals.sort()
    if intervals:
        require(intervals[0][0] == 0 and all(a[1] == b[0] for a, b in zip(intervals, intervals[1:])),
                'Gapped/overlapping tensor offsets')
    if file_data_bytes is not None:
        require((intervals[-1][1] if intervals else 0) == file_data_bytes, 'Truncated/oversized tensor payload')
    return counts


def read_header(path, scope):
    with Path(path).open('rb') as stream:
        prefix = stream.read(8)
        require(len(prefix) == 8, 'Truncated safetensors prefix')
        size = struct.unpack('<Q', prefix)[0]
        require(0 < size < 16 << 20, 'Invalid safetensors header size')
        raw = stream.read(size)
        require(len(raw) == size, 'Truncated safetensors header')
    header = strict_json(raw)
    return header, validate_header(header, scope, Path(path).stat().st_size - 8 - size)


def validate_config(config):
    for key, expected in dict(peft_type='LORA', r=128, lora_alpha=256, bias='none').items():
        require(config.get(key) == expected, 'Adapter config mismatch: ' + key)
    for key in ('use_dora', 'use_rslora', 'fan_in_fan_out', 'modules_to_save', 'rank_pattern',
                'alpha_pattern', 'layer_replication', 'target_parameters', 'lora_bias'):
        require(not config.get(key), 'Unsupported adapter option: ' + key)


def assert_no_adapters(model):
    require(not any('lora_' in key.lower() for key in model.state_dict()), 'Residual LoRA tensors')
    require(not any(hasattr(m, 'lora_A') or hasattr(m, 'lora_B') for m in model.modules()), 'Residual LoRA modules')
    require(not getattr(model, 'peft_config', None), 'Active PEFT config on base/merged model')


def verify_loaded(saved, loaded):
    import torch
    require(set(saved) == set(loaded), 'Saved/loaded adapter name mismatch')
    details = []
    for name, source in saved.items():
        target = loaded[name].detach().cpu()
        require(source.shape == target.shape, 'Saved/loaded shape mismatch: ' + name)
        require(torch.isfinite(source).all().item() and torch.isfinite(target).all().item(), 'NaN/Inf tensor: ' + name)
        # PEFT promotes FP16/BF16 adapters to FP32; forbid lossy downcasts.
        require(torch.equal(source.to(torch.float64), target.to(torch.float64)), 'Saved/loaded value mismatch: ' + name)
        details.append(dict(name=name, shape=list(source.shape), saved_dtype=str(source.dtype),
                            loaded_dtype=str(target.dtype), finite=True, exactly_equal=True))
    return details


def verify_model_shapes(model, saved, scope):
    expected = {}
    for name, module in model.named_modules():
        try:
            cat = tensor_category('base_model.model.' + name)
        except ValueError:
            continue
        if cat != 'language' and scope == 'llm_only':
            continue
        require(hasattr(module, 'weight') and module.weight.ndim == 2, 'Target is not a matrix: ' + name)
        out_dim, in_dim = module.weight.shape
        expected['base_model.model.' + name + '.lora_A.weight'] = (128, in_dim)
        expected['base_model.model.' + name + '.lora_B.weight'] = (out_dim, 128)
    require(set(expected) == set(saved), 'Adapter names do not cover exact base target topology')
    for name, shape in expected.items():
        require(tuple(saved[name].shape) == shape, 'Adapter/base shape mismatch: ' + name)


def tensor_sha(tensor):
    import torch
    t = tensor.detach().contiguous().cpu()
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()


def merge_witness(name, module):
    import torch
    require(set(module.lora_A) == {'default'} and set(module.lora_B) == {'default'}, 'Unexpected adapter names')
    before = module.get_base_layer().weight.detach()
    require(before.dtype == torch.bfloat16, 'Merge base must be BF16')
    delta = module.get_delta_weight('default').detach()
    require(torch.isfinite(before).all().item() and torch.isfinite(delta).all().item(), 'Nonfinite merge input')
    expected = before + delta.to(before.dtype)
    require(torch.isfinite(expected).all().item(), 'Nonfinite BF16 merge result')
    changed = int(torch.count_nonzero(expected != before).item())
    require(torch.count_nonzero(delta).item() > 0 and changed > 0, 'No effective update: ' + name)
    return dict(module=name, category=tensor_category(name), shape=list(before.shape), dtype=str(before.dtype),
                before_sha256=tensor_sha(before), expected_sha256=tensor_sha(expected),
                delta_sha256=tensor_sha(delta), changed_elements=changed)


def check_witness(witness, weight):
    require(list(weight.shape) == witness['shape'] and str(weight.dtype) == witness['dtype'], 'Merge shape/dtype mismatch')
    require(tensor_sha(weight) == witness['expected_sha256'], 'BF16 delta-first merge witness mismatch')
    return dict(witness, after_sha256=tensor_sha(weight), exact_merge=True)


def stock_peft_guard():
    import peft
    from peft.tuners.lora import layer
    require(peft.__version__ == '0.22.0', 'Requires stock PEFT 0.22.0')
    verify_hash(layer.__file__, STOCK_PEFT_LAYER_SHA256)
    return dict(version=peft.__version__, layer_sha256=sha(layer.__file__))


def verified_load_and_merge(model, adapter, scope, expected_sha, expected_config_sha):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    stock = stock_peft_guard()
    assert_no_adapters(model)
    verify_hash(adapter / 'adapter_model.safetensors', expected_sha)
    verify_hash(adapter / 'adapter_config.json', expected_config_sha)
    validate_config(strict_json((adapter / 'adapter_config.json').read_text()))
    _, counts = read_header(adapter / 'adapter_model.safetensors', scope)
    saved = load_file(str(adapter / 'adapter_model.safetensors'), device='cpu')
    require(all(torch.isfinite(t).all().item() for t in saved.values()), 'Saved adapter has NaN/Inf')
    verify_model_shapes(model, saved, scope)
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False, local_files_only=True).eval()
    loaded = get_peft_model_state_dict(model)
    tensor_details = verify_loaded(saved, loaded)
    witnesses = []
    for name, module in model.named_modules():
        if hasattr(module, 'lora_A'):
            witnesses.append((merge_witness(name, module), module.get_base_layer()))
    require({w['module'] + '.lora_' + s + '.weight' for w, _ in witnesses for s in ('A', 'B')} == set(saved),
            'Witness coverage does not equal all saved adapter tensors')
    witness_counts = collections.Counter(w['category'] for w, _ in witnesses)
    require(all(witness_counts[c] == counts[c] // 2 for c in CATEGORIES_TO_TENSORS), 'Wrong witness counts')
    del saved, loaded
    model = model.merge_and_unload(safe_merge=True)
    details = [check_witness(w, module.weight) for w, module in witnesses]
    # PEFT may leave inert peft_config metadata on the returned base model.
    # It must not retain any non-empty adapter registry or LoRA module/tensor.
    require(not any('lora_' in key.lower() for key in model.state_dict()), 'Residual LoRA tensors')
    require(not any(hasattr(m, 'lora_A') or hasattr(m, 'lora_B') for m in model.modules()), 'Residual LoRA modules')
    verify_hash(adapter / 'adapter_model.safetensors', expected_sha)
    verify_hash(adapter / 'adapter_config.json', expected_config_sha)
    return model, dict(verified=True, counts=counts, tensor_details=tensor_details, details=details,
                       witness_module_counts=dict(witness_counts), zero_residual_lora=True,
                       merge_arithmetic='stock_peft_safe_merge_bf16_delta_first', safe_merge=True,
                       compat_overlay_used=False, stock_peft=stock, **FLAGS)
