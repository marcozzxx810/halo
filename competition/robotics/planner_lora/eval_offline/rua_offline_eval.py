"""OFFLINE eight-turn tool-decision trajectory accuracy; never physical success."""
import argparse
import importlib.metadata
import inspect
import os
import platform
import random
import sys
import time
import urllib.request
from pathlib import Path
from adapter_loader import (BASE_PIN, EXPECTED, assert_no_adapters, verified_load_and_merge,
                            read_header, validate_config, tensor_sha)
from offline_core import *
from frozen_contract import convert_messages
from build_offline_eval_manifest import load_manifest

PUBLIC_ID = 'google/gemma-4-E4B-it'
PUBLIC_REVISION = '4ecc2ba63bcac23ba4a767fc87025b1450f84c9c'


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-model', required=True)
    p.add_argument('--base-revision', default=PUBLIC_REVISION)
    p.add_argument('--base-sha256')
    p.add_argument('--allow-unpinned-public', action='store_true',
                   help='OFFLINE permits omitted caller base pin ONLY for anonymous pinned official HF download; built-in hashes still mandatory')
    p.add_argument('--scope', choices=tuple(EXPECTED), required=True)
    p.add_argument('--adapter', type=Path)
    p.add_argument('--adapter-sha256')
    p.add_argument('--adapter-config-sha256')
    p.add_argument('--eval-manifest', type=Path, required=True)
    p.add_argument('--eval-manifest-sha256', help='OFFLINE explicit pin; otherwise mandatory .json.sha256 sidecar')
    p.add_argument('--seed', type=int, choices=SEEDS, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit-episodes', type=int)
    p.add_argument('--device', choices=('cpu','cuda:0'), default='cuda:0', help='OFFLINE inference device; CPU verification never invokes model inference')
    return p


def validate_cli(args):
    require(args.base_revision == PUBLIC_REVISION, 'OFFLINE unsupported base revision')
    public = args.base_model == PUBLIC_ID
    if args.allow_unpinned_public:
        require(public, 'OFFLINE --allow-unpinned-public requires exact public HF ID')
        require(args.base_sha256 in (None, BASE_PIN), 'OFFLINE supplied base pin conflicts with built-in pin')
    else:
        require(args.base_sha256 == BASE_PIN, 'OFFLINE --base-sha256 required unless anonymous public exception applies')
    values = (args.adapter, args.adapter_sha256, args.adapter_config_sha256)
    require(all(v is None for v in values) if args.scope == 'base' else all(v is not None for v in values),
            'OFFLINE Base forbids adapters; FT requires adapter path and both finalized hashes')
    require(args.limit_episodes is None or args.limit_episodes > 0, 'OFFLINE limit must be positive')
    out = args.output.resolve()
    require(not out.exists(), 'OFFLINE output directory already exists; use a unique run')
    require(not out.is_relative_to(ROOT), 'OFFLINE output must be outside evaluator checkout')
    for ancestor in ROOT.parents:
        if (ancestor/'.git').exists() or (ancestor/'workspaces').is_dir():
            require(not out.is_relative_to(ancestor), 'OFFLINE output must be outside checkout/project')
    for source in [args.eval_manifest.parent, args.adapter, None if public else Path(args.base_model)]:
        if source:
            require(not out.is_relative_to(source.resolve()), 'OFFLINE output cannot be inside an input directory')


def source_pins():
    return {p.name:sha(p) for p in sorted(ROOT.glob('*.py'))} | {
        'rua_tool_call.schema.json':sha(ROOT/'rua_tool_call.schema.json'), 'BASE_PINS.json':sha(ROOT/'BASE_PINS.json')}


def audit_base(path):
    pins = strict_json((ROOT/'BASE_PINS.json').read_text())
    require(pins['files']['model.safetensors'] == BASE_PIN, 'OFFLINE built-in base pin changed')
    require(not (path/'adapter_config.json').exists(), 'OFFLINE base contains adapter config')
    files = {name:verify_hash(path/name, value) for name,value in pins['files'].items()}
    # Additional tokenizer/model configuration can alter behavior despite matching
    # pinned files. Forbid unpinned executable and processor sidecars.
    for p in path.iterdir():
        if p.is_file() and (p.suffix in ('.json','.jinja','.safetensors','.py','.model','.txt')):
            require(p.name in files or p.name in ('README.txt','LICENSE.txt'), 'OFFLINE unpinned model sidecar: '+p.name)
    return files


def resolve_base(args):
    if args.base_model != PUBLIC_ID:
        return Path(args.base_model).resolve(), tagged(offline_downloaded=False, offline_credentials_sent=False)
    directory = args.output/'anonymous_public_base'
    directory.mkdir()
    pins = strict_json((ROOT/'BASE_PINS.json').read_text())
    downloads = []
    # urllib does not consult HF tokens/cache/netrc. No auth header is constructed.
    opener = urllib.request.build_opener()
    for name, expected in pins['files'].items():
        url = 'https://huggingface.co/'+PUBLIC_ID+'/resolve/'+PUBLIC_REVISION+'/'+name
        target = directory/name
        req = urllib.request.Request(url, headers={'User-Agent':'OFFLINE-RUA-evaluator/1'})
        with opener.open(req, timeout=120) as response, target.open('xb') as stream:
            require(response.status == 200, 'OFFLINE anonymous download denied')
            while True:
                block = response.read(16 << 20)
                if not block:
                    break
                stream.write(block)
        verify_hash(target, expected)
        downloads.append(dict(file=name, sha256=expected, bytes=target.stat().st_size))
    return directory, tagged(offline_downloaded=True, offline_credentials_sent=False,
                             offline_revision=PUBLIC_REVISION, offline_files=downloads)


class Budget:
    def __init__(self):
        self.started = time.monotonic()
        self.calls = 0
        self.tokens = 0

    def reserve(self, input_tokens):
        require(self.calls < SETTINGS['max_calls'], 'OFFLINE request budget exceeded')
        require(self.tokens+input_tokens+512 <= SETTINGS['max_total_tokens'], 'OFFLINE token budget exceeded')
        self.check_time()
        self.calls += 1
        self.tokens += input_tokens

    def finish(self, output_tokens):
        require(output_tokens <= 512, 'OFFLINE generation exceeded 512 tokens')
        self.tokens += output_tokens
        self.check_time()

    def check_time(self):
        require(time.monotonic()-self.started < SETTINGS['max_wall_seconds'], 'OFFLINE wall budget exceeded')

    def receipt(self):
        return tagged(offline_calls=self.calls, offline_total_tokens=self.tokens,
                      offline_elapsed_seconds=time.monotonic()-self.started)


def runtime_provenance(processor):
    import torch, transformers, peft
    return dict(python=platform.python_version(), packages={n:importlib.metadata.version(n) for n in
        ('torch','transformers','peft','safetensors','numpy','Pillow','scipy')},
        processor_class=type(processor).__name__, processor_source_sha256=sha(inspect.getfile(type(processor))),
        tokenizer_source_sha256=sha(inspect.getfile(type(processor.tokenizer))),
        model_source_sha256=sha(inspect.getfile(transformers.Gemma4ForConditionalGeneration)),
        chat_template_sha256=digest(processor.chat_template))


def prepare_inputs(processor, manifest, ids, manifest_root, output):
    """Freeze every selected request/tensor on CPU before any model inference."""
    from safetensors.torch import save_file
    indexed = {e['episode_id']: e for e in manifest['episodes']}
    (output/'offline_requests').mkdir()
    (output/'offline_processor_tensors').mkdir()
    frozen = []
    for ei, eid in enumerate(ids):
        for i, turn in enumerate(indexed[eid]['turns']):
            request = request_for_turn(turn, image_data(manifest_root, turn))
            require(digest(request) == turn['offline_request_sha256'], 'OFFLINE request changed before preprocessing')
            request_path = f'offline_requests/{ei:04d}-{i}.json'
            write_json(output/request_path, tagged(offline_request=request))
            inputs = processor.apply_chat_template(convert_messages(request['messages']), tokenize=True,
                return_dict=True, return_tensors='pt', add_generation_prompt=True, enable_thinking=False)
            tensors = {k: v.detach().contiguous().cpu() for k,v in inputs.items()}
            descriptions = {k:dict(sha256=tensor_sha(v), shape=list(v.shape), dtype=str(v.dtype)) for k,v in tensors.items()}
            tensor_path = f'offline_processor_tensors/{ei:04d}-{i}.safetensors'
            save_file(tensors, str(output/tensor_path))
            frozen.append(tagged(episode_id=eid, offline_turn_index=i,
                offline_input_tokens=int(tensors['input_ids'].shape[-1]),
                offline_request_file=request_path, offline_request_file_sha256=sha(output/request_path),
                offline_tensor_file=tensor_path, offline_tensor_file_sha256=sha(output/tensor_path),
                offline_request_sha256=digest(request), offline_text_sha256=input_identity(turn),
                offline_images_sha256={cam:turn['images'][cam]['sha256'] for cam in CAMERAS},
                offline_processor_tensors=descriptions))
    require(sum(r['offline_input_tokens']+512 for r in frozen) <= SETTINGS['max_total_tokens'],
            'OFFLINE complete partition exceeds worst-case token budget before inference')
    write_json(output/'offline_preinference_inputs.json', tagged(offline_inputs=frozen,
               offline_frozen_before_any_candidate_inference=True))
    return frozen


def run(args):
    validate_cli(args)
    manifest, manifest_sha = load_manifest(args.eval_manifest, args.eval_manifest_sha256)
    indexed = {e['episode_id']:e for e in manifest['episodes']}
    ids = manifest['partitions'][str(args.seed)]
    require(bool(ids), 'OFFLINE seed partition is empty')
    if args.limit_episodes is not None:
        require(args.limit_episodes <= len(ids), 'OFFLINE limit exceeds seed partition')
        ids = ids[:args.limit_episodes]
    require(len(ids)*8 <= SETTINGS['max_calls'], 'OFFLINE partition exceeds invocation call budget')
    args.output.mkdir(parents=True, exist_ok=False)
    meta = tagged(offline_status='running', version=VERSION, scope=args.scope, seed=args.seed,
                  offline_full_partition=len(ids) == len(manifest['partitions'][str(args.seed)]),
                  offline_episode_ids=ids, offline_manifest_sha256=manifest_sha,
                  offline_contract_sha256=manifest['contract_sha256'], offline_settings=SETTINGS,
                  offline_sources=source_pins(), offline_native_policyik_equivalent=False,
                  offline_kinematic_witness='not_requested', offline_perception_executed=False,
                  offline_inference_run=True)
    write_json(args.output/'offline_run_receipt.json', meta)
    try:
        base, download = resolve_base(args)
        meta['offline_base_files'] = audit_base(base)
        meta['offline_public_download'] = download
        os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                          HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_TELEMETRY='1',
                          TOKENIZERS_PARALLELISM='false', WANDB_MODE='disabled', COMET_MODE='DISABLED')
        import torch
        import numpy as np
        from transformers import AutoProcessor, Gemma4ForConditionalGeneration
        if args.device == 'cpu':
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        processor = AutoProcessor.from_pretrained(base, local_files_only=True, token=False)
        meta['offline_processor'] = runtime_provenance(processor)
        frozen_inputs = prepare_inputs(processor, manifest, ids, args.eval_manifest.parent, args.output)
        meta['offline_preinference_inputs_sha256'] = sha(args.output/'offline_preinference_inputs.json')
        write_json(args.output/'offline_run_receipt.json', meta)
        model = Gemma4ForConditionalGeneration.from_pretrained(base, dtype=torch.bfloat16,
            device_map=args.device, attn_implementation='eager', local_files_only=True, token=False).eval()
        require(all(not t.is_floating_point() or t.dtype == torch.bfloat16 for t in model.parameters()), 'OFFLINE base must be BF16')
        assert_no_adapters(model)
        if args.scope != 'base':
            model, proof = verified_load_and_merge(model, args.adapter, args.scope, args.adapter_sha256, args.adapter_config_sha256)
            meta['offline_adapter_sha256'] = args.adapter_sha256
            meta['offline_adapter_config_sha256'] = args.adapter_config_sha256
        else:
            proof = tagged(verified=True, counts=EXPECTED['base'], adapters_loaded=0, zero_residual_lora=True)
        write_json(args.output/'offline_merge_audit.json', tagged(offline_merge_proof=proof))
        model.generation_config.do_sample = False
        model.generation_config.temperature = 0.0
        model.generation_config.top_p = 1.0
        model.generation_config.top_k = 0
        meta['offline_generation_config'] = model.generation_config.to_dict()
        budget = Budget()
        results = []
        with (args.output/'offline_responses.jsonl').open('x') as stream:
            for ei, eid in enumerate(ids):
                ep = indexed[eid]
                expected = expected_calls(ep)
                responses, completions, provenance = [], [], []
                for i, turn in enumerate(ep['turns']):
                    from safetensors.torch import load_file
                    frozen = frozen_inputs[ei*8+i]
                    verify_hash(args.output/frozen['offline_tensor_file'], frozen['offline_tensor_file_sha256'])
                    inputs = load_file(str(args.output/frozen['offline_tensor_file']), device='cpu')
                    n = frozen['offline_input_tokens']
                    budget.reserve(n)
                    inputs = {k:v.to(args.device) for k,v in inputs.items()}
                    with torch.inference_mode():
                        output = model.generate(**inputs, max_new_tokens=512, do_sample=False, temperature=0.0)
                    tokens = output[0,n:]
                    raw = processor.decode(tokens, skip_special_tokens=True)
                    eos = model.generation_config.eos_token_id
                    eos = eos if isinstance(eos, list) else [eos]
                    complete = len(tokens) < 512 or (len(tokens) > 0 and int(tokens[-1]) in eos)
                    prov = {k:frozen[k] for k in ('offline_request_sha256','offline_text_sha256',
                                                  'offline_images_sha256','offline_processor_tensors')}
                    row = tagged(episode_id=eid, offline_turn_index=i, offline_response=raw,
                                 offline_raw_response=processor.decode(tokens, skip_special_tokens=False),
                                 offline_output_ids=tokens.cpu().tolist(), offline_input_tokens=n,
                                 offline_generated_tokens=len(tokens), offline_complete=complete,
                                 offline_grade=grade_turn(raw, expected[i], complete), **prov)
                    stream.write(json.dumps(row, allow_nan=False)+'\n')
                    stream.flush()
                    responses.append(raw); completions.append(complete); provenance.append(prov)
                    budget.finish(len(tokens))
                    require(complete, 'OFFLINE incomplete 512-token generation; no retry/truncation')
                    print(f'OFFLINE {args.scope} {eid} turn {i+1}: {row["offline_grade"]["offline_turn_pass"]}', flush=True)
                result = grade_episode(responses, expected, completions)
                result.update(episode_id=eid, offline_input_provenance=provenance)
                results.append(result)
        require(audit_base(base) == meta['offline_base_files'], 'OFFLINE model inputs changed during evaluation')
        load_manifest(args.eval_manifest, manifest_sha)
        require(source_pins() == meta['offline_sources'], 'OFFLINE evaluator sources changed during run')
        if args.scope != 'base':
            verify_hash(args.adapter/'adapter_model.safetensors', args.adapter_sha256)
            verify_hash(args.adapter/'adapter_config.json', args.adapter_config_sha256)
        write_json(args.output/'offline_episodes.json', tagged(offline_episodes=results))
        write_json(args.output/'offline_summary.json', summarize(results))
        meta.update(offline_status='completed', offline_budget=budget.receipt(),
                    offline_artifacts={name:sha(args.output/name) for name in ('offline_responses.jsonl',
                        'offline_episodes.json','offline_summary.json','offline_merge_audit.json','offline_preinference_inputs.json')})
    except Exception as exc:
        meta.update(offline_status='failed', offline_error=type(exc).__name__+': '+str(exc))
        write_json(args.output/'offline_run_receipt.json', meta)
        raise
    write_json(args.output/'offline_run_receipt.json', meta)
    return meta


if __name__ == '__main__':
    run(parser().parse_args())
