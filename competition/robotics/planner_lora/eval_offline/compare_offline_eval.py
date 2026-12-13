"""OFFLINE paired FT-minus-Base deltas over all three frozen disjoint seeds."""
import argparse
from pathlib import Path
from offline_core import *
from build_offline_eval_manifest import load_manifest

MATCH_KEYS = ('version','offline_manifest_sha256','offline_contract_sha256','offline_settings',
              'offline_sources','offline_base_files','offline_processor','offline_generation_config')


def read_run(directory, manifest, manifest_sha):
    directory = Path(directory)
    meta = strict_json((directory/'offline_run_receipt.json').read_text())
    require(meta['evaluation_kind'] == 'OFFLINE' and meta['offline_status'] == 'completed', 'OFFLINE completed run required')
    require(all(meta[k] is v for k,v in FLAGS.items()), 'OFFLINE diagnostic flags mismatch')
    require(meta['offline_manifest_sha256'] == manifest_sha, 'OFFLINE manifest differs')
    require(meta['offline_contract_sha256'] == manifest['contract_sha256'], 'OFFLINE prompt differs')
    require(meta['offline_settings'] == SETTINGS, 'OFFLINE settings differ')
    require(meta['seed'] in SEEDS and meta['offline_full_partition'] is True, 'OFFLINE comparison requires full seed partitions')
    require(meta['offline_episode_ids'] == manifest['partitions'][str(meta['seed'])], 'OFFLINE episode selection/order differs')
    expected_artifacts = {'offline_responses.jsonl','offline_episodes.json','offline_summary.json','offline_merge_audit.json','offline_preinference_inputs.json'}
    require(set(meta['offline_artifacts']) == expected_artifacts, 'OFFLINE required output artifact missing')
    for name,pin in meta['offline_artifacts'].items():
        verify_hash(directory/name, pin)
    frozen = strict_json((directory/'offline_preinference_inputs.json').read_text())
    require(frozen['offline_frozen_before_any_candidate_inference'] is True, 'OFFLINE preprocessing was not frozen before inference')
    prepared = frozen['offline_inputs']
    rows = [strict_json(s) for s in (directory/'offline_responses.jsonl').read_text().splitlines()]
    require(len(rows) == len(meta['offline_episode_ids'])*8, 'OFFLINE incomplete or extra responses')
    require(len(prepared) == len(rows), 'OFFLINE preprocessing count mismatch')
    indexed = {e['episode_id']:e for e in manifest['episodes']}
    episodes = []
    provenance = []
    for ei,eid in enumerate(meta['offline_episode_ids']):
        ep = indexed[eid]
        group = rows[ei*8:ei*8+8]
        for i,row in enumerate(group):
            require(row['episode_id'] == eid and row['offline_turn_index'] == i, 'OFFLINE response order/ID mismatch')
            require(row['evaluation_kind'] == 'OFFLINE' and all(row[k] is v for k,v in FLAGS.items()), 'OFFLINE response labels differ')
            turn = ep['turns'][i]
            saved_input = prepared[ei*8+i]
            require(saved_input['episode_id'] == eid and saved_input['offline_turn_index'] == i, 'OFFLINE frozen preprocessing order differs')
            for key in ('offline_request_sha256','offline_text_sha256','offline_images_sha256','offline_processor_tensors'):
                require(saved_input[key] == row[key], 'OFFLINE response does not match pre-inference input')
            request_path = contained(directory, saved_input['offline_request_file'])
            verify_hash(request_path, saved_input['offline_request_file_sha256'])
            require(digest(strict_json(request_path.read_text())['offline_request']) == row['offline_request_sha256'], 'OFFLINE saved request changed')
            tensor_path = contained(directory, saved_input['offline_tensor_file'])
            verify_hash(tensor_path, saved_input['offline_tensor_file_sha256'])
            from safetensors.torch import load_file
            from adapter_loader import tensor_sha
            tensors = load_file(str(tensor_path), device='cpu')
            descriptions = {k:dict(sha256=tensor_sha(v), shape=list(v.shape), dtype=str(v.dtype)) for k,v in tensors.items()}
            require(descriptions == row['offline_processor_tensors'], 'OFFLINE saved processor tensors changed')
            require(row['offline_request_sha256'] == turn['offline_request_sha256'], 'OFFLINE prompt/request mismatch')
            require(row['offline_text_sha256'] == turn['offline_text_sha256'], 'OFFLINE state/feedback mismatch')
            require(row['offline_images_sha256'] == {cam:turn['images'][cam]['sha256'] for cam in CAMERAS}, 'OFFLINE image mismatch')
            require(bool(row['offline_processor_tensors']) and 'input_ids' in row['offline_processor_tensors'], 'OFFLINE missing processor tensors')
        ep_result = grade_episode([r['offline_response'] for r in group], expected_calls(ep), [r['offline_complete'] for r in group])
        ep_result.update(episode_id=eid, offline_input_provenance=[{k:r[k] for k in
            ('offline_request_sha256','offline_text_sha256','offline_images_sha256','offline_processor_tensors')} for r in group])
        episodes.append(ep_result)
        provenance.extend(ep_result['offline_input_provenance'])
    saved = strict_json((directory/'offline_episodes.json').read_text())
    require(saved == tagged(offline_episodes=episodes), 'OFFLINE saved episode grades do not match regrading')
    stats = summarize(episodes)
    require(strict_json((directory/'offline_summary.json').read_text()) == stats, 'OFFLINE summary differs from raw response regrading')
    return meta, episodes, stats, provenance


def compare(base_dirs, ft_dirs, manifest_path, manifest_sha=None, permit_synthetic=False):
    manifest, pin = load_manifest(manifest_path, manifest_sha, permit_synthetic=permit_synthetic)
    require(len(base_dirs) == len(ft_dirs) == 3, 'OFFLINE exactly three Base and three FT runs required')
    groups = []
    for directories, is_base in ((base_dirs,True),(ft_dirs,False)):
        runs = {}
        for directory in directories:
            run = read_run(directory, manifest, pin)
            meta = run[0]
            require(meta['seed'] not in runs, 'OFFLINE duplicate evaluation seed')
            require(meta['scope'] == 'base' if is_base else meta['scope'] in ('llm_only','top8vision'), 'OFFLINE wrong model scope')
            runs[meta['seed']] = run
        require(set(runs) == set(SEEDS), 'OFFLINE all three seeds required')
        groups.append(runs)
    base, ft = groups
    reference = base[SEEDS[0]][0]
    ft_identity = None
    pairs, per_seed = [], []
    for seed in SEEDS:
        bm, be, bs, bp = base[seed]
        fm, fe, fs, fp = ft[seed]
        for m in (bm, fm):
            require(all(m[k] == reference[k] for k in MATCH_KEYS), 'OFFLINE mismatched manifest/prompt/model/processor/source/settings provenance')
        identity = (fm['scope'],fm['offline_adapter_sha256'],fm['offline_adapter_config_sha256'])
        if ft_identity is None:
            ft_identity = identity
        require(identity == ft_identity, 'OFFLINE FT checkpoint differs across seeds')
        require(bp == fp, 'OFFLINE processor tensors/input IDs/images/messages differ between Base and FT')
        require([e['episode_id'] for e in be] == [e['episode_id'] for e in fe], 'OFFLINE pairs not aligned')
        for b,f in zip(be,fe):
            pairs.append(tagged(seed=seed, episode_id=b['episode_id'],
                                offline_base_pass=b['offline_8turn_trajectory_pass'],
                                offline_ft_pass=f['offline_8turn_trajectory_pass'],
                                offline_ft_minus_base=int(f['offline_8turn_trajectory_pass'])-int(b['offline_8turn_trajectory_pass'])))
        per_seed.append(tagged(seed=seed, offline_base=bs, offline_ft=fs,
            offline_ft_minus_base_delta=fs['offline_8turn_tool_decision_accuracy']-bs['offline_8turn_tool_decision_accuracy'],
            offline_ft_minus_base_delta_pp=100*(fs['offline_8turn_tool_decision_accuracy']-bs['offline_8turn_tool_decision_accuracy'])))
    require(len({p['episode_id'] for p in pairs}) == len(manifest['episodes']), 'OFFLINE partitions overlap or omit episodes')
    b = sum(p['offline_base_pass'] for p in pairs)/len(pairs)
    f = sum(p['offline_ft_pass'] for p in pairs)/len(pairs)
    return tagged(offline_status='paired_comparison_completed', offline_manifest_sha256=pin, offline_scope=ft_identity[0],
                  offline_episode_count=len(pairs), offline_base_8turn_tool_decision_accuracy=b,
                  offline_ft_8turn_tool_decision_accuracy=f, offline_ft_minus_base_delta=f-b,
                  offline_ft_minus_base_delta_pp=100*(f-b),
                  offline_seed_mean_delta=sum(r['offline_ft_minus_base_delta'] for r in per_seed)/3,
                  offline_per_seed=per_seed, offline_episode_pairs=pairs,
                  offline_all_three_seeds_verified=True, offline_native_policyik_equivalent=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-runs', nargs=3, type=Path, required=True)
    p.add_argument('--ft-runs', nargs=3, type=Path, required=True)
    p.add_argument('--eval-manifest', type=Path, required=True)
    p.add_argument('--eval-manifest-sha256')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    require(not a.output.exists(), 'OFFLINE comparison output already exists')
    result = compare(a.base_runs, a.ft_runs, a.eval_manifest, a.eval_manifest_sha256)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.output, result)
    print('OFFLINE paired FT-minus-Base: '+str(result['offline_ft_minus_base_delta_pp'])+' pp')


if __name__ == '__main__':
    main()
