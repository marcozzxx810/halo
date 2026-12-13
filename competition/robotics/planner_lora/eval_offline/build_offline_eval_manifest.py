"""OFFLINE freeze a pre-inference, rights-cleared, non-final capture index.

No capture, perception, simulator, native tool, or protected dataset access occurs.
Exclusion authority supplies a signed/externally pinned attestation, not raw holdouts.
"""
import argparse
import copy
import json
from pathlib import Path
import shutil
from offline_core import *


def validate_attestation(attestation, episodes):
    require(attestation['evaluation_kind'] == 'OFFLINE', 'OFFLINE attestation label missing')
    for key in ('owner_approved_collection', 'rights_cleared_public', 'no_candidate_inference',
                'excludes_training_validation_154', 'excludes_dev_0_5',
                'excludes_holdout_6_15', 'excludes_fresh_pool_v2_2',
                'geometry_disjoint', 'images_disjoint', 'rgb_derived_receipts_only',
                'no_gt_or_scorer_in_model_inputs', 'all_attempts_accounted'):
        require(attestation.get(key) is True, 'OFFLINE exclusion authority must attest '+key)
    require(type(attestation['authority']) is str and bool(attestation['authority'].strip()), 'OFFLINE missing authority')
    require(attestation['admitted_episode_ids'] == sorted(e['episode_id'] for e in episodes), 'OFFLINE attestation episode set mismatch')
    require(attestation['episodes_content_sha256'] == digest(episodes), 'OFFLINE attestation does not bind capture content')
    require(type(attestation['inclusion_failures']) is list, 'OFFLINE inclusion failure log required')


def validate_episode(episode, root, verify_images=True):
    require(set(episode) == {'episode_id','scene_seed','first_arm','geometry_sha256','capture_version',
                            'calibration_sha256','perception_sha256','localized_receipts',
                            'receipt_provenance','turns'}, 'OFFLINE episode field mismatch')
    canonical_episode_id(episode['episode_id'])
    require(type(episode['scene_seed']) is int and episode['scene_seed'] > 15, 'OFFLINE dev/protected seed forbidden')
    for key in ('geometry_sha256','calibration_sha256','perception_sha256'):
        require(bool(re.fullmatch('[0-9a-f]{64}', episode[key])), 'OFFLINE invalid '+key)
    require(episode['capture_version'] == 'TOWER-RUA-v1.3', 'OFFLINE capture version mismatch')
    original = strict_json((ROOT/'frozen_sources/v21-harness-manifest.json').read_text())
    require(episode['calibration_sha256'] == original['static_calibration.json'], 'OFFLINE calibration pin mismatch')
    require(episode['perception_sha256'] == original['perception.py'], 'OFFLINE receipt perception pin mismatch')
    provenance = episode['receipt_provenance']
    require(set(provenance) == {'method','localized_receipts_sha256','capture_receipt_sha256'}, 'OFFLINE invalid receipt provenance')
    require(provenance['method'] == 'frozen-v2.1-rgb-only', 'OFFLINE only frozen RGB receipt conditioning is supported')
    require(provenance['localized_receipts_sha256'] == digest(episode['localized_receipts']), 'OFFLINE localized receipt changed')
    require(bool(re.fullmatch('[0-9a-f]{64}', provenance['capture_receipt_sha256'])), 'OFFLINE missing capture receipt pin')
    expected = expected_calls(episode)
    require(len(episode['turns']) == 8, 'OFFLINE exactly eight turns required')
    clocks = []
    previous_history = []
    for i, turn in enumerate(episode['turns']):
        require(set(turn) == {'robot_state','task_command','memory','current_turn_feedback','images',
                             'offline_text_sha256','offline_request_sha256'}, 'OFFLINE turn field mismatch')
        validate_state(turn)
        require(input_identity(turn) == turn['offline_text_sha256'], 'OFFLINE text hash mismatch')
        clocks.append(turn['robot_state']['simulation_time_s'])
        if verify_images:
            request = request_for_turn(turn, image_data(root, turn))
            require(digest(request) == turn['offline_request_sha256'], 'OFFLINE frozen request hash mismatch')
        # Replay histories are recorded gold prefixes, never candidate outputs.
        history = turn['memory']['tool_history']
        require(type(history) is list and len(history) == i, 'OFFLINE gold history must contain every prior turn')
        require(history[:max(0,i-1)] == previous_history, 'OFFLINE frozen gold prefix changed across turns')
        previous_history = history
        for j, item in enumerate(history):
            require(set(item) == {'tool_call','tool_result','sim_s', *FLAGS}, 'OFFLINE history entry fields mismatch')
            validate_call(item['tool_call'])
            require(all(item['tool_call'][k] == expected[j][k] for k in expected[j] if k != 'thought'), 'OFFLINE gold history target mismatch')
            require(all(item[k] is v for k,v in FLAGS.items()), 'OFFLINE history flags mismatch')
            # Localization feedback must be precisely the predeclared RGB estimate.
            if j in (0, 4):
                require(item['tool_result'] == episode['localized_receipts'][j//4], 'OFFLINE localization feedback differs from target')
            else:
                result = item['tool_result']
                require(set(result) == {'outcome','phase','arm','sim_s','gripper_width_m','grasp_position_world_m', *FLAGS},
                        'OFFLINE motion receipt allowlist mismatch')
                require(result['arm'] == expected[j]['arm'], 'OFFLINE motion receipt arm mismatch')
                outcomes = {'pick_block':'grasp_verified_and_lifted','place_block':'placed_release_and_retreat',
                            'park_arm':'parked_clear_115mm' if expected[j]['arm']=='left' else 'parked_clear_185mm'}
                require(result['outcome'] == outcomes[expected[j]['tool']], 'OFFLINE canonical motion receipt outcome mismatch')
                require(type(result['phase']) is str and all(result[k] is v for k,v in FLAGS.items()), 'OFFLINE invalid motion receipt')
                require(type(result['grasp_position_world_m']) is list and len(result['grasp_position_world_m']) == 3,
                        'OFFLINE encoder grasp position shape mismatch')
                for number in [result['sim_s'],result['gripper_width_m'],*result['grasp_position_world_m']]:
                    require(type(number) in (int,float) and math.isfinite(number), 'OFFLINE invalid motion sensor value')
        transfers = turn['memory']['completed_transfers']
        places = [c for c in expected[:i] if c['tool'] == 'place_block']
        require(type(transfers) is list and len(transfers) == len(places), 'OFFLINE recorded transfer count mismatch')
        for transfer, place in zip(transfers, places):
            require(set(transfer) == {'arm','dest_layer','release_s', *FLAGS}, 'OFFLINE transfer receipt allowlist mismatch')
            require(transfer['arm'] == place['arm'] and type(transfer['dest_layer']) is int and transfer['dest_layer'] == place['dest_layer'], 'OFFLINE transfer receipt target mismatch')
            require(all(transfer[k] is v for k,v in FLAGS.items()) and type(transfer['release_s']) in (int,float) and math.isfinite(transfer['release_s']), 'OFFLINE invalid transfer receipt')
        for feedback in turn['current_turn_feedback']:
            require(set(feedback) == {'tool_call','tool_result'}, 'OFFLINE feedback fields mismatch')
            require(any(feedback['tool_call'] == h['tool_call'] and feedback['tool_result'] == h['tool_result'] for h in history),
                    'OFFLINE feedback must refer to a prior frozen receipt')
    require(clocks == sorted(clocks), 'OFFLINE clock moved backwards')
    return expected


def load_manifest(path, expected_sha=None, verify_images=True, permit_synthetic=False):
    path = Path(path).resolve()
    expected_sha = expected_sha or path.with_suffix(path.suffix+'.sha256').read_text().strip()
    verify_hash(path, expected_sha)
    manifest = strict_json(path.read_text())
    require(manifest['evaluation_kind'] == 'OFFLINE' and manifest['version'] == VERSION, 'OFFLINE manifest version mismatch')
    require(all(manifest[k] is v for k, v in FLAGS.items()), 'OFFLINE manifest flags mismatch')
    require(permit_synthetic or manifest['synthetic_only'] is False, 'OFFLINE synthetic fixture cannot be evaluated as reserve')
    require(manifest['settings'] == SETTINGS and manifest['split_rule'] == SPLIT_RULE, 'OFFLINE frozen settings mismatch')
    require(manifest['contract_sha256'] == sha(ROOT/'frozen_contract.py'), 'OFFLINE prompt/contract source mismatch')
    episodes = manifest['episodes']
    validate_attestation(manifest['exclusion_attestation'], episodes)
    require(manifest['exclusion_attestation_sha256'] == digest(manifest['exclusion_attestation']), 'OFFLINE attestation hash mismatch')
    require(manifest['partitions'] == {str(k):v for k,v in partition(episodes).items()}, 'OFFLINE partition mismatch')
    require(len({e['scene_seed'] for e in episodes}) == len(episodes), 'OFFLINE duplicate scene seeds')
    require(len({e['geometry_sha256'] for e in episodes}) == len(episodes), 'OFFLINE duplicate scene geometry')
    for episode in episodes:
        validate_episode(episode, path.parent, verify_images)
    return manifest, expected_sha


def build(index_path, authority_path, authority_sha, output, synthetic_only=False):
    index_path, authority_path, output = Path(index_path), Path(authority_path), Path(output)
    require(not output.exists(), 'OFFLINE output manifest already exists')
    verify_hash(authority_path, authority_sha)
    index = strict_json(index_path.read_text())
    require(set(index) == {'evaluation_kind','episodes'}, 'OFFLINE capture index fields mismatch')
    require(index['evaluation_kind'] == 'OFFLINE', 'OFFLINE capture index label missing')
    episodes = copy.deepcopy(index['episodes'])
    # The input index is already content-hashed by the collector. Do not repair,
    # filter, resample, rebalance or rewrite any admitted episode at build time.
    authority = strict_json(authority_path.read_text())
    validate_attestation(authority, episodes)
    for e in episodes:
        validate_episode(e, index_path.parent)
    manifest = tagged(version=VERSION, synthetic_only=synthetic_only, settings=SETTINGS,
                      split_rule=SPLIT_RULE, contract_sha256=sha(ROOT/'frozen_contract.py'),
                      partitions={str(k):v for k,v in partition(episodes).items()}, episodes=episodes,
                      exclusion_attestation=authority, exclusion_attestation_sha256=digest(authority),
                      source_index_sha256=sha(index_path), source_attestation_file_sha256=authority_sha)
    # Output uses exactly the input's relative data root; copying is explicit and
    # content checked. No absolute local paths become part of public manifests.
    output.parent.mkdir(parents=True, exist_ok=True)
    for e in episodes:
        for turn in e['turns']:
            for rec in turn['images'].values():
                src, dst = contained(index_path.parent, rec['path']), contained(output.parent, rec['path'])
                if src != dst:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if dst.exists():
                        verify_hash(dst, rec['sha256'])
                    else:
                        shutil.copyfile(src, dst)
    write_json(output, manifest)
    output.with_suffix(output.suffix+'.sha256').write_text(sha(output)+'\n')
    load_manifest(output, permit_synthetic=synthetic_only)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture-index', type=Path, required=True)
    p.add_argument('--exclusion-attestation', type=Path, required=True)
    p.add_argument('--attestation-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    build(args.capture_index, args.exclusion_attestation, args.attestation_sha256, args.output)
    print('OFFLINE manifest frozen: '+str(args.output))


if __name__ == '__main__':
    main()
