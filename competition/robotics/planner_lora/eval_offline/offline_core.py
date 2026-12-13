"""OFFLINE receipt-conditioned decision grading. No native tool execution."""
import base64
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace
import unicodedata
from adapter_loader import FLAGS, require, sha, verify_hash
from frozen_contract import (CAMERAS, SYSTEM_PROMPT, RUA_TOOL_CALL_SCHEMA, PARAMS,
                             REQUIRED, build_request, validate_call, parse_tool_content,
                             strict_json as frozen_strict_json)

ROOT = Path(__file__).resolve().parent
SEEDS = (202612051, 202612052, 202612053)
VERSION = 'OFFLINE-8turn-v1.2'
SPLIT_RULE = 'OFFLINE-sha256-seed-pair-quota-matching-v1'
XYZ_TOLERANCE_M = 0.005
YAW_TOLERANCE_DEG = 5.0
TOOLS = ('localize_scene', 'pick_block', 'place_block', 'park_arm',
         'localize_scene', 'pick_block', 'place_block', 'dwell_hold')
SETTINGS = dict(temperature=0.0, do_sample=False, max_new_tokens=512,
                enable_thinking=False, dtype='bfloat16', attention_implementation='eager',
                deterministic_algorithms=True, tf32=False, max_calls=216,
                max_total_tokens=730000, max_wall_seconds=810,
                xyz_tolerance_m=XYZ_TOLERANCE_M, directed_yaw_tolerance_deg=YAW_TOLERANCE_DEG)
ROBOT_KEYS = {'simulation_time_s', 'remaining_time_s', 'arm_order', 'coordinate_frame',
              'joint_encoder_rad', 'gripper_width_m', 'grasp_center_encoder_base_m',
              'gripper_orientation_encoder_base_rpy_deg'}
MEMORY_KEYS = {'tool_history', 'completed_transfers', 'active_skill_status'}
FORBIDDEN = re.compile(r'(^|_)(gt|ground_truth|scorer|score|success|oracle|privileged|hidden|object_pose|scene_layout)(_|$)', re.I)


def finite_tree(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            finite_tree(v)
    elif isinstance(obj, list):
        for v in obj:
            finite_tree(v)
    elif isinstance(obj, float):
        require(math.isfinite(obj), 'OFFLINE JSON contains nonfinite number')


def strict_json(raw):
    # Frozen parser rejects named constants/duplicates; this extra recursive check
    # closes Python json's numeric-overflow (1e999) case before reporting parse validity.
    obj = frozen_strict_json(raw)
    finite_tree(obj)
    return obj


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def bytes_sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def tagged(**kwargs):
    return dict(evaluation_kind='OFFLINE', **FLAGS, **kwargs)


def canonical_episode_id(value):
    require(type(value) is str and value == unicodedata.normalize('NFC', value), 'OFFLINE ID must be NFC text')
    require(bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:/-]{0,159}', value)), 'OFFLINE invalid canonical ID')
    require('..' not in value and not value.startswith('/'), 'OFFLINE unsafe ID')
    return value


def partition(episodes):
    """Globally assign hash-ranked (seed, id) pairs subject to per-arm quotas.

    Sorting all pairs avoids independent per-seed selection overlaps. Each arm's
    quotas differ by <=1; remainder rotates across arms, balancing totals too.
    No Python hash(), filesystem ordering or candidate responses affect the split.
    """
    ids = [canonical_episode_id(e['episode_id']) for e in episodes]
    require(len(set(ids)) == len(ids) and ids, 'OFFLINE duplicate/empty episode IDs')
    result = {s: [] for s in SEEDS}
    offset = 0
    for arm in ('left', 'back'):
        group = [e['episode_id'] for e in episodes if e['first_arm'] == arm]
        q, rem = divmod(len(group), 3)
        quotas = {s: q for s in SEEDS}
        for i in range(rem):
            quotas[SEEDS[(offset+i) % 3]] += 1
        offset = (offset+rem) % 3
        pairs = sorted((hashlib.sha256((str(s)+'||'+eid).encode()).hexdigest(), s, eid)
                       for s in SEEDS for eid in group)
        assigned = set()
        for _, seed, eid in pairs:
            if eid not in assigned and quotas[seed]:
                result[seed].append(eid)
                quotas[seed] -= 1
                assigned.add(eid)
        require(len(assigned) == len(group), 'OFFLINE partition failed')
    require(sum(map(len, result.values())) == len(ids), 'OFFLINE unknown first_arm')
    for seed in SEEDS:
        result[seed].sort(key=lambda eid: (hashlib.sha256((str(seed)+'||'+eid).encode()).hexdigest(), eid))
    return result


def reject_privileged(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            require(not FORBIDDEN.search(k), 'OFFLINE forbidden model-input field: '+k)
            reject_privileged(v)
    elif isinstance(obj, list):
        for v in obj:
            reject_privileged(v)
    finite_tree(obj)


def validate_state(turn):
    require(set(turn['robot_state']) == ROBOT_KEYS, 'OFFLINE robot-state allowlist mismatch')
    state = turn['robot_state']
    require(state['arm_order'] == ['left', 'back'] and state['coordinate_frame'] == 'encoder_arm_base',
            'OFFLINE robot frame/order mismatch')
    for key, shape in [('joint_encoder_rad', (2, 7)), ('gripper_width_m', (2,)),
                       ('grasp_center_encoder_base_m', (2, 3)),
                       ('gripper_orientation_encoder_base_rpy_deg', (2, 3))]:
        def check(value, dims):
            if not dims:
                require(type(value) in (int, float) and math.isfinite(value), 'OFFLINE invalid encoder number')
            else:
                require(type(value) is list and len(value) == dims[0], 'OFFLINE encoder shape mismatch')
                for x in value:
                    check(x, dims[1:])
        check(state[key], shape)
    for key in ('simulation_time_s', 'remaining_time_s'):
        require(type(state[key]) in (int, float) and 0 <= state[key] <= 60, 'OFFLINE invalid clock')
    require(set(turn['memory']) == MEMORY_KEYS, 'OFFLINE memory allowlist mismatch')
    require(turn['memory']['active_skill_status'] is None, 'OFFLINE decision boundary has active skill')
    require(type(turn['task_command']) is str, 'OFFLINE invalid task text')
    require(isinstance(turn['current_turn_feedback'], list), 'OFFLINE invalid feedback')
    for key in ('robot_state', 'memory', 'current_turn_feedback'):
        reject_privileged(turn[key])


def contained(root, relative):
    require(type(relative) is str and not Path(relative).is_absolute(), 'OFFLINE path must be relative')
    p = (Path(root)/relative).resolve()
    require(p.is_relative_to(Path(root).resolve()), 'OFFLINE path escapes data root')
    # Never permit caller-controlled paths to protected datasets, even via symlinks.
    require(not re.search(r'fresh[-_]pool[-_]v2[_\.]2|(?:seed[_-]?|holdout[/_-])(?:[6-9]|1[0-5])(?:\D|$)', str(p), re.I),
            'OFFLINE protected path denied')
    return p


def image_data(root, turn):
    from PIL import Image
    require(set(turn['images']) == set(CAMERAS), 'OFFLINE requires exactly four cameras')
    images = {}
    for cam in CAMERAS:
        rec = turn['images'][cam]
        p = contained(root, rec['path'])
        verify_hash(p, rec['sha256'])
        data = p.read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            require(im.format == 'PNG' and im.mode == 'RGB' and im.size == (320, 240), 'OFFLINE image must be 320x240 RGB PNG')
            im.load()
        images[cam] = base64.b64encode(data).decode()
    return images


def request_for_turn(turn, images):
    validate_state(turn)
    body = {'prompt': turn['task_command'], 'images': images, '_offline_robot_state': turn['robot_state']}
    mg = SimpleNamespace(robot_state=lambda body, seconds, tcp: body['_offline_robot_state'])
    return build_request(SimpleNamespace(model='google/gemma-4-E4B-it'), body,
                         turn['robot_state']['simulation_time_s'], turn['memory'],
                         turn['current_turn_feedback'], mg, None)


def input_identity(turn):
    return digest({k: turn[k] for k in ('robot_state', 'task_command', 'memory', 'current_turn_feedback')})


def make_call(tool, **args):
    obj = dict(thought='OFFLINE frozen RGB-derived receipt target', tool=tool, **dict.fromkeys(PARAMS))
    obj.update(args)
    validate_call(obj)
    return obj


def expected_calls(episode):
    receipts = episode['localized_receipts']
    require(len(receipts) == 2, 'OFFLINE requires layer-2 and layer-1 localized receipts')
    calls = []
    arms = []
    for idx, r in enumerate(receipts):
        require(set(r) == {'destination', 'target_block', *FLAGS}, 'OFFLINE localization receipt fields mismatch')
        require(all(r[k] is v for k, v in FLAGS.items()), 'OFFLINE receipt diagnostic flags mismatch')
        dest, target = r['destination'], r['target_block']
        require(set(dest) == {'x_m', 'y_m', 'yaw_deg'}, 'OFFLINE destination fields mismatch')
        require(set(target) == {'layer', 'x_m', 'y_m', 'z_m', 'yaw_deg', 'recommended_arm'}, 'OFFLINE target fields mismatch')
        require(type(target['layer']) is int and target['layer'] == 2-idx, 'OFFLINE localized layer mismatch')
        arm = target['recommended_arm']
        require(arm in ('left', 'back'), 'OFFLINE invalid frozen arm')
        delta = abs((target['yaw_deg'] - dest['yaw_deg'] + 90) % 180 - 90)
        require(arm == ('left' if delta < 45 else 'back'), 'OFFLINE frozen orientation arm rule mismatch')
        arms.append(arm)
        calls.extend([make_call('localize_scene', layer=2-idx),
                      make_call('pick_block', arm=arm, **{k: target[k] for k in ('x_m','y_m','z_m','yaw_deg')}),
                      make_call('place_block', arm=arm, dest_x_m=dest['x_m'], dest_y_m=dest['y_m'],
                                dest_layer=1+idx, place_yaw_deg=dest['yaw_deg']+(90 if arm == 'back' else 0)),
                      make_call('park_arm' if idx == 0 else 'dwell_hold', arm=arm)])
    require(arms[0] == episode['first_arm'] and arms[1] != arms[0], 'OFFLINE first/second arm mismatch')
    require(receipts[0]['destination'] == receipts[1]['destination'], 'OFFLINE v2.1 empty-base destination cache changed')
    return calls


def grade_turn(raw, expected, complete=True):
    validate_call(expected)
    row = tagged(offline_raw_json_parse=False, offline_fenced_json_parse=False,
                 offline_fence_stripped=False, offline_schema_pass=False,
                 offline_tool_name_correct=False, offline_arm_correct=False,
                 offline_layer_correct=False, offline_coordinate_pass=False,
                 offline_yaw_pass=False, offline_turn_pass=False,
                 offline_coordinate_abs_errors_m={}, offline_yaw_abs_errors_deg={},
                 offline_completion_complete=bool(complete), offline_arm_required=expected['arm'] is not None, offline_error=None)
    try:
        strict_json(raw)
        row['offline_raw_json_parse'] = True
    except (ValueError, TypeError, OverflowError):
        pass
    try:
        text, fenced = parse_tool_content(raw)
        row['offline_fence_stripped'] = fenced
        call = strict_json(text)
        row['offline_fenced_json_parse'] = True
        # Exact tool/arm diagnostics remain independent of the stricter schema
        # gate; a correctly named tool with malformed args is still a failed turn.
        if type(call) is dict:
            row['offline_tool_name_correct'] = type(call.get('tool')) is str and call['tool'] == expected['tool']
            row['offline_arm_correct'] = 'arm' in call and type(call['arm']) is type(expected['arm']) and call['arm'] == expected['arm']
        validate_call(call)
        row['offline_schema_pass'] = True
        row['offline_tool_name_correct'] = call['tool'] == expected['tool']
        row['offline_arm_correct'] = call['arm'] == expected['arm']
        row['offline_layer_correct'] = all(call[k] == expected[k] for k in ('layer', 'dest_layer'))
        for key in ('x_m','y_m','z_m','dest_x_m','dest_y_m'):
            if expected[key] is not None and call[key] is not None:
                row['offline_coordinate_abs_errors_m'][key] = abs(call[key]-expected[key])
        for key in ('yaw_deg','place_yaw_deg'):
            if expected[key] is not None and call[key] is not None:
                row['offline_yaw_abs_errors_deg'][key] = abs((call[key]-expected[key]+180) % 360-180)
        coords = row['offline_coordinate_abs_errors_m']
        yaw = row['offline_yaw_abs_errors_deg']
        row['offline_coordinate_pass'] = (len(coords) == sum(expected[k] is not None for k in ('x_m','y_m','z_m','dest_x_m','dest_y_m'))
                                           and all(e <= XYZ_TOLERANCE_M+1e-12 for e in coords.values()))
        row['offline_yaw_pass'] = (len(yaw) == sum(expected[k] is not None for k in ('yaw_deg','place_yaw_deg'))
                                  and all(e <= YAW_TOLERANCE_DEG+1e-12 for e in yaw.values()))
        row['offline_turn_pass'] = complete and all(row[k] for k in ('offline_schema_pass','offline_tool_name_correct',
            'offline_arm_correct','offline_layer_correct','offline_coordinate_pass','offline_yaw_pass'))
    except (ValueError, TypeError, OverflowError) as exc:
        row['offline_error'] = str(exc)
    # Raw parse and exact runtime fence handling are separate diagnostics. The
    # primary pass follows the frozen runtime's complete outer-fence handling.
    return row


def grade_episode(responses, expected, complete=None):
    require(len(expected) == 8 and [x['tool'] for x in expected] == list(TOOLS), 'OFFLINE invalid eight-turn target')
    complete = complete if complete is not None else [True]*len(responses)
    require(len(complete) == len(responses), 'OFFLINE completion flag length mismatch')
    rows = [grade_turn(responses[i] if i < len(responses) else '', expected[i],
                       complete[i] if i < len(complete) else False) for i in range(8)]
    result = tagged(offline_turns=rows, offline_8turn_trajectory_pass=len(responses) == 8 and all(r['offline_turn_pass'] for r in rows),
                    offline_post_transfer_1_park_recall=rows[3]['offline_tool_name_correct'])
    result['offline_metrics'] = summarize([result])
    return result


def summarize(episodes):
    require(bool(episodes), 'OFFLINE empty results')
    turns = [r for e in episodes for r in e['offline_turns']]
    require(all(len(e['offline_turns']) == 8 for e in episodes), 'OFFLINE incomplete episode rows')
    stats = tagged(offline_episode_count=len(episodes), offline_turn_count=len(turns),
                   offline_8turn_trajectory_pass_count=sum(e['offline_8turn_trajectory_pass'] for e in episodes),
                   offline_8turn_tool_decision_accuracy=sum(e['offline_8turn_trajectory_pass'] for e in episodes)/len(episodes),
                   offline_post_transfer_1_park_recall=sum(e['offline_post_transfer_1_park_recall'] for e in episodes)/len(episodes))
    required_arms = [r for r in turns if r['offline_arm_required']]
    stats['offline_arm_selection_count'] = len(required_arms)
    stats['offline_arm_selection_accuracy'] = sum(r['offline_arm_correct'] for r in required_arms)/len(required_arms) if required_arms else None
    for key in ('offline_raw_json_parse','offline_fenced_json_parse','offline_schema_pass','offline_tool_name_correct',
                'offline_layer_correct','offline_arm_correct','offline_turn_pass'):
        stats[key+'_rate'] = sum(r[key] for r in turns)/len(turns)
    stats['offline_tool_accuracy_by_position'] = [sum(e['offline_turns'][i]['offline_tool_name_correct'] for e in episodes)/len(episodes) for i in range(8)]
    for field, label in [('offline_coordinate_abs_errors_m','offline_coordinate'),('offline_yaw_abs_errors_deg','offline_yaw')]:
        values = [v for r in turns for v in r[field].values()]
        unit = 'm' if label.endswith('coordinate') else 'deg'
        stats[label+'_error_count'] = len(values)
        stats[label+'_mae_'+unit] = sum(values)/len(values) if values else None
        stats[label+'_max_'+unit] = max(values) if values else None
    return stats
