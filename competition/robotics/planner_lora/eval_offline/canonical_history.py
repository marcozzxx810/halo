"""095b: rewrite only rationale fields in already-recorded gold-prefix calls.

No target calls, expected_calls, localized receipts or future turns are consulted.
Feedback contains duplicate prior calls and must be changed consistently.
"""
import copy
import json
from pathlib import Path
from offline_core import ROOT, require

THOUGHTS = tuple(json.loads((ROOT/'CANONICAL_THOUGHTS.json').read_text())['thoughts'])
PLACEHOLDER = 'Use the recorded RGB localization and permitted sensor feedback.'


def rewrite_prior_turn(turn):
    result = copy.deepcopy(turn)
    old_history = turn['memory']['tool_history']
    require(len(old_history) <= 7, 'Only an eight-turn prior prefix is supported')
    for prior_index, item in enumerate(result['memory']['tool_history']):
        require(item['tool_call']['thought'] == PLACEHOLDER, 'Unexpected source rationale')
        item['tool_call']['thought'] = THOUGHTS[prior_index]
    for feedback in result['current_turn_feedback']:
        matches = [i for i, item in enumerate(old_history)
                   if feedback['tool_call'] == item['tool_call'] and feedback['tool_result'] == item['tool_result']]
        require(len(matches) == 1, 'Feedback must identify exactly one prior call')
        feedback['tool_call']['thought'] = THOUGHTS[matches[0]]
    return result


def strip_prior_thoughts(turn):
    result = copy.deepcopy(turn)
    for item in result['memory']['tool_history'] + result['current_turn_feedback']:
        item['tool_call']['thought'] = '<prior rationale>'
    for key in ('offline_text_sha256', 'offline_request_sha256'):
        result.pop(key, None)
    return result
