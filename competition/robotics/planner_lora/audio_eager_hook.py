"""Process-local #411 shim; never edits installed files or bypasses support checks.

Gemma4Config alone receives a property override. Stock Transformers recursively
sets attention on subconfigs; turn scalar input into its supported nested map.
Halo still receives a scalar, retaining Hopper wide-head/flex setup conventions.
"""
from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parent

def audio_eager_request(value):
    if isinstance(value, dict):
        result = dict(value)
        result['audio_config'] = 'eager'
        return result
    if value is not None and not isinstance(value, str):
        raise TypeError('attention must be a string, None, or tower map')
    return {'': value, 'text_config': value, 'vision_config': value, 'audio_config': 'eager'}


def patch_config_class(config_class, base_class):
    """Same callable used in source-extracted CPU tests and the real runtime."""
    if config_class.__dict__.get('_rua_audio_eager_v2', False):
        return
    prop = base_class._attn_implementation
    if not isinstance(prop, property) or prop.fset is None:
        raise RuntimeError('unsupported Transformers config API')
    def set_attention(self, value):
        prop.fset(self, audio_eager_request(value))
        if getattr(self, 'audio_config', None) is not None:
            selected = assert_audio_eager(self)
            if os.environ.get('HALO_REPRO_V2_TRACE_ATTENTION') == 'true':
                print(json.dumps({'event':'rua_v2_config_attention', 'resolved':selected,
                                  'diagnostic_only':True, 'formal_eligible':False,
                                  'official_image_qualified':False, 'final_review':False}), flush=True)
    config_class._attn_implementation = property(prop.fget, set_attention)
    config_class._rua_audio_eager_v2 = True


def assert_audio_eager(config):
    if getattr(config, 'model_type', None) != 'gemma4':
        raise ValueError('expected full Gemma4 config')
    if getattr(config, 'audio_config', None) is None:
        raise ValueError('E4B audio tower must not be removed')
    if config.audio_config._attn_implementation != 'eager':
        raise ValueError('#411 unsafe audio backend')
    return {key: getattr(config, key)._attn_implementation
            for key in ('text_config', 'vision_config', 'audio_config')}


def install():
    import transformers
    pins = json.loads((ROOT/'TRANSFORMERS_SOURCE_PINS.json').read_text())
    if transformers.__version__ != pins['version']:
        raise RuntimeError('unverified Transformers version; refuse hook')
    root = Path(transformers.__file__).resolve().parent
    for name, item in pins['files'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != item['sha256']:
            raise RuntimeError('unverified Transformers source: '+name)
    from transformers import PretrainedConfig
    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config
    patch_config_class(Gemma4Config, PretrainedConfig)
    return {'hook': 'Gemma4Config scalar/dict audio eager v2', 'files_mutated': False,
            'transformers_version': transformers.__version__}
