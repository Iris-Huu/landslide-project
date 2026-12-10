"""Resolve configurable local paths without executing frozen experiment code."""
import json
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {'project': '.', 'pipeline': 'pipeline', 'results': 'results_tables',
            'formal_assets': 'assets/formal_runtime', 'raw_data': 'data/raw/CAS', 'weights': 'weights',
            'histogram_mapping': 'provenance/histogram_mappings.json'}

def load_paths(config_path=None):
    config_path = Path(config_path or ROOT/'configs/formal_paths.json').expanduser().resolve()
    supplied = json.loads(config_path.read_text(encoding='utf-8'))
    result = {}
    for key, default in DEFAULTS.items():
        value = Path(os.environ.get('LANDSLIDE_' + key.upper(), supplied.get(key, default))).expanduser()
        result[key] = (ROOT / value).resolve() if not value.is_absolute() else value.resolve()
    return result

def require_external_output(path, paths):
    out = Path(path).expanduser().resolve()
    for key in ('project','pipeline','results','formal_assets','raw_data','weights'):
        protected = paths[key]
        if out == protected or out in protected.parents or protected in out.parents:
            raise ValueError(f'output overlaps protected {key} path: {out}')
    return out

def verify_release_file(release_relative, actual):
    entries = {}
    for line in (ROOT/'provenance/release_v1_manifest.sha256').read_text(encoding='utf-8-sig').splitlines():
        digest, name = line.split('  ', 1)
        entries[name.removeprefix('./')] = digest
    expected = entries[release_relative]
    if hashlib.sha256(Path(actual).read_bytes()).hexdigest() != expected:
        raise ValueError(f'frozen release file differs: {release_relative}')

def resolve_recorded_path(name, paths):
    """Resolve a frozen historical path without modifying the frozen record."""
    old_project = '/root/autodl-tmp/landslide_project/'
    old_pipeline = '/root/autodl-tmp/supervisor_pilot/'
    if name.startswith(old_project):
        root, rel = paths['project'], Path(name[len(old_project):])
        if rel.is_absolute() or '..' in rel.parts: raise ValueError('unsupported recorded path')
        candidates = [root / rel]
    else:
        if name.startswith(old_pipeline): name = name[len(old_pipeline):]
        rel = Path(name)
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('unsupported recorded path')
        candidates = [paths['pipeline'] / rel, paths['formal_assets'] / rel]
    for candidate in candidates:
        if candidate.exists(): return candidate.resolve()
    return candidates[-1].resolve()
