"""Resolve current artifacts and immutable historical path references."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/artifact_paths.json'

def path_config():
    return json.loads(CONFIG.read_text(encoding='utf-8'))

def resolve_artifact(name, root=ROOT):
    """Resolve explicit legacy mappings, without creating a reports directory."""
    path = Path(name)
    if path.is_absolute():
        try: name = str(path.relative_to(root))
        except ValueError: raise ValueError('Artifact outside project')
    result = root / path_config()['legacy_paths'].get(str(name), str(name))
    if not result.resolve().is_relative_to(root.resolve()):
        raise ValueError('Artifact escapes project')
    return result

def verified_artifact(name, expected):
    """Resolve only an explicit historical alias, then verify its exact bytes."""
    path = resolve_artifact(name)
    if not path.is_file():
        raise FileNotFoundError(f'Historical artifact unavailable: {name} -> {path}')
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Historical artifact hash mismatch: {name} -> {path}')
    return path

def historical_source(name, expected):
    """Return the file with the recorded hash, never substitute a changed source."""
    current = ROOT / name
    if current.is_file() and hashlib.sha256(current.read_bytes()).hexdigest() == expected:
        return current
    item = path_config()['historical_sources_by_sha256'].get(expected)
    if item:
        source = ROOT / item['path']
        if hashlib.sha256(source.read_bytes()).hexdigest() == expected:
            return source
    raise FileNotFoundError(f'Historical source unavailable: {name} sha256={expected}')
