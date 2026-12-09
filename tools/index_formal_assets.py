#!/usr/bin/env python3
"""Index local formal assets without opening raw imagery or labels."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
from formal_paths import load_paths

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT / 'configs/formal_paths.json'))
    parser.add_argument('--output', default=str(ROOT / 'provenance/formal_assets.json'))
    args = parser.parse_args()
    paths = load_paths(args.config)
    project, supervisor, raw, weights = (paths[k] for k in ('project','formal_assets','raw_data','weights'))
    frozen = paths['pipeline']
    mapping = {}
    if paths['histogram_mapping'].is_file():
        document = json.loads(paths['histogram_mapping'].read_text(encoding='utf-8'))
        for item in document.get('mappings', []):
            rel = Path(item['relative_path'])
            if rel.is_absolute() or '..' in rel.parts or rel.suffix != '.npz':
                raise ValueError('unsafe histogram mapping: ' + str(rel))
            if str(rel) in mapping:
                raise ValueError('duplicate histogram mapping: ' + str(rel))
            actual = Path(item['actual_path']).expanduser().resolve()
            if actual.suffix.lower() != '.npz':
                raise ValueError('mapped histogram must be an NPZ file')
            mapping[str(rel)] = actual
    expected = {}
    def register(path, digest, source):
        path = str(path.resolve()); expected.setdefault(path, {}).setdefault(digest.lower(), []).append(source)
    preregs = list(frozen.glob('*/PREREGISTRATION.json')) + list(frozen.glob('*/*_PREREG.json'))
    for prereg in preregs:
        record = json.loads(prereg.read_text(encoding='utf-8'))
        for name, digest in record.get('dependency_sha256', {}).items():
            if not isinstance(digest, str) or len(digest) != 64: continue
            if name.startswith('/root/autodl-tmp/landslide_project/'):
                path = project / name.removeprefix('/root/autodl-tmp/landslide_project/')
            elif name.startswith('/root/autodl-tmp/supervisor_pilot/'):
                path = supervisor / name.removeprefix('/root/autodl-tmp/supervisor_pilot/')
            else: path = supervisor / name
            register(path, digest, 'pipeline/' + str(prereg.relative_to(frozen)))
    assets = []; seen = {}
    def add(path, kind, logical, baseline=None, source=None):
        path = path.resolve(); key = str(path)
        if key in seen:
            seen[key]['logical_names'].append(logical)
            if baseline: register(path, baseline, source)
            return
        actual = path
        if kind == 'stored_block_histogram' and path.is_relative_to(supervisor):
            actual = mapping.get(str(path.relative_to(supervisor)), path)
            if actual.is_relative_to(raw):
                raise ValueError('histogram mapping points into raw data')
        item = {'logical_names':[logical], 'kind':kind, 'actual_path':str(actual), 'canonical_path':key, 'exists':actual.is_file(), 'purpose':kind}
        if actual.is_relative_to(project): item['project_relative_path'] = str(actual.relative_to(project))
        if baseline: register(path,baseline,source)
        if actual.is_file(): item.update(size_bytes=actual.stat().st_size, sha256=sha(actual))
        else: item.update(size_bytes=None, sha256=None)
        assets.append(item); seen[key] = item
    for registry in ('formal/models.json','lx/models.json'):
        for m in json.loads((frozen / registry).read_text(encoding='utf-8')):
            p = Path(m['checkpoint'])
            if p.is_absolute() and str(p).startswith('/root/autodl-tmp/landslide_project/'):
                p = project / str(p).removeprefix('/root/autodl-tmp/landslide_project/')
            elif not p.is_absolute(): p = supervisor / p
            add(p,'formal_model',registry+':'+m['id'],m['checkpoint_sha256'],'pipeline/'+registry)
    # Frozen main protocol also consumes AdaBN buffers, which are not listed in models.json.
    formal_protocol = json.loads((frozen/'formal/PREREGISTRATION.json').read_text(encoding='utf-8'))
    for model in formal_protocol.get('models', []):
        if model.get('adabn_buffers'):
            add(supervisor/model['adabn_buffers'], 'formal_adabn_buffers', model['id'] + ':adabn',
                model['adabn_buffers_sha256'], 'pipeline/formal/PREREGISTRATION.json')
    # The A484 models support the published source-held-out diagnostic.
    held = json.loads((frozen/'formal/src_heldout.json').read_text(encoding='utf-8'))
    for seed, item in held.get('A484', {}).items():
        p = project / f'experiments/uav_A484_formal_fixed400_kY6hnfcR/seed{seed}/training/last.pt'
        add(p,'source_heldout_model','A484 seed '+seed,item.get('checkpoint_sha256'),'pipeline/formal/src_heldout.json')
    specs = [
        ('resnet50/resnet50-0676ba61.pth','0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a'),
        ('mit_b2/model.safetensors','ab18b54f81748427bae1183160822903470bcca0e3121944c0d185b4b1816a95'),
        ('dinov3/dinov3-vitl16-pretrain-lvd1689m/model.safetensors','dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179'),
        ('dinov3/dinov3-vitl16-pretrain-sat493m/model.safetensors','4e6356d992c1301b5e7c275f465e47296c5c4ad17052e262b29fc21e82ccc698')]
    for name,digest in specs: add(weights/name,'pretrained_weight',name,digest,'release weight metadata or frozen configuration')
    ancillary = ROOT/'provenance/ancillary_transfer.json'
    if ancillary.is_file():
        for rec in json.loads(ancillary.read_text(encoding='utf-8')).get('items', []):
            path = project/rec['destination']
            baseline = rec['sha256'] if rec['baseline_status'] == 'matches_frozen_hash' else None
            add(path, 'formal_ancillary', rec['destination'], baseline, 'frozen protocol')
            seen[str(path.resolve())]['transfer_sha256'] = rec['sha256']
    for band in ('formal/test', 'lx/test'):
        for job in json.loads((frozen/band/'index.json').read_text(encoding='utf-8')):
            add(supervisor/band/'hist'/(job+'.npz'), 'stored_block_histogram', band+':'+job)
    for stage in ('lx/ft', 'lx/fta', 'lx/ca', 'formal/cb'):
        for result in sorted((frozen/stage/'runs').glob('*.json')):
            rec = json.loads(result.read_text(encoding='utf-8'))
            job = rec.get('job', result.stem)
            hashes = rec.get('hist_sha256')
            if isinstance(hashes, str):
                add(supervisor/stage/'hist'/(job+'.npz'), 'stored_block_histogram', stage+':'+job, hashes, 'pipeline/' + str(result.relative_to(frozen)))
            elif isinstance(hashes, dict):
                for tag, digest in hashes.items():
                    add(supervisor/stage/'hist'/(job+'__'+tag+'.npz'), 'stored_block_histogram', stage+':'+job+':'+tag, digest, 'pipeline/' + str(result.relative_to(frozen)))
    # Stored logits are derived analysis artifacts, not test imagery or labels.
    for p in sorted(supervisor.rglob('*.npz')):
        if 'hist' in p.parts: add(p,'stored_block_histogram',str(p.relative_to(supervisor)))
    # Include missing frozen dependencies as well as files discovered locally.
    # Enumerating only existing files would hide omitted formal histograms.
    for name in sorted(list(expected)):
        path = Path(name)
        if path.suffix == '.npz' and path.is_relative_to(supervisor):
            add(path, 'stored_block_histogram', 'frozen dependency: ' + str(path.relative_to(supervisor)))
    for key,item in seen.items():
        references = expected.get(key,{})
        item['expected_sha256'] = references
        if len(references)>1: item['verification'] = 'conflicting_frozen_hashes'
        elif not item['exists']: item['verification'] = 'missing'
        elif not references: item['verification'] = 'current_hash_only_no_frozen_baseline'
        else: item['verification'] = 'matches_frozen_hash' if item['sha256'] in references else 'mismatch'
        if item.get('transfer_sha256') and item['sha256'] != item['transfer_sha256']:
            item['verification'] = 'mismatch'
    # Do not enumerate raw directories. Reuse earlier recorded sizes, if available.
    prior_raw = {}
    prior_path = ROOT/'provenance/formal_assets.json'
    if prior_path.is_file():
        prior = json.loads(prior_path.read_text(encoding='utf-8'))
        prior_raw = {x['logical_names'][0]: (x, prior.get('generated_utc'))
                     for x in prior.get('assets', []) if x.get('kind') == 'raw_data_directory'}
    for name in ['Moxitaidi_UAV_0.6m','Moxitaidi_SAT','Longxi_UAV','Longxi_SAT','Jiuzhai_UAV_0.5m','Mengdong','Hokkaido','Palu','Lombok']:
        p = raw/name; old, observed = prior_raw.get('CAS '+name, ({}, None))
        same_path = old.get('actual_path') == str(p)
        item = {'logical_names':['CAS '+name], 'kind':'raw_data_directory', 'actual_path':str(p), 'purpose':'original imagery and labels; access restricted', 'exists':p.is_dir(), 'size_bytes':old.get('size_bytes') if same_path else None, 'file_count':old.get('file_count') if same_path else None, 'size_observed_utc':old.get('size_observed_utc', observed) if same_path else None, 'sha256':None, 'verification':'not_read_test_data_prohibited', 'recorded_hash_sources':['data/interim/splits/', 'pipeline/formal/test/ACCESS_LOG.json', 'pipeline/lx/test/ACCESS_LOG.json']}
        if p.is_relative_to(project): item['project_relative_path'] = str(p.relative_to(project))
        assets.append(item)
    result={'generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source':'release v1.0 registries and local assets', 'config':str(Path(args.config).resolve()), 'assets':assets, 'notes':['Current-only hashes do not establish historical consistency.','Raw data directories are not enumerated; prior size observations are explicitly dated.','Stored logits retained; no evaluation performed.']}
    target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    from collections import Counter
    print('assets:',len(assets),'status:',dict(Counter(a['verification'] for a in assets)),'output:',target)
    return 1 if any(a['verification'] in ('missing','mismatch','conflicting_frozen_hashes') for a in assets) else 0

if __name__ == '__main__': raise SystemExit(main())
