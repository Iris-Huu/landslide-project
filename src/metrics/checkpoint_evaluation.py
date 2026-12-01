"""Evaluate new hash-verified checkpoints with component-local probability mosaics."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from src.data_audit.e2_common import sha
from src.data.nodata_v1 import valid_mask_v1
from src.data.preprocessing import preprocess_rgb_uint8, resolve_preprocessing
from src.metrics.mosaic_v1 import ProbabilityMosaic
from src.metrics.boundary_v1 import boundary_counts, boundary_metrics
from src.metrics.spatial_bootstrap_v1 import METRICS, block_counts, bootstrap, metrics


def current_path(value, base):
    path = Path(value)
    path = (path if path.is_absolute() else base / path).resolve()
    if 'reports' in path.parts:
        raise ValueError('Current artifacts cannot use reports paths')
    return path


def verified(path, expected):
    if not path.is_file():
        raise FileNotFoundError(path)
    if not isinstance(expected, str) or sha(path) != expected:
        raise ValueError(f'Input hash mismatch: {path}')
    return path


def build_model(spec, base):
    kind = spec['architecture']
    if kind == 'small_unet':
        from src.models.unet import SmallUNet
        return SmallUNet(spec.get('base_channels', 8))
    if kind == 'deeplabv3plus':
        from src.models.deeplabv3plus import build_deeplabv3plus
        return build_deeplabv3plus(spec.get('encoder', 'resnet50'), None)[0]
    if kind == 'segformer':
        from src.models.segformer import build_segformer
        return build_segformer(spec.get('encoder', 'mit_b2'), None)[0]
    if kind == 'dinov3_linear':
        from src.models.dinov3_segmentation import build_local_dinov3
        snapshot = current_path(spec['snapshot'], base)
        required = {'config.json', 'preprocessor_config.json', 'model.safetensors'}
        if not required.issubset(spec['snapshot_sha256']):
            raise ValueError('DINOv3 snapshot hashes must pin model, config and normalization')
        for name, expected in spec['snapshot_sha256'].items():
            verified(current_path(name, snapshot), expected)
        return build_local_dinov3(snapshot)
    raise ValueError(f'Unknown architecture: {kind}')


def read_tile(row, base, side):
    stored_valid = None
    if row.get('format') == 'npz':
        path = verified(current_path(row['tile_path'], base), row['tile_sha256'])
        with np.load(path, allow_pickle=False) as data:
            image, label = data['image'], data['label']
            if 'valid' in data: stored_valid = data['valid'].copy()
    else:
        import rasterio
        image_path = verified(current_path(row['img_path'], base), row['img_sha256'])
        mask_path = verified(current_path(row['mask_path'], base), row['mask_sha256'])
        with rasterio.Env(GDAL_PAM_ENABLED='NO'):
            with rasterio.open(image_path) as ds: image = ds.read()
            with rasterio.open(mask_path) as ds:
                if ds.count != 1: raise ValueError('Single-channel mask required')
                label = ds.read(1)
    if image.shape != (3, side, side) or image.dtype != np.uint8:
        raise ValueError('RGB uint8 tile required')
    if label.shape != (side, side) or label.dtype != np.uint8 or not np.isin(label, [0, 1]).all():
        raise ValueError('Single-channel uint8 0/1 label required')
    if stored_valid is not None:
        if stored_valid.dtype != np.bool_ or stored_valid.shape != label.shape or ((label == 1) & ~stored_valid).any():
            raise ValueError('Stored original-grid validity is invalid or excludes positive labels')
        return image, label, stored_valid
    return image, label, valid_mask_v1(image, label)


def clean(values):
    return {name: float(x) if np.isfinite(x) else None for name, x in zip(METRICS, values)}


def prepare_tile_input(image, preprocessing, device):
    """The exact single-tile input path used for generic checkpoint inference."""
    return torch.from_numpy(preprocess_rgb_uint8(image, preprocessing).copy()).unsqueeze(0).to(device)


def load_evaluation_checkpoint(run, checkpoint_path, base):
    """Strictly load one trusted, hash-pinned checkpoint and its preprocessing."""
    verified(Path(checkpoint_path), run['checkpoint_sha256'])
    model = build_model(run['model'], base)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if checkpoint['config']['seed'] != run['seed']: raise ValueError('Checkpoint seed mismatch')
    preprocessing=(resolve_preprocessing(checkpoint['config'], run.get('preprocessing'), require_explicit=True)
                   if run['model']['architecture'] in ('deeplabv3plus','segformer')
                   else resolve_preprocessing({}, run.get('preprocessing')))
    if 'checkpoint_config' in run and checkpoint['config'] != run['checkpoint_config']:
        raise ValueError('Checkpoint config mismatch')
    if run['model']['architecture']=='dinov3_linear' and run.get('head_only',False):
        model.head.load_state_dict({k.removeprefix('head.'):v for k,v in checkpoint['model'].items()},strict=True)
    else: model.load_state_dict(checkpoint['model'],strict=True)
    return model, preprocessing


def evaluate_checkpoints(protocol_path, protocol_sha256, checkpoints, output, device='cpu'):
    protocol_path = current_path(protocol_path, Path.cwd())
    verified(protocol_path, protocol_sha256)
    protocol = json.loads(protocol_path.read_text())
    if protocol['schema_version'] != 1 or protocol['valid_policy'] != 'valid_mask_v1':
        raise ValueError('Unsupported evaluation schema or validity policy')
    if protocol.get('approved_for_evaluation') is not True:
        raise ValueError('New protocol is not approved for evaluation')
    base = protocol_path.parent
    rows_path = verified(current_path(protocol['manifest'], base), protocol['manifest_sha256'])
    with rows_path.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    tile_inputs = None
    if protocol.get('manifest_format') == 'frozen_uav_split_v1':
        rows = [r for r in rows if r.get('split_v1') == protocol['test_split']]
        if len(rows) != protocol['test_count']:
            raise ValueError('Frozen test count mismatch')
        data_dir = current_path(protocol['target_data_dir'], base)
        tile_inputs = []
        for row in rows:
            name = row['filename']
            if Path(name).name != name or row.get('platform') != 'UAV':
                raise ValueError('Invalid target filename or platform')
            image = current_path('img/'+name, data_dir)
            mask = current_path('mask/'+name, data_dir)
            if not image.is_file() or not mask.is_file(): raise FileNotFoundError(name)
            row.update(source='Moxitaidi_UAV_0.6m',img_path=str(image),mask_path=str(mask),
                       img_sha256=sha(image),mask_sha256=sha(mask))
            tile_inputs.append({'filename':name,'img_sha256':row['img_sha256'],'mask_sha256':row['mask_sha256']})
    runs = protocol['runs']
    if not rows or not runs or len({r['id'] for r in runs}) != len(runs):
        raise ValueError('Empty manifest/runs or duplicate run IDs')
    if set(checkpoints) != {r['id'] for r in runs}:
        raise ValueError('Checkpoint IDs must match protocol run IDs exactly')
    if len({(r['configuration'],r['seed']) for r in runs}) != len(runs):
        raise ValueError('Duplicate configuration/seed')
    for config in {r['configuration'] for r in runs}:
        specs = [r['model'] for r in runs if r['configuration'] == config]
        if any(spec != specs[0] for spec in specs):
            raise ValueError('One configuration must use one model specification')
    for run in runs:
        verified(current_path(checkpoints[run['id']], Path.cwd()), run['checkpoint_sha256'])
    side, step = protocol['tile_size'], protocol['grid_step']
    if not isinstance(side,int) or not isinstance(step,int) or not 0 < step <= side:
        raise ValueError('Invalid tile size/step')
    if not 0 <= protocol['threshold'] <= 1: raise ValueError('Invalid threshold')
    for name, expected in protocol.get('source_sha256', {}).items():
        verified(current_path(name, base), expected)
    groups = defaultdict(list)
    positions = set()
    for row in rows:
        key = (row['source'],row['component'],int(row['grid_row']),int(row['grid_col']))
        if key in positions or min(key[2:]) < 0: raise ValueError('Duplicate/negative grid position')
        positions.add(key); groups[key[:2]].append(row)
    output = current_path(output, Path.cwd())
    output.mkdir(parents=True, exist_ok=False)
    result = {'status':'started','protocol':str(protocol_path),'protocol_sha256':protocol_sha256,
              'manifest_sha256':sha(rows_path),'evaluation_source_sha256':sha(Path(__file__)),
              'runs':[],'configurations':{},'scope':protocol.get('scope'),
              'source_sha256':{str(p.relative_to(Path(__file__).resolve().parents[2])):sha(p) for p in
                  [Path(__file__).resolve(), Path(__file__).with_name('mosaic_v1.py'),
                   Path(__file__).with_name('boundary_v1.py'),Path(__file__).with_name('spatial_bootstrap_v1.py'),
                   Path(__file__).parents[1]/'data/nodata_v1.py',
                   Path(__file__).parents[1]/'data/preprocessing.py']},
              'environment':{'torch':torch.__version__,'numpy':np.__version__,'device':str(device)},
              'limitations':['Relative within-component coverage only; cross-component overlap unknown.',
                              'Spatial bootstrap conditional on fixed models and evaluation regions.']}
    if tile_inputs is not None:
        result['target_tile_hashes_at_evaluation'] = tile_inputs
    try:
        all_counts=[]; block_identity=None
        for run in runs:
            model,preprocessing = load_evaluation_checkpoint(run, checkpoints[run['id']], base)
            model.to(device).eval(); counts=[]; ids=[]; boundary=defaultdict(int); components=[]
            for group_index,(group,tiles) in enumerate(sorted(groups.items())):
                top=min(int(r['grid_row']) for r in tiles)*step
                left=min(int(r['grid_col']) for r in tiles)*step
                h=max(int(r['grid_row']) for r in tiles)*step+side-top
                w=max(int(r['grid_col']) for r in tiles)*step+side-left
                if h*w > protocol['max_mosaic_pixels']: raise ValueError(f'Mosaic memory cap exceeded: {group}')
                mosaic=ProbabilityMosaic(h,w)
                with torch.inference_mode():
                    for row in tiles:
                        image,label,valid=read_tile(row,base,side)
                        tensor=prepare_tile_input(image,preprocessing,device)
                        logits=model(tensor)
                        if logits.shape!=(1,1,side,side) or not bool(torch.isfinite(logits).all()):
                            raise ValueError('Invalid model logits')
                        probability=torch.sigmoid(logits)[0,0].cpu().numpy()
                        mosaic.add(probability,label,valid,int(row['grid_row'])*step-top,int(row['grid_col'])*step-left)
                probability,truth,valid=mosaic.result(); prediction=probability>=protocol['threshold']
                component_ids,component_counts=block_counts(prediction,truth,valid,top,left,side=protocol['block_side_pixels'])
                ids.extend([[group_index,*i] for i in component_ids.tolist()]); counts.append(component_counts)
                for k,v in boundary_counts(prediction,truth,valid,tolerance=protocol['boundary_tolerance_pixels']).items(): boundary[k]+=v
                components.append({'source':group[0],'component':group[1],'unique_valid_pixels':int(valid.sum()),
                                   'valid_tile_contributions':int(mosaic.count.sum(dtype=np.uint64))})
            ids=np.asarray(ids); counts=np.concatenate(counts)
            if block_identity is None: block_identity=ids
            elif not np.array_equal(block_identity,ids): raise ValueError('Spatial block identity differs')
            total=counts.sum(axis=0)
            result['runs'].append({'id':run['id'],'configuration':run['configuration'],'seed':run['seed'],
                'checkpoint_sha256':run['checkpoint_sha256'],'checkpoint':str(Path(checkpoints[run['id']]).resolve()),
                'preprocessing':preprocessing,
                'confusion':dict(zip(('tp','fp','fn','tn'),map(int,total))), 'metrics':clean(metrics(total)),
                'boundary_counts':dict(boundary),'boundary_metrics':boundary_metrics(boundary),'components':components})
            all_counts.append(counts)
        stacked=np.stack(all_counts)
        np.savez_compressed(output/'spatial_block_counts.npz',block_ids=block_identity,counts=stacked,
                            run_ids=np.asarray([r['id'] for r in runs]))
        result['spatial_block_counts_sha256']=sha(output/'spatial_block_counts.npz')
        for config in sorted({r['configuration'] for r in runs}):
            indices=[i for i,r in enumerate(runs) if r['configuration']==config]
            summary={}
            for metric in (*METRICS,'boundary_f1'):
                values=[result['runs'][i]['boundary_metrics' if metric=='boundary_f1' else 'metrics'][metric] for i in indices]
                summary[metric]={'seed_mean':float(np.mean(values)) if all(v is not None for v in values) else None,
                                'seed_sample_sd':float(np.std(values,ddof=1)) if len(values)>1 and all(v is not None for v in values) else None}
            result['configurations'][config]={'run_ids':[runs[i]['id'] for i in indices],'seed_summary':summary,
                'spatial_bootstrap':bootstrap(stacked[indices],replicates=protocol['bootstrap_replicates'],seed=protocol['bootstrap_seed'])}
        if 'effect_contrasts' in protocol:
            configs = {r['configuration'] for r in runs}
            seed_sets = [{r['seed'] for r in runs if r['configuration']==c} for c in sorted(configs)]
            if not seed_sets or any(x != seed_sets[0] for x in seed_sets):
                raise ValueError('Effects require matched seed sets')
            contrasts = {}
            for name, coeffs in protocol['effect_contrasts'].items():
                if set(coeffs) != configs or any(not np.isfinite(v) for v in coeffs.values()):
                    raise ValueError('Invalid effect contrast')
                contrasts[name]=[coeffs[r['configuration']]/len(seed_sets[0]) for r in runs]
            result['paired_effect_bootstrap']=bootstrap(stacked,replicates=protocol['bootstrap_replicates'],
                                                        seed=protocol['bootstrap_seed'],contrasts=contrasts)['paired_iou_contrasts']
        result['status']='completed'
    except BaseException as exc:
        result.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (output/'run.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result
