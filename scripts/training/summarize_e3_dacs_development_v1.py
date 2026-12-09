"""Summarize already saved E3 validation and training evidence; never infer or load models."""
import json, statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiments/e3_dacs_mechanism_development_v1'

def main():
    p=OUT/'summary.json'
    if p.exists(): raise FileExistsError('Refusing to overwrite result summary')
    initials=json.loads((ROOT/'experiments/e3_deeplab_four_methods_three_seeds_v1/summary.json').read_text())['reference_original_D']
    old17=json.loads((ROOT/'experiments/e3_seed17_budget_400_continuation_v1/summary.json').read_text())['groups']
    oldothers=json.loads((ROOT/'experiments/e3_seed42_123_budget_400_continuation_v1/summary.json').read_text())['groups']
    rows=[]
    for seed in (17,42,123):
        d=json.loads((OUT/f'seed{seed}/summary.json').read_text())
        if d['status']!='completed' or d['updates']!=400: raise ValueError('incomplete seed')
        source=old17['A'] if seed==17 else oldothers[f'A_{seed}']
        ema=old17['C'] if seed==17 else oldothers[f'C_{seed}']
        base=initials[str(seed)]['validation']['confusion']['metrics']['iou']
        control=source['evaluation_400']['validation']['confusion']['metrics']['iou']
        ema_iou=ema['evaluation_400']['validation']['confusion']['metrics']['iou']
        metrics=d['evaluation']['confusion']['metrics'];iou=metrics['iou']; hist=d['history']
        nv=sum(h['target_valid_pixels'] for h in hist);nm=sum(h['mixed_valid_pixels'] for h in hist)
        rows.append({'seed':seed,'metrics':metrics,'initial_iou':base,'source_400_iou':control,'ema_400_iou':ema_iou,'delta_initial':iou-base,'delta_source':iou-control,'delta_ema':iou-ema_iou,
                     'source_trace_matches_control':d['source_trace_sha256']==source['source_trace_sha256'],
                     'confidence_coverage':sum(h['confident_pixels'] for h in hist)/nv,'pseudo_positive_fraction':sum(h['pseudo_positive'] for h in hist)/nv,
                     'mixed_source_fraction':sum(h['mixed_source_pixels'] for h in hist)/nm,'source_loss_mean':statistics.mean(h['source_loss_mean'] for h in hist),
                     'mixed_loss_mean':statistics.mean(h['mixed_loss_mean'] for h in hist),'training_seconds':d['training_elapsed_seconds'],'peak_allocated_bytes':d['peak_allocated_bytes'],'peak_reserved_bytes':d['peak_reserved_bytes'],'access':d['access']})
    stats={}
    for k in ['iou','f1','precision','recall']:
        x=[r['metrics'][k] for r in rows];stats[k]={'mean':statistics.mean(x),'sample_sd':statistics.stdev(x)}
    for k in ['delta_initial','delta_source','delta_ema']:
        x=[r[k] for r in rows];stats[k]={'mean':statistics.mean(x),'sample_sd':statistics.stdev(x)}
    out={'status':'completed','scope':'71 validation tiles, no test or E4; 400 additional updates, final student','rows':rows,'statistics':stats,'failures':[],
         'comparability':'same E2 D initial checkpoints and source order/geometry; batch, source loss, optimizer, learning rate, source/target geometry and frozen student BN common. Prior deterministic/TF32 backend settings were not fully recorded; the present run explicitly uses deterministic algorithms and disables TF32. DACS-specific adaptive EMA, mix, confidence weighting, strong augmentation and mixed loss differ by design; finite training budget.'}
    with p.open('x') as f:json.dump(out,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    print(json.dumps(out,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
