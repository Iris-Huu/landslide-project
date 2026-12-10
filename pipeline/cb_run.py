"""Confirmatory test B (preregistered addendum formal/CB_PREREG.json; second use of the Moxitaidi test tiles).
One job = a model (off-target collapsed cell D, or target-site A) fine-tuned 100 updates on the labelled pixels of 4
drawn 833-px blocks (near: validation region; far: training region), then evaluated ONCE on the 149 test tiles with
the fused-mosaic protocol of the main preregistration (ft_run.fused_block_hist; tile hashes of the main test access
log checked). Recipe of Longxi step 2 (mp_common.train_loop). A job writes an atomic opened-marker before it reads any
test tile and never runs again; a job whose fine-tuning diverges is recorded without opening the test tiles.
usage: python cb_run.py --job <id> --prereg formal/CB_PREREG.json --prereg-sha256 <sha>
       python cb_run.py --job <id> --prereg formal/CB_PREREG_DRAFT.json --prereg-sha256 <sha> --dry-run   (validation)"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import lx_common as L
import mp_common as M
from ft_run import fused_block_hist


def write(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job', required=True)
    ap.add_argument('--prereg', required=True)
    ap.add_argument('--prereg-sha256', required=True)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    if L.sha(args.prereg) != args.prereg_sha256:
        raise SystemExit('addendum hash mismatch')
    pre = json.loads(Path(args.prereg).read_text())
    if pre.get('status') != ('draft' if args.dry_run else 'frozen'):
        raise SystemExit('a run needs the frozen addendum, a dry run the draft')
    for name, digest in {**pre['script_sha256'], **pre['dependency_sha256']}.items():
        if L.sha(name) != digest:
            raise SystemExit('changed since the addendum: ' + name)
    job = json.loads(Path('formal/cb/jobs.json').read_text())[args.job]
    rows = json.loads(Path('formal/cb/rows.json').read_text())
    base_dir = Path('formal/cb/dry') if args.dry_run else Path('formal/cb')
    out = base_dir / 'runs' / f'{args.job}.json'
    mark = base_dir / 'opened' / f'{args.job}.json'
    if out.exists() or mark.exists():
        raise SystemExit('job already ran (result or opened marker exists); refusing')
    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.time()
    split = 'val' if args.dry_run else 'test'
    torch.manual_seed(job['seed']); np.random.seed(job['seed'])
    arch = job['arch']
    m = {x['id']: x for x in pre['base_models']}[job['base']]
    if L.sha(m['checkpoint']) != m['checkpoint_sha256']:
        raise SystemExit('base checkpoint changed')
    rec = {**job, 'job': args.job, 'prereg_sha256': args.prereg_sha256, 'started_utc': started_utc, 'split': split}
    model = M.load_base(m)
    ds = M.BlockTiles2D(rows[job['region']], [tuple(b) for b in job['blocks']], job['seed'], L.PROF[arch]['preprocessing'])
    assert len(ds) > 0, 'no tile in the drawn blocks'
    model, done, div = M.train_loop(model, ds, job['updates'], job['seed'], arch)
    rec.update(n_train_tiles=len(ds), updates_done=done, diverged=div)
    if div:
        rec.update(band_opened=False, minutes=round((time.time() - t0) / 60, 2))
        write(out, rec)
        print(args.job, 'DIVERGED; evaluation tiles not opened', flush=True)
        return
    mark.parent.mkdir(parents=True, exist_ok=True)
    with open(mark, 'x') as f:  # atomic: a second run of this job (or a parallel duplicate) stops here
        json.dump({'started_utc': started_utc, 'opened_utc': datetime.now(timezone.utc).isoformat(),
                   'prereg_sha256': args.prereg_sha256, 'split': split}, f)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = model.to(memory_format=torch.contiguous_format).eval()
    ids, h = fused_block_hist(model, rows[split], True)
    hp = base_dir / 'hist' / f'{args.job}.npz'
    hp.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(hp, block_ids=ids, hist=h)
    rec['after'] = M.metrics(h)
    rec.update(band_opened=True, hist_sha256=L.sha(hp), minutes=round((time.time() - t0) / 60, 2),
               finished_utc=datetime.now(timezone.utc).isoformat())
    write(out, rec)
    print('%s %s iou@0.5 %.3f ap %.3f pred/true %.2f (%d tiles, %.1f min)' % (
        args.job, split, rec['after']['iou@0.5'], rec['after']['ap'], rec['after']['pred_true@0.5'], len(ds),
        rec['minutes']), flush=True)


if __name__ == '__main__':
    main()
