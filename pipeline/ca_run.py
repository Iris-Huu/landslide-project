"""Confirmatory test A (preregistered addendum lx/CA_PREREG.json; fourth use of the Longxi test band).
Kinds:
  farft : an off-target collapsed cell (base seed) fine-tuned 100 updates on the 4 far training-region blocks of a draw
          (the far draws of the validation-band pilot), evaluated once on the test band; DeepLab jobs also evaluate the
          same model after AdaBN (BatchNorm statistics re-estimated on the test-band imagery, no labels)
  Afar  : the target-site model A fine-tuned on the same blocks with the same recipe (fair reference)
  tentq : no labels: the base model at the source-prior quantile threshold of its logits on the test-band imagery;
          then TENT (normalisation affine parameters, entropy, 100 updates) on the test-band imagery and the quantile
          threshold of the adapted model
Fine-tuning recipe of step 2 and the pilots (mp_common.train_loop). Evaluation: the lx_eval.py protocol of ft_run.py
(fused mosaic, 833-px blocks, TF32 off for matrix products) with the tile hashes of the frozen split checked. A job writes
an atomic opened-marker before it reads any test-band tile (image or label) and never runs again; a job whose
fine-tuning diverges is recorded without opening the test band.
usage: python ca_run.py --job <id> --prereg lx/CA_PREREG.json --prereg-sha256 <sha>
       python ca_run.py --job <id> --prereg lx/CA_PREREG_DRAFT.json --prereg-sha256 <sha> --dry-run   (validation band)"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import lx_common as L
import mp_common as M
from formal_test_eval import logit_bins
from ft_run import fused_block_hist


def eval_mode(model):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    return model.to(memory_format=torch.contiguous_format).eval()


def band_hist(model, rows, check_hash):
    return fused_block_hist(eval_mode(model), rows, check_hash)


def tent(model, arch, seed, rows, steps):
    items = [(r, np.zeros((M.SIDE, M.SIDE), np.uint8), np.ones((M.SIDE, M.SIDE), bool)) for r in rows]
    ds = M.PseudoTiles(items, seed, L.PROF[arch]['preprocessing'])
    for p in model.parameters():
        p.requires_grad = False
    params = M.norm_affine_params(model)
    for p in params:
        p.requires_grad = True
    model, done, div = M.train_loop(model, ds, steps, seed, arch, params=params, loss='entropy')
    for p in model.parameters():
        p.requires_grad = True
    return model, done, div


def adabn(model, rows):
    model = eval_mode(model)
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.reset_running_stats(); m.momentum = None; m.train()
    with torch.no_grad():
        for b0 in range(0, len(rows), 8):
            x = torch.stack([torch.from_numpy(M.preprocess_rgb_uint8(M.read_rgb(r['img_path']).copy(), M.IMAGENET).copy())
                             for r in rows[b0:b0 + 8]]).to(M.DEV)
            model(x)
    return model.eval()


def quantile_bin(model, prior, rows):
    """Label-free threshold: the (1 - prior) quantile of the logits over valid pixels of the deployment imagery."""
    lg = M.pool_logits(eval_mode(model), rows)
    allv = np.concatenate([z[v] for z, v in lg])
    q = float(np.quantile(allv, 1 - prior))
    return int(logit_bins(np.array([1 / (1 + np.exp(-q))]))[0]), q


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
    job = json.loads(Path('lx/ca/jobs.json').read_text())[args.job]
    base_dir = Path('lx/ca/dry') if args.dry_run else Path('lx/ca')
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
    if job['kind'] in ('farft', 'Afar'):
        ds = M.BlockTiles2D(M.train_rows(), [tuple(b) for b in job['blocks']], job['seed'], L.PROF[arch]['preprocessing'])
        assert len(ds) > 0, 'no training tile in the drawn blocks'
        model, done, div = M.train_loop(model, ds, job['updates'], job['seed'], arch)
        rec.update(n_train_tiles=len(ds), updates_done=done, diverged=div)
        if div:
            rec.update(band_opened=False, minutes=round((time.time() - t0) / 60, 2))
            write(out, rec)
            print(args.job, 'DIVERGED; evaluation band not opened', flush=True)
            return
    # ---- one-shot opening of the evaluation band (test; validation in a dry run)
    mark.parent.mkdir(parents=True, exist_ok=True)
    with open(mark, 'x') as f:  # atomic: a second run of this job (or a parallel duplicate) stops here
        json.dump({'started_utc': started_utc, 'opened_utc': datetime.now(timezone.utc).isoformat(),
                   'prereg_sha256': args.prereg_sha256, 'split': split}, f)
    rows = L.split_rows(split)
    hdir = base_dir / 'hist'
    hdir.mkdir(parents=True, exist_ok=True)
    hashes = {}

    def save(tag, ids, h):
        p = hdir / f'{args.job}__{tag}.npz'
        np.savez_compressed(p, block_ids=ids, hist=h)
        hashes[tag] = L.sha(p)

    if job['kind'] == 'tentq':
        kb, qb = quantile_bin(model, m['source_prior'], rows)
        ids, h = band_hist(model, rows, True)
        save('base', ids, h)
        rec['base_eval'] = dict(M.metrics(h, kb), quantile_logit=qb)
        model = M.load_base(m)
        torch.manual_seed(job['seed'])
        model, done, div = tent(model, arch, job['seed'], rows, job['updates'])
        rec.update(tent_updates_done=done, diverged=div)
        if not div:
            kt, qt = quantile_bin(model, m['source_prior'], rows)
            ids, h = band_hist(model, rows, False)
            save('after', ids, h)
            rec['after'] = dict(M.metrics(h, kt), quantile_logit=qt)
    else:
        ids, h = band_hist(model, rows, True)
        save('after', ids, h)
        rec['after'] = M.metrics(h)
        if job.get('adabn'):
            model = adabn(model, rows)
            ids, h = band_hist(model, rows, False)
            save('adabn', ids, h)
            rec['after_adabn'] = M.metrics(h)
    rec.update(band_opened=True, hist_sha256=hashes, minutes=round((time.time() - t0) / 60, 2),
               finished_utc=datetime.now(timezone.utc).isoformat())
    write(out, rec)
    a = rec.get('after', {})
    msg = '%s %s iou@0.5 %.3f ap %.3f' % (args.job, split, a.get('iou@0.5', float('nan')), a.get('ap', float('nan')))
    if 'iou@kthr' in a:
        msg += ' iou@q %.3f (base iou@q %.3f)' % (a['iou@kthr'], rec['base_eval']['iou@kthr'])
    if 'after_adabn' in rec:
        msg += ' adabn %.3f' % rec['after_adabn']['iou@0.5']
    print(msg + ' (%.1f min)' % rec['minutes'], flush=True)


if __name__ == '__main__':
    main()
