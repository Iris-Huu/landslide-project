#!/usr/bin/env python3
"""Allowlisted, read-only result delivery; no experiment launch facility."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from formal_paths import ROOT, load_paths, require_external_output, verify_release_file, resolve_recorded_path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def supplements(args, paths):
    records = json.loads((ROOT/'provenance/missing_histograms.json').read_text(encoding='utf-8'))['files']
    # Treat the editable supplement list as an index, not as the authority for hashes.
    for record in records:
        stage = 'lx/ca' if record['category'] == 'CA' else 'formal/cb' if record['category'] == 'CB' else None
        if stage is None: raise ValueError('unknown histogram category')
        name = record['task_id']
        if not name or Path(name).name != name: raise ValueError('unsafe task ID')
        tag = record['histogram_tag']
        if tag is not None and (not tag or Path(tag).name != tag): raise ValueError('unsafe histogram tag')
        basename = name + ('__' + tag if tag else '') + '.npz'
        if Path(record['original_path']).name != basename: raise ValueError('histogram filename does not match task ID')
        run = paths['pipeline']/stage/'runs'/(name+'.json')
        verify_release_file('pipeline/'+stage+'/runs/'+name+'.json', run)
        baseline = json.loads(run.read_text(encoding='utf-8')).get('hist_sha256')
        if isinstance(baseline, dict): baseline = baseline.get(record['histogram_tag'])
        if baseline != record['expected_sha256']:
            raise ValueError('supplement hash differs from frozen task result: '+name)
    source = Path(args.directory).expanduser().resolve()
    raw = paths['raw_data']
    if not source.is_dir() or source == raw or raw in source.parents or source in raw.parents:
        raise ValueError('input must be a non-raw directory, outside any raw-data ancestor')
    output = require_external_output(args.output, paths)
    if output.exists(): raise ValueError('output already exists')
    wanted = {Path(r['original_path']).name: r for r in records}
    matches = {}; mismatches = []
    for cur, dirs, files in os.walk(source, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(cur)/d).is_symlink()]
        for name in files:
            if name not in wanted: continue
            candidate = Path(cur)/name
            if candidate.is_symlink() or not candidate.is_file(): continue
            record = wanted[name]; digest = sha(candidate)
            if digest != record['expected_sha256']:
                mismatches.append({'path':str(candidate),'expected_sha256':record['expected_sha256'],'actual_sha256':digest})
                continue
            category = 'lx/ca/hist' if record['category'] == 'CA' else 'formal/cb/hist'
            relative = str(Path(category)/name)
            matches.setdefault(relative, {'relative_path':relative,'actual_path':str(candidate.resolve()),'verified_sha256':digest})
    result = {'mappings':sorted(matches.values(),key=lambda x:x['relative_path']), 'expected_count':len(records),
              'matched_count':len(matches),'unmatched_count':len(records)-len(matches),'hash_mismatches':mismatches,
              'note':'Expected hashes originate from frozen task results; no raw data or test tasks read.'}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as f: json.dump(result,f,ensure_ascii=False,indent=2); f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'mappings'},ensure_ascii=False,indent=2))
    return int(result['unmatched_count'] > 0 or bool(mismatches))


def histogram_report(args, paths):
    pipe, supervisor = paths['pipeline'], paths['formal_assets']
    output = require_external_output(args.output, paths)
    if output.exists(): raise ValueError('output already exists')
    script = pipe/'report/posthoc_ap.py'
    verify_release_file('pipeline/report/posthoc_ap.py', script)
    stats = pipe/'lx/test/STATS.json'
    verify_release_file('pipeline/lx/test/STATS.json', stats)
    runs = pipe/'lx/ft/runs'; hist = supervisor/'lx/ft/hist'
    if not runs.is_dir() or not hist.is_dir(): raise FileNotFoundError('FT saved runs or histograms unavailable')
    jobs = json.loads((pipe/'lx/ft/jobs.json').read_text(encoding='utf-8'))
    verify_release_file('pipeline/lx/ft/jobs.json', pipe/'lx/ft/jobs.json')
    run_files = list(runs.glob('*.json'))
    if {p.stem for p in run_files} != set(jobs): raise ValueError('FT run set differs from saved jobs')
    for p in run_files:
        verify_release_file('pipeline/lx/ft/runs/' + p.name, p)
        r = json.loads(p.read_text(encoding='utf-8'))
        h = hist/(p.stem+'.npz')
        if r.get('job') != p.stem or not h.is_file() or sha(h) != r.get('hist_sha256'):
            raise ValueError('missing or changed FT histogram: '+p.stem)
    # The unmodified release script writes a relative results_tables file. Its working
    # directory is an isolated temporary tree containing only read-only input links.
    with tempfile.TemporaryDirectory(prefix='landslide-offline-') as tmp:
        temp = Path(tmp); cwd = temp/'pipeline'; (cwd/'lx/ft').mkdir(parents=True); (cwd/'lx/test').mkdir()
        (temp/'results_tables').mkdir()
        (cwd/'lx/ft/runs').symlink_to(runs, target_is_directory=True)
        (cwd/'lx/ft/hist').symlink_to(hist, target_is_directory=True)
        (cwd/'lx/test/STATS.json').symlink_to(stats)
        subprocess.run([sys.executable,'-X','utf8',str(script)],cwd=cwd,check=True,stdout=subprocess.PIPE)
        generated = json.loads((temp/'results_tables/posthoc_ap.json').read_text(encoding='utf-8'))
        reference = json.loads((paths['results']/'posthoc_ap.json').read_text(encoding='utf-8'))
        if generated != reference: raise ValueError('offline result differs from the released posthoc AP record')
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('x',encoding='utf-8') as f: json.dump(generated,f,ensure_ascii=False,indent=1); f.write('\n')
    print('Saved offline AP summary; values match released JSON:', output)
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=None)
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('paths',help='show resolved paths')
    sub.add_parser('show-results',help='list released result files')
    m=sub.add_parser('map-path',help='resolve a historical frozen path without running it');m.add_argument('recorded_path')
    t=sub.add_parser('tables',help='render saved statistics');t.add_argument('--output-dir',required=True)
    h=sub.add_parser('histogram-report',help='reproduce released posthoc AP from saved histograms');h.add_argument('--output',required=True)
    a=sub.add_parser('audit-assets',help='hash local formal assets without reading raw imagery');a.add_argument('--output',required=True)
    s=sub.add_parser('verify-supplements',help='check candidate missing histogram files');s.add_argument('--directory',required=True);s.add_argument('--output',required=True)
    sub.add_parser('reproduction-method',help='show the method-only documentation')
    for name in ('train','test','evaluate','infer','run'):
        sub.add_parser(name,help='disabled in this instance')
    args=p.parse_args()
    if args.command in ('train','test','evaluate','infer','run'):
        print('Refused: experiment execution is disabled; the test band is closed.',file=sys.stderr)
        return 2
    paths=load_paths(args.config)
    if args.command=='paths': print(json.dumps({k:str(v) for k,v in paths.items()},ensure_ascii=False,indent=2)); return 0
    if args.command=='map-path':
        p = resolve_recorded_path(args.recorded_path, paths)
        print(json.dumps({'recorded':args.recorded_path,'resolved':str(p),'exists':p.exists()},ensure_ascii=False));return 0 if p.exists() else 1
    if args.command=='show-results':
        for f in sorted(paths['results'].iterdir()):
            if f.is_file(): print(f)
        return 0
    if args.command=='reproduction-method':
        print('Method only: see README.md, 复现方法与本实例限制, and frozen protocols. All experiment execution is disabled.')
        return 0
    if args.command=='tables':
        cmd=[sys.executable,'-B',str(ROOT/'tools/render_tables.py'),'--output-dir',args.output_dir]
        if args.config: cmd += ['--config',args.config]
        return subprocess.run(cmd,check=False).returncode
    if args.command=='histogram-report': return histogram_report(args,paths)
    if args.command=='audit-assets':
        output = require_external_output(args.output, paths)
        if output.exists(): raise ValueError('output already exists')
        cmd=[sys.executable,'-B',str(ROOT/'tools/index_formal_assets.py'),'--output',str(output)]
        if args.config: cmd += ['--config',args.config]
        return subprocess.run(cmd,check=False).returncode
    if args.command=='verify-supplements': return supplements(args,paths)
    raise AssertionError(args.command)

if __name__=='__main__':
    try: raise SystemExit(main())
    except (OSError,ValueError,KeyError,subprocess.CalledProcessError) as exc:
        print('Error:',exc,file=sys.stderr);raise SystemExit(1)
