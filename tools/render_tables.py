#!/usr/bin/env python3
"""Render released statistics only, without reading data or running a model."""
import argparse
from pathlib import Path
import subprocess
import sys
from formal_paths import load_paths, require_external_output, verify_release_file

ROOT = Path(__file__).resolve().parents[1]
PIPE = ROOT / 'pipeline'
JOBS = {
    'moxitaidi_main_tables.md': ('formal_report.py', 'formal/test/STATS.json', 'formal/x1_eval.json'),
    'longxi_main_tables.md': ('lx_report.py', 'lx/test/STATS.json'),
    'longxi_fewlabel_tables.md': ('ft_report.py', 'lx/ft/FT_STATS.json'),
    'longxi_A_control_tables.md': ('fta_report.py', 'lx/fta/FTA_STATS.json'),
}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', required=True, help='Empty destination for generated tables')
    p.add_argument('--config', default=None)
    args = p.parse_args()
    paths = load_paths(args.config)
    try: out = require_external_output(args.output_dir, paths)
    except ValueError as exc: p.error(str(exc))
    pipe = paths['pipeline']
    out.mkdir(parents=True, exist_ok=True)
    if any((out/name).exists() for name in JOBS): p.error('destination table already exists')
    different = False
    for name, spec in JOBS.items():
        verify_release_file('pipeline/report/' + spec[0], pipe/'report'/spec[0])
        command = [sys.executable, '-X', 'utf8', str(pipe/'report'/spec[0]), *[str(pipe/x) for x in spec[1:]]]
        result = subprocess.run(command, cwd=pipe, check=True, stdout=subprocess.PIPE)
        with (out/name).open('xb') as f: f.write(result.stdout)
        original = (paths['results']/name).read_bytes()
        if result.stdout == original:
            status = 'byte-identical'
        elif result.stdout.replace(b'\r\n', b'\n') == original.replace(b'\r\n', b'\n'):
            status = 'matches after line-ending normalization'
        else:
            status = 'content differs from published table'
            different = True
        print(name, status)
    return int(different)

if __name__ == '__main__': raise SystemExit(main())
