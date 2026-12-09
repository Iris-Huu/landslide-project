#!/usr/bin/env python3
"""Read-only checks of integrated release files and recorded access guards."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    omissions = {'README.md','使用说明.md','RELEASE_NOTES.md','student_project/README.md','student_project/.gitignore','student_project/.gitattributes'}
    bad = []; good = 0
    for line in (ROOT/'provenance/release_v1_manifest.sha256').read_text(encoding='utf-8-sig').splitlines():
        expected, name = line.split('  ',1); name = name.removeprefix('./')
        if name in omissions: continue
        if name == 'tools/verify_release.py': path = ROOT/'provenance/verify_upstream_release.py'
        elif name == 'student_project/SNAPSHOT_COMMIT.txt': path = ROOT/'provenance/student_snapshot_commit.txt'
        elif name.startswith('student_project/'): path = ROOT/name.removeprefix('student_project/')
        else: path = ROOT/name
        if not path.is_file() or sha(path) != expected: bad.append(name)
        else: good += 1
    marker_issues=[]
    markers=json.loads((ROOT/'provenance/access_markers.json').read_text(encoding='utf-8'))['markers']
    for m in markers:
        p=ROOT/m['integrated']
        if not p.is_file() or sha(p)!=m['sha256']:marker_issues.append(m['integrated'])
    guard={}
    for d in ('lx/ft','lx/fta','lx/ca','formal/cb'):
        base=ROOT/'pipeline'/d; jobs=json.loads((base/'jobs.json').read_text(encoding='utf-8'))
        missing=[x for x in jobs if not (base/'runs'/(x+'.json')).is_file() and not (base/'opened'/(x+'.json')).is_file()]
        guard[d]={'jobs':len(jobs),'without_result_or_opened':missing}
    syntax=[]
    for p in (ROOT/'pipeline').rglob('*.py'):
        try:ast.parse(p.read_bytes(),filename=str(p))
        except (SyntaxError,ValueError) as e:syntax.append({'path':str(p.relative_to(ROOT)),'error':str(e)})
    index=json.loads((ROOT/'provenance/formal_assets.json').read_text(encoding='utf-8'))
    absent=[a['actual_path'] for a in index['assets'] if not (ROOT/a['project_relative_path'] if a.get('project_relative_path') else Path(a['actual_path'])).exists()]
    result={'frozen_files_matching':good,'intentionally_different_or_omitted':sorted(omissions),'frozen_file_errors':bad,'markers_checked':len(markers),'marker_errors':marker_issues,'job_guards':guard,'pipeline_syntax_errors':syntax,'assets_missing_count':len(absent),'assets_missing_examples':absent[:5]}
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return int(bool(bad or marker_issues or syntax or absent or any(v['without_result_or_opened'] for v in guard.values())))

if __name__ == '__main__': raise SystemExit(main())
