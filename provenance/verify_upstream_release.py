"""Check the released files against the SHA-256 values recorded in the frozen protocol files.

Usage (from the release root):  python tools/verify_release.py
Standard library only. For every frozen addendum it reports how many recorded scripts and dependencies are present
in this release with an identical hash, how many differ, and how many are not shipped (checkpoints, logit
histograms, pretrained weights and raw data are not part of the release by design).
"""
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SP = '/root/autodl-tmp/supervisor_pilot/'
LP = '/root/autodl-tmp/landslide_project/'
ADDENDA = [
    ('Moxitaidi main', 'pipeline/formal/PREREGISTRATION.json'),
    ('Longxi main', 'pipeline/lx/PREREGISTRATION.json'),
    ('Longxi few-label fine-tuning', 'pipeline/lx/FT_PREREG.json'),
    ('Longxi A fine-tuning control', 'pipeline/lx/FTA_PREREG.json'),
    ('Longxi confirmatory test A', 'pipeline/lx/CA_PREREG.json'),
    ('Moxitaidi confirmatory test B', 'pipeline/formal/CB_PREREG.json'),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def local_path(key):
    if key.startswith(LP):
        return os.path.join(ROOT, 'student_project', key[len(LP):])
    if key.startswith(SP):
        return os.path.join(ROOT, 'pipeline', key[len(SP):])
    return os.path.join(ROOT, 'pipeline', key)


def check(record):
    ok, diff, absent = [], [], []
    for key, want in sorted(record.items()):
        p = local_path(key)
        if not os.path.isfile(p):
            absent.append(key)
        elif sha256(p) == want:
            ok.append(key)
        else:
            diff.append(key)
    return ok, diff, absent


def main():
    bad = 0
    print('%-32s %-18s %-26s' % ('addendum', 'scripts ok/diff', 'dependencies ok/diff/absent'))
    details = []
    for name, rel in ADDENDA:
        p = os.path.join(ROOT, rel)
        j = json.load(open(p, encoding='utf-8'))
        s_ok, s_diff, s_abs = check(j.get('script_sha256', {}))
        d_ok, d_diff, d_abs = check(j.get('dependency_sha256', {}))
        print('%-32s %3d/%-14d %4d/%d/%d' % (name, len(s_ok), len(s_diff) + len(s_abs), len(d_ok), len(d_diff), len(d_abs)))
        bad += len(s_diff) + len(s_abs) + len(d_diff)
        details.append((name, sha256(p), s_diff + s_abs, d_diff, d_abs))
    for name, digest, s_bad, d_diff, d_abs in details:
        print('\n[%s] file SHA-256 %s' % (name, digest))
        for k in s_bad:
            print('  script differs or missing:', k)
        for k in d_diff:
            print('  dependency differs:', k)
        kinds = {}
        for k in d_abs:
            ext = os.path.splitext(k)[1] or '(none)'
            kinds[ext] = kinds.get(ext, 0) + 1
        if kinds:
            print('  not shipped:', ', '.join('%d %s' % (v, k) for k, v in sorted(kinds.items())))
    print('\nRESULT:', 'all shipped files match the frozen records' if bad == 0 else '%d mismatches' % bad)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
