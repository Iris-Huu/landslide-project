#!/usr/bin/env python3
"""List required source image/mask ZIP entries, without extracting or reading pixels."""
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[2]
ARCHIVES=['Mengdong Township.zip','Hokkaido Iburi-Tobu.zip','palu.zip','Lombok.zip']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def main():
 import argparse
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('output',type=Path,help='new output directory')
 args=parser.parse_args()
 out=args.output; out.mkdir(parents=True,exist_ok=False)
 rows=[]; errors=[]
 for name in ARCHIVES:
  path=ROOT/'data/raw/CAS'/name
  if not path.is_file(): errors.append({'archive':name,'error':'archive missing'}); continue
  try:
   with zipfile.ZipFile(path) as z:
    for member in z.namelist():
     parts=PurePosixPath(member.replace('\\','/')).parts
     if len(parts)>1 and parts[-2].lower() in ('img','mask') and member.lower().endswith(('.tif','.tiff')):
      rows.append({'archive':str(path.relative_to(ROOT)),'zip_member':member,'kind':parts[-2].lower(),'filename':parts[-1]})
  except (OSError,zipfile.BadZipFile) as e: errors.append({'archive':name,'error':str(e)})
 with (out/'zip_only_members.csv').open('x',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['archive','zip_member','kind','filename']); w.writeheader(); w.writerows(rows)
 summary={'created_utc':datetime.now(timezone.utc).isoformat(),'script_sha256':sha(Path(__file__)),'csv_sha256':sha(out/'zip_only_members.csv'),'count':len(rows),'errors':errors,'scope':'ZIP central directory only; entries are present in archives but not extracted at conventional source directories. No pixel data read; does not establish extraction integrity or eligibility.'}
 (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({'entries':len(rows),'errors':errors}))
if __name__=='__main__':main()
