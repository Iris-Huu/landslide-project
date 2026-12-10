"""Pin the frozen 484 A training image paths only; never open target masks."""
import csv,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SPLIT=ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
AUDIT=ROOT/'data/interim/splits/e2_equal234_candidates_v1/a_train_pool_audit.csv'
REGISTRY=ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json'
OUT=ROOT/'data/interim/splits/e3_d237_a484_unlabeled_v1'
CONFIG=ROOT/'configs/protocols/current/e3_d237_a484_unlabeled_data_v1.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if OUT.exists() or CONFIG.exists():raise FileExistsError('E3 outputs already exist')
 if sha(SPLIT)!='8788ed446d7c2e9573ce1e9e8b77bff8a26eae4c0763d4eea7698889210c45ba':raise ValueError('Frozen A split mismatch')
 if sha(REGISTRY)!='c7941eacb9c8eaa533787a9d1dae6bbd6290ac6937b938c183bcf271d5ba974f':raise ValueError('N237 registry mismatch')
 with SPLIT.open(newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
 train=sorted((r for r in rows if r['split_v1']=='train'),key=lambda x:x['filename'])
 if len(train)!=484 or len({r['filename'] for r in train})!=484 or any(r['component']!='2' or r['platform']!='UAV' for r in train):raise ValueError('Frozen train membership mismatch')
 # Existing audit supplies only RGB image identifiers/hashes to the E3 manifest.
 with AUDIT.open(newline='',encoding='utf-8-sig') as f:
  reader=csv.reader(f);header=next(reader);indexes=[header.index(k) for k in ('filename','img_path','img_sha256')]
  image_audit={row[indexes[0]]:(row[indexes[1]],row[indexes[2]]) for row in reader}
 if len(image_audit)!=484 or set(image_audit)!={r['filename'] for r in train}:raise ValueError('Image audit does not match frozen train pool')
 images=[]
 for r in train:
  name=r['filename'];path,digest=image_audit[name];expected=f'data/raw/CAS/Moxitaidi_UAV_0.6m/img/{name}'
  if Path(name).name!=name or path!=expected or len(digest)!=64 or not (ROOT/path).is_file():raise ValueError('Invalid train image path/hash: '+name)
  images.append({'filename':name,'img_path':path,'img_sha256':digest,'component':r['component'],'grid_row':r['grid_row'],'grid_col':r['grid_col']})
 OUT.mkdir(parents=True,exist_ok=False);manifest=OUT/'target_train_images.csv'
 with manifest.open('x',newline='',encoding='utf-8') as f:
  writer=csv.DictWriter(f,fieldnames=list(images[0]));writer.writeheader();writer.writerows(images)
 config={'status':'data_interface_preparation_only_no_adaptation_training','scope':'E3 first phase D237 labeled source and frozen A484 unlabeled training images',
  'source_registry':str(REGISTRY.relative_to(ROOT)),'source_registry_sha256':sha(REGISTRY),'source_unit':'D','source_manifest':json.loads(REGISTRY.read_text())['units']['D'],
  'target_manifest':str(manifest.relative_to(ROOT)),'target_manifest_sha256':sha(manifest),'target_count':484,
  'target_membership_frozen_split':str(SPLIT.relative_to(ROOT)),'target_membership_frozen_split_sha256':sha(SPLIT),
  'target_image_hash_source':str(AUDIT.relative_to(ROOT)),'target_image_hash_source_sha256':sha(AUDIT),
  'target_validity':'inference_valid_mask: ignore 4-connected edge-connected pure black; no labels consulted; white remains valid; black positives cannot be protected',
  'source_validity':'existing valid_mask_v1 uses labels to retain positive pixels; labeled source only',
  'target_geometry':'same horizontal/vertical flips and 90-degree rotation applied synchronously to RGB and valid mask; sample_geometry(seed,epoch,index)',
  'normalization_profiles':['configs/protocols/current/uav_a_resnet50_imagenet_v1.json','configs/protocols/current/segformer_mit_b2_imagenet_v1.json'],
  'target_labels_access':'forbidden','target_validation_test_buffer_excluded':'forbidden','pseudo_labels_generated':False,'adaptation_training_performed':False}
 with CONFIG.open('x') as f:json.dump(config,f,ensure_ascii=False,indent=2);f.write('\n')
 print('target images',len(images),'manifest sha256',sha(manifest),'config',CONFIG)
if __name__=='__main__':main()
