"""Summarize saved DINO matrix artifacts only; never perform inference."""
import hashlib,json,statistics
from pathlib import Path
import numpy as np
from src.data.geometric_augmentation import sample_geometry
ROOT=Path(__file__).resolve().parents[2];EXP=ROOT/'experiments/dinov3_n237_controlled_800_v1';CFG=ROOT/'configs/protocols/current/dinov3_n237_controlled_800_v1.json'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def expected_trace(seed):
 rng=np.random.default_rng(seed);order=rng.permutation(237).tolist();pos=0;epoch=1;trace=[]
 for _ in range(3200):
  if pos==237:epoch+=1;pos=0;order=rng.permutation(237).tolist()
  i=order[pos];pos+=1;trace.append([epoch,i,*map(int,sample_geometry(seed,epoch,i))])
 return hashlib.sha256(json.dumps(trace,separators=(',',':')).encode()).hexdigest()
def main():
 cfg=json.loads(CFG.read_text());entries=[];trace_by_seed={s:expected_trace(s) for s in cfg['seeds']};heads={s:set() for s in cfg['seeds']}
 for version in cfg['variants']:
  for unit in cfg['units']:
   for seed in cfg['seeds']:
    p=EXP/version/unit/f'seed{seed}';reuse=version=='lvd1689m' and unit=='A' and seed==17;f=p/('reuse_audit.json' if reuse else 'summary.json');row={'variant':version,'unit':unit,'seed':seed,'status':'not_completed','summary':str(f.relative_to(ROOT))}
    if f.exists():
     d=json.loads(f.read_text());checkpoint=ROOT/d['checkpoint'] if reuse else p/'last.pt';trace=d['source_trace_sha256_reconstructed'] if reuse else d['source_trace_sha256'];head=d['initial_head_sha256_reconstructed'] if reuse else d['head_initial_sha256'];verified=(d['config_sha256']==sha(CFG) and d['successful_updates']==800 and sha(checkpoint)==d['checkpoint_sha256'] and d['encoder_unchanged'] and trace==trace_by_seed[seed] and not d['formal_test_access']);row.update(status='reused_development' if reuse and verified else 'completed' if verified else 'audit_failed',checkpoint=str(checkpoint.relative_to(ROOT)),checkpoint_sha256=d['checkpoint_sha256'],trace_sha256=trace,trace_match_expected=trace==trace_by_seed[seed],head_initial_sha256=head,encoder_unchanged=d['encoder_unchanged'],dev_validation=d['development_validation'],elapsed_seconds=(d['original_400_elapsed_seconds']+d['continuation_400_elapsed_seconds']) if reuse else d['elapsed_seconds'],peak_allocated_bytes=max(d['original_peak_allocated_bytes'],d['continuation_peak_allocated_bytes']) if reuse else d['peak_allocated_bytes']);heads[seed].add(head)
    elif (p/'failure.json').exists():row['status']='failed';row['failure']=str((p/'failure.json').relative_to(ROOT))
    elif (p/'status.json').exists():row['status']='in_progress';row['progress']=json.loads((p/'status.json').read_text())
    entries.append(row)
 head_equal={str(s):len(heads[s])<=1 for s in cfg['seeds']};complete=all(x['status'] in ('completed','reused_development') for x in entries) and all(head_equal.values())
 output={'status':'completed' if complete else 'incomplete','config_sha256':sha(CFG),'entries':entries,'initial_head_consistent_by_seed':head_equal,'expected_trace_by_seed':trace_by_seed,'limitations':['frozen encoder linear-head study','seed17 LVD A participated in development, budget 800 post-development','A validation development only','no new formal test','not equivalent DeepLab optimization']};(EXP/'matrix_inventory.json').write_text(json.dumps(output,indent=2,ensure_ascii=False)+'\n')
 lines=['# DINOv3 N237 受控矩阵（800步）','',f"状态：{'全部完成' if complete else '未全部完成'}；配置SHA256 `{sha(CFG)}`。800步是在LVD A seed17开发后确定，3200次图块曝光仅为资源说明，不表示与DeepLab优化过程等价或已经收敛。A验证结果为开发记录，B/C/D未进行目标验证；没有访问正式测试。",'', '| 版本 | 单元 | 种子 | 状态 | A开发验证IoU | 训练+评价耗时秒 | 检查点 |','|---|---|---:|---|---:|---:|---|']
 for x in entries:
  m=x.get('dev_validation');val=m['confusion']['metrics']['iou'] if m else None;valtext=f'{val*100:.2f}%' if val is not None else '—';cost=f"{x['elapsed_seconds']:.1f}" if 'elapsed_seconds' in x else '—';lines.append(f"| {x['variant']} | {x['unit']} | {x['seed']} | {x['status']} | {valtext} | {cost} | `{x.get('checkpoint','—')}` |")
 lines+=['', 'LVD A seed17使用原400步及严格恢复后的800步检查点，核验原源码、配置、清单、权重及采样游标；它参与过预算开发，初始头哈希和全程顺序从记录的种子及代码重建，而不是最初逐步保存的轨迹。其余组合按此协议从各自本地预训练编码器启动。LVD使用均值[0.485,0.456,0.406]、标准差[0.229,0.224,0.225]；SAT使用均值[0.430,0.411,0.296]、标准差[0.213,0.156,0.143]。均为512×512分割视场，无分类预处理默认224缩放。','',f"同种子样本顺序和同步几何轨迹均逐组合按预期核验；各种子初始化头一致性：`{head_equal}`。结果文件、逐组合训练日志、来源/初始化/编码器哈希与恢复检查点在 `experiments/dinov3_n237_controlled_800_v1/`；头部检查点须配合对应冻结预训练权重加载。",'', '本表支持同骨干结构、数据、预算下比较LVD与SAT的预训练来源；当前仅A的开发验证可见，不作为独立确认。不同网络的batch、更新次数、冻结方式与计算量不同，不把本结果作为等优化预算的跨网络比较。正式测试与空间统计需另行事前冻结。']
 (ROOT/'docs/dinov3_n237_controlled_800_matrix_20261205.md').write_text('\n'.join(lines)+'\n');print('matrix',output['status'],'counts', {x:sum(z['status']==x for z in entries) for x in set(z['status'] for z in entries)})
if __name__=='__main__':main()
