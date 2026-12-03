"""Strictly derive SAM3.1 real-valued RoPE buffers from checkpoint values."""
import torch

def complete_rope_state(module,state,expected_derived=64):
 current=module.state_dict();missing=set(current)-set(state);unexpected=set(state)-set(current)
 if unexpected or len(missing)!=expected_derived:raise ValueError(f'Unexpected checkpoint keys: missing={len(missing)}, unexpected={len(unexpected)}')
 parameters=set(dict(module.named_parameters(remove_duplicate=False)));completed=dict(state);derived=[]
 for name in sorted(missing):
  if name in parameters or not name.startswith('detector.backbone.vision_backbone.trunk.blocks.') or not name.endswith(('attn.freqs_cis_real','attn.freqs_cis_imag')):raise ValueError('Missing non-derived buffer or parameter: '+name)
  parent=name.rsplit('_',1)[0]
  if parent not in state or not torch.is_complex(state[parent]):raise ValueError('Missing complex frequency parent: '+name)
  value=state[parent].real if name.endswith('_real') else state[parent].imag
  if value.shape!=current[name].shape or value.dtype!=current[name].dtype:raise ValueError('Derived frequency shape/dtype mismatch: '+name)
  completed[name]=value;derived.append({'buffer':name,'source':parent,'part':'real' if name.endswith('_real') else 'imag'})
 if set(completed)!=set(current):raise ValueError('Checkpoint still mismatched after derivation')
 return completed,derived
