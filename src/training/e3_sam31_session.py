"""Compatibility for the pinned official SAM3.1 session/model signatures."""
import inspect

def fix_session_init_compatibility(predictor):
 original=predictor.model.init_state;parameters=inspect.signature(original).parameters
 if 'offload_state_to_cpu' in parameters:return 'native'
 def compatible_init(*args,offload_state_to_cpu=False,**kwargs):
  if offload_state_to_cpu:raise ValueError('Pinned SAM3.1 model does not support state CPU offload')
  return original(*args,**kwargs)
 predictor.model.init_state=compatible_init
 return 'omit_unsupported_false_offload_state_to_cpu'
