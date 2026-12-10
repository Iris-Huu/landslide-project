import unittest
from types import SimpleNamespace
from src.training.e3_sam31_session import fix_session_init_compatibility
class Tests(unittest.TestCase):
 def test_no_unsupported_kwarg(self):
  class M:
   def init_state(self,resource_path,offload_video_to_cpu=False,async_loading_frames=False):return resource_path
  p=SimpleNamespace(model=M());self.assertEqual(fix_session_init_compatibility(p),'omit_unsupported_false_offload_state_to_cpu');self.assertEqual(p.model.init_state('fixed',offload_state_to_cpu=False),'fixed')
  with self.assertRaises(ValueError):p.model.init_state('fixed',offload_state_to_cpu=True)
if __name__=='__main__':unittest.main()
