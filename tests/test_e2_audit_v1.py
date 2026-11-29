"""Synthetic checks of relative coverage and inherited NoData semantics."""
import unittest
import numpy as np
from scripts.audit.e2_b_candidate_audit_v1 import coverage
from src.data.nodata_v1 import valid_mask_v1
from src.data_audit.audit_nodata_candidate import find_candidate

class E2AuditTest(unittest.TestCase):
    def tile(self, row, col, component='1'):
        return {'component': component, 'grid_row': str(row), 'grid_col': str(col)}

    def test_overlap_union_half_stride(self):
        r=coverage([self.tile(0,0),self.tile(0,1)])
        self.assertEqual(r['sum_tile_pixels'],2*512*512)
        self.assertEqual(r['relative_grid_union_pixels'],6*256*256)
        self.assertEqual(r['union_over_sum'],.75)

    def test_four_tile_union_and_components(self):
        r=coverage([self.tile(0,0),self.tile(0,1),self.tile(1,0),self.tile(1,1)])
        self.assertEqual(r['relative_grid_union_pixels'],9*256*256)
        self.assertEqual(coverage([self.tile(0,0,'1'),self.tile(0,0,'2')])['relative_grid_union_pixels'],8*256*256)

    def test_duplicate_coordinates_rejected(self):
        with self.assertRaises(ValueError): coverage([self.tile(0,0), self.tile(0,0)])

    def test_mask_positive_retained_suspect_is_not_validity_truth(self):
        rgb=np.full((3,3,3),100,dtype=np.uint8); rgb[:,0,0]=0; rgb[:,0,1]=0; rgb[:,2,2]=255
        label=np.zeros((3,3),dtype=np.uint8); label[0,1]=1
        valid=valid_mask_v1(rgb,label); suspect=find_candidate(rgb)
        self.assertFalse(valid[0,0]); self.assertTrue(valid[0,1]); self.assertTrue(valid[2,2])
        self.assertEqual(int(suspect.sum()),3)
        self.assertEqual(int((suspect & (label==1)).sum()),1)

if __name__=='__main__': unittest.main()
