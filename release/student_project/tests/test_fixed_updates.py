import json
import unittest
from pathlib import Path
import torch
from src.training.fixed_updates import next_batch_indices, scaler_optimizer_step
from src.data.geometric_augmentation import sample_geometry

ROOT=Path(__file__).resolve().parents[1]


class FixedUpdatesTests(unittest.TestCase):
    def test_pass_boundary_reshuffle_and_augmentation_epoch(self):
        samples, epoch, position=next_batch_indices(5,17,1,3,8)
        self.assertEqual((epoch,position),(3,1))
        self.assertEqual([e for e,_ in samples],[1,1,2,2,2,2,2,3])
        self.assertEqual(len(set(i for e,i in samples if e==2)),5)
        self.assertEqual((samples,epoch,position),next_batch_indices(5,17,1,3,8))
        self.assertNotEqual([sample_geometry(17,1,i) for i in range(20)],
                            [sample_geometry(17,2,i) for i in range(20)])

    def test_amp_overflow_must_not_count(self):
        class FakeScaler:
            def __init__(self,skip):self.scale=8;self.skip=skip;self.executed=False
            def get_scale(self):return self.scale
            def step(self,optimizer):self.executed=not self.skip
            def update(self):self.scale=self.scale/2 if self.skip else self.scale
        for skip in (True,False):
            scaler=FakeScaler(skip)
            self.assertEqual(scaler_optimizer_step(scaler,None),not skip)
            self.assertEqual(scaler.executed,not skip)

    def test_candidates_differ_only_in_augmentation(self):
        base=ROOT/'configs/protocols/current'
        a=json.loads((base/'uav_a_resnet50_fixed_updates_noaug_candidate_v1.json').read_text())
        b=json.loads((base/'uav_a_resnet50_fixed_updates_geometry_candidate_v1.json').read_text())
        self.assertNotEqual(a.pop('augmentation'),b.pop('augmentation'))
        self.assertEqual(a,b)
        self.assertEqual((a['max_updates'],a['micro_batch_size'],a['gradient_accumulation_steps']),(3000,8,1))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_real_amp_overflow_skips_optimizer_step(self):
        value=torch.nn.Parameter(torch.tensor([1.0],device='cuda'))
        optimizer=torch.optim.SGD([value],lr=0.1)
        scaler=torch.amp.GradScaler('cuda')
        scaler.scale((value*torch.tensor(float('inf'),device='cuda')).sum()).backward()
        self.assertFalse(scaler_optimizer_step(scaler,optimizer))
        self.assertEqual(value.item(),1.0)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(value.sum()).backward()
        self.assertTrue(scaler_optimizer_step(scaler,optimizer))
        self.assertLess(value.item(),1.0)


if __name__=='__main__':unittest.main()
