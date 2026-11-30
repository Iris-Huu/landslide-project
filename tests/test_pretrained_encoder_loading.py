import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from src.models.deeplabv3plus import build_deeplabv3plus
from scripts.training.uav_a_v1 import load_pretrained_config


class PretrainedEncoderLoadingTests(unittest.TestCase):
    def test_missing_and_unexpected_encoder_keys_are_rejected(self):
        torch.set_num_threads(1)
        model, _ = build_deeplabv3plus('resnet18')
        state = model.encoder.state_dict()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'weights.pth'
            path.touch()
            missing = dict(state); missing.pop('conv1.weight')
            with patch('src.models.deeplabv3plus.torch.load', return_value=missing):
                with self.assertRaisesRegex(ValueError, 'conv1.weight'):
                    build_deeplabv3plus('resnet18', path)
            unexpected = dict(state, extra_tensor=torch.ones(1))
            with patch('src.models.deeplabv3plus.torch.load', return_value=unexpected):
                with self.assertRaisesRegex(ValueError, 'extra_tensor'):
                    build_deeplabv3plus('resnet18', path)

    def test_missing_and_wrong_hash_files_fail(self):
        config = Path(__file__).resolve().parents[1] / 'configs/protocols/current/uav_a_resnet50_imagenet_v1.json'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'weights.pth'
            with self.assertRaises(FileNotFoundError): load_pretrained_config(config, path)
            path.write_bytes(b'wrong weight')
            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'): load_pretrained_config(config, path)


if __name__ == '__main__':
    unittest.main()
