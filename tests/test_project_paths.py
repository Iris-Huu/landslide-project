import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.project_paths import resolve_artifact, historical_source

class ProjectPathsTest(unittest.TestCase):
    def test_relocation_does_not_recreate_reports(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); target=root/'data/interim/audits/input.json'
            target.parent.mkdir(parents=True); target.write_text('{}')
            config={'legacy_paths':{'reports/tables/input.json':'data/interim/audits/input.json'}}
            with patch('src.project_paths.path_config',return_value=config):
                self.assertEqual(resolve_artifact('reports/tables/input.json',root),target)
                self.assertEqual(json.loads(target.read_text()),{})
                with self.assertRaises(ValueError): resolve_artifact('../escape',root)
            self.assertFalse((root/'reports').exists())
    def test_mapping_never_bypasses_hash_or_missing(self):
        from src.project_paths import verified_artifact
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/'mapped.json'; target.write_text('{}')
            with patch('src.project_paths.resolve_artifact',return_value=target):
                self.assertEqual(verified_artifact('old.json',hashlib.sha256(b'{}').hexdigest()),target)
                with self.assertRaises(ValueError): verified_artifact('old.json','0'*64)
                with self.assertRaises(FileNotFoundError): self._check_missing(target,verified_artifact)

    def _check_missing(self,target,verify):
        with patch('src.project_paths.resolve_artifact',return_value=target.parent/'absent.json'):
            verify('missing.json','0'*64)

    def test_history_requires_recorded_bytes(self):
        with self.assertRaises(FileNotFoundError):
            historical_source('src/project_paths.py','0'*64)

if __name__=='__main__': unittest.main()
