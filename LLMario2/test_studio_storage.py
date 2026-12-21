"""Run without a GUI, network access or model files."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import model_storage as storage


class StorageTests(unittest.TestCase):
    def test_default_without_machine_configuration(self):
        with patch.object(storage, "preference", return_value=None):
            self.assertEqual(storage.default("models"), Path("models"))

    def test_machine_preference_and_unmounted_drive(self):
        root = Path("/Volumes/Unavailable-LLMario-Test")
        with patch.object(storage, "preference", return_value=(root,root/"Models")):
            self.assertEqual(storage.initial("/tmp/old", "."), root/"Models")
            self.assertEqual(storage.initial(root/"Chat", "."), root/"Chat")
            with self.assertRaisesRegex(ValueError, "Connect"):
                storage.destination(root/"Models")

    def test_rejects_another_volume_and_symlink_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "volume"
            root.mkdir()
            (root/"link").symlink_to(root.parent)
            with patch.object(storage, "preference", return_value=(root, root)), patch.object(Path, "is_mount", return_value=True):
                self.assertEqual(storage.destination(root/"models"), root/"models")
                for outside in [root.parent,root/"link"/"other",root/".."/"other"]:
                    with self.assertRaisesRegex(ValueError,"Choose a folder"):
                        storage.destination(outside)
