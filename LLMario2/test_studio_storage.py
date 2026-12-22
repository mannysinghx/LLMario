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


class SettingsFolderTests(unittest.TestCase):
    def choose(self, root, standalone=False, blocked=()):
        """Return the settings folder for a packaged Mac app inside root."""
        import window
        app = root / "LLMario2.app/Contents"
        (app / "MacOS").mkdir(parents=True, exist_ok=True)
        (app / "Resources").mkdir(exist_ok=True)
        if standalone:
            (app / "Resources/standalone.flag").touch()
        program = app / "MacOS/LLMario"
        program.touch()
        with patch.object(window.sys, "platform", "darwin"), \
             patch.object(window.sys, "frozen", True, create=True), \
             patch.object(window.sys, "executable", str(program)), \
             patch.object(window.Path, "home", return_value=root / "home"), \
             patch.object(window.os, "access", side_effect=lambda path, mode: path not in blocked):
            return window.state_path()

    def test_settings_stay_beside_the_app_or_move_to_the_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            beside = root / "LLMario Data"
            shared = root / "home/Library/Application Support/LLMario2/Beta 1"
            self.assertEqual(self.choose(root), beside)
            self.assertFalse(beside.exists())
            self.assertEqual(self.choose(root, blocked=[root]), shared)
            # The app was opened from a read-only copy, then moved to a writable folder.
            shared.mkdir(parents=True)
            self.assertEqual(self.choose(root), shared)
            beside.mkdir()
            self.assertEqual(self.choose(root), beside)
            # An existing folder is what counts, even when its parent is read-only.
            self.assertEqual(self.choose(root, blocked=[root]), beside)
            self.assertEqual(self.choose(root, blocked=[beside]), shared)
            self.assertEqual(self.choose(root, standalone=True), shared)


@unittest.skipUnless(storage.sys.platform == "darwin", "Studio requires macOS")
class DownloadFolderTests(unittest.TestCase):
    def test_picker_and_transfer_use_one_time_location(self):
        import studio_host as host
        with tempfile.TemporaryDirectory() as tmp, patch.object(storage, "preference", return_value=None):
            root = Path(tmp).resolve()
            default = root / "models"
            custom = root / "chosen"
            custom.mkdir()
            studio = host.Studio(root, lambda _: None)
            self.addCleanup(studio.close)
            self.assertEqual(studio.dispatch("init", {}, 0)["folder"], str(default))
            with patch.object(host, "choose", side_effect=[custom, None]):
                self.assertEqual(studio.dispatch("folder", {}, 1), str(custom))
                self.assertIsNone(studio.dispatch("folder", {}, 2))
            self.assertEqual(studio.destination, default)
            self.assertNotIn("folder", studio.settings)
            self.assertEqual(studio.download_folder({}), default)
            with self.assertRaises(ValueError):
                studio.download_folder(dict(destination=str(root / "unpicked")))
            with patch.object(studio, "scan", return_value=[]), patch.object(host.model_fetch, "download", return_value=custom/"test.gguf") as fetch:
                studio.dispatch("download", dict(destination=str(custom),url="https://example.org/test.gguf",digest=""), 3)
                studio.transfer.join(2)
                self.assertEqual(fetch.call_args.args[1], custom)
            parts = tuple(host.hub_models.Part(f"model-{n:05}-of-00002.gguf","url",100,"sha") for n in (1,2))
            variant = host.hub_models.Variant("Q4",parts)
            studio.variants["test"] = ("publisher/model-abliterated", variant)
            data = dict(destination=str(custom),key="test",context=8192)
            target = custom / "publisher--model-abliterated"
            checked = studio.dispatch("localVariant", data, 4)
            self.assertEqual(checked["folder"], str(target / "model-00001-of-00002.parts"))
            with patch.object(studio, "scan", return_value=[]), patch.object(host.hub_models, "fetch", return_value=target/"test.gguf") as fetch:
                studio.dispatch("download", data, 5)
                studio.transfer.join(2)
                self.assertEqual(fetch.call_args.args[1], target)
            self.assertEqual(studio.download_folder(dict(destination=str(default))), default)

    def test_default_persists_only_after_success_or_settings_save(self):
        import studio_host as host
        with tempfile.TemporaryDirectory() as tmp, patch.object(storage, "preference", return_value=None):
            root = Path(tmp).resolve()
            first, second = root/"first", root/"second"
            first.mkdir()
            second.mkdir()

            def launch():
                studio = host.Studio(root, lambda _: None)
                self.addCleanup(studio.close)
                return studio

            studio = launch()
            with patch.object(host, "choose", return_value=first):
                studio.dispatch("folder", {}, 1)
            data = dict(destination=str(first), makeDefault=True, url="https://example.org/model.gguf", digest="")
            with patch.object(host.model_fetch, "download", side_effect=InterruptedError("Cancelled")):
                studio.dispatch("download", data, 2)
                studio.transfer.join(2)
                studio.drain()
            self.assertEqual(studio.destination, root/"models")
            with patch.object(studio, "scan", return_value=[]), patch.object(host.model_fetch, "download", return_value=first/"model.gguf"):
                studio.dispatch("download", data, 3)
                studio.transfer.join(2)
                self.assertIn(["defaultFolder", str(first)], studio.drain())
            reopened = launch()
            self.assertEqual(reopened.destination, first)
            with patch.object(host, "choose", return_value=second):
                reopened.dispatch("folder", {}, 4)
            self.assertEqual(launch().destination, first)
            settings = dict(context=8192, power="auto", thinking="auto", device="auto", destination=str(second))
            self.assertEqual(reopened.dispatch("settings", settings, 5), str(second))
            reopened.events.put(("downloadDefault", (first, root/"older")))
            reopened.drain()
            self.assertEqual(launch().destination, second)
