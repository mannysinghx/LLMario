"""Exercise model migration only with isolated fixture files."""
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import library
import model_move as move


class MoveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.old = self.root/"old"
        self.new = self.old/"new"
        self.new.mkdir(parents=True)
        self.paths = [self.old/"nested"/f"sample-{i:05}-of-00002.gguf" for i in (1,2)]
        self.paths[0].parent.mkdir()
        for path in self.paths:
            path.write_bytes(path.name.encode())
        self.targets = [self.new/p.relative_to(self.old) for p in self.paths]
        self.model = dict(files=[dict(name=p.name) for p in self.paths])
        self.entry = library.Entry(self.paths[0], "Fits", "", self.model, library.fingerprint(self.paths[0]))
        for mock in (patch.object(move.model_storage, "preference", return_value=None),
                     patch.object(move.portable, "metadata", return_value=self.model),
                     patch.object(move, "active_files", return_value=set())):
            mock.start()
            self.addCleanup(mock.stop)
        self.stop = threading.Event()

    def preview(self):
        return move.preview(self.old, self.new, [self.entry], None)

    def test_nested_destination_and_open_shard(self):
        groups, skipped = self.preview()
        self.assertEqual((len(groups),len(skipped)), (1,0))
        self.assertTrue(all(p.exists() for p in self.paths))
        with patch.object(move, "active_files", return_value={move.stamp(self.paths[1])[:2]}):
            self.assertFalse(self.preview()[0])
            with self.assertRaisesRegex(ValueError, "In use"):
                move.move_group(groups[0], self.old, self.new, self.stop)
        move.move_group(groups[0], self.old, self.new, self.stop)
        for source, target in zip(self.paths,self.targets):
            self.assertFalse(source.exists())
            self.assertEqual(target.read_bytes(),source.name.encode())

    def test_no_replace_and_rollback(self):
        groups, _ = self.preview()
        self.targets[0].parent.mkdir()
        self.targets[0].write_bytes(b"existing")
        self.assertFalse(self.preview()[0])
        with self.assertRaises(ValueError):
            move.move_group(groups[0],self.old,self.new,self.stop)
        self.assertEqual(self.targets[0].read_bytes(),b"existing")
        self.targets[0].unlink()
        original=move.relocate
        def fail_first_part(source,target):
            if source==self.paths[0]:
                raise OSError("lost access")
            original(source,target)
        with patch.object(move,"relocate",side_effect=fail_first_part), self.assertRaises(OSError):
            move.move_group(groups[0],self.old,self.new,self.stop)
        self.assertTrue(all(p.exists() for p in self.paths))
        self.assertFalse(any(p.exists() for p in self.targets))

    def test_copy_cancellation_then_verified_move(self):
        groups, _ = self.preview()
        self.targets[0].parent.mkdir()
        pairs = list(zip(self.paths, self.targets))
        self.stop.set()
        with self.assertRaises(InterruptedError):
            move.copy_group(groups[0], pairs, self.old, self.new, self.stop)
        self.assertTrue(all(p.exists() for p in self.paths))
        self.assertFalse(any(p.exists() for p in self.targets))
        self.stop.clear()
        move.copy_group(groups[0], pairs, self.old, self.new, self.stop)
        for source, target in pairs:
            self.assertFalse(source.exists())
            self.assertEqual(target.read_bytes(), source.name.encode())

    def test_modified_shard_and_symlink_escape(self):
        groups,_ = self.preview()
        self.targets[0].parent.symlink_to(self.root)
        self.assertFalse(self.preview()[0])
        self.targets[0].parent.unlink()
        self.paths[1].write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"changed"):
            move.move_group(groups[0],self.old,self.new,self.stop)

    @unittest.skipUnless(sys.platform=="darwin", "macOS Studio")
    def test_host_preview_approval_profile_and_replay(self):
        import studio_host
        host = studio_host.Studio(self.root,lambda _:None)
        self.addCleanup(host.close)
        host.destination=self.new
        host.settings["previousFolder"]=str(self.old)
        host.entries[str(self.entry.path)]=self.entry
        host.saved_profiles[str(self.entry.path)]={"temperature":0.3}
        preview=host.preview_move()
        self.assertEqual(preview["models"][0]["parts"],2)
        with self.assertRaises(ValueError):
            host.dispatch("moveModels",dict(token="stale"),1)
        data=dict(token=preview["token"])
        host.dispatch("moveModels",data,2)
        host.transfer.join(3)
        messages=host.drain()
        self.assertEqual(messages[-1][1][1]["errors"],[])
        self.assertNotIn(str(self.entry.path),host.entries)
        self.assertIn(str(self.targets[0]),host.saved_profiles)
        with self.assertRaises(ValueError):
            host.dispatch("moveModels",data,3)
