"""Release engines must not carry the builder's home folder path."""
from pathlib import Path
import shutil,subprocess,sys,tempfile,unittest

import scrub_paths

HOME=b"/Users/example"

class ScrubPaths(unittest.TestCase):
    def test_only_the_folder_changes(self):
        data=b"\x00\x01/Users/example/.cargo/a.rs\x00/Users/example2/b.rs\xff"
        clean=scrub_paths.scrub(data,HOME)
        self.assertEqual(len(clean),len(data))
        self.assertEqual(clean,b"\x00\x01/build________/.cargo/a.rs\x00/Users/example2/b.rs\xff")
        self.assertEqual(scrub_paths.scrub(b"/root/x",b"/root"),b"/buil/x")

    def test_check_names_the_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"engine"; path.write_bytes(b"x"+HOME+b"/a.rs"); path.chmod(0o755)
            with self.assertRaisesRegex(SystemExit,r"engine \(1\)"):scrub_paths.check([path],HOME)
            self.assertEqual(scrub_paths.fix(path,HOME),1)
            scrub_paths.check([path],HOME)
            self.assertEqual(path.stat().st_mode&0o777,0o755)
            self.assertEqual(scrub_paths.fix(path,HOME),0)

    def test_refuses_combined_architectures(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"engine"; data=b"\xca\xfe\xba\xbe"+HOME+b"/a.rs"; path.write_bytes(data)
            with self.assertRaises(SystemExit):scrub_paths.fix(path,HOME)
            self.assertEqual(path.read_bytes(),data)

    @unittest.skipUnless(sys.platform=="darwin" and shutil.which("clang"),"needs a Mac compiler")
    def test_mac_program_still_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/"a.c"; path=Path(folder)/"a"
            source.write_text('#include <stdio.h>\nint main(){puts("/Users/example/a.rs");}\n')
            subprocess.run(["clang","-o",path,source],check=True,capture_output=True)
            self.assertEqual(scrub_paths.fix(path,HOME),1)
            subprocess.run(["codesign","--verify","--strict",path],check=True)
            self.assertEqual(subprocess.run([path],capture_output=True,check=True).stdout,b"/build________/a.rs\n")
