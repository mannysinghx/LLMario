"""Guard the shared Studio release before packaging either desktop app."""
from pathlib import Path
import unittest

from release_version import APP_NAME, PACKAGE, VERSION

ROOT = Path(__file__).resolve().parent
BASE = f"https://github.com/mannysinghx/LLMario/releases/download/llmario2-v{VERSION}/"


class ReleaseSync(unittest.TestCase):
    def test_documentation(self):
        for path in ("../README.md", "README.md", "QUICKSTART.md", "WINDOWS.md", "RELEASE_NOTES.md"):
            with self.subTest(path=path):
                self.assertIn(APP_NAME, (ROOT / path).read_text(encoding="utf-8"))

    def test_standalone_downloads(self):
        for path in ("../README.md", "README.md", "../website/index.html"):
            with self.subTest(path=path):
                page = (ROOT / path).read_text(encoding="utf-8")
                for suffix in ("-mac-arm64.dmg", "-Windows-x64-Native.zip"):
                    self.assertIn(BASE + PACKAGE + suffix, page)
                if path.endswith(".html"):
                    self.assertIn(BASE + PACKAGE + "-portable.zip", page)
                    self.assertIn(BASE + PACKAGE + "-mac-arm64.zip", page)
                    self.assertIn(BASE + "SHA256SUMS", page)
