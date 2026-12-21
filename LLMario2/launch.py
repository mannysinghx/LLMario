"""Portable entry point. Keep CLI setup and inference usable without Tk."""
from pathlib import Path
import runpy
import sys

def main():
    if sys.version_info < (3,11):
        sys.exit("LLMario requires Python 3.11 or newer. See QUICKSTART.md.")
    if len(sys.argv)>1:
        target="desktop.py"
    else:
        try:
            import tkinter
        except ImportError:
            sys.exit("The window needs Python with Tk. You can run desktop.py --doctor or use --ask without Tk. See QUICKSTART.md.")
        target="window.py"
    runpy.run_path(str(Path(__file__).resolve().with_name(target)),run_name="__main__")

if __name__=="__main__":main()
