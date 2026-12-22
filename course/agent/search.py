"""Compatibility entry point for commands printed on earlier log screenshots."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[2]/"agent"/"search.py"),run_name="__main__")
