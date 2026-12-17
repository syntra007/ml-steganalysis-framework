"""Entry point: python main.py <command> [options]   (see: python main.py --help)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from stegdetect.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
