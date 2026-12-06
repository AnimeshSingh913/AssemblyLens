"""Module entry point for `python -m assemblylens`."""

from __future__ import annotations

import sys

from assemblylens.cli import main

if __name__ == "__main__":
    sys.exit(main())
