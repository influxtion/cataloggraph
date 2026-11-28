"""Replay WDC exact-pair overlap sensitivity from frozen local artifacts."""

import argparse
import os
from pathlib import Path
from cataloggraph.overlap_audit import audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("."))
    os.chdir(parser.parse_args().run_dir)
    audit()
