"""Locations read and written by the table scripts, set on the command line of each script.

    --results DIR       one directory per run, named as in docs/reproducing.md (default: results/)
    --data DIR          the data of docs/data.md (default: data/)
    --ramesh DIR        followup/manifests of Ramesh's repository (default: delta-attention-record-omission/followup/manifests)
    --out DIR           LaTeX tables (default: tables/)
    --figure-data DIR   CSV files of the figures (default: figures/data/)

The options are taken out of `sys.argv` when this module is imported, so a script's own arguments keep their places.
"""
import argparse
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--results", type=Path, default=PACKAGE / "results")
_parser.add_argument("--data", type=Path, default=PACKAGE / "data")
_parser.add_argument("--ramesh", type=Path, default=PACKAGE / "delta-attention-record-omission" / "followup" / "manifests")
_parser.add_argument("--out", type=Path, default=PACKAGE / "tables")
_parser.add_argument("--figure-data", type=Path, default=PACKAGE / "figures" / "data")
_args, _rest = _parser.parse_known_args()
sys.argv[1:] = _rest

RESULTS: Path = _args.results
DATA: Path = _args.data
RAMESH: Path = _args.ramesh
TABLES: Path = _args.out
FIGURE_DATA: Path = _args.figure_data
RUNS = PACKAGE / "runs"  # the fixed manifests shipped with the package
CODE = PACKAGE / "unwrite"


def data_file(recorded: str) -> Path:
    """A data path as a run recorded it (relative to the package root, under data/) inside `--data`."""
    path = Path(recorded)
    return DATA / path.relative_to("data") if path.parts[:1] == ("data",) else path
