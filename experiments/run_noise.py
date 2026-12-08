"""Run the paired GBGAD and UniCAD attribute-noise experiment."""
from __future__ import annotations

import argparse
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.noise.tables import publication_tables

DATA = ROOT / "datasets" / "Classical"
OUTPUT = ROOT / "outputs"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gbgad = sub.add_parser("gbgad", help="Run GBGAD with 10 percent of attributes selected for replacement.",
                          epilog="Other options (e.g. --device, --datasets, --epochs, --dry-run) are forwarded to the GBGAD runner.")
    gbgad.add_argument("--data", type=Path, default=DATA)
    gbgad.add_argument("--output-dir", type=Path, default=OUTPUT / "noise" / "gbgad")
    gbgad.add_argument("--feature-fractions", nargs="+", type=float, choices=(0.10,), default=[0.10])
    gbgad.add_argument("--repeats", type=int, choices=(1,), default=1)
    unicad = sub.add_parser("unicad", help="Run UniCAD on inputs paired with a complete GBGAD q10 run.",
                           epilog="Requires externally supplied official UniCAD source. Other model-runner flags are forwarded unchanged.")
    unicad.add_argument("--data", type=Path, default=DATA)
    unicad.add_argument("--unicad-root", type=Path, required=True)
    unicad.add_argument("--gbgad-reference-dir", type=Path, required=True)
    unicad.add_argument("--output-dir", type=Path, default=OUTPUT / "noise" / "unicad")
    tables = sub.add_parser("tables", help="Summarize paired runs using each model's clean-data fit at beta=0.")
    tables.add_argument("--gbgad-reference-dir", type=Path, required=True)
    tables.add_argument("--unicad-results-dir", type=Path, required=True)
    tables.add_argument("--output-dir", type=Path, default=OUTPUT / "noise" / "tables")
    args, forwarded = parser.parse_known_args(argv)
    if args.command == "gbgad":
        from experiments.noise.gbgad_runner import main as run_gbgad

        return run_gbgad([
            "--data", str(args.data.resolve()), "--output-dir", str(args.output_dir.resolve()),
            "--feature-fractions", "0.10", "--repeats", "1", *forwarded,
        ])
    if args.command == "unicad":
        from experiments.noise.unicad_runner import main as run_unicad

        return run_unicad([
            "--data", str(args.data.resolve()), "--unicad-root", str(args.unicad_root.resolve()),
            "--gbgad-reference-dir", str(args.gbgad_reference_dir.resolve()),
            "--output-dir", str(args.output_dir.resolve()),
            *forwarded,
        ])
    if forwarded:
        parser.error("unrecognized arguments: " + " ".join(forwarded))
    for path in publication_tables(args.gbgad_reference_dir, args.unicad_results_dir, args.output_dir):
        print(path.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
