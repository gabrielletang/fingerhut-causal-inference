#!/usr/bin/env python3
"""Rebuild the Fingerhut analysis from the two course CSVs."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from build_cohorts import source_file


ROOT = Path(__file__).resolve().parents[1]


def run(*command):
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--event-definitions", type=Path, required=True)
    args = parser.parse_args()
    sources = json.loads((ROOT / "audit/source_checksums.json").read_text(encoding="utf-8"))
    events = args.events.resolve(strict=True)
    definitions = args.event_definitions.resolve(strict=True)
    for name, path in (("event_export", events), ("event_definitions", definitions)):
        actual, _ = source_file(path)
        if any(actual[field] != sources[name][field] for field in ("bytes", "sha256")):
            parser.error(f"Input does not match the course export checksum: {path}")
        print(f"Verified {name} SHA-256 {actual['sha256']}", flush=True)

    python = sys.executable
    print("Rebuilding the recorded-timestamp cohorts", flush=True)
    run(python, "src/build_cohorts.py", "--events", str(events),
        "--event-definitions", str(definitions))

    print("Recording the independent 12-week fit", flush=True)
    run(python, "src/run_sensitivity.py", "--reference-only")
    shutil.copyfile(ROOT / "results/sensitivity.csv", ROOT / "data/derived/independent_12w.csv")

    print("Estimating the primary models and rebuilding Figure 2", flush=True)
    run(python, "src/estimate_primary.py")
    print("Running sensitivities, including the noon cohort rebuild", flush=True)
    run(python, "src/run_sensitivity.py")
    run(python, "src/run_sensitivity.py", "--reconcile-c", "results/primary.csv")

    print("Generating report tables", flush=True)
    run(python, "report/build_tables.py")
    print("Reproducing the Appendix D legacy controlled model", flush=True)
    run(python, "appendix_d_supplement/reproduce_legacy_control.py",
        "--output", "results/legacy_control_26w.json")


if __name__ == "__main__":
    main()
