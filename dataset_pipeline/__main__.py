"""Run a dataset build end to end, or resume it from a stage.

    python -m dataset_pipeline v1                 # UNIFIED_PALM_YOLO26     (~8 min)
    python -m dataset_pipeline v2                 # UNIFIED_PALM_YOLO26_V2  (~15 min)
    python -m dataset_pipeline v1 --from s05      # resume from a stage
    python -m dataset_pipeline v2 --list          # show the stages

Each stage runs in its own process and stores its results in dataset_pipeline/work/<build>/,
so any stage can be re-run without repeating the earlier ones.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

from dataset_pipeline.config import PROJECT_ROOT

STAGES = {
    "v1": [
        ("s01", "s01_audit", "inventory, label parsing, perceptual hashes, audit report"),
        ("s02", "s02_duplicate_pairs", "orientation-invariant duplicate candidates + fine similarity"),
        ("s03", "s03_orientation_model", "'which way is up' classifier"),
        ("s04", "s04_recover_labels", "register Roboflow copies to the original photos, recover labels"),
        ("s05", "s05_curate", "class mapping, de-duplication, orientation, letterbox removal, leakage groups"),
        ("s06", "s06_transfer_labels", "recover classes that exist only on dropped duplicate copies"),
        ("s07", "s07_split", "group-aware, class/source-stratified 80/10/10 split"),
        ("s08", "s08_build", "write images/labels, train-only flower augmentation, data.yaml"),
        ("s09", "s09_validate", "automated validation, distribution reports, charts, previews"),
        ("s10", "s10_report", "final validation report"),
    ],
    "v2": [
        ("s01", "s01_ingest", "inventory of the new palm-tree sources + hashes of v1"),
        ("s02", "s02_curate_split", "de-duplicate, choose the best copy, leakage groups, split"),
        ("s03", "s03_build_validate", "write the dataset, validate, report"),
    ],
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m dataset_pipeline", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("build", choices=sorted(STAGES), help="which dataset to build")
    ap.add_argument("--from", dest="start", default="s01", help="first stage to run")
    ap.add_argument("--list", action="store_true", help="list the stages and exit")
    args = ap.parse_args(argv)

    stages = STAGES[args.build]
    if args.list:
        for key, module, desc in stages:
            print(f"{key}  {module:<24} {desc}")
        return 0
    keys = [k for k, *_ in stages]
    if args.start not in keys:
        ap.error(f"--from must be one of {', '.join(keys)}")

    for key, module, desc in stages[keys.index(args.start) :]:
        print(f"\n=== {args.build} {key}: {desc}", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", f"dataset_pipeline.{args.build}.{module}"], cwd=PROJECT_ROOT)
        if r.returncode:
            print(f"stage {key} failed (exit {r.returncode})", file=sys.stderr)
            return r.returncode
        print(f"=== {key} done in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
