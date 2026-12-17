"""Command line entry point: ``uv run masld-reproduce``."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import pandas as pd

from . import clustering, cohort, download, figures, statistics

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "patsy", "pyreadstat", "threadpoolctl",
            "umap-learn", "pynndescent", "numba", "matplotlib"]


def _write(tables: dict[str, pd.DataFrame], out: Path) -> None:
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False)


def run(root: Path, raw_dir: Path, results: Path, exclusions: Path, skip_download: bool = False,
        skip_figures: bool = False) -> dict:
    timings = {}
    results.mkdir(parents=True, exist_ok=True)

    t = time.time()
    if not skip_download:
        download.download(raw_dir)
    timings["download"] = time.time() - t

    t = time.time()
    a, flow, extra = cohort.build_cohort(raw_dir, exclusions)
    flow.to_csv(results / "cohort_flow.csv", index=False)
    extra["insulin_code_audit"].to_csv(results / "insulin_code_audit.csv")
    extra["feature_distributions"].to_csv(results / "feature_distributions.csv", index=False)
    (results / "data_audit.json").write_text(json.dumps(extra["audit"], indent=2), encoding="utf-8")
    a.to_parquet(results / "analysis_frame.parquet")
    timings["cohort"] = time.time() - t
    print(flow.to_string(index=False), flush=True)

    t = time.time()
    runs, tables = clustering.run_clustering(a)
    clustering.save_labels(runs, results / "labels.npz")
    _write(tables, results)
    timings["clustering"] = time.time() - t

    t = time.time()
    liver = statistics.liver_tests(a, runs)
    _write(liver, results)
    timings["liver_tests"] = time.time() - t

    t = time.time()
    survey, design = statistics.survey_estimates(a, runs)
    _write(survey, results)
    (results / "survey_design.json").write_text(json.dumps(design, indent=2), encoding="utf-8")
    desc = statistics.descriptions(a, runs)
    desc["urine_summary"] = statistics.urine_summary(raw_dir, a, runs)
    _write(desc, results)
    table = statistics.characteristics_table({**desc, **liver})
    table.to_csv(results / "characteristics_table_C.csv", index=False)
    timings["descriptions"] = time.time() - t

    if not skip_figures:
        t = time.time()
        xy = figures.make_figures(a, runs, liver["liver_thresholds"], results / "figures")
        pd.DataFrame({"UMAP1": xy[:, 0], "UMAP2": xy[:, 1], "cluster": runs["max_C"]["labels"] + 1}).to_csv(
            results / "figures" / "umap_coordinates.csv", index=False)
        timings["figures"] = time.time() - t

    info = {"python": sys.version, "platform": platform.platform(),
            "packages": {p: importlib.metadata.version(p) for p in PACKAGES},
            "seconds": {k: round(v, 1) for k, v in timings.items()},
            "raw_files": json.loads((raw_dir / "manifest.json").read_text()) if (raw_dir / "manifest.json").exists() else None}
    (results / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("finished; timings (s):", info["seconds"], flush=True)
    return info


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Reproduce the MASLD metabolic cluster analysis from NHANES files.")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="project folder (default: current folder)")
    parser.add_argument("--raw-dir", type=Path, help="NHANES XPT folder (default: <root>/data/raw)")
    parser.add_argument("--results", type=Path, help="output folder (default: <root>/results)")
    parser.add_argument("--skip-download", action="store_true", help="use files already in the raw folder")
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    run(root, args.raw_dir or root / "data" / "raw", args.results or root / "results",
        root / "data" / "historical_exclusions.csv", args.skip_download, args.skip_figures)


if __name__ == "__main__":
    main()
