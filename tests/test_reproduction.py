"""Check regenerated results against the aggregate values reported in the paper.

Run ``uv run masld-reproduce`` first; the tests read the ``results`` folder.
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("MASLD_RESULTS", ROOT / "results"))
EXPECTED = json.loads((Path(__file__).parent / "expected_results.json").read_text(encoding="utf-8"))
RTOL = 1e-9

pytestmark = pytest.mark.skipif(not (RESULTS / "run_info.json").exists(),
                                reason="no results yet: run `uv run masld-reproduce` first")


def close(a, b):
    if a is None or b is None or (isinstance(a, float) and math.isnan(a)):
        return (a is None or (isinstance(a, float) and math.isnan(a))) and (b is None or (isinstance(b, float) and math.isnan(b)))
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    return math.isclose(float(a), float(b), rel_tol=RTOL, abs_tol=0) or float(a) == float(b)


def check_records(name, keys, csv=None, query=None):
    frame = pd.read_csv(RESULTS / f"{csv or name}.csv")
    if query:
        frame = frame.query(query)
    expected = EXPECTED[name]
    assert len(frame) == len(expected), name
    for got, exp in zip(frame.to_dict("records"), expected):
        for k, v in exp.items():
            assert close(got[k], v), (name, {c: exp[c] for c in keys}, k, got[k], v)


def test_cohort_flow():
    flow = pd.read_csv(RESULTS / "cohort_flow.csv")
    assert flow.to_dict("records") == EXPECTED["cohort_flow"]


def test_cluster_sizes_all_runs():
    z = np.load(RESULTS / "labels.npz")
    sizes = {run: np.bincount(z[run + "__labels"]).tolist() for run in EXPECTED["cluster_sizes"]}
    assert sizes == EXPECTED["cluster_sizes"]
    assert sizes["max_C"] == [420, 364, 251, 47]


def test_main_labels_match_full_pipeline():
    from masld_clusters.clustering import main_labels

    a = pd.read_parquet(RESULTS / "analysis_frame.parquet")
    z = np.load(RESULTS / "labels.npz")
    for run, r in main_labels(a).items():
        assert np.array_equal(r["ids"], z[run + "__ids"])
        assert np.array_equal(r["labels"], z[run + "__labels"])


def test_liver_global_tests_and_holm():
    check_records("liver_global", ["run", "outcome"])


def test_liver_thresholds():
    check_records("liver_thresholds", ["run", "outcome", "group"])


def test_liver_pairwise_and_effects():
    check_records("liver_pairwise", ["run", "outcome", "group1", "group2"])
    check_records("liver_adjusted_effects", ["run", "outcome", "group"])


def test_firth_bootstrap():
    check_records("firth_convergence", ["run", "outcome"])


def test_silhouette_and_method_sensitivity():
    check_records("method_sensitivity", ["run", "method", "k"])


def test_stability():
    check_records("split_half_summary", ["run"])
    check_records("stability_summary", ["run", "type", "group"])
    check_records("variant_comparisons", ["run1", "run2"])
    check_records("cohort_sensitivities", ["restriction", "variant"])


def test_survey():
    check_records("survey_global", ["run", "outcome"])
    check_records("survey_proportions", ["run", "cut", "group"])
    check_records("survey_adjusted_effects", ["run", "group"])


def test_urine_summary():
    check_records("urine_summary_max_C", ["group", "field"], csv="urine_summary", query="run == 'max_C'")


def test_characteristics_table():
    table = pd.read_csv(RESULTS / "characteristics_table_C.csv").fillna("")
    rows = [list(r[1:]) for r in table.itertuples(index=False) if any(str(x) for x in r[1:])]
    assert rows == EXPECTED["characteristics_table_max_C"]


def test_data_audit():
    audit = json.loads((RESULTS / "data_audit.json").read_text())
    for k, v in EXPECTED["data_audit"].items():
        assert audit[k] == v, k
