"""K-means clustering of the four feature sets, with stability and sensitivity checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import RobustScaler, StandardScaler
from threadpoolctl import threadpool_limits

from .cohort import CORE, SETS

SEED = 20261102
NUMERIC = CORE + ["eGFR", "LBXHSCRP", "RIDAGEYR", "BMXBMI", "LBXSCR", "LBDSUASI", "LUXSMED", "LBXSASSI",
                  "LBXSATSI", "LBXPLTSI", "LBDSALSI", "LBXSGTSI"]
LOG_FEATURES = ["HOMA_IR", "LBXTLG", "LBXHSCRP"]
RUNS = [f"{mode}_{v}" for mode in ["common", "max"] for v in SETS]


def transformed(d: pd.DataFrame, features: list[str], mode: str = "log1p") -> np.ndarray:
    r = d[features].astype(float).copy()
    cols = [c for c in LOG_FEATURES if c in features]
    if mode == "log1p":
        r[cols] = np.log1p(r[cols])
    if mode == "log":
        r[cols] = np.log(r[cols])
    return r.to_numpy()


def fit(raw, k=4, seed=SEED, n_init=50, robust=False):
    scaler = (RobustScaler() if robust else StandardScaler()).fit(raw)
    model = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(scaler.transform(raw))
    return model.labels_, scaler, model


def match(ref, new):
    """One-to-one Hungarian matching of cluster labels by Jaccard overlap."""
    gs = np.unique(ref)
    hs = np.unique(new)
    j = np.array([[np.sum((ref == g) & (new == h)) / np.sum((ref == g) | (new == h)) for h in hs] for g in gs])
    ii, jj = linear_sum_assignment(-j)
    mapping = {int(hs[y]): int(gs[x]) for x, y in zip(ii, jj)}
    lab = np.array([mapping.get(int(h), -1) for h in new])
    return lab, [{"group": int(gs[x]), "matched": int(hs[y]), "jaccard": float(j[x, y])} for x, y in zip(ii, jj)], mapping


def rows_profile(d, labels, tag):
    rows = []
    for g in np.unique(labels):
        f = d.iloc[np.flatnonzero(labels == g)]
        r = {"run": tag, "group": int(g), "n": len(f), "female_percent": 100 * f.RIAGENDR.eq(2).mean(),
             "insulin_n": int(f.insulin_verified.eq(True).sum())}
        for c in NUMERIC:
            r[c] = float(f[c].median())
        for cut in [8, 12, 15]:
            r[f"events{cut}"] = int(f.LUXSMED.ge(cut).sum())
        rows.append(r)
    return rows


def main_labels(a: pd.DataFrame) -> dict:
    """Cluster labels of the eight runs only, without the robustness checks (same fits as run_clustering)."""
    runs = {}
    common = a.loc[a.eligible_D]
    with threadpool_limits(1):
        for mode in ["common", "max"]:
            for variant, features in SETS.items():
                tag = f"{mode}_{variant}"
                d = common if mode == "common" else a.loc[a[f"eligible_{variant}"]]
                raw = transformed(d, features)
                lab, sc, _ = fit(raw)
                if tag == "common_A":
                    burden = np.mean(sc.transform(raw) * np.array([1, 1, 1, 1, -1, 1]), axis=1)
                    order = sorted(range(4), key=lambda g: np.mean(burden[lab == g]))
                    mapping = {g: i for i, g in enumerate(order)}
                else:
                    ref_tag = "common_A" if mode == "common" else "common_" + variant
                    ref = pd.Series(runs[ref_tag]["labels"], index=runs[ref_tag]["ids"])
                    ix = d.index.isin(ref.index)
                    _, _, mapping = match(ref.reindex(d.index[ix]).to_numpy(), lab[ix])
                runs[tag] = {"ids": d.index.to_numpy(), "labels": np.array([mapping[int(g)] for g in lab]),
                             "features": features}
    return runs


def run_clustering(a: pd.DataFrame, verbose: bool = True) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Fit all eight runs (4 feature sets x common/maximum cohort) and the robustness checks."""
    with threadpool_limits(1):
        return _run(a, verbose)


def _run(a, verbose):
    runs = {}
    profiles, comparison, stability, split, methods, demog = [], [], [], [], [], []
    common = a.loc[a.eligible_D].copy()
    ref_common = None
    for mode in ["common", "max"]:
        for variant, features in SETS.items():
            tag = f"{mode}_{variant}"
            d = common if mode == "common" else a.loc[a[f"eligible_{variant}"]].copy()
            raw = transformed(d, features)
            lab, sc, km = fit(raw)
            if mode == "common" and variant == "A":
                # Display order by mean standardized metabolic burden (HDL reversed); liver outcomes not used.
                burden = np.mean(sc.transform(raw) * np.array([1, 1, 1, 1, -1, 1]), axis=1)
                order = sorted(range(4), key=lambda g: np.mean(burden[lab == g]))
                mapping = {g: i for i, g in enumerate(order)}
                lab = np.array([mapping[int(g)] for g in lab])
                ref_common = pd.Series(lab, index=d.index)
            else:
                ref = ref_common if mode == "common" else pd.Series(runs["common_" + variant]["labels"], index=runs["common_" + variant]["ids"])
                ix = d.index.isin(ref.index)
                _, matched, mapping = match(ref.reindex(d.index[ix]).to_numpy(), lab[ix])
                lab = np.array([mapping[int(g)] for g in lab])
                comparison.append({"run1": "common_A" if mode == "common" else "common_" + variant, "run2": tag,
                                   "shared_n": int(ix.sum()), "ari": adjusted_rand_score(ref.reindex(d.index[ix]), lab[ix]),
                                   "mean_jaccard": np.mean([r["jaccard"] for r in matched])})
            runs[tag] = {"ids": d.index.to_numpy(), "labels": lab, "features": features}
            profiles += rows_profile(d, lab, tag)
            x = sc.transform(raw)
            age = d.RIDAGEYR.to_numpy()
            eta = sum(np.sum(lab == g) * (age[lab == g].mean() - age.mean()) ** 2 for g in range(4)) / sum((age - age.mean()) ** 2)
            tab = pd.crosstab(lab, d.RIAGENDR.to_numpy())
            sexv = np.sqrt(stats.chi2_contingency(tab, correction=False).statistic / len(d))
            demo = np.asarray(dmatrix('cr(age,df=4,constraints="center") + female',
                                      {"age": age, "female": d.RIAGENDR.eq(2).astype(float)}))
            for j, c in enumerate(features):
                m = sm.OLS(x[:, j], demo).fit()
                demog.append({"run": tag, "field": c, "variance_explained_age_sex": m.rsquared,
                              "age_eta2_clusters": eta, "sex_cramers_v_clusters": sexv})
            methods.append({"run": tag, "method": "standard_kmeans", "k": 4, "silhouette": silhouette_score(x, lab),
                            "ari": 1.0, "smallest_n": int(np.bincount(lab).min())})
            # Maximum and common cohorts are identical for B and D: reuse those checks.
            duplicate = mode == "max" and np.array_equal(d.index, runs["common_" + variant]["ids"])
            if duplicate:
                for records in [stability, split, methods]:
                    records.extend([{**r, "run": tag} for r in list(records) if r["run"] == "common_" + variant
                                    and not (records is methods and r["method"] == "standard_kmeans" and r["k"] == 4)])
                if verbose:
                    print(tag, "same cohort as common, checks reused", len(d), flush=True)
                continue
            for typ, nrep in [("initialization", 30), ("subsample80", 100)]:
                for rep in range(nrep):
                    ix = np.arange(len(d)) if typ == "initialization" else np.sort(
                        np.random.default_rng(SEED + rep).choice(len(d), int(0.8 * len(d)), replace=False))
                    new, _, _ = fit(raw[ix], seed=SEED + rep + 1, n_init=1 if typ == "initialization" else 30)
                    aligned, js, _ = match(lab[ix], new)
                    ari = adjusted_rand_score(lab[ix], new)
                    for row in js:
                        g = row["group"]
                        oldp = np.median(x[ix][lab[ix] == g], axis=0)
                        newp = np.median(x[ix][aligned == g], axis=0)
                        row.update(run=tag, type=typ, rep=rep, ari=ari, profile_correlation=float(np.corrcoef(oldp, newp)[0, 1]))
                        stability.append(row)
            for rep in range(30):
                ix = np.random.default_rng(SEED + 700 + rep).permutation(len(d))
                i, j = np.array_split(ix, 2)
                l1, s1, m1 = fit(raw[i], seed=SEED + rep, n_init=30)
                l2, s2, m2 = fit(raw[j], seed=SEED + rep, n_init=30)
                # Each half is compared with predictions from a model trained on the other half.
                values, aris, jacs = [], [], []
                for ll, pp in [(l2, m1.predict(s1.transform(raw[j]))), (l1, m2.predict(s2.transform(raw[i])))]:
                    aris.append(adjusted_rand_score(ll, pp))
                    _, jj, _ = match(ll, pp)
                    jacs.extend([v["jaccard"] for v in jj])
                    for g in range(4):
                        n = np.sum(ll == g)
                        cnt = np.bincount(pp[ll == g], minlength=4)
                        values.append(np.sum(cnt * (cnt - 1)) / (n * (n - 1)) if n > 1 else 0)
                split.append({"run": tag, "rep": rep, "prediction_strength": min(values), "ari_min": min(aris),
                              "ari_mean": np.mean(aris), "jaccard_min": min(jacs)})
            for k in [3, 5]:
                ll, _, _ = fit(raw, k=k)
                methods.append({"run": tag, "method": "standard_kmeans", "k": k, "silhouette": silhouette_score(x, ll),
                                "ari": adjusted_rand_score(lab, ll), "smallest_n": int(np.bincount(ll).min())})
                profiles += rows_profile(d, ll, tag + f"_k{k}")
            alt = {"ward": AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(x),
                   "robust_kmeans": fit(raw, robust=True)[0],
                   "no_log": fit(transformed(d, features, "none"))[0],
                   "natural_log": fit(transformed(d, features, "log"))[0]}
            for name, ll in alt.items():
                aligned, js, _ = match(lab, ll)
                methods.append({"run": tag, "method": name, "k": 4, "silhouette": silhouette_score(x, ll),
                                "ari": adjusted_rand_score(lab, ll), "smallest_n": int(np.bincount(ll).min()),
                                "min_matched_jaccard": min(r["jaccard"] for r in js)})
                profiles += rows_profile(d, aligned, tag + "_" + name)
            if verbose:
                print(tag, "done", len(d), flush=True)

    out = {}
    out["cluster_profiles"] = pd.DataFrame(profiles)
    st = pd.DataFrame(stability)
    out["stability_repeats"] = st
    out["stability_summary"] = st.groupby(["run", "type", "group"]).agg(
        ari_median=("ari", "median"), ari_p10=("ari", lambda v: v.quantile(0.1)), ari_min=("ari", "min"),
        jaccard_median=("jaccard", "median"), jaccard_p10=("jaccard", lambda v: v.quantile(0.1)),
        jaccard_min=("jaccard", "min"), profile_correlation_median=("profile_correlation", "median"),
        profile_correlation_p10=("profile_correlation", lambda v: v.quantile(0.1))).reset_index()
    out["split_half_repeats"] = pd.DataFrame(split)
    out["split_half_summary"] = pd.DataFrame(split).groupby("run").agg(
        prediction_strength_median=("prediction_strength", "median"),
        prediction_strength_p10=("prediction_strength", lambda v: v.quantile(0.1)),
        prediction_strength_min=("prediction_strength", "min"), ari_mean_median=("ari_mean", "median"),
        ari_min_p10=("ari_min", lambda v: v.quantile(0.1)), jaccard_min_median=("jaccard_min", "median")).reset_index()
    out["method_sensitivity"] = pd.DataFrame(methods)
    out["demography"] = pd.DataFrame(demog)

    transitions = []
    for i, v in enumerate(SETS):
        for w in list(SETS)[i + 1:]:
            ref = runs["common_" + v]["labels"]
            new = runs["common_" + w]["labels"]
            aligned, js, _ = match(ref, new)
            comparison.append({"run1": "common_" + v, "run2": "common_" + w, "shared_n": len(ref),
                               "ari": adjusted_rand_score(ref, new), "mean_jaccard": np.mean([r["jaccard"] for r in js]),
                               "matched_same_percent": 100 * np.mean(ref == aligned)})
            for g in range(4):
                for h in range(4):
                    transitions.append({"run1": v, "run2": w, "group1": g, "group2": h, "n": int(np.sum((ref == g) & (new == h)))})
    out["variant_comparisons"] = pd.DataFrame(comparison)
    out["variant_transitions"] = pd.DataFrame(transitions)

    # Separate restrictions; the main population is never altered.
    sensitivity, sprof = [], []
    for name, condition in [("hscrp_le10", a.LBXHSCRP.le(10)), ("known_alcohol", a.known_alcohol),
                            ("age_below80", a.RIDAGEYR.lt(80))]:
        for v, fs in SETS.items():
            d = a.loc[a[f"eligible_{v}"] & condition]
            ll, _, _ = fit(transformed(d, fs))
            reference = pd.Series(runs["max_" + v]["labels"], index=runs["max_" + v]["ids"]).reindex(d.index).to_numpy()
            aligned, jj, _ = match(reference, ll)
            sensitivity.append({"restriction": name, "variant": v, "n": len(d), "removed": len(runs["max_" + v]["ids"]) - len(d),
                                "ari": adjusted_rand_score(reference, ll), "jaccard_min": min(r["jaccard"] for r in jj)})
            sprof += rows_profile(d, aligned, name + "_" + v)
    out["cohort_sensitivities"] = pd.DataFrame(sensitivity)
    out["cohort_sensitivity_profiles"] = pd.DataFrame(sprof)

    associations = []
    for c in ["eGFR", "LBXHSCRP"]:
        d = common.dropna(subset=[c, "BMXBMI"])
        y = np.log1p(d[c]) if c == "LBXHSCRP" else d[c]
        for predictor in ["RIDAGEYR", "BMXBMI", "WHtR"]:
            rr = stats.spearmanr(d[c], d[predictor])
            associations.append({"feature": c, "predictor": predictor, "method": "Spearman", "estimate": rr.statistic,
                                 "p": rr.pvalue, "n": len(d)})
        X = dmatrix('cr(age,df=4,constraints="center")+female+bmi',
                    {"age": d.RIDAGEYR, "female": d.RIAGENDR.eq(2).astype(float), "bmi": d.BMXBMI}, return_type="dataframe")
        m = sm.OLS(y.to_numpy(), X).fit(cov_type="HC3")
        for p in ["female", "bmi"]:
            ci = m.conf_int().loc[p]
            associations.append({"feature": c, "predictor": p, "method": "adjusted log1p" if c == "LBXHSCRP" else "adjusted raw",
                                 "estimate": m.params[p], "low": ci.iloc[0], "high": ci.iloc[1], "p": m.pvalues[p],
                                 "n": len(d), "r2": m.rsquared})
    out["new_feature_associations"] = pd.DataFrame(associations)
    out.update(optimizer_checks(a, runs))
    return runs, out


def optimizer_checks(a: pd.DataFrame, runs: dict) -> dict[str, pd.DataFrame]:
    """Compare the saved solutions with other seeds and with n_init=1000."""
    seedrows, multi = [], {}
    for tag in RUNS:
        v = tag.split("_")[1]
        d = a.loc[runs[tag]["ids"]]
        fs = SETS[v]
        r = d[fs].copy()
        logs = [c for c in LOG_FEATURES if c in fs]
        r[logs] = np.log1p(r[logs])
        x = StandardScaler().fit_transform(r)
        ref = runs[tag]["labels"]
        refinertia = sum(np.sum((x[ref == g] - x[ref == g].mean(0)) ** 2) for g in range(4))
        for rep in range(20):
            m = KMeans(n_clusters=4, n_init=50, random_state=SEED + rep + 900).fit(x)
            seedrows.append({"run": tag, "rep": rep, "n_init": 50, "ari": adjusted_rand_score(ref, m.labels_), "inertia": m.inertia_,
                             "reference_inertia": refinertia, "relative_inertia_difference_percent": 100 * (m.inertia_ - refinertia) / refinertia})
        m = KMeans(n_clusters=4, n_init=1000, random_state=SEED).fit(x)
        multi[tag] = pd.Series(m.labels_, index=d.index)
        seedrows.append({"run": tag, "rep": 0, "n_init": 1000, "ari": adjusted_rand_score(ref, m.labels_), "inertia": m.inertia_,
                         "reference_inertia": refinertia, "relative_inertia_difference_percent": 100 * (m.inertia_ - refinertia) / refinertia})
    mrows = []
    for v in SETS:
        ix = multi["common_" + v].index
        mrows.append({"variant": v, "shared_n": len(ix),
                      "ari_common_max_ninit1000": adjusted_rand_score(multi["common_" + v], multi["max_" + v].loc[ix])})
    return {"optimizer_diagnostic": pd.DataFrame(seedrows), "optimizer_common_max": pd.DataFrame(mrows)}


def save_labels(runs: dict, path) -> None:
    np.savez_compressed(path, **{tag + "__" + k: np.array(v) for tag, r in runs.items() for k, v in r.items()})


def load_labels(path) -> dict:
    z = np.load(path)
    return {tag: {"ids": z[tag + "__ids"], "labels": z[tag + "__labels"], "features": list(z[tag + "__features"])} for tag in RUNS}
