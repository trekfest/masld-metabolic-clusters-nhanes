"""Liver outcome tests, survey-weighted estimates and descriptive tables by cluster."""

from __future__ import annotations

import io
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix
from scipy import optimize, special, stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint
from threadpoolctl import threadpool_limits

from .clustering import RUNS
from .cohort import SETS, read_table
from .labels import (CHARACTERISTICS, CLUSTER_NAMES, FLAG_LABELS, NUMERIC_APPENDED, NUMERIC_FIELDS,
                     QUESTIONNAIRE_EXTRA, QUESTIONNAIRE_PREFIXES, URINE_FIELDS)

SEED = 20261102
CONT = {"log_lsm": ("LUXSMED", "log"), "ALT": ("LBXSATSI", "log"), "AST": ("LBXSASSI", "log"),
        "platelets": ("LBXPLTSI", "raw"), "albumin": ("LBDSALSI", "raw"), "GGT": ("LBXSGTSI", "log"),
        "FIB4": ("fib4_current", "log"), "bilirubin": ("LBDSTBSI", "log"), "ALP": ("LBXSAPSI", "log")}
WEIGHT = "GLU_L_WTSAF2YR"


def design(d, lab):
    base = np.asarray(dmatrix('cr(age,df=4,constraints="center")+female',
                              {"age": d.RIDAGEYR.to_numpy(), "female": d.RIAGENDR.eq(2).astype(float).to_numpy()}))
    return np.column_stack([base, *[(lab == g).astype(float) for g in range(1, 4)]])


def pfit(X, y, fixed=None, start=None):
    """Firth-penalized logistic regression; ``fixed`` holds coefficients at given values."""
    p = X.shape[1]
    fixed = fixed or {}
    free = np.array([i for i in range(p) if i not in fixed])
    b = np.zeros(p) if start is None else start.copy()
    for i, v in fixed.items():
        b[i] = v

    def val_grad(v):
        beta = b.copy()
        beta[free] = v
        eta = X @ beta
        mu = special.expit(eta)
        w = np.maximum(mu * (1 - mu), 1e-12)
        info = X.T @ (X * w[:, None])
        sign, ld = np.linalg.slogdet(info)
        if sign <= 0:
            return 1e20, np.zeros(len(free))
        inv = np.linalg.inv(info)
        h = np.sum((X @ inv) * X, axis=1) * w
        ll = np.sum(y * eta - np.logaddexp(0, eta)) + 0.5 * ld
        grad = X.T @ (y - mu + h * (0.5 - mu))
        return -ll, -grad[free]

    res = optimize.minimize(val_grad, b[free], jac=True, method="BFGS", options={"maxiter": 200, "gtol": 1e-7})
    b[free] = res.x
    val, gr = val_grad(res.x)
    ok = bool(np.max(np.abs(gr)) < 2e-4)
    return b, -val, ok


def profile_ci(X, y, b, ll, j):
    target = stats.chi2.ppf(0.95, 1)

    def root(v):
        _, ll0, ok = pfit(X, y, {j: v}, b)
        if not ok:
            raise RuntimeError("Firth profile not converged")
        return 2 * (ll - ll0) - target

    bounds = []
    for direction in [-1, 1]:
        size = 0.5
        edge = b[j] + direction * size
        while root(edge) < 0 and size < 12:
            size *= 1.7
            edge = b[j] + direction * size
        bounds.append(optimize.brentq(root, min(b[j], edge), max(b[j], edge), xtol=1e-5))
    return bounds


def exact_global(lab, y):
    """Monte Carlo test of independence with fixed margins (19,999 tables)."""
    tab = pd.crosstab(lab, y).reindex(index=range(4), columns=[0, 1], fill_value=0).to_numpy()
    expected = np.outer(tab.sum(1), tab.sum(0)) / tab.sum()
    if np.any(expected == 0):
        return 1.0
    obs = np.sum((tab - expected) ** 2 / expected)
    sim = stats.random_table.rvs(tab.sum(1), tab.sum(0), size=19999, random_state=np.random.default_rng(SEED))
    return (1 + np.sum(np.sum((sim - expected) ** 2 / expected, axis=(1, 2)) >= obs - 1e-12)) / 20000


def _subset(a, runs, run):
    return a.loc[runs[run]["ids"]], np.asarray(runs[run]["labels"])


def liver_tests(a: pd.DataFrame, runs: dict, verbose: bool = True) -> dict[str, pd.DataFrame]:
    with threadpool_limits(1):
        return _liver_tests(a, runs, verbose)


def _liver_tests(a, runs, verbose):
    globalrows, effects, pairs, counts, convergence = [], [], [], [], []
    for mode in ["common", "max"]:
        for variant in SETS:
            run = mode + "_" + variant
            d, lab = _subset(a, runs, run)
            duplicate = (mode == "max" and np.array_equal(runs[run]["ids"], runs["common_" + variant]["ids"])
                         and np.array_equal(lab, runs["common_" + variant]["labels"]))
            if duplicate:
                for records in [globalrows, effects, pairs, counts]:
                    records.extend([{**r, "run": run} for r in list(records) if r["run"] == "common_" + variant])
                if verbose:
                    print(run, "same cohort and labels as common, results reused", flush=True)
                continue
            for code, (col, transform) in CONT.items():
                valid = d[col].notna().to_numpy().copy()
                if code == "FIB4":
                    valid &= d.RIDAGEYR.ge(35).to_numpy()
                if transform == "log":
                    valid &= d[col].gt(0).to_numpy()
                f = d.loc[valid]
                ll = lab[valid]
                y = f[col].to_numpy(float)
                y = np.log(y) if transform == "log" else y
                X = design(f, ll)
                m = sm.OLS(y, X).fit(cov_type="HC3")
                R = np.eye(X.shape[1])[-3:]
                p = float(m.wald_test(R, scalar=True).pvalue)
                globalrows.append({"run": run, "outcome": code, "n": len(f), "events": None, "adjusted_p": p,
                                   "unadjusted_p": stats.kruskal(*[y[ll == g] for g in range(4)]).pvalue,
                                   "method": "OLS HC3; spline age df4 + sex", "scale": transform,
                                   "primary": code == "log_lsm", "r2": m.rsquared})
                for g in range(1, 4):
                    b = m.params[-4 + g]
                    ci = m.conf_int()[-4 + g]
                    log = transform == "log"
                    effects.append({"run": run, "outcome": code, "group": g, "reference": 0,
                                    "estimate": np.exp(b) if log else b, "low": np.exp(ci[0]) if log else ci[0],
                                    "high": np.exp(ci[1]) if log else ci[1],
                                    "meaning": "geometric_mean_ratio" if log else "mean_difference", "p": m.pvalues[-4 + g]})
                if code == "log_lsm":
                    for g in range(4):
                        for h in range(g + 1, 4):
                            c = np.zeros(X.shape[1])
                            if g > 0:
                                c[-4 + g] = -1
                            if h > 0:
                                c[-4 + h] = 1
                            t = m.t_test(c)
                            ci = t.conf_int()[0]
                            pairs.append({"run": run, "outcome": code, "group1": g, "group2": h,
                                          "estimate": float(np.exp(t.effect.item())), "low": np.exp(ci[0]), "high": np.exp(ci[1]),
                                          "p": float(t.pvalue), "meaning": "adjusted_geometric_mean_ratio_2_vs_1"})
            for cut in [8, 12, 15]:
                code = f"lsm_ge{cut}"
                valid = d.LUXSMED.notna().to_numpy()
                f = d.loc[valid]
                ll = lab[valid]
                y = f.LUXSMED.ge(cut).to_numpy(int)
                X = design(f, ll)
                b, pell, ok = pfit(X, y)
                nullfixed = {i: 0.0 for i in range(X.shape[1] - 3, X.shape[1])}
                bn, ln, okn = pfit(X, y, nullfixed, b)
                assert ok and okn, (run, code)
                lr = max(0, 2 * (pell - ln))
                p = stats.chi2.sf(lr, 3)
                method = "Firth penalized LR (exploratory)"
                if cut == 12:
                    rng = np.random.default_rng(SEED + 12)
                    nullmu = special.expit(X @ bn)
                    draws, fail = [], 0
                    for rep in range(999):
                        yy = rng.binomial(1, nullmu)
                        bb, l1, o1 = pfit(X, yy, start=bn)
                        bb0, l0, o0 = pfit(X, yy, nullfixed, bn)
                        if o1 and o0:
                            draws.append(max(0, 2 * (l1 - l0)))
                        else:
                            fail += 1
                    assert len(draws) >= 990
                    p = (1 + np.sum(np.array(draws) >= lr - 1e-12)) / (1 + len(draws))
                    method = "Firth LR, parametric null bootstrap 999"
                    convergence.append({"run": run, "outcome": code, "successful_null_bootstrap": len(draws),
                                        "failed": fail, "observed_lr": lr, "p": p})
                    for g in range(1, 4):
                        j = X.shape[1] - 4 + g
                        ci = profile_ci(X, y, b, pell, j)
                        effects.append({"run": run, "outcome": code, "group": g, "reference": 0, "estimate": np.exp(b[j]),
                                        "low": np.exp(ci[0]), "high": np.exp(ci[1]),
                                        "meaning": "age_sex_adjusted_odds_ratio_Firth_profile", "p": None})
                    for g in range(4):
                        for h in range(g + 1, 4):
                            e1 = int(y[ll == g].sum())
                            n1 = int(np.sum(ll == g))
                            e2 = int(y[ll == h].sum())
                            n2 = int(np.sum(ll == h))
                            res = stats.fisher_exact([[e2, n2 - e2], [e1, n1 - e1]])
                            low, high = confint_proportions_2indep(e2, n2, e1, n1, method="newcomb")
                            pairs.append({"run": run, "outcome": code, "group1": g, "group2": h,
                                          "estimate": (e2 / n2 - e1 / n1) * 100, "low": low * 100, "high": high * 100,
                                          "p": res.pvalue, "meaning": "unweighted_risk_difference_percent_2_minus_1",
                                          "odds_ratio": res.statistic})
                globalrows.append({"run": run, "outcome": code, "n": len(f), "events": int(y.sum()), "adjusted_p": p,
                                   "unadjusted_p": exact_global(ll, y), "method": method, "primary": cut == 12})
                for g in range(4):
                    v = y[ll == g]
                    e = int(v.sum())
                    n = len(v)
                    ci = proportion_confint(e, n, method="beta")
                    counts.append({"run": run, "outcome": code, "group": g, "events": e, "n": n, "percent": 100 * e / n,
                                   "low": 100 * ci[0], "high": 100 * ci[1], "interval": "exact binomial 95%; fixed groups"})
            if verbose:
                print(run, "liver tests done", flush=True)
    g = pd.DataFrame(globalrows)
    # Holm families: primary (log stiffness, >=12 kPa) and secondary outcomes, separately per cohort type.
    for mode in ["common", "max"]:
        for primary in [True, False]:
            ix = g.run.str.startswith(mode + "_") & g.primary.eq(primary)
            g.loc[ix, "adjusted_p_holm"] = multipletests(g.loc[ix, "adjusted_p"], method="holm")[1]
            g.loc[ix, "unadjusted_p_holm"] = multipletests(g.loc[ix, "unadjusted_p"], method="holm")[1]
    p = pd.DataFrame(pairs)
    for mode in ["common", "max"]:
        for code in ["log_lsm", "lsm_ge12"]:
            ix = p.run.str.startswith(mode + "_") & p.outcome.eq(code)
            p.loc[ix, "p_holm"] = multipletests(p.loc[ix, "p"], method="holm")[1]
    return {"liver_global": g, "liver_pairwise": p, "liver_adjusted_effects": pd.DataFrame(effects),
            "liver_thresholds": pd.DataFrame(counts), "firth_convergence": pd.DataFrame(convergence)}


def survey_estimates(a: pd.DataFrame, runs: dict) -> tuple[dict[str, pd.DataFrame], dict]:
    """Design-based estimates with fasting weights, strata and PSUs over the full positive-weight frame."""
    with threadpool_limits(1):
        return _survey(a, runs)


def _survey(a, runs):
    frame = a.loc[a[WEIGHT].gt(0)]
    designframe = frame[["SDMVSTRA", "SDMVPSU"]]
    fullpairs = designframe.drop_duplicates()
    assert fullpairs.groupby("SDMVSTRA").size().eq(2).all()

    def covariance(influence):
        keys = designframe.join(influence.reindex(frame.index).fillna(0)).groupby(["SDMVSTRA", "SDMVPSU"]).sum()
        cov = np.zeros((influence.shape[1], influence.shape[1]))
        for _, v in keys.groupby(level=0):
            q = v.to_numpy()
            center = q - q.mean(0)
            cov += len(q) / (len(q) - 1) * (center.T @ center)
        return cov

    def df_domain(d):
        return len(d[["SDMVSTRA", "SDMVPSU"]].drop_duplicates()) - d.SDMVSTRA.nunique()

    survey, sglobal, seffects = [], [], []
    for run in RUNS:
        d = a.loc[runs[run]["ids"]].copy()
        d["group"] = runs[run]["labels"]
        f = d.loc[d[WEIGHT].gt(0)]
        for cut in [8, 12, 15]:
            probs, infs, dfs = [], [], []
            for group in range(4):
                s = f.loc[f.group.eq(group) & f.LUXSMED.notna()]
                w = s[WEIGHT].to_numpy()
                y = s.LUXSMED.ge(cut).to_numpy(int)
                p0 = np.average(y, weights=w)
                probs.append(p0)
                dfs.append(df_domain(s))
                infs.append(pd.Series(w * (y - p0) / w.sum(), index=s.index))
            inf = pd.concat(infs, axis=1)
            cov = covariance(inf)
            for group in range(4):
                s = f.loc[f.group.eq(group) & f.LUXSMED.notna()]
                w = s[WEIGHT].to_numpy()
                p0 = probs[group]
                se = np.sqrt(cov[group, group])
                df = dfs[group]
                t = stats.t.ppf(0.975, df)
                ci = special.expit(special.logit(p0) + np.array([-1, 1]) * t * se / (p0 * (1 - p0))) if 0 < p0 < 1 else [np.nan, np.nan]
                events = int(s.LUXSMED.ge(cut).sum())
                survey.append({"run": run, "cut": cut, "group": group, "n_all": int(d.group.eq(group).sum()),
                               "n_weighted": len(s), "events": events, "weighted_percent": 100 * p0,
                               "low": 100 * ci[0], "high": 100 * ci[1], "df": int(df), "strata": int(s.SDMVSTRA.nunique()),
                               "psus": len(s[["SDMVSTRA", "SDMVPSU"]].drop_duplicates()), "kish_n": w.sum() ** 2 / sum(w * w),
                               "reliability_note": "sparse events, interval approximate" if events < 10 else ""})
            C = np.column_stack([-np.ones(3), np.eye(3)])
            diff = C @ probs
            V = C @ cov @ C.T
            df = df_domain(f)
            F = float(diff @ np.linalg.pinv(V) @ diff / 3)
            sglobal.append({"run": run, "outcome": f"lsm_ge{cut}", "F": F, "df_num": 3, "df_den": int(df),
                            "p": stats.f.sf(F, 3, df), "n": len(f), "method": "Taylor Wald exploratory; fixed labels"})
        f = f.dropna(subset=["LUXSMED", "RIDAGEYR", "RIAGENDR"])
        X = design(f, f.group.to_numpy())
        y = np.log(f.LUXSMED.to_numpy())
        w = f[WEIGHT].to_numpy()
        w = w / w.mean()
        bread = np.linalg.inv(X.T @ (X * w[:, None]))
        beta = bread @ (X.T @ (w * y))
        resid = y - X @ beta
        scores = pd.DataFrame(X * (w * resid)[:, None], index=f.index)
        cov = bread @ covariance(scores) @ bread
        df = df_domain(f)
        b = beta[-3:]
        V = cov[-3:, -3:]
        F = float(b @ np.linalg.pinv(V) @ b / 3)
        sglobal.append({"run": run, "outcome": "log_lsm", "F": F, "df_num": 3, "df_den": int(df), "p": stats.f.sf(F, 3, df),
                        "n": len(f), "method": "weighted OLS spline age + sex; Taylor F; fixed labels"})
        for group in range(1, 4):
            j = len(beta) - 4 + group
            se = np.sqrt(cov[j, j])
            ci = beta[j] + np.array([-1, 1]) * stats.t.ppf(0.975, df) * se
            seffects.append({"run": run, "group": group, "reference": 0, "ratio": np.exp(beta[j]),
                             "low": np.exp(ci[0]), "high": np.exp(ci[1]), "df": int(df)})
    sg = pd.DataFrame(sglobal)
    for mode in ["common", "max"]:
        ix = sg.run.str.startswith(mode + "_") & sg.outcome.isin(["log_lsm", "lsm_ge12"])
        sg.loc[ix, "p_holm_primary"] = multipletests(sg.loc[ix, "p"], method="holm")[1]
    design_info = {"frame_n": len(frame), "strata": int(frame.SDMVSTRA.nunique()), "psus": len(fullpairs),
                   "df": len(fullpairs) - frame.SDMVSTRA.nunique(), "weight": WEIGHT,
                   "method": "Full fasting frame with zero domain influences outside each selected group; no PSU bootstrap",
                   "weighted_cluster_training": False, "selection_nonresponse_adjustment": False,
                   "fixed_label_uncertainty_only": True}
    return {"survey_proportions": pd.DataFrame(survey), "survey_global": sg,
            "survey_adjusted_effects": pd.DataFrame(seffects)}, design_info


def descriptions(a: pd.DataFrame, runs: dict) -> dict[str, pd.DataFrame]:
    """Numeric medians, yes/known counts and questionnaire code counts for every run and cluster."""
    qcols = [c for c in a if c.startswith(QUESTIONNAIRE_PREFIXES) and c not in ["ALQ121_days", "DMDHHSIZ"]]
    qcols += QUESTIONNAIRE_EXTRA
    main_fields = [c for c in NUMERIC_FIELDS if c not in NUMERIC_APPENDED]
    numeric, appended, flags, questionnaire = [], [], [], []

    def numeric_row(run, g, f, c):
        name, unit, section, precision = NUMERIC_FIELDS[c]
        values = f[c].dropna().astype(float)
        if c == "fib4_current":
            values = f.loc[f.RIDAGEYR.ge(35), c].dropna().astype(float)
        if c == "grams_per_day":
            values = f.loc[f.known_alcohol, c].dropna().astype(float)
        return {"run": run, "group": int(g), "field": c, "name": name, "unit": unit, "section": section,
                "precision": int(precision), "n": len(values), "group_n": len(f), "median": values.median(),
                "q25": values.quantile(0.25), "q75": values.quantile(0.75), "min": values.min(), "max": values.max()}

    for run in RUNS:
        d = a.loc[runs[run]["ids"]].copy()
        d["group"] = runs[run]["labels"]
        for g, f in d.groupby("group"):
            numeric += [numeric_row(run, g, f, c) for c in main_fields]
            appended += [numeric_row(run, g, f, c) for c in NUMERIC_APPENDED]
            for c, label in FLAG_LABELS.items():
                values = f[c]
                if c == "strict_metabolic_preserved":
                    values = values.where(f.strict_metabolic_profile_observed)
                values = values.dropna()
                flags.append({"run": run, "group": int(g), "field": c, "name": label, "known": len(values),
                              "yes": int(values.eq(True).sum()), "group_n": len(f)})
            for c in qcols:
                values = f[c]
                for code, count in values.value_counts(dropna=False).items():
                    questionnaire.append({"run": run, "group": int(g), "field": c,
                                          "code": "missing" if pd.isna(code) else str(code), "n": int(count),
                                          "nonmissing_n": int(values.notna().sum()), "group_n": len(f)})
    missing = []
    eligible = a.loc[a.eligible_new]
    for c in SETS["D"]:
        missing.append({"field": c, "eligible_before_completeness": len(eligible), "missing": int(eligible[c].isna().sum()),
                        "nonfinite": int((eligible[c].notna() & ~np.isfinite(eligible[c])).sum())})
    return {"numeric_descriptions": pd.DataFrame(numeric + appended), "flag_descriptions": pd.DataFrame(flags),
            "questionnaire_descriptions": pd.DataFrame(questionnaire), "missing_data": pd.DataFrame(missing)}


def urine_summary(raw_dir: Path | str, a: pd.DataFrame, runs: dict) -> pd.DataFrame:
    """Unweighted urine albumin, creatinine and albumin-to-creatinine ratio by cluster (ALB_CR_L)."""
    u = read_table(raw_dir, "ALB_CR_L").set_index("SEQN")
    assert {"URXUMA", "URXUCR", "URDACT", "URDUMALC", "URDUCRLC"} <= set(u.columns)
    rows = []
    for run in RUNS:
        ids = runs[run]["ids"]
        lab = np.asarray(runs[run]["labels"])
        assert len(set(ids)) == len(ids) and set(ids) <= set(a.index)
        joined = u.reindex(ids)
        for g in range(4):
            dg = joined.iloc[np.flatnonzero(lab == g)]
            for col, unit in URINE_FIELDS:
                x = dg[col].dropna()
                rows.append({"run": run, "group": g, "field": col, "unit": unit, "n": len(x), "group_n": len(dg),
                             "median": float(x.median()) if len(x) else None,
                             "q25": float(x.quantile(0.25)) if len(x) else None,
                             "q75": float(x.quantile(0.75)) if len(x) else None})
    return pd.DataFrame(rows)


def _round(x, d):
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def _fmt(x, d):
    return f"{_round(x, d):.{d}f}"


def characteristics_table(tables: dict[str, pd.DataFrame], run: str = "max_C") -> pd.DataFrame:
    """Characteristics of participants by cluster in the layout of the paper's table."""
    # The paper's table was formatted from the CSV files as read back by pandas. The CSV round trip
    # reproduces that rounding exactly (it can turn 15.014999999999999 into 15.015).
    t = {name: pd.read_csv(io.StringIO(tables[name].to_csv(index=False)),
                           dtype={"code": str} if name == "questionnaire_descriptions" else None).query("run == @run")
         for name in ["numeric_descriptions", "flag_descriptions", "questionnaire_descriptions",
                      "liver_thresholds", "urine_summary"]}
    num, flg, qst = t["numeric_descriptions"], t["flag_descriptions"], t["questionnaire_descriptions"]
    thr, uri = t["liver_thresholds"], t["urine_summary"]
    sizes = num[num.field.eq("RIDAGEYR")].sort_values("group").group_n.astype(int).tolist()
    header = [f"Cluster {g + 1} {CLUSTER_NAMES[g]} (n = {sizes[g]})" for g in range(4)]
    rows = []
    for label, kind, field, dec in CHARACTERISTICS:
        cells = []
        for g in range(4):
            if kind == "section":
                cells.append("")
            elif kind in ("num", "urine"):
                s = (num if kind == "num" else uri).query("field == @field and group == @g").iloc[0]
                cells.append(f"{_fmt(s['median'], dec)} [{_fmt(s.q25, dec)}; {_fmt(s.q75, dec)}]")
            elif kind in ("flag", "men"):
                s = flg.query("field == @field and group == @g").iloc[0]
                yes = s.known - s["yes"] if kind == "men" else s["yes"]
                cells.append(f"{int(yes)}/{int(s.known)} ({_fmt(100 * yes / s.known, dec)})")
            elif kind == "race":
                s = qst[qst.field.eq("RIDRETH1") & qst.group.eq(g) & qst.code.astype(str).eq(str(field))].iloc[0]
                cells.append(f"{int(s.n)}/{int(s.nonmissing_n)} ({_fmt(100 * s.n / s.nonmissing_n, dec)})")
            elif kind == "lsm":
                s = thr.query("outcome == @field and group == @g").iloc[0]
                cells.append(f"{int(s.events)}/{int(s.n)} ({_fmt(s.percent, dec)})")
            elif kind == "ci":
                s = thr.query("outcome == @field and group == @g").iloc[0]
                cells.append(f"{_fmt(s.low, dec)}-{_fmt(s.high, dec)}")
        rows.append([label, *cells])
    return pd.DataFrame(rows, columns=["Characteristic", *header])
