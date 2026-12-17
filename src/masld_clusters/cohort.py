"""Build the participant-level analysis frame and the study cohorts from raw NHANES files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

CORE = ["LUXCAPM", "HOMA_IR", "LBXGH", "LBXTLG", "LBDHDD", "WHtR"]
SETS = {
    "A": CORE,
    "B": CORE + ["eGFR"],
    "C": CORE + ["LBXHSCRP"],
    "D": CORE + ["eGFR", "LBXHSCRP"],
}

# Tables and columns of the original project's merged datasets.
FULL_TABLES = ["DEMO_L", "BMX_L", "LUX_L", "HDL_L", "TRIGLY_L", "TCHOL_L", "GHB_L", "GLU_L",
               "BIOPRO_L", "CBC_L", "INS_L", "FERTIN_L", "BPXO_L"]
FULL_COLUMNS = ["SEQN", "RIAGENDR", "RIDAGEYR", "BMXWAIST", "BMXHT", "BMXBMI", "LUXCAPM", "LBDHDD",
                "LBXTLG", "LBXTC", "LBXGH", "LBDGLUSI", "LBDSALSI", "LBDSTPSI", "LBDSTBSI", "LBXSASSI",
                "LBXSATSI", "LBDSUASI", "LBXPLTSI", "LBXIN", "LUXSMED", "LBXSCR", "LBDLYMNO", "LBXFER",
                "BPXOSY1", "BPXODI1", "BPXOSY2", "BPXODI2", "BPXOSY3", "BPXODI3"]
FILTER_TABLES = ["DEMO_L", "LUX_L", "HEPBD_L", "HEPC_L", "ALQ_L", "BMX_L", "TRIGLY_L", "HDL_L",
                 "GHB_L", "GLU_L", "DIQ_L", "BPQ_L", "BPXO_L"]
BIOPRO_EXTRA = ["SEQN", "LBXSAPSI", "LBXSGTSI", "LBXSCK", "LBXSLDSI", "LBXSIR"]
FEATURES15 = ["WHtR", "BMXBMI", "LUXCAPM", "LBDHDD", "LBXTLG", "TG_HDL_ratio", "LBXGH", "LBXSASSI",
              "LBXSATSI", "AST_ALT_ratio", "LBDSUASI", "LBXPLTSI", "HOMA_IR", "LUXSMED", "LBXSCR"]

ALQ121_DAYS = {0: 0, 1: 365, 2: 350, 3: 182, 4: 104, 5: 52, 6: 30, 7: 12, 8: 9, 9: 5, 10: 2,
               77: None, 99: None}
GRAMS_PER_DRINK = 14
HEAVY_ALCOHOL = {"male": 30, "female": 20}

FLOW_LABELS = {
    "start": "Initial eligible population",
    "historical": "Excluded historical 11 participants",
    "insulin_yes": "Excluded confirmed insulin therapy",
    "insulin_unknown": "Excluded unknown insulin status",
    "fasting": "Effective blood fasting 8 to <24 h confirmed",
}


def read_table(raw_dir: Path | str, table: str) -> pd.DataFrame:
    frame, _ = pyreadstat.read_xport(Path(raw_dir) / f"{table}.xpt", encoding="WINDOWS-1252")
    assert frame.SEQN.is_unique, table
    return frame


def _join(frames: dict[str, pd.DataFrame], key: str = "SEQN") -> pd.DataFrame:
    """Outer join on SEQN; columns present in several tables get a table-name prefix."""
    owners: dict[str, list[str]] = {}
    for name, frame in frames.items():
        for col in frame.columns:
            if col != key:
                owners.setdefault(col, []).append(name)
    conflicts = {c for c, o in owners.items() if len(o) > 1}
    renamed = {name: frame.rename(columns={c: f"{name}_{c}" for c in frame.columns if c in conflicts})
               for name, frame in frames.items()}
    merged = None
    for frame in renamed.values():
        merged = frame if merged is None else merged.merge(frame, on=key, how="outer")
    return merged


def _alcohol(d: pd.DataFrame) -> pd.DataFrame:
    unknown = set(d.ALQ121.dropna().unique()) - set(ALQ121_DAYS)
    if unknown:
        raise ValueError(f"unexpected ALQ121 codes {sorted(unknown)}")
    d["ALQ121_days"] = d.ALQ121.map(ALQ121_DAYS).astype("Int64")
    alq130 = d.ALQ130.where(~d.ALQ130.isin([777, 999]))
    drinks = d.ALQ121_days * alq130
    d["drinks_per_year"] = drinks.mask(d.ALQ121_days == 0, 0)
    d["grams_per_day"] = d.drinks_per_year * GRAMS_PER_DRINK / 365
    return d


def _in_project(d: pd.DataFrame) -> pd.Series:
    """Original project selection: exclusion criteria, then at least one metabolic criterion."""
    male = d.RIAGENDR == 1
    heavy = (male & (d.grams_per_day > HEAVY_ALCOHOL["male"])) | (~male & (d.grams_per_day > HEAVY_ALCOHOL["female"]))
    excluded = ((d.LBDHBG == 1) | (d.LBDHCI == 1) | (d.RIDEXPRG == 1) | heavy.fillna(False)
                | d.grams_per_day.isna() | d.LUXCAPM.isna())
    included = ((d.BMXBMI >= 25)
                | (male & (d.BMXWAIST >= 94)) | (~male & (d.BMXWAIST >= 80))
                | (d.LBXTLG >= 150) | (d.LBXGH >= 5.7)
                | (male & (d.LBDHDD <= 39)) | (~male & (d.LBDHDD <= 50))
                | (d.LBDGLUSI >= 5.6) | (d.DIQ070 == 1) | (d.BPQ101D == 1) | (d.BPQ150 == 1)
                | (d.BPXOSY1 >= 130) | (d.BPXOSY2 >= 130) | (d.BPXOSY3 >= 130)
                | (d.BPXODI1 >= 85) | (d.BPXODI2 >= 85) | (d.BPXODI3 >= 85))
    return (~excluded.astype(bool)) & included.astype(bool)


def _trior(*values: pd.Series) -> pd.Series:
    """Three-valued OR: any positive gives True; False only when every input is observed and negative."""
    f = pd.concat([v.astype("boolean") for v in values], axis=1)
    result = pd.Series(pd.NA, index=f.index, dtype="boolean")
    result.loc[(f == True).any(axis=1)] = True  # noqa: E712
    result.loc[f.notna().all(axis=1) & ~f.fillna(False).any(axis=1)] = False
    return result


def _observed(s: pd.Series, positive: pd.Series) -> pd.Series:
    result = positive.astype("boolean")
    result.loc[s.isna()] = pd.NA
    return result


def _medication(s: pd.Series, skip_negative=None, no_rx=None) -> pd.Series:
    result = pd.Series(pd.NA, index=s.index, dtype="boolean")
    result.loc[s == 1] = True
    result.loc[s == 2] = False
    if skip_negative is not None:
        result.loc[s.isna() & skip_negative.fillna(False)] = False
    if no_rx is not None:
        result.loc[s.isna() & no_rx.fillna(False)] = False
    return result


def _effective_fasting(d: pd.DataFrame) -> pd.Series:
    """Hours since last food or drink, shortened by any later coffee, alcohol, gum, antacid or supplement."""
    effective = d.PHAFSTHR + d.PHAFSTMN / 60
    for question, hour, minute in [("PHQ020", "PHACOFHR", "PHACOFMN"), ("PHQ030", "PHAALCHR", "PHAALCMN"),
                                   ("PHQ040", "PHAGUMHR", "PHAGUMMN"), ("PHQ050", "PHAANTHR", "PHAANTMN"),
                                   ("PHQ060", "PHASUPHR", "PHASUPMN")]:
        yes = d[question].eq(1)
        duration = d[hour] + d[minute] / 60
        effective.loc[yes & duration.isna()] = np.nan
        use = yes & duration.notna() & effective.notna()
        effective.loc[use] = np.minimum(effective.loc[use], duration.loc[use])
        effective.loc[~d[question].isin([1, 2])] = np.nan
    return effective


def _annotate(d: pd.DataFrame) -> pd.DataFrame:
    male = d.RIAGENDR == 1
    d["HOMA_IR"] = d.LBXIN * d.LBDGLUSI / 22.5
    d["WHtR"] = d.BMXWAIST / d.BMXHT
    d["TG_HDL_ratio"] = d.LBXTLG / d.LBDHDD
    d["AST_ALT_ratio"] = d.LBXSASSI / d.LBXSATSI
    d["in_project"] = _in_project(d)
    d["complete15"] = d[FEATURES15].notna().all(axis=1)
    d["adult"] = d.RIDAGEYR >= 18
    d["quality_lux"] = (d.LUAXSTAT == 1) & (d.LUANMVGP >= 10) & (d.LUXSIQRM < 30)
    d["viral_negative"] = d.LBDHBG.eq(2) & d.LBDHCI.isin([2, 3])
    d["viral_any_positive"] = d.LBDHBG.eq(1) | d.LBDHCI.isin([1, 4])
    d["blood_fasting_hours"] = d.PHAFSTHR + d.PHAFSTMN / 60
    d["blood_fasting_effective_hours"] = _effective_fasting(d)
    d["homa_fasting_supported"] = d.blood_fasting_effective_hours.between(8, 24, inclusive="left")
    sbp, dbp = ["BPXOSY1", "BPXOSY2", "BPXOSY3"], ["BPXODI1", "BPXODI2", "BPXODI3"]
    d["bp_readings"] = d[sbp].notna().sum(axis=1)
    d["sbp_mean"] = d[sbp].mean(axis=1)
    d["dbp_mean"] = d[dbp].mean(axis=1)
    d.loc[d.bp_readings < 2, ["sbp_mean", "dbp_mean"]] = np.nan
    no_rx = d.RXQ033.eq(2)
    d["insulin_treatment"] = _medication(d.DIQ050, d.DIQ010.isin([2, 3]), no_rx)
    d["oral_diabetes_treatment"] = _medication(d.DIQ070, d.DIQ010.eq(2) & d.DIQ160.eq(2), no_rx)
    d["bp_treatment"] = _medication(d.BPQ150, d.BPQ020.eq(2), no_rx)
    d["lipid_treatment"] = _medication(d.BPQ101D, no_rx=no_rx)
    known_dm = _observed(d.DIQ010, d.DIQ010.eq(1))
    fasting_glucose = d.LBXGLU.where(d.homa_fasting_supported)
    d["glycaemia_risk"] = _trior(_observed(d.LBXGH, d.LBXGH >= 5.7),
                                 _observed(fasting_glucose, fasting_glucose >= 100),
                                 known_dm, d.insulin_treatment, d.oral_diabetes_treatment)
    d["adiposity_risk"] = _trior(_observed(d.BMXBMI, d.BMXBMI >= 25),
                                 _observed(d.BMXWAIST, d.BMXWAIST >= np.where(male, 94, 80)))
    d["triglycerides_risk"] = _trior(_observed(d.LBXTLG, d.LBXTLG >= 150), d.lipid_treatment)
    d["hdl_risk"] = _trior(_observed(d.LBDHDD, d.LBDHDD <= np.where(male, 39, 50)), d.lipid_treatment)
    d["bp_risk"] = _trior(_observed(d.sbp_mean, d.sbp_mean >= 130), _observed(d.dbp_mean, d.dbp_mean >= 85),
                          d.bp_treatment)
    domains = ["adiposity_risk", "glycaemia_risk", "triglycerides_risk", "hdl_risk", "bp_risk"]
    d["risk_domains_observed"] = d[domains].notna().sum(axis=1)
    d["risk_domains_min"] = d[domains].fillna(False).sum(axis=1).astype(int)
    d["risk_domains_max"] = d.risk_domains_min + 5 - d.risk_domains_observed
    d["risk_domains_complete"] = d.risk_domains_observed.eq(5)
    asian = d.RIDRETH3.eq(6)
    adjusted = _trior(_observed(d.BMXBMI, d.BMXBMI >= np.where(asian, 23, 25)),
                      _observed(d.BMXWAIST, d.BMXWAIST >= np.where(male, np.where(asian, 90, 94), 80)))
    d["risk_domains_min_asian_adjusted"] = (d.risk_domains_min - d.adiposity_risk.fillna(False).astype(int)
                                            + adjusted.fillna(False).astype(int))
    normals = ((d.LBXGH < 5.7) & (d.LBXGLU < 100) & (d.LBXTC < 200) & (d.LBXTLG < 150)
               & (d.LBDHDD > np.where(male, 39, 50)) & (d.sbp_mean < 130) & (d.dbp_mean < 85))
    treatments = ["insulin_treatment", "oral_diabetes_treatment", "bp_treatment", "lipid_treatment"]
    treatment_known = d[treatments].notna().all(axis=1)
    no_treatment = ~d[treatments].fillna(True).any(axis=1)
    required = ["LBXGH", "LBXGLU", "LBXTC", "LBXTLG", "LBDHDD", "sbp_mean", "dbp_mean", "DIQ010"]
    d["strict_metabolic_profile_observed"] = d[required].notna().all(axis=1) & treatment_known & d.homa_fasting_supported
    d["strict_metabolic_preserved"] = normals & d.DIQ010.eq(2) & no_treatment & d.strict_metabolic_profile_observed
    d["fib4"] = d.RIDAGEYR * d.LBXSASSI / (d.LBXPLTSI * np.sqrt(d.LBXSATSI))
    d["fib4_low_cutoff"] = np.where(d.RIDAGEYR >= 65, 2.0, 1.3)
    d["fib4_interpretable_age"] = d.RIDAGEYR >= 35
    d["fib4_not_low"] = d.fib4.ge(d.fib4_low_cutoff) & d.fib4_interpretable_age
    d["alt_elevated_guideline"] = d.LBXSATSI > np.where(male, 33, 25)
    d["project_alcohol_acceptable"] = d.grams_per_day.notna() & (d.grams_per_day <= np.where(male, 30, 20))
    d["clinical_eligible"] = (d.adult & d.quality_lux & d.viral_negative & d.project_alcohol_acceptable
                              & d.RIDEXPRG.ne(1))
    d["clinical_cc"] = d.clinical_eligible & d.complete15
    return d


def build_participant_frame(raw_dir: Path | str) -> pd.DataFrame:
    """Merge raw tables and add the derived clinical fields (one row per NHANES participant)."""
    tables = {t: read_table(raw_dir, t) for t in dict.fromkeys(FULL_TABLES + FILTER_TABLES)}
    full = _join({t: tables[t] for t in FULL_TABLES}).loc[:, FULL_COLUMNS]
    filtering = _alcohol(_join({t: tables[t] for t in FILTER_TABLES}))
    extras = [c for c in filtering if c not in full or c == "SEQN"]
    d = full.merge(filtering[extras], on="SEQN", how="left", validate="one_to_one")
    bio = read_table(raw_dir, "BIOPRO_L")[BIOPRO_EXTRA]
    d = d.merge(bio, on="SEQN", how="left", validate="one_to_one")
    for table in ["FASTQX_L", "RXQ_RX_L"]:
        d = d.merge(read_table(raw_dir, table), on="SEQN", how="left", validate="one_to_one")
    return _annotate(d).set_index("SEQN")


def build_cohort(raw_dir: Path | str, exclusions_csv: Path | str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return the annotated participant frame, the cohort flow table and an aggregate data audit."""
    a = build_participant_frame(raw_dir)
    assert a.index.is_unique
    excluded = set(pd.read_csv(exclusions_csv).SEQN)
    assert len(excluded) == 11

    # Insulin: explicit answer, or the documented skip after a "no"/"borderline" diabetes answer.
    ins = pd.Series(pd.NA, index=a.index, dtype="boolean")
    ins[a.DIQ050.eq(1)] = True
    ins[a.DIQ050.eq(2)] = False
    ins[a.DIQ050.isna() & a.DIQ010.isin([2, 3])] = False
    a["insulin_verified"] = ins
    insulin_audit = pd.crosstab([a.DIQ010.fillna(-1), a.DIQ050.fillna(-1)],
                                [ins.astype(str), a.insulin_treatment.astype(str)], dropna=False)

    effective = a.PHAFSTHR + a.PHAFSTMN / 60
    for q, h, m in [("PHQ020", "PHACOFHR", "PHACOFMN"), ("PHQ030", "PHAALCHR", "PHAALCMN"),
                    ("PHQ040", "PHAGUMHR", "PHAGUMMN"), ("PHQ050", "PHAANTHR", "PHAANTMN"),
                    ("PHQ060", "PHASUPHR", "PHASUPMN")]:
        duration = a[h] + a[m] / 60
        effective = effective.mask(a[q].eq(1) & duration.isna())
        use = a[q].eq(1) & duration.notna() & effective.notna()
        effective.loc[use] = np.minimum(effective.loc[use], duration.loc[use])
        effective = effective.mask(~a[q].isin([1, 2]))
    assert np.allclose(effective, a.blood_fasting_effective_hours, equal_nan=True)
    fast = effective.ge(8) & effective.lt(24)
    assert fast.eq(a.homa_fasting_supported).all()

    clinical = (a.RIDAGEYR.ge(18) & a.LUAXSTAT.eq(1) & a.LUANMVGP.ge(10) & a.LUXSIQRM.lt(30) & a.LBDHBG.eq(2)
                & a.LBDHCI.isin([2, 3]) & a.grams_per_day.notna()
                & a.grams_per_day.le(np.where(a.RIAGENDR.eq(1), 30, 20)) & a.RIDEXPRG.ne(1))
    assert clinical.eq(a.clinical_eligible).all()
    factor = (a.BMXBMI.ge(25) | a.BMXWAIST.ge(np.where(a.RIAGENDR.eq(1), 94, 80)) | a.LBXGH.ge(5.7)
              | a.LBDGLUSI.ge(5.6) | a.DIQ070.eq(1) | a.LBXTLG.ge(150)
              | a.LBDHDD.le(np.where(a.RIAGENDR.eq(1), 39, 50)) | a.BPQ101D.eq(1) | a.BPQ150.eq(1)
              | a[["BPXOSY1", "BPXOSY2", "BPXOSY3"]].ge(130).any(axis=1)
              | a[["BPXODI1", "BPXODI2", "BPXODI3"]].ge(85).any(axis=1))

    a["known_alcohol"] = a.ALQ111.eq(2) | a.ALQ121.eq(0) | (a.ALQ121.isin(range(1, 11)) & a.ALQ130.between(1, 15))
    female = a.RIAGENDR.eq(2)
    kappa = np.where(female, 0.7, 0.9)
    alpha = np.where(female, -0.241, -0.302)
    a["eGFR"] = (142 * np.minimum(a.LBXSCR / kappa, 1) ** alpha * np.maximum(a.LBXSCR / kappa, 1) ** (-1.2)
                 * 0.9938 ** a.RIDAGEYR * np.where(female, 1.012, 1))
    a["eGFR"] = a.eGFR.where(a.RIDAGEYR.ge(18) & a.LBXSCR.gt(0) & a.RIAGENDR.isin([1, 2]))

    crp = read_table(raw_dir, "HSCRP_L")
    assert crp.SEQN.notna().all()
    assert set(crp.columns) == {"SEQN", "WTPH2YR", "LBXHSCRP", "LBDHRPLC"}
    assert crp.LBDHRPLC.dropna().isin([0, 1]).all()
    a = a.join(crp.set_index("SEQN").rename(columns={"WTPH2YR": "HSCRP_WTPH2YR"}), validate="one_to_one")

    mask = (a.in_project & clinical & a.LUXCAPM.ge(249) & factor).fillna(False)
    flow = [{"step": FLOW_LABELS["start"], "n": int(mask.sum()), "excluded": 0}]

    def step(label, condition):
        nonlocal mask
        before = int(mask.sum())
        mask = mask & condition.fillna(False)
        flow.append({"step": label, "n": int(mask.sum()), "excluded": before - int(mask.sum())})

    step(FLOW_LABELS["historical"], pd.Series(~a.index.isin(excluded), index=a.index))
    base_mask = mask.copy()
    step(FLOW_LABELS["insulin_yes"], ~ins.fillna(False))
    step(FLOW_LABELS["insulin_unknown"], ins.notna())
    step(FLOW_LABELS["fasting"], fast)
    a["eligible_new"] = mask
    for name, cols in SETS.items():
        complete = a[cols].notna().all(axis=1) & np.isfinite(a[cols]).all(axis=1)
        a[f"eligible_{name}"] = mask & complete
        flow.append({"step": f"Complete features {name}", "n": int((mask & complete).sum()),
                     "excluded": int((mask & ~complete).sum())})

    a["fib4_current"] = a.RIDAGEYR * a.LBXSASSI / (a.LBXPLTSI * np.sqrt(a.LBXSATSI))
    a["fib4_age_notlow"] = (a.fib4_current.ge(np.where(a.RIDAGEYR > 65, 2.0, 1.3)).astype("boolean")
                            .where(a.RIDAGEYR.ge(35) & a.fib4_current.notna()))
    for cut in [8, 12, 15]:
        a[f"lsm_ge{cut}"] = a.LUXSMED.ge(cut).astype("boolean").where(a.LUXSMED.notna())
    a["female"] = a.RIAGENDR.eq(2).astype("boolean").where(a.RIAGENDR.isin([1, 2]))
    a["diabetes_reported"] = a.DIQ010.eq(1).astype("boolean").where(a.DIQ010.isin([1, 2, 3]))
    a["hypertension_reported"] = a.BPQ020.eq(1).astype("boolean").where(a.BPQ020.isin([1, 2]))
    a["alt_high"] = a.LBXSATSI.gt(np.where(a.RIAGENDR == 1, 33, 25)).astype("boolean").where(a.LBXSATSI.notna())
    a["platelets_low"] = a.LBXPLTSI.lt(150).astype("boolean").where(a.LBXPLTSI.notna())
    a["albumin_low"] = a.LBDSALSI.lt(35).astype("boolean").where(a.LBDSALSI.notna())
    a["hscrp_gt10"] = a.LBXHSCRP.gt(10).astype("boolean").where(a.LBXHSCRP.notna())

    new = a[a.eligible_A]
    audit = {
        "source_rows": len(a),
        "unique_ids": bool(a.index.is_unique),
        "excluded11": len(excluded),
        "insulin_unknown_all": int(ins.isna().sum()),
        "insulin_derivation_disagreement_all": int((ins.astype(str) != a.insulin_treatment.astype(str)).sum()),
        "insulin_derivation_disagreement_eligible": int(((ins.astype(str) != a.insulin_treatment.astype(str)) & base_mask).sum()),
        "base_insulin_yes": int((base_mask & ins.eq(True)).sum()),
        "base_insulin_unknown": int((base_mask & ins.isna()).sum()),
        "fast_unknown_after_insulin": int((base_mask & ins.eq(False) & effective.isna()).sum()),
        "fast_short_after_insulin": int((base_mask & ins.eq(False) & effective.lt(8)).sum()),
        "fast_long_after_insulin": int((base_mask & ins.eq(False) & effective.ge(24)).sum()),
        "crp_rows": len(crp),
        "crp_below_lod": int(crp.LBDHRPLC.eq(1).sum()),
        "crp_below_lod_values": crp.loc[crp.LBDHRPLC.eq(1), "LBXHSCRP"].unique().tolist(),
        "unknown_alcohol_A": int((~new.known_alcohol).sum()),
        "zero_fasting_weight_A": int(new.GLU_L_WTSAF2YR.eq(0).sum()),
        "new_n": {k: int(a[f"eligible_{k}"].sum()) for k in SETS},
        "ferritin_outside_women18_49_A": int((new.LBXFER.notna() & ~(new.RIAGENDR.eq(2) & new.RIDAGEYR.between(18, 49))).sum()),
        "age_topcoded80_A": int(new.RIDAGEYR.eq(80).sum()),
    }
    distribution = []
    for c in CORE + ["eGFR", "LBXHSCRP", "LBXSCR", "LBXIN", "LBDGLUSI"]:
        v = a.loc[mask, c].dropna().astype(float)
        distribution.append({"field": c, "observed": len(v), "missing": int(mask.sum()) - len(v), "min": v.min(),
                             "p01": v.quantile(0.01), "q25": v.quantile(0.25), "median": v.median(),
                             "q75": v.quantile(0.75), "p99": v.quantile(0.99), "max": v.max(),
                             "raw_skew": v.skew(), "log1p_skew": np.log1p(v).skew(), "nonpositive": int(v.le(0).sum())})
    extras = {"insulin_code_audit": insulin_audit, "feature_distributions": pd.DataFrame(distribution)}
    return a, pd.DataFrame(flow), {"audit": audit, **extras}
