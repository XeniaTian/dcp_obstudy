import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from analysis_config import GLGC_2013_SUMSTATS_URLS, RAW_DIR, REPORT_DIR, TABLE_DIR
from finngen_io import extract_rsids, extract_gws

COMPLEMENT = str.maketrans("ACGT", "TGCA")
GWS = 5e-8
CLUMP_BP = 1_000_000
MIN_F = 10
RNG = np.random.default_rng(20260505)

FINNGEN_FILES = {
    "ALZHEIMER_DISEASE": "finngen_R11_G6_ALZHEIMER.gz",
    "DEMENTIA": "finngen_R11_F5_DEMENTIA.gz",
    "VASCULAR_DEMENTIA": "finngen_R11_F5_VASCDEM.gz",
    "STROKE_EXCL_SAH": "finngen_R11_I9_STR.gz",
    "CEREBROVASCULAR_SEQUELAE": "finngen_R11_I9_SEQULAE.gz",
    "OTHER_CEREBROVASCULAR": "finngen_R11_I9_CEREBDOTH.gz",
    "MEMORY_LOSS": "finngen_R11_MEMLOSS.gz",
}
MVMR_TRAITS = ["HDL_C", "LDL_C", "TRIGLYCERIDES"]
REVERSE_EXPOSURES = ["ALZHEIMER_DISEASE", "STROKE_EXCL_SAH"]

OUT = TABLE_DIR / "mr_sensitivity"
OUT.mkdir(parents=True, exist_ok=True)
FG_DIR = RAW_DIR / "finngen"


# ----------------------------------------------------------------------------
# GLGC helpers
# ----------------------------------------------------------------------------
def load_glgc(trait: str) -> pd.DataFrame:
    path = RAW_DIR / "glgc_2013" / Path(GLGC_2013_SUMSTATS_URLS[trait]).name
    df = pd.read_csv(path, sep="\t", compression="gzip")
    df = df.rename(columns={"P-value": "pval"})
    parts = df["SNP_hg19"].astype(str).str.replace("chr", "", regex=False).str.split(":", expand=True)
    df["chrom"] = parts[0].astype(str)
    df["pos"] = pd.to_numeric(parts[1], errors="coerce")
    for c in ("beta", "se", "pval"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["eaf"] = pd.to_numeric(df["Freq.A1.1000G.EUR"], errors="coerce")
    df["A1"] = df["A1"].str.upper()
    df["A2"] = df["A2"].str.upper()
    return df[["rsid", "chrom", "pos", "A1", "A2", "beta", "se", "pval", "eaf", "N"]]


def prune_1mb(df: pd.DataFrame, max_n: int | None = None) -> pd.DataFrame:
    df = df.sort_values("pval").copy()
    occ: dict[str, list[float]] = {}
    keep = []
    for _, r in df.iterrows():
        c, p = str(r["chrom"]), r["pos"]
        if not np.isfinite(p):
            continue
        if all(abs(p - q) > CLUMP_BP for q in occ.get(c, [])):
            occ.setdefault(c, []).append(p)
            keep.append(r)
            if max_n and len(keep) >= max_n:
                break
    return pd.DataFrame(keep)


# ----------------------------------------------------------------------------
# Consolidated FinnGen pass (matched rsids + GWS rows for reverse instruments)
# ----------------------------------------------------------------------------
def finngen_pass(wanted_rsids: set) -> tuple[pd.DataFrame, pd.DataFrame]:
    eff_cache = OUT / "finngen_effects_for_wanted.csv"
    rev_cache = OUT / "finngen_gws_reverse_instruments.csv"
    if eff_cache.exists() and rev_cache.exists():
        return pd.read_csv(eff_cache), pd.read_csv(rev_cache)

    eff_rows, rev_rows = [], []
    for outcome, fname in FINNGEN_FILES.items():
        path = FG_DIR / fname
        for row in extract_rsids(path, wanted_rsids):
            row.pop("nearest_genes", None)
            row["outcome"] = outcome
            eff_rows.append(row)
        n_rev = 0
        if outcome in REVERSE_EXPOSURES:
            for row in extract_gws(path):
                row["exposure"] = outcome
                rev_rows.append(row)
                n_rev += 1
        print(f"[finngen] {outcome}: matched={sum(e['outcome']==outcome for e in eff_rows)} reverse_gws={n_rev}")
    eff = pd.DataFrame(eff_rows).drop_duplicates(["outcome", "rsid"])
    rev = pd.DataFrame(rev_rows)
    eff.to_csv(eff_cache, index=False)
    rev.to_csv(rev_cache, index=False)
    return eff, rev


# ----------------------------------------------------------------------------
# Harmonization + core MR
# ----------------------------------------------------------------------------
def comp(a: str) -> str:
    return a.upper().translate(COMPLEMENT)


def palindromic(a1: str, a2: str) -> bool:
    return {a1, a2} in ({"A", "T"}, {"C", "G"})


def harmonise(exp: pd.DataFrame, out: pd.DataFrame) -> pd.DataFrame:
    m = exp.merge(out, on="rsid", how="inner")
    rows = []
    for _, r in m.iterrows():
        ea, oa = r["effect_allele_exposure"], r["other_allele_exposure"]
        eo, oo = r["effect_allele_outcome"], r["other_allele_outcome"]
        b = r["beta_outcome"]
        if ea == eo and oa == oo:
            pass
        elif ea == oo and oa == eo:
            b = -b
        elif comp(ea) == eo and comp(oa) == oo:
            pass
        elif comp(ea) == oo and comp(oa) == eo:
            b = -b
        else:
            continue
        if palindromic(ea, oa):
            eaf = r["eaf_exposure"]
            if pd.isna(eaf) or 0.42 <= eaf <= 0.58:
                continue
        rr = r.copy()
        rr["beta_outcome_h"] = b
        rr["wald_ratio"] = b / r["beta_exposure"]
        rr["wald_se"] = r["se_outcome"] / abs(r["beta_exposure"])
        rows.append(rr)
    return pd.DataFrame(rows)


def norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def z_p(b: float, se: float) -> float:
    if not np.isfinite(b) or not np.isfinite(se) or se <= 0:
        return np.nan
    return 2 * (1 - norm_cdf(abs(b / se)))


def ivw_beta(df: pd.DataFrame) -> tuple[float, float]:
    w = 1 / (df["wald_se"] ** 2)
    beta = float(np.sum(w * df["wald_ratio"]) / np.sum(w))
    se = float(math.sqrt(1 / np.sum(w)))
    return beta, se


def cochran_q(df: pd.DataFrame, beta: float) -> tuple[float, float, float]:
    w = 1 / (df["wald_se"] ** 2)
    q = float(np.sum(w * (df["wald_ratio"] - beta) ** 2))
    dof = len(df) - 1
    i2 = max(0.0, (q - dof) / q) * 100 if q > 0 else 0.0
    from scipy.stats import chi2
    q_p = float(chi2.sf(q, dof)) if dof > 0 else np.nan
    return q, i2, q_p


def egger_intercept(df: pd.DataFrame) -> tuple[float, float]:
    if len(df) < 4:
        return np.nan, np.nan
    x = sm.add_constant(df["beta_exposure"])
    w = 1 / (df["se_outcome"] ** 2)
    fit = sm.WLS(df["beta_outcome_h"], x, weights=w).fit()
    return float(fit.params["const"]), float(fit.pvalues["const"])


def leave_one_out(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rsid in df["rsid"]:
        sub = df[df["rsid"] != rsid]
        if len(sub) < 2:
            continue
        b, se = ivw_beta(sub)
        rows.append({"excluded": rsid, "beta": b, "or": math.exp(b),
                     "or_lci": math.exp(b - 1.96 * se), "or_uci": math.exp(b + 1.96 * se),
                     "p_value": z_p(b, se)})
    return pd.DataFrame(rows)


def mr_presso_global(df: pd.DataFrame, n_sim: int = 1000) -> dict:
    """MR-PRESSO-style global test: observed RSS vs parametric simulation."""
    beta, _ = ivw_beta(df)
    w = 1 / (df["wald_se"] ** 2)
    rss_obs = float(np.sum(w * (df["wald_ratio"] - beta) ** 2))
    ratios = df["wald_ratio"].to_numpy()
    ses = df["wald_se"].to_numpy()
    exceed = 0
    for _ in range(n_sim):
        sim = RNG.normal(beta, ses)
        wsim = 1 / ses ** 2
        bsim = np.sum(wsim * sim) / np.sum(wsim)
        rss_sim = np.sum(wsim * (sim - bsim) ** 2)
        if rss_sim >= rss_obs:
            exceed += 1
    # per-SNP outlier: studentized residual against remaining IVW
    outliers = []
    for rsid in df["rsid"]:
        sub = df[df["rsid"] != rsid]
        if len(sub) < 2:
            continue
        b_loo, _ = ivw_beta(sub)
        row = df[df["rsid"] == rsid].iloc[0]
        resid = (row["wald_ratio"] - b_loo) / row["wald_se"]
        p_out = z_p(resid, 1.0)
        outliers.append({"rsid": rsid, "resid_z": float(resid), "p_outlier": p_out})
    out_df = pd.DataFrame(outliers)
    if not out_df.empty:
        out_df["p_outlier_bonf"] = np.minimum(out_df["p_outlier"] * len(out_df), 1.0)
    return {"rss_obs": rss_obs, "global_p": (exceed + 1) / (n_sim + 1), "outliers": out_df}


def steiger(df: pd.DataFrame, n_exp: float = 100000, n_out: float = 300000) -> pd.DataFrame:
    """Per-SNP Steiger directionality: r2_exp vs r2_out (approx via z^2/N)."""
    rows = []
    for _, r in df.iterrows():
        z_exp = r["beta_exposure"] / r["se_exposure"]
        z_out = r["beta_outcome_h"] / r["se_outcome"]
        r2_exp = z_exp ** 2 / (z_exp ** 2 + n_exp)
        r2_out = z_out ** 2 / (z_out ** 2 + n_out)
        rows.append({"rsid": r["rsid"], "r2_exposure": r2_exp, "r2_outcome": r2_out,
                     "correct_direction": bool(r2_exp > r2_out)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# MVMR
# ----------------------------------------------------------------------------
def build_mvmr_instruments(glgc: dict) -> pd.DataFrame:
    pooled = []
    for t in MVMR_TRAITS:
        g = glgc[t]
        sig = g[(g["pval"] < GWS) & g["rsid"].astype(str).str.startswith("rs")]
        pooled.append(sig[["rsid", "chrom", "pos", "pval"]])
    allsig = pd.concat(pooled).sort_values("pval").drop_duplicates("rsid")
    pruned = prune_1mb(allsig)
    return pruned[["rsid", "chrom", "pos"]]


def align_trait(glgc_t: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Align a trait's beta to the reference (first-trait) effect allele."""
    m = ref.merge(glgc_t[["rsid", "A1", "A2", "beta"]], on="rsid", how="left")
    def aligned(row):
        if pd.isna(row["A1"]):
            return np.nan
        if row["A1"] == row["ref_ea"] and row["A2"] == row["ref_oa"]:
            return row["beta"]
        if row["A1"] == row["ref_oa"] and row["A2"] == row["ref_ea"]:
            return -row["beta"]
        if comp(row["A1"]) == row["ref_ea"] and comp(row["A2"]) == row["ref_oa"]:
            return row["beta"]
        if comp(row["A1"]) == row["ref_oa"] and comp(row["A2"]) == row["ref_ea"]:
            return -row["beta"]
        return np.nan
    m["beta_aligned"] = m.apply(aligned, axis=1)
    return m["beta_aligned"].to_numpy()


def run_mvmr(glgc: dict, mvmr_inst: pd.DataFrame, eff: pd.DataFrame) -> pd.DataFrame:
    # reference allele frame from HDL (first trait)
    hdl = glgc["HDL_C"]
    ref = mvmr_inst.merge(hdl[["rsid", "A1", "A2", "se"]], on="rsid", how="left")
    ref = ref.rename(columns={"A1": "ref_ea", "A2": "ref_oa"})
    ref = ref.dropna(subset=["ref_ea", "ref_oa"])
    beta_mat = {}
    for t in MVMR_TRAITS:
        beta_mat[t] = align_trait(glgc[t], ref)
    B = pd.DataFrame(beta_mat, index=ref["rsid"].to_numpy())
    B = B.dropna()
    results = []
    for outcome in FINNGEN_FILES:
        oeff = eff[eff["outcome"] == outcome].set_index("rsid")
        common = [r for r in B.index if r in oeff.index]
        if len(common) < len(MVMR_TRAITS) + 5:
            continue
        Xrows, yrows, serows = [], [], []
        for rsid in common:
            orow = oeff.loc[rsid]
            # align outcome beta to reference EA
            ea_o, oa_o = orow["effect_allele_outcome"], orow["other_allele_outcome"]
            ref_row = ref[ref["rsid"] == rsid].iloc[0]
            ea_r, oa_r = ref_row["ref_ea"], ref_row["ref_oa"]
            b_o = orow["beta_outcome"]
            if ea_o == ea_r and oa_o == oa_r:
                pass
            elif ea_o == oa_r and oa_o == ea_r:
                b_o = -b_o
            elif comp(ea_o) == ea_r and comp(oa_o) == oa_r:
                pass
            elif comp(ea_o) == oa_r and comp(oa_o) == ea_r:
                b_o = -b_o
            else:
                continue
            Xrows.append(B.loc[rsid, MVMR_TRAITS].to_numpy(dtype=float))
            yrows.append(b_o)
            serows.append(orow["se_outcome"])
        if len(Xrows) < len(MVMR_TRAITS) + 5:
            continue
        X = np.array(Xrows)
        y = np.array(yrows)
        wse = np.array(serows)
        w = 1 / wse ** 2
        fit = sm.WLS(y, X, weights=w).fit()  # no intercept: MVMR-IVW
        # conditional F per exposure (approx): regress each exposure on the others
        cond_f = {}
        for j, t in enumerate(MVMR_TRAITS):
            others = np.delete(X, j, axis=1)
            xj = X[:, j]
            r = sm.OLS(xj, sm.add_constant(others)).fit()
            resid_var = np.sum(r.resid ** 2) / (len(xj) - others.shape[1] - 1)
            cond_f[t] = float(np.sum(xj ** 2) / resid_var / len(xj)) if resid_var > 0 else np.nan
        for j, t in enumerate(MVMR_TRAITS):
            b = float(fit.params[j])
            se = float(fit.bse[j])
            results.append({
                "outcome": outcome, "exposure": t, "n_snps": len(Xrows),
                "beta": b, "se": se, "or": math.exp(b),
                "or_lci": math.exp(b - 1.96 * se), "or_uci": math.exp(b + 1.96 * se),
                "p_value": float(fit.pvalues[j]), "conditional_f": cond_f[t],
            })
    res = pd.DataFrame(results)
    if not res.empty:
        res["fdr_p"] = multipletests(res["p_value"], method="fdr_bh")[1]
    return res


# ----------------------------------------------------------------------------
# Reverse MR
# ----------------------------------------------------------------------------
def run_reverse_mr(rev: pd.DataFrame, glgc: dict) -> pd.DataFrame:
    results = []
    for exposure in REVERSE_EXPOSURES:
        inst = rev[rev["exposure"] == exposure].copy()
        if inst.empty:
            continue
        inst["f_stat"] = (inst["beta"] / inst["se"]) ** 2
        inst = inst[inst["f_stat"] > MIN_F]
        inst = prune_1mb(inst)
        for t in MVMR_TRAITS + ["TOTAL_CHOLESTEROL"]:
            g = glgc[t] if t in glgc else load_glgc(t)
            exp = inst.rename(columns={
                "effect_allele": "effect_allele_exposure", "other_allele": "other_allele_exposure",
                "beta": "beta_exposure", "se": "se_exposure", "eaf": "eaf_exposure",
            })[["rsid", "effect_allele_exposure", "other_allele_exposure", "beta_exposure", "se_exposure", "eaf_exposure", "f_stat"]]
            out = g.rename(columns={
                "A1": "effect_allele_outcome", "A2": "other_allele_outcome",
                "beta": "beta_outcome", "se": "se_outcome", "eaf": "eaf_outcome", "pval": "p_outcome",
            })[["rsid", "effect_allele_outcome", "other_allele_outcome", "beta_outcome", "se_outcome", "eaf_outcome"]]
            h = harmonise(exp, out)
            if len(h) < 3:
                continue
            b, se = ivw_beta(h)
            results.append({
                "exposure": exposure, "outcome_lipid": t, "n_snps": len(h),
                "beta": b, "se": se, "or": math.exp(b),
                "or_lci": math.exp(b - 1.96 * se), "or_uci": math.exp(b + 1.96 * se),
                "p_value": z_p(b, se), "mean_f_stat": float(h["f_stat"].mean()),
            })
    res = pd.DataFrame(results)
    if not res.empty:
        res["fdr_p"] = multipletests(res["p_value"], method="fdr_bh")[1]
    return res


# ----------------------------------------------------------------------------
def main() -> None:
    print("loading GLGC ...")
    glgc = {t: load_glgc(t) for t in MVMR_TRAITS + ["TOTAL_CHOLESTEROL"]}

    # univariable instruments (reuse table9 rsids, refresh full fields from GLGC)
    inst_tab = pd.read_csv(TABLE_DIR / "table9_glgc2013_lipid_instruments.csv")
    inst_tab["effect_allele_exposure"] = inst_tab["effect_allele_exposure"].str.upper()
    inst_tab["other_allele_exposure"] = inst_tab["other_allele_exposure"].str.upper()
    uni_rsids = set(inst_tab["rsid"])

    mvmr_inst = build_mvmr_instruments(glgc)
    mvmr_inst.to_csv(OUT / "mvmr_instruments.csv", index=False)
    print(f"MVMR union instruments: {len(mvmr_inst)}")

    try:
        dt_inst = pd.read_csv(TABLE_DIR / "drug_target_mr" / "drug_target_cis_instruments.csv")
        dt_rsids = set(dt_inst["rsid"])
    except FileNotFoundError:
        dt_rsids = set()

    wanted = uni_rsids | set(mvmr_inst["rsid"]) | dt_rsids
    print(f"wanted rsids for FinnGen pass: {len(wanted)}")
    eff, rev = finngen_pass(wanted)

    # ---- univariable sensitivity suite ----
    inst_full = inst_tab.rename(columns={})  # already has *_exposure columns
    sens_rows, loo_all, presso_all, steiger_all = [], [], [], []
    for trait, sub_inst in inst_full.groupby("trait"):
        exp = sub_inst[["rsid", "effect_allele_exposure", "other_allele_exposure",
                        "beta_exposure", "se_exposure", "eaf_exposure", "f_stat"]]
        for outcome in FINNGEN_FILES:
            oeff = eff[eff["outcome"] == outcome]
            h = harmonise(exp, oeff)
            if len(h) < 4:
                continue
            beta, se = ivw_beta(h)
            q, i2, q_p = cochran_q(h, beta)
            eg_b, eg_p = egger_intercept(h)
            presso = mr_presso_global(h)
            st = steiger(h)
            st["trait"] = trait
            st["outcome"] = outcome
            steiger_all.append(st)
            loo = leave_one_out(h)
            loo["trait"] = trait
            loo["outcome"] = outcome
            loo_all.append(loo)
            if not presso["outliers"].empty:
                po = presso["outliers"].copy()
                po["trait"] = trait
                po["outcome"] = outcome
                presso_all.append(po)
            sens_rows.append({
                "exposure": trait, "outcome": outcome, "n_snps": len(h),
                "ivw_or": math.exp(beta), "ivw_p": z_p(beta, se),
                "cochran_q": q, "q_df": len(h) - 1, "q_p": q_p, "i2": i2,
                "egger_intercept": eg_b, "egger_intercept_p": eg_p,
                "presso_global_p": presso["global_p"],
                "n_presso_outliers": int((presso["outliers"]["p_outlier_bonf"] < 0.05).sum()) if not presso["outliers"].empty else 0,
                "n_steiger_correct": int(st["correct_direction"].sum()),
                "steiger_frac_correct": float(st["correct_direction"].mean()),
            })
    pd.DataFrame(sens_rows).to_csv(OUT / "univariable_sensitivity_summary.csv", index=False)
    if loo_all:
        pd.concat(loo_all).to_csv(OUT / "leave_one_out.csv", index=False)
    if presso_all:
        pd.concat(presso_all).to_csv(OUT / "presso_outliers.csv", index=False)
    if steiger_all:
        pd.concat(steiger_all).to_csv(OUT / "steiger_directionality.csv", index=False)

    # ---- MVMR ----
    mvmr = run_mvmr(glgc, mvmr_inst, eff)
    mvmr.to_csv(OUT / "mvmr_results.csv", index=False)

    # ---- reverse MR ----
    reverse = run_reverse_mr(rev, glgc)
    reverse.to_csv(OUT / "reverse_mr_results.csv", index=False)

    summary = {
        "n_mvmr_instruments": int(len(mvmr_inst)),
        "mvmr_significant": mvmr[mvmr["fdr_p"] < 0.05][["outcome", "exposure", "or", "p_value", "fdr_p"]].to_dict("records") if not mvmr.empty else [],
        "reverse_mr": reverse.to_dict("records") if not reverse.empty else [],
        "sensitivity_pairs": len(sens_rows),
    }
    (REPORT_DIR / "mvmr_sensitivity_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
