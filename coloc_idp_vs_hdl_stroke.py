
import gzip
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
COLOC_TABLES = ROOT / "results" / "coloc_expanded_v2" / "tables"
WINDOW_DIR = HERE / "results" / "locus_windows"
OUT_DIR = HERE / "results"

LOCUS_ID = "HDL_C__STROKE_EXCL_SAH__chr6_34063164_35063164"


P1, P2, P12 = 1e-4, 1e-4, 1e-5
W_QUANT = 0.15**2 
W_BINARY = 0.20**2 
MIN_SHARED_SNPS = 50

COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}


def logsumexp(values) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return -np.inf
    m = np.max(arr)
    return float(m + np.log(np.sum(np.exp(arr - m))))


def logdiffexp(a: float, b: float) -> float:
    if b >= a:
        return -np.inf
    return float(a + np.log1p(-np.exp(b - a)))


def log_abf(beta, se, prior_var):
    beta = pd.to_numeric(beta, errors="coerce")
    se = pd.to_numeric(se, errors="coerce")
    z = beta / se
    r = prior_var / (se**2 + prior_var)
    return 0.5 * (np.log1p(-r) + r * z**2)


def coloc_abf(beta1, se1, w1, beta2, se2, w2) -> dict:
    lbf1 = log_abf(beta1, se1, w1)
    lbf2 = log_abf(beta2, se2, w2)
    lbf12 = lbf1 + lbf2
    l1, l2, l12 = logsumexp(lbf1), logsumexp(lbf2), logsumexp(lbf12)
    logs = [
        0.0,
        math.log(P1) + l1,
        math.log(P2) + l2,
        math.log(P1) + math.log(P2) + logdiffexp(l1 + l2, l12),
        math.log(P12) + l12,
    ]
    denom = logsumexp(logs)
    pp = {f"PP.H{i}": (math.exp(v - denom) if np.isfinite(v) else 0.0)
          for i, v in enumerate(logs)}

    pp["_snp_pp"] = np.exp(lbf12 - logsumexp(lbf12))
    return pp


def is_palindromic(a1: str, a2: str) -> bool:
    return COMPLEMENT.get(a1) == a2


def harmonise(ref: pd.DataFrame, alt: pd.DataFrame) -> pd.DataFrame:

    m = ref.merge(alt, on="rsid", suffixes=("_ref", "_alt"))
    m = m[(m.se_ref > 0) & (m.se_alt > 0)].copy()

    a1r, a2r = m.ea_ref.str.upper(), m.oa_ref.str.upper()
    a1a, a2a = m.ea_alt.str.upper(), m.oa_alt.str.upper()

    m["palindromic"] = [is_palindromic(x, y) for x, y in zip(a1r, a2r)]
    same = (a1r == a1a) & (a2r == a2a)
    flip = (a1r == a2a) & (a2r == a1a)

    m["beta_alt_aligned"] = np.where(same, m.beta_alt,
                                     np.where(flip, -m.beta_alt, np.nan))
    kept = m[(~m.palindromic) & m.beta_alt_aligned.notna()].copy()
    kept.attrs["n_merged"] = len(m)
    kept.attrs["n_palindromic"] = int(m.palindromic.sum())
    kept.attrs["n_allele_mismatch"] = int(m.beta_alt_aligned.isna().sum())
    return kept


def load_reference_traits() -> tuple[pd.DataFrame, pd.DataFrame]:
    lip = pd.read_csv(COLOC_TABLES / "expanded_lipid_locus_sumstats.csv")
    lip = lip[(lip.locus_id == LOCUS_ID)][
        ["rsid", "effect_allele_exposure", "other_allele_exposure",
         "beta_exposure", "se_exposure"]]
    lip.columns = ["rsid", "ea", "oa", "beta", "se"]

    fg = pd.read_csv(COLOC_TABLES / "expanded_finngen_locus_sumstats.csv")
    fg = fg[(fg.locus_id == LOCUS_ID)][
        ["rsid", "effect_allele_outcome", "other_allele_outcome",
         "beta_outcome", "se_outcome"]]
    fg.columns = ["rsid", "ea", "oa", "beta", "se"]
    return lip, fg


def load_idp(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d[["rsid", "a1", "a2", "beta", "se"]]
    d.columns = ["rsid", "ea", "oa", "beta", "se"]
    return d.drop_duplicates("rsid")


def run_pair(ref, w_ref, idp, label) -> dict:
    h = harmonise(ref, idp)
    n = len(h)
    if n < MIN_SHARED_SNPS:
        return {"comparison": label, "n_shared": n, "status": "shared_snps_too_few"}
    pp = coloc_abf(h.beta_ref, h.se_ref, w_ref,
                   h.beta_alt_aligned, h.se_alt, W_QUANT)
    snp_pp = pp.pop("_snp_pp")
    top = h.iloc[int(np.argmax(snp_pp))]
    out = {"comparison": label, "n_shared": n,
           "n_palindromic_dropped": h.attrs["n_palindromic"],
           **{k: round(v, 4) for k, v in pp.items()},
           "top_shared_rsid": top.rsid,
           "top_shared_snp_pp": round(float(np.max(snp_pp)), 4)}
    out["status"] = ("shared_signal_supported" if pp["PP.H4"] >= 0.80
                     else "distinct_or_uncertain")
    return out


def main() -> None:
    lipid, stroke = load_reference_traits()

    import json
    log = json.loads((ROOT / "data" / "raw" / "big40" / "sumstats"
                      / "download_log.json").read_text())

    rows = []
    for path in sorted(WINDOW_DIR.glob("*.csv.gz")):
        code = path.name.split(".")[0]
        name = log.get(code, {}).get("idp", code)
        idp = load_idp(path)
        for ref, w, tag in ((lipid, W_QUANT, "HDL_C"),
                            (stroke, W_BINARY, "STROKE_EXCL_SAH")):
            r = run_pair(ref, w, idp, f"{name} vs {tag}")
            r.update({"code": code, "idp": name, "reference_trait": tag})
            rows.append(r)

    res = pd.DataFrame(rows)
    cols = ["code", "idp", "reference_trait", "n_shared", "PP.H0", "PP.H1",
            "PP.H2", "PP.H3", "PP.H4", "top_shared_rsid", "top_shared_snp_pp",
            "n_palindromic_dropped", "status"]
    res = res[[c for c in cols if c in res.columns]]
    res = res.sort_values(["reference_trait", "PP.H4"], ascending=[True, False])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "idp_coloc_vs_hdl_stroke.csv"
    res.to_csv(out_path, index=False)

    pd.set_option("display.width", 220, "display.max_columns", 30)
    for tag in ["HDL_C", "STROKE_EXCL_SAH"]:
        sub = res[res.reference_trait == tag]
        print(f"\n=== IDP vs {tag} ===")
        print(sub[["idp", "n_shared", "PP.H3", "PP.H4",
                   "top_shared_rsid"]].to_string(index=False))




if __name__ == "__main__":
    main()
