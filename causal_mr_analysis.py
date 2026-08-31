import gzip
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from analysis_config import (
    FINNGEN_R11_OUTCOME_URLS,
    GLGC_2013_SUMSTATS_URLS,
    FIGURE_DIR,
    PALETTE,
    RAW_DIR,
    REPORT_DIR,
    TABLE_DIR,
)
from nature_style import NATURE, forest_plot, save_figure


sns.set_theme(style="white", context="paper")

P_THRESHOLD = 5e-8
CLUMP_WINDOW_BP = 1_000_000
MAX_VARIANTS_PER_TRAIT = 120
COMPLEMENT = str.maketrans("ACGT", "TGCA")


def download_file(url: str, out_path: Path, timeout: int = 240) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 0:
        return
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"}) as response:
        response.raise_for_status()
        with tmp_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    tmp_path.replace(out_path)
    time.sleep(0.2)


def parse_chr_pos(snp_hg19: pd.Series) -> tuple:
    parts = snp_hg19.astype(str).str.replace("chr", "", regex=False).str.split(":", expand=True)
    chrom = parts[0].astype(str)
    pos = pd.to_numeric(parts[1], errors="coerce")
    return chrom, pos


def locus_prune(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("pval").copy()
    selected = []
    occupied = {}
    for _, row in df.iterrows():
        chrom = str(row["chrom"])
        pos = row["pos"]
        if not np.isfinite(pos):
            continue
        keep = True
        for selected_pos in occupied.get(chrom, []):
            if abs(pos - selected_pos) <= CLUMP_WINDOW_BP:
                keep = False
                break
        if keep:
            selected.append(row)
            occupied.setdefault(chrom, []).append(pos)
        if len(selected) >= MAX_VARIANTS_PER_TRAIT:
            break
    if not selected:
        return pd.DataFrame(columns=df.columns)
    return pd.DataFrame(selected)


def extract_lipid_instruments() -> pd.DataFrame:
    records = []
    for trait, url in GLGC_2013_SUMSTATS_URLS.items():
        out_path = RAW_DIR / "glgc_2013" / Path(url).name
        download_file(url, out_path)
        hits = []
        for chunk in pd.read_csv(out_path, sep="\t", compression="gzip", chunksize=500_000):
            chunk = chunk.rename(columns={"P-value": "pval"})
            chunk["pval"] = pd.to_numeric(chunk["pval"], errors="coerce")
            sub = chunk[(chunk["pval"] < P_THRESHOLD) & chunk["rsid"].astype(str).str.startswith("rs")].copy()
            if not sub.empty:
                sub["chrom"], sub["pos"] = parse_chr_pos(sub["SNP_hg19"])
                hits.append(sub)
        if not hits:
            continue
        trait_hits = pd.concat(hits, ignore_index=True)
        trait_hits["trait"] = trait
        trait_hits["beta_exposure"] = pd.to_numeric(trait_hits["beta"], errors="coerce")
        trait_hits["se_exposure"] = pd.to_numeric(trait_hits["se"], errors="coerce")
        trait_hits["eaf_exposure"] = pd.to_numeric(trait_hits["Freq.A1.1000G.EUR"], errors="coerce")
        trait_hits["f_stat"] = (trait_hits["beta_exposure"] / trait_hits["se_exposure"]) ** 2
        trait_hits = trait_hits.dropna(subset=["beta_exposure", "se_exposure", "chrom", "pos", "f_stat"])
        trait_hits = trait_hits[trait_hits["f_stat"] > 10].copy()
        selected = locus_prune(trait_hits)
        records.append(selected)
    if not records:
        return pd.DataFrame()
    instruments = pd.concat(records, ignore_index=True)
    instruments = instruments[
        [
            "trait",
            "rsid",
            "chrom",
            "pos",
            "A1",
            "A2",
            "beta_exposure",
            "se_exposure",
            "pval",
            "eaf_exposure",
            "f_stat",
        ]
    ].rename(columns={"A1": "effect_allele_exposure", "A2": "other_allele_exposure", "pval": "p_exposure"})
    return instruments


def extract_finngen_outcomes(rsids: set) -> pd.DataFrame:
    records = []
    for outcome, url in FINNGEN_R11_OUTCOME_URLS.items():
        with requests.get(url, stream=True, timeout=240, headers={"User-Agent": "Mozilla/5.0"}) as response:
            response.raise_for_status()
            with gzip.GzipFile(fileobj=response.raw) as gz:
                header = gz.readline().decode("utf-8").strip().split("\t")
                idx = {name: i for i, name in enumerate(header)}
                for raw_line in gz:
                    line = raw_line.decode("utf-8").rstrip("\n")
                    values = line.split("\t")
                    variant_rsids = values[idx["rsids"]].split(",")
                    overlap = [rsid for rsid in variant_rsids if rsid in rsids]
                    if not overlap:
                        continue
                    for rsid in overlap:
                        records.append(
                            {
                                "outcome": outcome,
                                "rsid": rsid,
                                "chrom_outcome": values[idx["#chrom"]],
                                "pos_outcome": values[idx["pos"]],
                                "effect_allele_outcome": values[idx["alt"]].upper(),
                                "other_allele_outcome": values[idx["ref"]].upper(),
                                "beta_outcome": float(values[idx["beta"]]),
                                "se_outcome": float(values[idx["sebeta"]]),
                                "p_outcome": float(values[idx["pval"]]),
                                "eaf_outcome": float(values[idx["af_alt"]]),
                                "nearest_genes": values[idx["nearest_genes"]],
                            }
                        )
    return pd.DataFrame(records).drop_duplicates(["outcome", "rsid"])


def complement_allele(allele: str) -> str:
    return allele.upper().translate(COMPLEMENT)


def is_palindromic(a1: str, a2: str) -> bool:
    pair = {a1.upper(), a2.upper()}
    return pair == {"A", "T"} or pair == {"C", "G"}


def harmonise(exposure: pd.DataFrame, outcome: pd.DataFrame) -> pd.DataFrame:
    merged = exposure.merge(outcome, on="rsid", how="inner")
    rows = []
    for _, row in merged.iterrows():
        ea_exp = str(row["effect_allele_exposure"]).upper()
        oa_exp = str(row["other_allele_exposure"]).upper()
        ea_out = str(row["effect_allele_outcome"]).upper()
        oa_out = str(row["other_allele_outcome"]).upper()
        beta_out = row["beta_outcome"]
        action = None
        if ea_exp == ea_out and oa_exp == oa_out:
            action = "aligned"
        elif ea_exp == oa_out and oa_exp == ea_out:
            beta_out = -beta_out
            action = "flipped"
        else:
            ea_exp_c = complement_allele(ea_exp)
            oa_exp_c = complement_allele(oa_exp)
            if ea_exp_c == ea_out and oa_exp_c == oa_out:
                action = "strand_aligned"
            elif ea_exp_c == oa_out and oa_exp_c == ea_out:
                beta_out = -beta_out
                action = "strand_flipped"
            else:
                continue
        if is_palindromic(ea_exp, oa_exp):
            eaf = row["eaf_exposure"]
            if pd.isna(eaf) or 0.42 <= eaf <= 0.58:
                continue
        out = row.copy()
        out["beta_outcome_harmonised"] = beta_out
        out["harmonisation_action"] = action
        rows.append(out)
    if not rows:
        return pd.DataFrame()
    harmonised = pd.DataFrame(rows)
    harmonised["wald_ratio"] = harmonised["beta_outcome_harmonised"] / harmonised["beta_exposure"]
    harmonised["wald_se"] = harmonised["se_outcome"] / harmonised["beta_exposure"].abs()
    return harmonised


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def z_pvalue(beta: float, se: float) -> float:
    if not np.isfinite(beta) or not np.isfinite(se) or se <= 0:
        return np.nan
    return 2 * (1 - norm_cdf(abs(beta / se)))


def ivw(df: pd.DataFrame) -> dict:
    w = 1 / (df["wald_se"] ** 2)
    beta = np.sum(w * df["wald_ratio"]) / np.sum(w)
    se = math.sqrt(1 / np.sum(w))
    q = np.sum(w * (df["wald_ratio"] - beta) ** 2)
    return {"method": "IVW", "beta": beta, "se": se, "p_value": z_pvalue(beta, se), "q_stat": q}


def weighted_median(df: pd.DataFrame) -> dict:
    valid = df.dropna(subset=["wald_ratio", "wald_se"]).copy()
    valid = valid.sort_values("wald_ratio")
    w = 1 / (valid["wald_se"] ** 2)
    cum = w.cumsum() / w.sum()
    beta = valid.loc[cum >= 0.5, "wald_ratio"].iloc[0]
    # Bootstrap uncertainty for weighted median.
    rng = np.random.default_rng(20260505)
    ratios = valid["wald_ratio"].to_numpy()
    probs = (w / w.sum()).to_numpy()
    boots = []
    for _ in range(500):
        sample = rng.choice(ratios, size=len(ratios), replace=True, p=probs)
        boots.append(np.median(sample))
    se = float(np.std(boots, ddof=1))
    return {"method": "Weighted median", "beta": beta, "se": se, "p_value": z_pvalue(beta, se), "q_stat": np.nan}


def mr_egger(df: pd.DataFrame) -> list:
    if len(df) < 4:
        return []
    x = sm.add_constant(df["beta_exposure"])
    y = df["beta_outcome_harmonised"]
    w = 1 / (df["se_outcome"] ** 2)
    fit = sm.WLS(y, x, weights=w).fit()
    return [
        {
            "method": "MR-Egger slope",
            "beta": fit.params["beta_exposure"],
            "se": fit.bse["beta_exposure"],
            "p_value": fit.pvalues["beta_exposure"],
            "q_stat": np.nan,
        },
        {
            "method": "MR-Egger intercept",
            "beta": fit.params["const"],
            "se": fit.bse["const"],
            "p_value": fit.pvalues["const"],
            "q_stat": np.nan,
        },
    ]


def run_mr(harmonised: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (trait, outcome), sub in harmonised.groupby(["trait", "outcome"]):
        sub = sub.dropna(subset=["wald_ratio", "wald_se", "beta_exposure", "beta_outcome_harmonised"])
        if len(sub) < 3:
            continue
        methods = [ivw(sub), weighted_median(sub)] + mr_egger(sub)
        for method in methods:
            rows.append(
                {
                    "exposure": trait,
                    "outcome": outcome,
                    "method": method["method"],
                    "n_snps": int(len(sub)),
                    "beta": method["beta"],
                    "se": method["se"],
                    "p_value": method["p_value"],
                    "or": math.exp(method["beta"]) if method["method"] != "MR-Egger intercept" else np.nan,
                    "or_lci": math.exp(method["beta"] - 1.96 * method["se"]) if method["method"] != "MR-Egger intercept" and method["se"] > 0 else np.nan,
                    "or_uci": math.exp(method["beta"] + 1.96 * method["se"]) if method["method"] != "MR-Egger intercept" and method["se"] > 0 else np.nan,
                    "q_stat": method["q_stat"],
                    "mean_f_stat": sub["f_stat"].mean(),
                }
            )
    result = pd.DataFrame(rows)
    if not result.empty:
        primary = result["method"].eq("IVW")
        result.loc[primary, "fdr_p"] = multipletests(result.loc[primary, "p_value"], method="fdr_bh")[1]
    return result


def plot_mr_forest(result: pd.DataFrame) -> None:
    primary = result[result["method"].eq("IVW")].copy()
    if primary.empty:
        return
    primary["label"] = primary["exposure"].str.replace("_", " ") + " \u2192 " + primary["outcome"].str.replace("_", " ")
    primary = primary.sort_values("or")
    fig, ax = plt.subplots(figsize=(7.5, 4.7))
    forest_plot(
        ax,
        primary["label"].tolist(),
        primary["or"].to_numpy(),
        primary["or_lci"].to_numpy(),
        primary["or_uci"].to_numpy(),
        ref=1,
        xlabel="MR odds ratio per genetically predicted lipid increment",
        marker_color=NATURE["blue"],
    )
    ax.set_title("Two-sample MR: lipids and neurodegenerative outcomes", loc="left", pad=8)
    fig.tight_layout()
    save_figure(fig, FIGURE_DIR / "figure8_mr_lipids_finngen_forest.png")


def plot_method_heatmap(result: pd.DataFrame) -> None:
    methods = result[result["method"].isin(["IVW", "Weighted median", "MR-Egger slope"])].copy()
    if methods.empty:
        return
    methods["comparison"] = methods["exposure"].str.replace("_", " ") + " \u2192 " + methods["outcome"].str.replace("_", " ")
    matrix = methods.pivot_table(index="comparison", columns="method", values="beta")
    fig, ax = plt.subplots(figsize=(7.2, 4.45))
    sns.heatmap(
        matrix,
        ax=ax,
        cmap=sns.diverging_palette(220, 18, s=55, l=55, as_cmap=True),
        center=0,
        linewidths=0.65,
        linecolor="white",
        cbar_kws={"label": "MR log odds ratio", "shrink": 0.78, "pad": 0.02},
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Direction consistency across MR methods", loc="left", pad=8)
    ax.tick_params(axis="both", length=0)
    fig.tight_layout()
    save_figure(fig, FIGURE_DIR / "figure9_mr_method_consistency_heatmap.png")


def main() -> None:
    instruments = extract_lipid_instruments()
    instruments.to_csv(TABLE_DIR / "table9_glgc2013_lipid_instruments.csv", index=False)
    if instruments.empty:
        raise RuntimeError("No lipid instruments were extracted.")
    outcome = extract_finngen_outcomes(set(instruments["rsid"]))
    outcome.to_csv(TABLE_DIR / "table10_finngen_outcome_effects_for_lipid_instruments.csv", index=False)
    harmonised = harmonise(instruments, outcome)
    harmonised.to_csv(TABLE_DIR / "table11_mr_harmonised_lipid_finngen.csv", index=False)
    mr_result = run_mr(harmonised)
    mr_result.to_csv(TABLE_DIR / "table12_two_sample_mr_results.csv", index=False)
    plot_mr_forest(mr_result)
    plot_method_heatmap(mr_result)

    summary = {
        "n_instruments_total": int(instruments.shape[0]),
        "n_outcome_effect_rows": int(outcome.shape[0]),
        "n_harmonised_rows": int(harmonised.shape[0]),
        "n_mr_result_rows": int(mr_result.shape[0]),
        "primary_ivw_results": mr_result[mr_result["method"].eq("IVW")].to_dict(orient="records"),
        "instrument_selection": {
            "p_threshold": P_THRESHOLD,
            "distance_pruning_window_bp": CLUMP_WINDOW_BP,
            "max_variants_per_trait": MAX_VARIANTS_PER_TRAIT,
            "minimum_f_stat": 10,
        },
    }
    (REPORT_DIR / "causal_mr_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
