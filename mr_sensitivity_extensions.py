import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests

from analysis_config import FIGURE_DIR, PALETTE, REPORT_DIR, TABLE_DIR
from nature_style import NATURE, clean_axis, save_figure


sns.set_theme(style="white", context="paper")

APOE_CHR = "19"
APOE_START = 44_000_000
APOE_END = 46_500_000


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def pvalue(beta: float, se: float) -> float:
    if not np.isfinite(beta) or not np.isfinite(se) or se <= 0:
        return np.nan
    return 2 * (1 - norm_cdf(abs(beta / se)))


def ivw(sub: pd.DataFrame, model: str) -> dict:
    w = 1 / (sub["wald_se"] ** 2)
    beta = float(np.sum(w * sub["wald_ratio"]) / np.sum(w))
    q = float(np.sum(w * (sub["wald_ratio"] - beta) ** 2))
    df = int(len(sub) - 1)
    inflation = max(1.0, q / df) if model == "multiplicative_random_effects" and df > 0 else 1.0
    se = float(math.sqrt(inflation / np.sum(w)))
    return {
        "beta": beta,
        "se": se,
        "p_value": pvalue(beta, se),
        "or": math.exp(beta),
        "or_lci": math.exp(beta - 1.96 * se),
        "or_uci": math.exp(beta + 1.96 * se),
        "q_stat": q,
        "q_df": df,
        "q_p_value": float(chi2.sf(q, df)) if df > 0 else np.nan,
        "residual_inflation": inflation,
    }


def apoe_mask(df: pd.DataFrame) -> pd.Series:
    chrom = df["chrom"].astype(str)
    pos = pd.to_numeric(df["pos"], errors="coerce")
    return (chrom == APOE_CHR) & (pos >= APOE_START) & (pos <= APOE_END)


def scenario_table(df: pd.DataFrame) -> tuple:
    rows = []
    outliers = []
    for (trait, outcome), sub in df.groupby(["trait", "outcome"]):
        sub = sub.dropna(subset=["wald_ratio", "wald_se"]).copy()
        if len(sub) < 4:
            continue
        scenarios = {
            "All instruments": sub,
            "APOE-region excluded": sub[~apoe_mask(sub)].copy(),
        }
        fixed = ivw(sub, "fixed_effects")
        sub["q_contribution"] = ((sub["wald_ratio"] - fixed["beta"]) / sub["wald_se"]) ** 2
        sub["standardized_residual"] = (sub["wald_ratio"] - fixed["beta"]) / sub["wald_se"]
        outlier_sub = sub[sub["standardized_residual"].abs() > 3].copy()
        if not outlier_sub.empty:
            outliers.append(
                outlier_sub.assign(exposure=trait, mr_outcome=outcome)[
                    [
                        "exposure",
                        "mr_outcome",
                        "rsid",
                        "chrom",
                        "pos",
                        "nearest_genes",
                        "wald_ratio",
                        "wald_se",
                        "standardized_residual",
                        "q_contribution",
                    ]
                ]
            )
        scenarios["Outlier-filtered"] = sub[sub["standardized_residual"].abs() <= 3].copy()
        scenarios["APOE + outlier filtered"] = scenarios["Outlier-filtered"][~apoe_mask(scenarios["Outlier-filtered"])].copy()

        for scenario, data in scenarios.items():
            if len(data) < 4:
                continue
            for model in ["fixed_effects", "multiplicative_random_effects"]:
                result = ivw(data, model)
                rows.append(
                    {
                        "exposure": trait,
                        "outcome": outcome,
                        "scenario": scenario,
                        "model": model,
                        "n_snps": int(len(data)),
                        "n_apoe_region_snps": int(apoe_mask(data).sum()),
                        "n_outliers_removed": int(len(sub) - len(data)) if "Outlier" in scenario or "outlier" in scenario else 0,
                        **result,
                    }
                )
    table = pd.DataFrame(rows)
    if not table.empty:
        primary = table["model"].eq("multiplicative_random_effects")
        table.loc[primary, "fdr_p"] = multipletests(table.loc[primary, "p_value"], method="fdr_bh")[1]
    outlier_table = pd.concat(outliers, ignore_index=True) if outliers else pd.DataFrame()
    return table, outlier_table


def plot_sensitivity(table: pd.DataFrame) -> None:
    data = table[(table["model"] == "multiplicative_random_effects") & (table["scenario"].isin(["All instruments", "APOE-region excluded", "APOE + outlier filtered"]))].copy()
    if data.empty:
        return
    data["comparison"] = data["exposure"].str.replace("_", " ") + " \u2192 " + data["outcome"].str.replace("_", " ")
    data["scenario"] = pd.Categorical(data["scenario"], ["All instruments", "APOE-region excluded", "APOE + outlier filtered"])
    data = data.sort_values(["comparison", "scenario"])
    comparisons = data["comparison"].drop_duplicates().tolist()
    y_base = np.arange(len(comparisons))
    offsets = {"All instruments": -0.22, "APOE-region excluded": 0.0, "APOE + outlier filtered": 0.22}
    colors = {
        "All instruments": NATURE["neutral"],
        "APOE-region excluded": NATURE["blue"],
        "APOE + outlier filtered": NATURE["risk"],
    }
    fig, ax = plt.subplots(figsize=(8.2, 5.35))
    for yi in y_base[::2]:
        ax.axhspan(yi - 0.45, yi + 0.45, color="#F7F8F9", zorder=0)
    for scenario, sub in data.groupby("scenario", observed=True):
        y = [y_base[comparisons.index(c)] + offsets[str(scenario)] for c in sub["comparison"]]
        ax.errorbar(
            sub["or"],
            y,
            xerr=[sub["or"] - sub["or_lci"], sub["or_uci"] - sub["or"]],
            fmt="o",
            color=colors[str(scenario)],
            ecolor=colors[str(scenario)],
            capsize=2.5,
            elinewidth=0.95,
            markersize=4.2,
            markeredgecolor="white",
            markeredgewidth=0.45,
            label=str(scenario),
            zorder=3,
        )
    ax.axvline(1, color=NATURE["risk"], linestyle=(0, (3, 2)), linewidth=0.85)
    ax.set_yticks(y_base)
    ax.set_yticklabels(comparisons)
    ax.set_xlabel("MR odds ratio (multiplicative random-effects IVW)")
    ax.set_title("MR sensitivity to APOE-region and outlier filtering", loc="left", pad=8)
    ax.legend(frameon=False, fontsize=7.2, loc="lower right")
    clean_axis(ax, "x")
    fig.tight_layout()
    save_figure(fig, FIGURE_DIR / "figure12_mr_apoe_outlier_sensitivity.png")


def main() -> None:
    df = pd.read_csv(TABLE_DIR / "table11_mr_harmonised_lipid_finngen.csv")
    table, outliers = scenario_table(df)
    table.to_csv(TABLE_DIR / "table15_mr_apoe_outlier_sensitivity.csv", index=False)
    outliers.to_csv(TABLE_DIR / "table16_mr_outlier_variants.csv", index=False)
    plot_sensitivity(table)
    summary = {
        "sensitivity_rows": int(table.shape[0]),
        "outlier_rows": int(outliers.shape[0]),
        "apoe_region": {"chr": APOE_CHR, "start": APOE_START, "end": APOE_END},
        "random_effects_all_instruments": table[
            (table["model"] == "multiplicative_random_effects") & (table["scenario"] == "All instruments")
        ].to_dict(orient="records"),
        "random_effects_apoe_outlier_filtered": table[
            (table["model"] == "multiplicative_random_effects") & (table["scenario"] == "APOE + outlier filtered")
        ].to_dict(orient="records"),
    }
    (REPORT_DIR / "mr_sensitivity_extension_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
