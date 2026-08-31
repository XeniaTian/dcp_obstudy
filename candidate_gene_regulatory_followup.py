from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
COLOC_PATH = ROOT / "colocalization" / "outputs" / "tables" / "coloc_locus_summary.csv"
COLOC_SNP_PATH = ROOT / "colocalization" / "outputs" / "tables" / "coloc_snp_posteriors.csv"
OUT_DIR = ROOT / "outputs" / "tables" / "candidate_gene_followup"
REPORT_DIR = ROOT / "outputs" / "reports"
CACHE_DIR = ROOT / "data" / "cache" / "candidate_gene_followup"

GTEX_BASE = "https://gtexportal.org/api/v2"
ENSEMBL_BASE = "https://rest.ensembl.org"
NCBI_ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
GWAS_BASE = "https://www.ebi.ac.uk/gwas/rest/api"
OPEN_TARGETS_GRAPHQL = "https://api.platform.opentargets.org/api/v4/graphql"
OPEN_TARGETS_MHC_B38 = (25_726_063, 33_400_556)

TARGETS = {
    "TSBP1-AS1": {
        "lead_rsid": "rs9391858",
        "ncbi_gene_id": "101929163",
        "ensembl_id": "ENSG00000225914",
        "gtex_fallback_id": "ENSG00000225914.1",
        "expected_biotype": "lncRNA",
    },
    "MTCO3P1": {
        "lead_rsid": "rs10947332",
        "ncbi_gene_id": "404026",
        "ensembl_id": "ENSG00000233317",
        "gtex_fallback_id": "ENSG00000235040.1",
        "expected_biotype": "pseudogene",
    },
}

RELEVANT_TISSUES = {
    "brain": lambda x: x.startswith("Brain_"),
    "vascular": lambda x: x.startswith("Artery_") or x.startswith("Heart_"),
    "lipid_metabolic": lambda x: x.startswith("Adipose_") or x in {"Liver", "Pancreas"},
    "immune_blood": lambda x: x in {"Whole_Blood", "Spleen"} or "lymphocyte" in x.lower(),
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class CachedClient:
    def __init__(self, refresh: bool = False) -> None:
        self.refresh = refresh
        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": "lipid-brain-candidate-gene-followup/1.0", "Accept": "application/json"}
        )

    def get(self, source: str, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        key_text = json.dumps([source, url, sorted(params.items())], ensure_ascii=False)
        key = hashlib.sha256(key_text.encode("utf-8")).hexdigest()[:24]
        path = CACHE_DIR / f"{source}_{key}.json"
        if path.exists() and not self.refresh:
            cached = json.loads(path.read_text(encoding="utf-8"))
            # Successful and true "not recorded" responses are stable cache
            # entries. Transient network/API failures must be retried.
            if cached.get("status") in {"ok", "not_recorded"}:
                return cached

        last_error = ""
        for attempt in range(4):
            try:
                response = self.session.get(url, params=params, timeout=120)
                if response.status_code == 404:
                    result = {
                        "status": "not_recorded",
                        "status_code": 404,
                        "url": response.url,
                        "fetched_at": now_iso(),
                        "data": None,
                    }
                    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                    return result
                response.raise_for_status()
                payload = response.json()
                result = {
                    "status": "ok",
                    "status_code": response.status_code,
                    "url": response.url,
                    "fetched_at": now_iso(),
                    "data": payload,
                }
                path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                return result
            except Exception as exc:  # network/API failures must remain distinguishable from no data
                last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(1.5 * (attempt + 1))

        result = {
            "status": "unavailable",
            "status_code": None,
            "url": url,
            "params": params,
            "fetched_at": now_iso(),
            "error": last_error,
            "data": None,
        }
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    def post(self, source: str, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        key_text = json.dumps([source, url, payload], ensure_ascii=False, sort_keys=True)
        key = hashlib.sha256(key_text.encode("utf-8")).hexdigest()[:24]
        path = CACHE_DIR / f"{source}_{key}.json"
        if path.exists() and not self.refresh:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached.get("status") == "ok":
                return cached

        last_error = ""
        for attempt in range(4):
            try:
                response = self.session.post(url, json=payload, timeout=120)
                response.raise_for_status()
                data = response.json()
                if data.get("errors"):
                    raise ValueError(json.dumps(data["errors"], ensure_ascii=False))
                result = {
                    "status": "ok",
                    "status_code": response.status_code,
                    "url": response.url,
                    "fetched_at": now_iso(),
                    "data": data,
                }
                path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                return result
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(1.5 * (attempt + 1))

        result = {
            "status": "unavailable",
            "status_code": None,
            "url": url,
            "payload": payload,
            "fetched_at": now_iso(),
            "error": last_error,
            "data": None,
        }
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result


def classify_tissue(tissue: str) -> str:
    for label, rule in RELEVANT_TISSUES.items():
        if rule(tissue):
            return label
    return "other"


def classify_trait(trait: str) -> str:
    text = trait.lower()
    if any(k in text for k in ["cholesterol", "lipid", "lipoprotein", "triglycer", "sphingomyelin"]):
        return "lipid"
    if any(k in text for k in ["alzheimer", "dement", "cognit", "memory", "tangle", "tau", "amyloid"]):
        return "cognition_neurodegeneration"
    if any(k in text for k in ["stroke", "cerebrovascular", "white matter", "infarct", "artery", "vascular"]):
        return "vascular_brain"
    if any(k in text for k in ["immune", "hla", "autoimmune", "inflammation", "lymph", "leukocyte"]):
        return "immune"
    return "other"


def get_embedded(payload: dict[str, Any] | None, key: str) -> list[dict[str, Any]]:
    if not payload:
        return []
    return payload.get("_embedded", {}).get(key, []) or []


def load_target_loci() -> pd.DataFrame:
    if not COLOC_PATH.exists():
        raise FileNotFoundError(f"Missing colocalization input: {COLOC_PATH}")
    loci = pd.read_csv(COLOC_PATH)
    wanted = {v["lead_rsid"] for v in TARGETS.values()}
    loci = loci[(loci["lead_rsid"].isin(wanted)) & (loci["outcome"] == "ALZHEIMER_DISEASE")].copy()
    loci = loci.sort_values("PP.H4", ascending=False).drop_duplicates("lead_rsid")
    if set(loci["lead_rsid"]) != wanted:
        raise ValueError("The two expected lead variants were not both found in the local colocalization table")
    return loci


def fetch_gene_annotations(client: CachedClient) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for symbol, cfg in TARGETS.items():
        ncbi = client.get(
            "ncbi_gene",
            NCBI_ESUMMARY,
            {"db": "gene", "id": cfg["ncbi_gene_id"], "retmode": "json"},
        )
        ndata = ((ncbi.get("data") or {}).get("result") or {}).get(cfg["ncbi_gene_id"], {})
        ens = client.get(
            "ensembl_gene",
            f"{ENSEMBL_BASE}/lookup/symbol/homo_sapiens/{symbol}",
            {"expand": 1},
        )
        edata = ens.get("data") or {}
        records.append(
            {
                "gene": symbol,
                "ncbi_gene_id": cfg["ncbi_gene_id"],
                "ncbi_description": ndata.get("description"),
                "ncbi_map_location": ndata.get("maplocation"),
                "ncbi_aliases": ndata.get("otheraliases"),
                "ensembl_id_current": edata.get("id", cfg["ensembl_id"]),
                "ensembl_biotype": edata.get("biotype"),
                "assembly": edata.get("assembly_name"),
                "chromosome": edata.get("seq_region_name"),
                "start": edata.get("start"),
                "end": edata.get("end"),
                "strand": edata.get("strand"),
                "expected_biotype": cfg["expected_biotype"],
                "ncbi_status": ncbi["status"],
                "ensembl_status": ens["status"],
                "ncbi_fetched_at_utc": ncbi.get("fetched_at"),
                "ensembl_fetched_at_utc": ens.get("fetched_at"),
            }
        )
    return pd.DataFrame(records)


def resolve_gtex_gene(client: CachedClient, symbol: str, cfg: dict[str, Any]) -> dict[str, Any]:
    attempts = [symbol, cfg["ensembl_id"], cfg["gtex_fallback_id"]]
    candidates: list[dict[str, Any]] = []
    for query in attempts:
        result = client.get(
            "gtex_gene",
            f"{GTEX_BASE}/reference/gene",
            {
                "geneId": query,
                "gencodeVersion": "v26",
                "genomeBuild": "GRCh38/hg38",
                "itemsPerPage": 250,
            },
        )
        rows = (result.get("data") or {}).get("data", []) if result["status"] == "ok" else []
        candidates.extend(rows)
        exact = [
            row
            for row in rows
            if row.get("geneSymbol", "").upper() == symbol.upper()
            or row.get("gencodeId", "").split(".")[0] == cfg["ensembl_id"]
            or row.get("gencodeId") == cfg["gtex_fallback_id"]
        ]
        if exact:
            return exact[0]
    return {
        "geneSymbol": symbol,
        "gencodeId": cfg["gtex_fallback_id"],
        "geneType": None,
        "resolution_status": "fallback_only",
    }


def fetch_gtex(
    client: CachedClient,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    variant_rows: list[dict[str, Any]] = []
    eqtl_rows: list[dict[str, Any]] = []
    gtex_gene_ids: dict[str, str] = {}

    for symbol, cfg in TARGETS.items():
        gene_info = resolve_gtex_gene(client, symbol, cfg)
        gtex_gene_ids[symbol] = gene_info.get("gencodeId", cfg["gtex_fallback_id"])

        var_result = client.get(
            "gtex_variant",
            f"{GTEX_BASE}/dataset/variant",
            {"snpId": cfg["lead_rsid"], "datasetId": "gtex_v8", "itemsPerPage": 250},
        )
        variants = (var_result.get("data") or {}).get("data", []) if var_result["status"] == "ok" else []
        for variant in variants:
            variant_rows.append(
                {
                    "nominal_gene": symbol,
                    "lead_rsid": cfg["lead_rsid"],
                    "variant_id_b38": variant.get("variantId"),
                    "chromosome": variant.get("chromosome"),
                    "position_b38": variant.get("pos"),
                    "variant_query_status": var_result["status"],
                }
            )
            eqtl_result = client.get(
                "gtex_lead_eqtl",
                f"{GTEX_BASE}/association/singleTissueEqtl",
                {"variantId": variant.get("variantId"), "datasetId": "gtex_v8", "itemsPerPage": 250},
            )
            rows = (eqtl_result.get("data") or {}).get("data", []) if eqtl_result["status"] == "ok" else []
            for row in rows:
                copied = dict(row)
                copied.update(
                    {
                        "nominal_gene": symbol,
                        "lead_rsid": cfg["lead_rsid"],
                        "tissue_class": classify_tissue(row.get("tissueSiteDetailId", "")),
                        "query_status": eqtl_result["status"],
                    }
                )
                eqtl_rows.append(copied)

    variants_df = pd.DataFrame(variant_rows)
    eqtl_df = pd.DataFrame(eqtl_rows)

    # GTEx provides ancestry-matched LD for its reference panel. Query the
    # second lead variant and retain the direct pair if present.
    ld_rows: list[dict[str, Any]] = []
    target_variant_ids = set(variants_df.get("variant_id_b38", pd.Series(dtype=str)).dropna())
    if len(target_variant_ids) == 2:
        for anchor in sorted(target_variant_ids, reverse=True):
            result = client.get(
                "gtex_ld",
                f"{GTEX_BASE}/dataset/ldByVariant",
                {"variantId": anchor, "page": 0, "itemsPerPage": 250},
            )
            raw_rows = (result.get("data") or {}).get("data", []) if result["status"] == "ok" else []
            for pair_text, r2 in raw_rows:
                pair = set(str(pair_text).split(","))
                if pair == target_variant_ids:
                    ld_rows.append(
                        {
                            "variant_pair": pair_text,
                            "r2": r2,
                            "reference": "GTEx_v8",
                            "query_anchor": anchor,
                            "query_status": result["status"],
                        }
                    )
            if ld_rows:
                break

    # Query median expression for every direct eQTL target plus the two nominal genes.
    expression_targets: dict[str, str] = dict(gtex_gene_ids)
    if not eqtl_df.empty:
        for _, row in eqtl_df[["geneSymbol", "gencodeId"]].drop_duplicates().iterrows():
            expression_targets.setdefault(str(row["geneSymbol"]), str(row["gencodeId"]))

    expression_rows: list[dict[str, Any]] = []
    for symbol, gencode_id in sorted(expression_targets.items()):
        result = client.get(
            "gtex_expression",
            f"{GTEX_BASE}/expression/medianGeneExpression",
            {"gencodeId": gencode_id, "datasetId": "gtex_v8", "itemsPerPage": 250},
        )
        rows = (result.get("data") or {}).get("data", []) if result["status"] == "ok" else []
        if not rows:
            expression_rows.append(
                {
                    "gene": symbol,
                    "gencodeId": gencode_id,
                    "tissueSiteDetailId": None,
                    "median_tpm": None,
                    "tissue_class": None,
                    "query_status": result["status"] if result["status"] != "ok" else "not_measured",
                }
            )
        for row in rows:
            expression_rows.append(
                {
                    "gene": symbol,
                    "gencodeId": gencode_id,
                    "tissueSiteDetailId": row.get("tissueSiteDetailId"),
                    "median_tpm": row.get("median"),
                    "unit": row.get("unit"),
                    "tissue_class": classify_tissue(row.get("tissueSiteDetailId", "")),
                    "query_status": result["status"],
                }
            )
    return variants_df, eqtl_df, pd.DataFrame(ld_rows), pd.DataFrame(expression_rows), gtex_gene_ids


def compare_local_snp_posteriors(loci: pd.DataFrame) -> pd.DataFrame:
    if not COLOC_SNP_PATH.exists():
        return pd.DataFrame()
    snps = pd.read_csv(COLOC_SNP_PATH)
    locus_ids = set(loci["locus_id"])
    selected = snps[snps["locus_id"].isin(locus_ids)].copy()
    if selected.empty:
        return pd.DataFrame()
    selected["analysis"] = selected["trait"].map(
        {"TOTAL_CHOLESTEROL": "TC_AD", "LDL_C": "LDL_C_AD"}
    ).fillna(selected["trait"])
    pivot = selected.pivot_table(
        index=["rsid", "chrom", "pos"],
        columns="analysis",
        values="snp_pp_h4_conditional",
        aggfunc="max",
    ).reset_index()
    genes = (
        selected.groupby("rsid")["nearest_genes"]
        .agg(lambda x: ";".join(sorted(set(str(v) for v in x if pd.notna(v)))))
        .rename("nearest_genes")
        .reset_index()
    )
    pivot = pivot.merge(genes, on="rsid", how="left")
    for column in ["TC_AD", "LDL_C_AD"]:
        if column not in pivot:
            pivot[column] = math.nan
    pivot["max_conditional_h4_weight"] = pivot[["TC_AD", "LDL_C_AD"]].max(axis=1)
    return pivot.sort_values("max_conditional_h4_weight", ascending=False)


def fetch_open_targets_mhc_assessment(
    client: CachedClient, variants: pd.DataFrame
) -> pd.DataFrame:
    query = """
    query VariantCredibleSets($variantId: String!) {
      variant(variantId: $variantId) {
        id
        rsIds
        credibleSets(page: {index: 0, size: 100}) { count }
      }
    }
    """
    rows: list[dict[str, Any]] = []
    for _, variant in variants.iterrows():
        raw_id = str(variant["variant_id_b38"])
        ot_id = raw_id.removeprefix("chr").removesuffix("_b38")
        result = client.post(
            "open_targets_variant",
            OPEN_TARGETS_GRAPHQL,
            {"query": query, "variables": {"variantId": ot_id}},
        )
        payload = result.get("data") or {}
        variant_data = (payload.get("data") or {}).get("variant")
        position = int(variant["position_b38"])
        in_mhc = OPEN_TARGETS_MHC_B38[0] <= position <= OPEN_TARGETS_MHC_B38[1]
        rows.append(
            {
                "lead_rsid": variant["lead_rsid"],
                "open_targets_variant_id": ot_id,
                "position_b38": position,
                "within_open_targets_excluded_mhc_interval": in_mhc,
                "variant_present": variant_data is not None,
                "credible_set_count": (
                    (variant_data.get("credibleSets") or {}).get("count") if variant_data else 0
                ),
                "l2g_available": bool(
                    variant_data and (variant_data.get("credibleSets") or {}).get("count", 0) > 0
                ),
                "query_status": result["status"],
                "interpretation": (
                    "MHC credible sets excluded by Open Targets QC; absence is not biological evidence"
                    if in_mhc and variant_data is None
                    else "available_for_standard_open_targets_followup"
                ),
                "qc_documentation": "https://platform-docs.opentargets.org/faqs",
            }
        )
    return pd.DataFrame(rows)


def fetch_phewas(client: CachedClient) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []
    for symbol, cfg in TARGETS.items():
        rsid = cfg["lead_rsid"]
        result = client.get(
            "gwas_catalog",
            f"{GWAS_BASE}/singleNucleotidePolymorphisms/{rsid}/associations",
            {"projection": "associationBySnp"},
        )
        associations = get_embedded(result.get("data"), "associations") if result["status"] == "ok" else []
        status_rows.append(
            {
                "lead_rsid": rsid,
                "nominal_gene": symbol,
                "query_status": result["status"],
                "association_count": len(associations),
                "error": result.get("error"),
            }
        )
        for index, assoc in enumerate(associations, start=1):
            traits = assoc.get("efoTraits") or []
            if not traits:
                traits = [{"trait": None, "uri": None}]
            alleles = []
            for locus in assoc.get("loci") or []:
                alleles.extend(x.get("riskAlleleName") for x in locus.get("strongestRiskAlleles") or [])
            for trait in traits:
                trait_name = trait.get("trait") or "unmapped_trait"
                rows.append(
                    {
                        "lead_rsid": rsid,
                        "nominal_gene": symbol,
                        "association_index": index,
                        "trait": trait_name,
                        "trait_category": classify_trait(trait_name),
                        "efo_uri": trait.get("uri"),
                        "p_value": assoc.get("pvalue"),
                        "beta": assoc.get("betaNum"),
                        "odds_ratio": assoc.get("orPerCopyNum"),
                        "risk_allele": "; ".join(x for x in alleles if x),
                        "query_status": result["status"],
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(status_rows)


def summarize_candidates(eqtl: pd.DataFrame, expression: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "gene", "gencode_id", "is_nominal_gene", "lead_variants", "n_lead_variants",
        "n_eqtl_rows", "n_brain_eqtl_rows", "n_vascular_eqtl_rows",
        "n_lipid_metabolic_eqtl_rows", "min_eqtl_p", "strongest_eqtl_tissue",
        "max_brain_tpm", "max_vascular_tpm", "max_lipid_metabolic_tpm",
        "evidence_score", "interpretation_flag",
    ]
    if eqtl.empty:
        return pd.DataFrame(columns=columns)

    expr = expression.copy()
    expr["median_tpm"] = pd.to_numeric(expr["median_tpm"], errors="coerce")
    records: list[dict[str, Any]] = []
    nominal = set(TARGETS)
    all_genes = sorted(set(eqtl["geneSymbol"]) | nominal)
    for gene in all_genes:
        e = eqtl[eqtl["geneSymbol"] == gene]
        x = expr[expr["gene"] == gene]
        min_idx = e["pValue"].astype(float).idxmin() if not e.empty else None
        min_row = e.loc[min_idx] if min_idx is not None else None
        variants = sorted(set(e["lead_rsid"])) if not e.empty else []
        max_by_class = x.groupby("tissue_class")["median_tpm"].max().to_dict() if not x.empty else {}
        brain_n = int((e["tissue_class"] == "brain").sum()) if not e.empty else 0
        vascular_n = int((e["tissue_class"] == "vascular").sum()) if not e.empty else 0
        lipid_n = int((e["tissue_class"] == "lipid_metabolic").sum()) if not e.empty else 0
        score = (
            3 * len(variants)
            + (3 if brain_n else 0)
            + (2 if vascular_n else 0)
            + (1 if lipid_n else 0)
            + (1 if (max_by_class.get("brain") or 0) >= 0.1 else 0)
            + (1 if gene in nominal else 0)
        )
        flags = ["MHC_complex_LD"]
        if gene == "MTCO3P1":
            flags.extend(["pseudogene", "mitochondrial_homology_mapping_risk"])
        if gene == "TSBP1-AS1":
            flags.append("lncRNA")
        if gene in nominal and e.empty:
            flags.append("no_direct_lead_variant_eqtl")
        records.append(
            {
                "gene": gene,
                "gencode_id": e["gencodeId"].iloc[0] if not e.empty else None,
                "is_nominal_gene": gene in nominal,
                "lead_variants": ";".join(variants),
                "n_lead_variants": len(variants),
                "n_eqtl_rows": len(e),
                "n_brain_eqtl_rows": brain_n,
                "n_vascular_eqtl_rows": vascular_n,
                "n_lipid_metabolic_eqtl_rows": lipid_n,
                "min_eqtl_p": float(e["pValue"].min()) if not e.empty else math.nan,
                "strongest_eqtl_tissue": min_row["tissueSiteDetailId"] if min_row is not None else None,
                "max_brain_tpm": max_by_class.get("brain"),
                "max_vascular_tpm": max_by_class.get("vascular"),
                "max_lipid_metabolic_tpm": max_by_class.get("lipid_metabolic"),
                "evidence_score": score,
                "interpretation_flag": ";".join(flags),
            }
        )
    return pd.DataFrame(records).sort_values(
        ["evidence_score", "n_brain_eqtl_rows", "min_eqtl_p"],
        ascending=[False, False, True],
        na_position="last",
    )


def build_report(
    loci: pd.DataFrame,
    annotations: pd.DataFrame,
    variants: pd.DataFrame,
    eqtl: pd.DataFrame,
    lead_ld: pd.DataFrame,
    expression: pd.DataFrame,
    candidates: pd.DataFrame,
    posterior_comparison: pd.DataFrame,
    open_targets: pd.DataFrame,
    phewas: pd.DataFrame,
    phewas_status: pd.DataFrame,
) -> tuple[dict[str, Any], str]:
    loci_by_rs = loci.set_index("lead_rsid")
    a = loci_by_rs.loc["rs9391858"]
    b = loci_by_rs.loc["rs10947332"]
    # The local locus summary stores start/end but not a separate lead position;
    # all windows were constructed symmetrically around the lead SNP.
    a_lead_pos = int((int(a["start"]) + int(a["end"])) // 2)
    b_lead_pos = int((int(b["start"]) + int(b["end"])) // 2)
    distance = abs(a_lead_pos - b_lead_pos)
    overlap_bp = max(0, min(int(a["end"]), int(b["end"])) - max(int(a["start"]), int(b["start"])) + 1)
    lead_r2 = float(lead_ld["r2"].iloc[0]) if not lead_ld.empty else None

    named_stats: list[dict[str, Any]] = []
    for gene in TARGETS:
        x = expression[expression["gene"] == gene].copy()
        x["median_tpm"] = pd.to_numeric(x["median_tpm"], errors="coerce")
        e = eqtl[eqtl["geneSymbol"] == gene] if not eqtl.empty else pd.DataFrame()
        brain = x[x["tissue_class"] == "brain"]
        named_stats.append(
            {
                "gene": gene,
                "nonzero_tissues": int((x["median_tpm"] > 0).sum()),
                "max_tpm": float(x["median_tpm"].max()) if x["median_tpm"].notna().any() else None,
                "max_brain_tpm": float(brain["median_tpm"].max()) if brain["median_tpm"].notna().any() else None,
                "direct_lead_eqtl_rows": int(len(e)),
                "direct_lead_eqtl_brain_rows": int((e.get("tissue_class") == "brain").sum()) if not e.empty else 0,
            }
        )

    top = candidates.head(10).copy()
    top_records = top.where(pd.notna(top), None).to_dict("records")
    phewas_counts = (
        phewas.groupby(["lead_rsid", "trait_category"]).size().rename("n").reset_index().to_dict("records")
        if not phewas.empty else []
    )
    summary = {
        "generated_at_utc": now_iso(),
        "inputs": {"colocalization_table": str(COLOC_PATH)},
        "locus_relationship": {
            "chromosome": int(a["chrom"]),
            "distance_bp_grch37": distance,
            "windows_overlap": overlap_bp > 0,
            "overlap_bp": overlap_bp,
            "lead_variant_r2_gtex_v8": lead_r2,
            "same_cytoband": "6p21.32",
            "interpretation": "same_complex_MHC_region_not_two_independent_gene_loci",
        },
        "original_colocalization": loci[
            ["trait", "outcome", "lead_rsid", "nearest_genes", "PP.H3", "PP.H4", "shared_snps"]
        ].where(pd.notna(loci), None).to_dict("records"),
        "nominal_gene_statistics": named_stats,
        "top_direct_eqtl_candidates": top_records,
        "top_cross_locus_snp_posteriors": (
            posterior_comparison.head(10).where(pd.notna(posterior_comparison), None).to_dict("records")
            if not posterior_comparison.empty else []
        ),
        "open_targets_mhc_assessment": open_targets.where(pd.notna(open_targets), None).to_dict("records"),
        "phewas_category_counts": phewas_counts,
        "phewas_query_status": phewas_status.where(pd.notna(phewas_status), None).to_dict("records"),
        "main_conclusion": (
            "Neither lead variant is a significant GTEx v8 eQTL for the nominal nearest gene. "
            "Both variants regulate multiple MHC/HLA genes, with brain evidence strongest for "
            "HLA-DQB2, BTNL2, HLA-DRA and related genes."
        ),
    }

    ann_lines = []
    for _, row in annotations.iterrows():
        ann_lines.append(
            f"- **{row['gene']}**：Ensembl 类型为 `{row['ensembl_biotype']}`，"
            f"位置 {row['chromosome']}:{row['start']}-{row['end']}（{row['assembly']}）。"
        )
    named_lines = []
    for item in named_stats:
        named_lines.append(
            f"- **{item['gene']}**：GTEx v8 中非零组织 {item['nonzero_tissues']}/54，"
            f"最高中位表达 {item['max_tpm']:.3g} TPM，脑组织最高 {item['max_brain_tpm']:.3g} TPM；"
            f"两个 lead SNP 的直接显著 eQTL 记录为 {item['direct_lead_eqtl_rows']}。"
        )
    top_lines = []
    for _, row in top.head(8).iterrows():
        top_lines.append(
            f"- **{row['gene']}**：涉及 {int(row['n_lead_variants'])} 个 lead SNP，"
            f"显著 eQTL {int(row['n_eqtl_rows'])} 条，其中脑组织 {int(row['n_brain_eqtl_rows'])} 条，"
            f"最小 P={row['min_eqtl_p']:.2e}。"
        )
    status_lines = []
    for _, row in phewas_status.iterrows():
        status_lines.append(
            f"- {row['lead_rsid']}：{row['query_status']}，GWAS Catalog 返回 {int(row['association_count'])} 条关联。"
        )
    lead_posterior_lines = []
    for rsid in ["rs9391858", "rs10947332"]:
        x = posterior_comparison[posterior_comparison["rsid"] == rsid]
        if not x.empty:
            row = x.iloc[0]
            lead_posterior_lines.append(
                f"- **{rsid}**：TC–AD 条件 SNP 权重={row['TC_AD']:.3f}，"
                f"LDL-C–AD 条件 SNP 权重={row['LDL_C_AD']:.3f}。"
            )
    r2_text = f"{lead_r2:.3f}" if lead_r2 is not None else "未获得"


    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Ignore cached API responses")
    args = parser.parse_args()

    for path in [OUT_DIR, REPORT_DIR, CACHE_DIR]:
        path.mkdir(parents=True, exist_ok=True)

    client = CachedClient(refresh=args.refresh)
    loci = load_target_loci()
    annotations = fetch_gene_annotations(client)
    variants, eqtl, lead_ld, expression, _ = fetch_gtex(client)
    phewas, phewas_status = fetch_phewas(client)
    candidates = summarize_candidates(eqtl, expression)
    posterior_comparison = compare_local_snp_posteriors(loci)
    open_targets = fetch_open_targets_mhc_assessment(client, variants)

    annotations.to_csv(OUT_DIR / "gene_annotation.csv", index=False)
    variants.to_csv(OUT_DIR / "lead_variants_gtex.csv", index=False)
    lead_ld.to_csv(OUT_DIR / "lead_variant_ld.csv", index=False)
    eqtl.to_csv(OUT_DIR / "gtex_eqtl.csv", index=False)
    expression.to_csv(OUT_DIR / "gtex_expression.csv", index=False)
    candidates.to_csv(OUT_DIR / "regional_candidate_genes.csv", index=False)
    candidates.to_csv(OUT_DIR / "candidate_gene_evidence_matrix.csv", index=False)
    posterior_comparison.to_csv(OUT_DIR / "shared_locus_posterior_comparison.csv", index=False)
    open_targets.to_csv(OUT_DIR / "open_targets_mhc_assessment.csv", index=False)
    phewas.to_csv(OUT_DIR / "lead_variant_phewas.csv", index=False)
    phewas_status.to_csv(OUT_DIR / "lead_variant_phewas_query_status.csv", index=False)

    summary, report = build_report(
        loci, annotations, variants, eqtl, lead_ld, expression, candidates,
        posterior_comparison, open_targets, phewas, phewas_status
    )
    (REPORT_DIR / "candidate_gene_followup_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (REPORT_DIR / "candidate_gene_followup_results_zh.md").write_text(report, encoding="utf-8")

    print(report)


if __name__ == "__main__":
    main()
