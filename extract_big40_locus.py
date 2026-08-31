import gzip
import json
import multiprocessing as mp
from pathlib import Path

CHROM = 6
START = 34_063_164
END = 35_063_164

ROOT = Path(__file__).resolve().parents[3]
SUMSTATS_DIR = ROOT / "data" / "raw" / "big40" / "sumstats"
OUT_DIR = Path(__file__).resolve().parent / "results" / "locus_windows"


def extract_one(path: Path) -> dict:
    code = path.name.split(".")[0]
    rows = []
    n_scanned = 0
    with gzip.open(path, "rt") as fh:
        header = fh.readline().split()
        for line in fh:
            n_scanned += 1
            chrom_str, rest = line.split(" ", 1)
            chrom = int(chrom_str)
            if chrom < CHROM:
                continue
            if chrom > CHROM:
                break
            pos = int(rest.split(" ", 2)[1])
            if pos < START:
                continue
            if pos > END:
                break
            rows.append(line.split())

    out_path = OUT_DIR / f"{code}.csv.gz"
    with gzip.open(out_path, "wt", newline="") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join(r) + "\n")

    return {"code": code, "n_window": len(rows), "n_scanned": n_scanned,
            "out": str(out_path)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(SUMSTATS_DIR.glob("*.txt.gz"))
    if not files:
        raise SystemExit(f"没有找到 BIG40 汇总统计：{SUMSTATS_DIR}")

    n_proc = min(len(files), max(1, mp.cpu_count()))
    print(f"抽取 {len(files)} 个 IDP，窗口 chr{CHROM}:{START:,}-{END:,} (hg19)，"
          f"{n_proc} 进程")

    with mp.Pool(n_proc) as pool:
        results = pool.map(extract_one, files)

    for r in sorted(results, key=lambda x: x["code"]):
        print(f"  {r['code']}: 窗口内 {r['n_window']:>6,} 个变异 "
              f"(扫描 {r['n_scanned']:,} 行)")

    log_path = OUT_DIR / "extract_log.json"
    log_path.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\n完成 -> {OUT_DIR}")


if __name__ == "__main__":
    main()
