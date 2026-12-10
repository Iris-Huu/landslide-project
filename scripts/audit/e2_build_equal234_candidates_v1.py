"""Build unapproved, source-proportional stratified E2 candidate manifests."""
import argparse
import csv
import hashlib
import json
import random
import sys
import warnings
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning

from src.data_audit.e2_common import sha, read_csv
from src.data.nodata_v1 import valid_mask_v1

SEED = 20261129
N = 234
STRATA = ("zero", "(0,1%)", "[1%,5%)", "[5%,10%)", "[10%,100%]")
QUOTAS = (
    ("A", "Moxitaidi_UAV_0.6m", 234),
    ("B", "Moxitaidi_SAT", 234),
    ("C", "Jiuzhai_UAV_0.5m", 117),
    ("C", "Longxi_UAV", 117),
    ("D", "Mengdong", 47),
    ("D", "Hokkaido", 47),
    ("D", "Palu", 47),
    ("D", "Lombok", 47),
    ("D", "Longxi_SAT", 46),
)

def layer(value):
    assert np.isfinite(value) and 0 <= value <= 1
    if value == 0:
        return 0
    if value < .01:
        return 1
    if value < .05:
        return 2
    if value < .10:
        return 3
    return 4

def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def normalize(row, unit, source):
    assert row["status"] == "ok"
    value = float(row["valid_positive_fraction"])
    return {
        "unit": unit, "source": source, "filename": row["filename"],
        "img_path": row["img_path"], "mask_path": row["mask_path"],
        "img_sha256": row["img_sha256"], "mask_sha256": row["mask_sha256"],
        "full_positive_fraction": float(row["full_positive_fraction"]),
        "provisional_valid_positive_fraction": value,
        "stratum": STRATA[layer(value)],
        "approved_for_training": False,
        "selection_status": "E2_equal234_candidate_v1",
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    out = args.output_dir
    if out.exists():
        raise SystemExit(f"输出已存在，未覆盖：{out}")

    manifest = ROOT / "data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv"
    bmanifest = ROOT / "data/interim/splits/moxitaidi_sat_B_candidates_v1.csv"
    btable = ROOT / "data/interim/audits/e2_b_candidate_audit_v2/per_image.csv"
    cdtable = ROOT / "data/interim/audits/e2_cd_candidate_audit_v1/per_image.csv"
    cdsummary = ROOT / "data/interim/audits/e2_cd_candidate_audit_v1/summary.json"

    assert sha(manifest) == (
        "8788ed446d7c2e9573ce1e9e8b77bff8a26eae4c0763d4eea7698889210c45ba"
    ), "冻结UAV划分发生变化"
    assert sha(bmanifest) == (
        "d39d1f4322f9b8037ba83202eae30f549686ed249811cad6b391204fb632be68"
    ), "B候选清单发生变化"
    assert sha(cdtable) == json.loads(
        cdsummary.read_text()
    )["per_image_csv_sha256"], "C/D审计表哈希不符"

    training = sorted(
        (r for r in read_csv(manifest) if r["split_v1"] == "train"),
        key=lambda r: r["filename"],
    )
    assert len(training) == len({r["filename"] for r in training}) == 484
    assert all(r["platform"] == "UAV" for r in training)

    pool = []
    a_audit = []
    warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
    data = ROOT / "data/raw/CAS/Moxitaidi_UAV_0.6m"

    print("仅审计A的484张冻结训练影像，不读取验证或测试影像。", flush=True)
    with rasterio.Env(GDAL_PAM_ENABLED="NO"):
        for number, row in enumerate(training, 1):
            name = row["filename"]
            assert Path(name).name == name and "/" not in name and "\\" not in name
            image_path = data / "img" / name
            mask_path = data / "mask" / name
            with rasterio.open(image_path) as ds:
                image = ds.read()
            with rasterio.open(mask_path) as ds:
                mask = ds.read()
            assert image.shape == (3, 512, 512) and image.dtype == np.uint8, name
            assert mask.shape == (1, 512, 512) and mask.dtype == np.uint8, name
            label = mask[0]
            assert np.isin(label, (0, 1)).all(), name
            valid = valid_mask_v1(image, label)
            assert valid.dtype == np.bool_ and valid.shape == label.shape
            nv = int(valid.sum())
            assert nv > 0 and not ((~valid) & (label == 1)).any(), name

            rec = {
                "filename": name, "status": "ok",
                "img_path": str(image_path.relative_to(ROOT)),
                "mask_path": str(mask_path.relative_to(ROOT)),
                "img_sha256": sha(image_path), "mask_sha256": sha(mask_path),
                "full_positive_fraction": float((label == 1).mean()),
                "valid_positive_fraction": float(((label == 1) & valid).sum() / nv),
                "component": row["component"],
                "grid_row": row["grid_row"], "grid_col": row["grid_col"],
                "valid_pixels": nv,
            }
            a_audit.append(rec)
            pool.append(normalize(rec, "A", "Moxitaidi_UAV_0.6m"))
            if number % 100 == 0 or number == len(training):
                print(f"A训练区：{number}/484", flush=True)

    brows = read_csv(bmanifest)
    assert len(brows) == 234
    assert all(r["approved_for_training"].lower() == "false" for r in brows)
    bnames = {r["filename"] for r in brows}
    baudit = read_csv(btable)
    assert len(baudit) == 234
    assert {r["filename"] for r in baudit} == bnames
    for row in baudit:
        pool.append(normalize(row, "B", "Moxitaidi_SAT"))

    cdrows = read_csv(cdtable)
    assert len(cdrows) == 9917
    for row in cdrows:
        assert row["unit"] in ("C", "D")
        pool.append(normalize(row, row["unit"], row["source"]))

    keys = [(r["source"], r["filename"]) for r in pool]
    assert len(keys) == len(set(keys)), "训练池存在重复来源/文件名"

    selected = []
    allocations = []
    for unit, source, quota in QUOTAS:
        rows = sorted(
            (r for r in pool if r["unit"] == unit and r["source"] == source),
            key=lambda r: r["filename"],
        )
        assert len(rows) >= quota, f"{source}容量不足"
        groups = [[r for r in rows if r["stratum"] == s] for s in STRATA]
        counts = [len(g) for g in groups]

        # 最大余数法：保持各子域自己的分层比例。
        base = [quota * count // len(rows) for count in counts]
        remainder_order = sorted(
            range(5),
            key=lambda i: (-(quota * counts[i] % len(rows)), i),
        )
        for i in remainder_order[:quota - sum(base)]:
            base[i] += 1
        assert sum(base) == quota
        assert all(n <= capacity for n, capacity in zip(base, counts))

        for i, (group, count) in enumerate(zip(groups, base)):
            material = f"{SEED}|{unit}|{source}|{STRATA[i]}"
            subseed = int.from_bytes(
                hashlib.sha256(material.encode()).digest()[:8], "big"
            )
            chosen = random.Random(subseed).sample(group, count)
            selected.extend(chosen)
            allocations.append({
                "unit": unit, "source": source, "stratum": STRATA[i],
                "pool_count": len(group), "selected_count": count,
                "derived_sampling_seed": subseed,
            })

    selected.sort(key=lambda r: (r["unit"], r["source"], r["filename"]))
    assert Counter(r["unit"] for r in selected) == Counter(
        {"A": N, "B": N, "C": N, "D": N}
    )
    assert len({(r["source"], r["filename"]) for r in selected}) == 936
    assert {r["filename"] for r in selected if r["unit"] == "A"} <= {
        r["filename"] for r in training
    }
    assert {r["filename"] for r in selected if r["unit"] == "B"} == bnames

    # 核对最终候选仍对应审计过的文件。
    for number, row in enumerate(selected, 1):
        for kind in ("img", "mask"):
            assert sha(ROOT / row[kind + "_path"]) == row[kind + "_sha256"], (
                row["source"], row["filename"], kind, "审计后文件发生变化"
            )
        if number % 250 == 0 or number == len(selected):
            print(f"候选文件哈希复核：{number}/936", flush=True)

    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "a_train_pool_audit.csv", a_audit)
    write_csv(out / "allocation.csv", allocations)
    write_csv(out / "all_candidates.csv", selected)
    for unit in "ABCD":
        write_csv(
            out / f"{unit}_candidates.csv",
            [r for r in selected if r["unit"] == unit],
        )

    inputs = [manifest, bmanifest, btable, cdtable, cdsummary]
    sources = [
        Path(__file__),
        ROOT / "scripts/audit/e2_b_candidate_audit_v1.py",
        ROOT / "src/data/nodata_v1.py",
    ]
    record = {
        "status": "candidate_only_not_approved",
        "python": sys.version,
        "sampling_seed": SEED,
        "training_seeds_proposed": [17, 42, 123],
        "counts": dict(Counter(r["unit"] for r in selected)),
        "source_quotas": [
            {"unit": u, "source": s, "quota": n} for u, s, n in QUOTAS
        ],
        "sampling": (
            "Without replacement; source-proportional strata; largest remainder; "
            "ties follow stratum order; independent SHA256-derived seed per stratum."
        ),
        "stratification_variable": "provisional valid-region positive fraction",
        "input_sha256": {str(p.relative_to(ROOT)): sha(p) for p in inputs},
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sources},
        "output_sha256": {p.name: sha(p) for p in sorted(out.glob("*.csv"))},
        "limitations": [
            "All models are proposed to share these candidate manifests.",
            "B is retained in full; A/C/D are sampled without replacement.",
            "Stratum proportions are not matched across units.",
            "Positive-fraction distributions may differ between units.",
            "Source quotas and N=234 are unapproved examples.",
            "Existing A484 models are not A234 experiment results.",
            "No spatial isolation or registration checks were repeated.",
            "Four D sources lack assessed relative grids.",
            "Equal tile counts do not establish equal independent coverage.",
            "NoData applicability and label alignment remain qualifications.",
            "No training budget, validation policy, or training protocol frozen.",
            "No target validation/test imagery or labels read.",
            "No formal training is authorized by this candidate manifest.",
        ],
    }
    (out / "summary.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\n=== 候选清单生成完成，全部未批准 ===")
    print("各单元数量：", record["counts"])
    for unit, source, quota in QUOTAS:
        entries = [r for r in allocations if r["source"] == source]
        print(
            unit, source, "总配额", quota,
            "各层", [r["selected_count"] for r in entries],
        )
    print("输出目录：", out)

if __name__ == "__main__":
    main()
