"""Audit C/D source images and masks; no training approval or target test access."""
import argparse
import csv
import json
import platform
import sys
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import rasterio
import scipy
from rasterio.errors import NotGeoreferencedWarning

from src.data_audit.e2_common import sha, read_csv, coverage
from src.data.nodata_v1 import valid_mask_v1
from src.data_audit.audit_nodata_candidate import find_candidate

SOURCES = (
    ("C", "Jiuzhai_UAV_0.5m", 1752, "jiuzhai_uav_05_grid_coordinates_v1.csv"),
    ("C", "Longxi_UAV", 2504, "longxi_uav_grid_coordinates_v1.csv"),
    ("D", "Longxi_SAT", 1769, "longxi_sat_grid_coordinates_v1.csv"),
    ("D", "Mengdong", 1155, None),
    ("D", "Hokkaido", 1484, None),
    ("D", "Palu", 817, None),
    ("D", "Lombok", 436, None),
)

def files(folder):
    return {
        p.name: p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    cas = ROOT / "data/raw/CAS"
    missing_dirs = [
        str(cas / source / folder)
        for _, source, _, _ in SOURCES
        for folder in ("img", "mask")
        if not (cas / source / folder).is_dir()
    ]
    if missing_dirs:
        raise SystemExit("尚未解压齐全，停止：\n" + "\n".join(missing_dirs))

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
    summaries = []

    fields = [
        "unit", "source", "filename", "status", "error",
        "img_path", "mask_path", "img_sha256", "mask_sha256",
        "image_shape", "image_dtype", "mask_shape", "mask_dtype",
        "label_values", "total_pixels", "positive_pixels",
        "full_positive_fraction", "provisional_valid_pixels",
        "provisional_excluded_pixels", "valid_positive_pixels",
        "valid_positive_fraction", "suspect_black_white_pixels",
        "suspect_positive_overlap",
    ]
    total_keys = (
        "total_pixels", "positive_pixels", "provisional_valid_pixels",
        "provisional_excluded_pixels", "valid_positive_pixels",
        "suspect_black_white_pixels", "suspect_positive_overlap",
    )

    with (out / "per_image.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()

        for unit, source, expected, grid_name in SOURCES:
            directory = cas / source
            images = files(directory / "img")
            masks = files(directory / "mask")
            names = sorted(set(images) | set(masks))
            good, errors = [], []

            print(
                f"\n{unit}/{source}：img={len(images)} mask={len(masks)} "
                f"预期配对={expected}", flush=True,
            )

            for number, name in enumerate(names, 1):
                rec = {
                    "unit": unit, "source": source, "filename": name,
                    "status": "ok", "error": "",
                }
                try:
                    for kind, mapping in (("img", images), ("mask", masks)):
                        path = directory / kind / name
                        rec[kind + "_path"] = str(path.relative_to(ROOT))
                        if name not in mapping:
                            raise FileNotFoundError(f"缺少{kind}：{name}")
                        rec[kind + "_sha256"] = sha(path)

                    with rasterio.Env(GDAL_PAM_ENABLED="NO"):
                        with rasterio.open(images[name]) as ds:
                            image = ds.read()
                        with rasterio.open(masks[name]) as ds:
                            mask = ds.read()

                    rec.update(
                        image_shape=str(list(image.shape)),
                        image_dtype=str(image.dtype),
                        mask_shape=str(list(mask.shape)),
                        mask_dtype=str(mask.dtype),
                    )
                    if image.shape != (3, 512, 512) or image.dtype != np.uint8:
                        raise ValueError("影像不是512×512三通道uint8")
                    if mask.shape != (1, 512, 512) or mask.dtype != np.uint8:
                        raise ValueError("mask不是512×512单通道uint8")

                    label = mask[0]
                    values = np.unique(label)
                    rec["label_values"] = "|".join(map(str, values.tolist()))
                    if not np.isin(values, [0, 1]).all():
                        raise ValueError(f"标签值异常：{values.tolist()}")

                    valid = valid_mask_v1(image, label)
                    suspect = find_candidate(image)
                    assert valid.dtype == np.bool_ and valid.shape == label.shape
                    assert suspect.dtype == np.bool_ and suspect.shape == label.shape
                    positive = label == 1
                    if ((~valid) & positive).any():
                        raise ValueError("既有规则意外排除正类")
                    nv = int(valid.sum())
                    if nv == 0:
                        raise ValueError("暂用规则下无有效像素")

                    pos = int(positive.sum())
                    vp = int((positive & valid).sum())
                    rec.update(
                        total_pixels=int(label.size),
                        positive_pixels=pos,
                        full_positive_fraction=pos / label.size,
                        provisional_valid_pixels=nv,
                        provisional_excluded_pixels=int(label.size - nv),
                        valid_positive_pixels=vp,
                        valid_positive_fraction=vp / nv,
                        suspect_black_white_pixels=int(suspect.sum()),
                        suspect_positive_overlap=int((suspect & positive).sum()),
                    )
                    good.append(rec)
                except Exception as exc:
                    rec["status"] = "error"
                    rec["error"] = f"{type(exc).__name__}: {exc}"
                    errors.append({"filename": name, "error": rec["error"]})

                writer.writerow(rec)
                if number % 250 == 0 or number == len(names):
                    stream.flush()
                    print(
                        f"{source}：{number}/{len(names)}，异常{len(errors)}",
                        flush=True,
                    )

            totals = {
                key: sum(rec[key] for rec in good) for key in total_keys
            }
            quantiles = {}
            for key in ("full_positive_fraction", "valid_positive_fraction"):
                quantiles[key] = (
                    dict(zip(
                        ("min", "q25", "median", "q75", "max"),
                        np.quantile(
                            [rec[key] for rec in good], [0, .25, .5, .75, 1]
                        ).tolist(),
                    )) if good else None
                )

            grid_result = {"status": "no_grid_assessed"}
            if grid_name:
                grid_path = ROOT / "data/interim/reconstructed_grids" / grid_name
                if grid_path.is_file():
                    grid_rows = read_csv(grid_path)
                    required = {"filename", "component", "grid_row", "grid_col"}
                    assert grid_rows and required.issubset(grid_rows[0]), grid_path
                    grid_names = [r["filename"] for r in grid_rows]
                    assert len(grid_names) == len(set(grid_names)), grid_path
                    good_names = {r["filename"] for r in good}
                    selected = [
                        r for r in grid_rows if r["filename"] in good_names
                    ]
                    grid_result = {
                        "status": "existing_relative_grid_only",
                        "path": str(grid_path.relative_to(ROOT)),
                        "sha256": sha(grid_path),
                        "successful_images_without_grid": sorted(
                            good_names - set(grid_names)
                        ),
                        "coverage": coverage(selected),
                        "limitation": (
                            "Geometric coverage grouped by local component IDs; "
                            "not a valid-pixel union, physical area, or proof "
                            "that different components are geographically disjoint."
                        ),
                    }
                else:
                    grid_result = {
                        "status": "expected_grid_missing",
                        "path": str(grid_path.relative_to(ROOT)),
                    }

            item = {
                "unit": unit, "source": source,
                "expected_pairs": expected,
                "image_files": len(images), "mask_files": len(masks),
                "paired_names": len(set(images) & set(masks)),
                "counts_match_expected": (
                    len(images) == len(masks) == expected
                    and set(images) == set(masks)
                ),
                "successful_pairs": len(good),
                "failed_or_unpaired_names": len(errors),
                "errors": errors,
                "labels": dict(Counter(r["label_values"] for r in good)),
                "zero_positive_images": sum(r["positive_pixels"] == 0 for r in good),
                "pixel_totals": totals,
                "pooled_full_positive_fraction": (
                    totals["positive_pixels"] / totals["total_pixels"]
                    if totals["total_pixels"] else None
                ),
                "pooled_provisional_valid_positive_fraction": (
                    totals["valid_positive_pixels"] / totals["provisional_valid_pixels"]
                    if totals["provisional_valid_pixels"] else None
                ),
                "fraction_quantiles": quantiles,
                "relative_grid": grid_result,
                "training_approval": "not_established_by_this_audit",
            }
            summaries.append(item)

    source_paths = [
        Path(__file__),
        ROOT / "scripts/audit/e2_b_candidate_audit_v1.py",
        ROOT / "src/data/nodata_v1.py",
        ROOT / "src/data_audit/audit_nodata_candidate.py",
    ]
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "scope": "Only listed C/D source images and masks; no target test data.",
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "rasterio": rasterio.__version__,
        },
        "source_sha256": {
            str(p.relative_to(ROOT)): sha(p) for p in source_paths
        },
        "per_image_csv_sha256": sha(out / "per_image.csv"),
        "sources": summaries,
        "limitations": [
            "NoData v1 is applied provisionally; applicability is not established.",
            "Suspect black/white regions are diagnostics, not invalid-area truth.",
            "Positive labels are preserved by the provisional validity rule.",
            "Image/mask readability does not establish semantic alignment.",
            "Tile pixel totals include overlap; no absolute area is inferred.",
            "No formal training eligibility or sampling scheme is approved.",
        ],
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\n=== C/D审计汇总 ===")
    for item in summaries:
        print(json.dumps({
            key: item[key] for key in (
                "unit", "source", "expected_pairs", "paired_names",
                "counts_match_expected", "successful_pairs",
                "failed_or_unpaired_names", "zero_positive_images",
                "pooled_full_positive_fraction",
                "pooled_provisional_valid_positive_fraction",
            )
        }, ensure_ascii=False))
        print(
            "疑似区域与正类重叠图块像素：",
            item["pixel_totals"]["suspect_positive_overlap"],
        )
        print("空间证据：", item["relative_grid"]["status"])
    print("\n结果目录：", out)

if __name__ == "__main__":
    main()
