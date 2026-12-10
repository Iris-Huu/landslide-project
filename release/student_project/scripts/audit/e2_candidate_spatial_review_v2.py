"""Review candidate geometry and byte-identical files; no image/test reads."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data_audit.e2_common import sha, read_csv, coverage

BASE = ROOT / "data/interim/splits/e2_equal234_candidates_v1"
OUT = ROOT / "data/interim/audits/e2_candidate_spatial_review_v2"
from src.data_audit.e2_common import GRIDS

def main():
    import argparse
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output_dir

    if OUT.exists():
        raise SystemExit(f"输出已存在，未覆盖：{OUT}")
    summary_path = BASE / "summary.json"
    plan = json.loads(summary_path.read_text())
    for name, expected in plan["output_sha256"].items():
        assert sha(BASE / name) == expected, f"候选输入发生变化：{name}"

    rows = read_csv(BASE / "all_candidates.csv")
    assert len(rows) == 936
    assert Counter(r["unit"] for r in rows) == Counter(dict.fromkeys("ABCD", 234))
    assert all(r["approved_for_training"].lower() == "false" for r in rows)

    spatial = []
    summaries = []
    input_hashes = {str(summary_path.relative_to(ROOT)): sha(summary_path)}
    grid_tables = {}

    for source, relative in GRIDS.items():
        path = ROOT / relative
        if path.is_file():
            table = read_csv(path)
            assert len(table) == len({r["filename"] for r in table}), source
            grid_tables[source] = {r["filename"]: r for r in table}
            input_hashes[relative] = sha(path)

    for source in sorted({r["source"] for r in rows}):
        selected = [r for r in rows if r["source"] == source]
        grid = grid_tables.get(source, {})
        mapped = []
        missing = []
        for row in selected:
            item = {
                "unit": row["unit"], "source": source,
                "filename": row["filename"],
                "component": "", "grid_row": "", "grid_col": "",
                "spatial_status": "unknown",
            }
            if row["filename"] in grid:
                g = grid[row["filename"]]
                assert all(g[k] != "" for k in ("component", "grid_row", "grid_col"))
                item.update(
                    component=g["component"],
                    grid_row=int(g["grid_row"]),
                    grid_col=int(g["grid_col"]),
                    spatial_status="existing_relative_grid",
                )
                mapped.append(g)
            else:
                missing.append(row["filename"])
            spatial.append(item)

        result = {
            "unit": selected[0]["unit"], "source": source,
            "selected_tiles": len(selected), "mapped_tiles": len(mapped),
            "unmapped_filenames": missing,
            "component_counts": dict(Counter(r["component"] for r in mapped)),
            "geometric_relative_coverage": coverage(mapped) if mapped else None,
            "interpretation": (
                "Local component coordinate accounting only; not independent "
                "ground area, effective sample size, or valid-pixel coverage."
            ),
        }
        summaries.append(result)

    # 仅使用冻结划分的坐标元数据，不打开验证/测试影像或mask。
    agrid = grid_tables["Moxitaidi_UAV_0.6m"]
    aselected = [
        agrid[r["filename"]] for r in rows if r["unit"] == "A"
    ]
    assert all(r["split_v1"] == "train" for r in aselected)
    separation = {}
    for split in ("val", "test"):
        reference = [r for r in agrid.values() if r["split_v1"] == split]
        min_gap = None
        overlaps = 0
        witness = None
        for a in aselected:
            for b in reference:
                if a["component"] != b["component"]:
                    continue
                # 512px footprints on 256px-step component grids.
                gap_x = abs(int(a["grid_col"]) - int(b["grid_col"])) * 256 - 512
                gap_y = abs(int(a["grid_row"]) - int(b["grid_row"])) * 256 - 512
                if gap_x < 0 and gap_y < 0:
                    overlaps += 1
                gap = max(0, gap_x, gap_y)
                if min_gap is None or gap < min_gap:
                    min_gap = gap
                    witness = [a["filename"], b["filename"]]
        separation[split] = {
            "overlapping_tile_pairs_same_component": overlaps,
            "minimum_chebyshev_footprint_gap_pixels_same_component": min_gap,
            "minimum_gap_pair": witness,
            "limitation": (
                "Geometric check within established components only; "
                "does not resolve unknown relationships across components."
            ),
        }

    # 文件SHA相同只证明文件字节相同；不能排除不同编码的重复影像。
    by_hash = defaultdict(list)
    for row in rows:
        by_hash[row["img_sha256"]].append({
            "unit": row["unit"], "source": row["source"],
            "filename": row["filename"], "mask_sha256": row["mask_sha256"],
        })
    duplicates = [
        {"image_sha256": digest, "members": members}
        for digest, members in by_hash.items() if len(members) > 1
    ]

    strata = {
        unit: dict(Counter(r["stratum"] for r in rows if r["unit"] == unit))
        for unit in "ABCD"
    }
    geometry = ROOT / "data/interim/provenance/satellite_B_geometry_candidates_v1.json"
    if geometry.is_file():
        input_hashes[str(geometry.relative_to(ROOT))] = sha(geometry)

    result = {
        "status": "candidate_spatial_review_only",
        "candidate_summary_sha256": sha(summary_path),
        "input_sha256": input_hashes,
        "source_sha256": {
            str(Path(__file__).relative_to(ROOT)): sha(Path(__file__)),
            "scripts/audit/e2_b_candidate_audit_v1.py":
                sha(ROOT / "scripts/audit/e2_b_candidate_audit_v1.py"),
        },
        "sources": summaries,
        "A_selected_vs_frozen_holdouts": separation,
        "candidate_image_byte_duplicate_groups": duplicates,
        "unit_stratum_counts": strata,
        "B_isolation": {
            "status": "existing_evidence_referenced_not_recomputed",
            "evidence_path": str(geometry.relative_to(ROOT)),
            "evidence_exists": geometry.is_file(),
        },
        "limitations": [
            "No target validation/test imagery or masks opened.",
            "No image files read; duplicate check uses candidate audit file hashes.",
            "Different file hashes do not establish different pixel content.",
            "Overlap coverage does not measure statistical independence.",
            "Unknown local-component relationships remain unresolved.",
            "D grids establish within-component relative geometry only; cross-component relations are unknown.",
            "C/D geographical mixtures and label distributions differ.",
            "Results do not identify a pure causal sensor/platform effect.",
            "B isolation was not independently recomputed.",
            "No training approval fields changed; no training launched.",
        ],
    }

    OUT.mkdir(parents=True, exist_ok=False)
    with (OUT / "candidate_coordinates.csv").open(
        "x", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(spatial[0]))
        writer.writeheader()
        writer.writerows(spatial)
    result["coordinates_sha256"] = sha(OUT / "candidate_coordinates.csv")
    (OUT / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("=== 候选空间分组与几何覆盖 ===")
    for item in summaries:
        cov = item["geometric_relative_coverage"]
        print(
            item["unit"], item["source"],
            "候选", item["selected_tiles"],
            "有网格", item["mapped_tiles"],
            "分组", item["component_counts"],
            "局部网格覆盖/切片像素和",
            f"{cov['union_over_sum']:.4%}" if cov else "未知",
        )
    print("\nA与冻结验证/测试区：")
    print(json.dumps(separation, ensure_ascii=False, indent=2))
    print("\n候选影像字节重复组数：", len(duplicates))
    for group in duplicates[:10]:
        print(json.dumps(group, ensure_ascii=False))
    print("\n各单元分层：")
    print(json.dumps(strata, ensure_ascii=False, indent=2))
    print("\n结果：", OUT)

if __name__ == "__main__":
    main()
