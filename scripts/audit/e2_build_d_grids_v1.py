"""Reuse existing grid tools for four D sources without changing old scripts."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src/grid_reconstruction"))

import find_source_hv_candidates as hv
import build_source_grid as builder
import validate_source_grids as validator
from src.data_audit.e2_common import sha, read_csv

DATASETS = {
    "e2_mengdong": "Mengdong",
    "e2_hokkaido": "Hokkaido",
    "e2_palu": "Palu",
    "e2_lombok": "Lombok",
}
GRID = ROOT / "data/interim/reconstructed_grids"
OUT = ROOT / "data/interim/audits/e2_d_grid_build_v1"

def invoke(module, arguments):
    previous = sys.argv
    try:
        sys.argv = [module.__file__, *map(str, arguments)]
        module.main()
    finally:
        sys.argv = previous

def main():
    import argparse
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output_dir

    if OUT.exists():
        raise SystemExit(f"运行记录已存在，未覆盖：{OUT}")

    audit_path = ROOT / "data/interim/audits/e2_cd_candidate_audit_v1/per_image.csv"
    audit_summary = ROOT / "data/interim/audits/e2_cd_candidate_audit_v1/summary.json"
    assert sha(audit_path) == json.loads(
        audit_summary.read_text()
    )["per_image_csv_sha256"], "C/D审计表发生变化"
    audited = read_csv(audit_path)

    for key, source in DATASETS.items():
        paths = [
            GRID / f"{key}_hv_candidates_v1.csv",
            GRID / f"{key}_grid_coordinates_v1.csv",
            GRID / f"{key}_grid_conflicts_v1.csv",
            GRID / f"{key}_grid_summary_v1.json",
            GRID / f"{key}_grid_overlap_validation_v1.csv",
            GRID / f"{key}_grid_overlap_validation_v1.csv.partial",
        ]
        assert not any(p.exists() for p in paths), f"{source}已有输出，停止避免覆盖"
        assert (ROOT / "data/raw/CAS" / source / "img").is_dir(), source

    OUT.mkdir(parents=True, exist_ok=False)
    GRID.mkdir(parents=True, exist_ok=True)
    hv.DATASETS = DATASETS
    builder.DATASETS = DATASETS

    dependencies = [
        Path(__file__),
        Path(hv.__file__), Path(builder.__file__), Path(validator.__file__),
        ROOT / "src/grid_reconstruction/find_horizontal_vertical_matches.py",
        ROOT / "src/grid_reconstruction/validate_grid_overlaps.py",
        ROOT / "scripts/audit/e2_b_candidate_audit_v1.py",
    ]
    record = {
        "status": "started",
        "audit_csv_sha256": sha(audit_path),
        "source_sha256": {
            str(p.relative_to(ROOT)): sha(p) for p in dependencies
        },
        "datasets": {},
        "limitations": [
            "Relative 512px tile / 256px step reconstruction only.",
            "No absolute geolocation, resolution, or ground area inferred.",
            "Ambiguous matches are not automatically accepted.",
            "Cross-component relationships remain unknown.",
            "Image overlap validation does not validate label overlap.",
            "No training or validation split created.",
        ],
    }

    def save():
        path = OUT / "run.json"
        temporary = OUT / "run.json.tmp"
        temporary.write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    save()
    for key, source in DATASETS.items():
        item = {"status": "started"}
        record["datasets"][source] = item
        save()
        print(f"\n========== {source} ==========", flush=True)

        try:
            # 确认重建所读影像与本轮审计一致。
            rows = [r for r in audited if r["source"] == source]
            assert rows and all(r["status"] == "ok" for r in rows)
            image_dir = ROOT / "data/raw/CAS" / source / "img"
            actual = {p.name for p in image_dir.glob("*.tif")}
            assert actual == {r["filename"] for r in rows}, "影像清单不同"
            for row in rows:
                assert sha(ROOT / row["img_path"]) == row["img_sha256"], (
                    f"影像发生变化：{row['filename']}"
                )

            candidates = GRID / f"{key}_hv_candidates_v1.csv"
            invoke(hv, ["--dataset", key, "--output", candidates])
            edges = read_csv(candidates)
            item["candidate_status_counts"] = dict(Counter(r["status"] for r in edges))
            item["candidate_sha256"] = sha(candidates)

            if not any(r["status"] == "unique_candidate" for r in edges):
                item["status"] = "no_unique_edges"
                print("没有唯一半幅重叠边，不制造已验证网格。", flush=True)
                save()
                continue

            invoke(builder, [
                "--dataset", key, "--root", ROOT, "--output-dir", GRID,
            ])
            coordinates = GRID / f"{key}_grid_coordinates_v1.csv"
            overlap = GRID / f"{key}_grid_overlap_validation_v1.csv"
            invoke(validator, [
                "--images", image_dir,
                "--coordinates", coordinates,
                "--output", overlap,
            ])

            grid_summary = GRID / f"{key}_grid_summary_v1.json"
            item["grid_summary"] = json.loads(grid_summary.read_text())
            item["overlap_status_counts"] = dict(Counter(
                r["status"] for r in read_csv(overlap)
            ))
            item["output_sha256"] = {
                str(p.relative_to(ROOT)): sha(p)
                for p in (
                    coordinates,
                    GRID / f"{key}_grid_conflicts_v1.csv",
                    grid_summary, overlap,
                )
            }
            item["status"] = "within_component_image_overlaps_verified"
        except (Exception, SystemExit) as exc:
            item["status"] = "failed"
            item["error"] = f"{type(exc).__name__}: {exc}"
            print("该来源停止：", item["error"], flush=True)
        finally:
            save()

    record["status"] = "finished_with_qualifications"
    save()
    print("\n=== 四个D来源网格结果 ===")
    for source, item in record["datasets"].items():
        print(source, item["status"])
        if "grid_summary" in item:
            s = item["grid_summary"]
            print(
                "图块", s["image_count"],
                "连通组", s["component_count"],
                "最大组", s["largest_components"],
                "孤立图", s["isolated_images"],
                "冲突", s["conflict_count"],
            )
            print("重叠验证：", item["overlap_status_counts"])
        if "error" in item:
            print(item["error"])
    print("运行记录：", OUT / "run.json")

if __name__ == "__main__":
    main()
