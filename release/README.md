# Code release v1.0: off-target training of UAV landslide segmentation

Accompanies the IGARSS 2027 full-paper submission *Threshold Collapse and Ranking Degradation under Off-Target Training:
UAV Landslide Segmentation at Two Co-Located Sites*. Released 2026-12-08.

The archive holds the code behind every number in the paper, the frozen protocol records, the split and manifest files,
and the result statistics. Raw imagery, pretrained weights, model checkpoints (about 16 GB) and the per-block test logit
histograms (about 190 MB) are not included; they are kept by the authors.

## Layout

| Path | Content |
| --- | --- |
| `student_project/` | Exact snapshot of the project repository at commit `c4b59a5` (2026-12-07): data audit, grid reconstruction, spatial split, N = 237 manifests, tile reader, NoData rule, models, loss, mosaic evaluation, spatial bootstrap. The pipeline imports these modules unchanged. Two untracked inputs the pipeline reads are added under `experiments/deeplab_n237_target_test_xYpsv4Wh/`. |
| `pipeline/` | Training, evaluation and statistics scripts, flat as on the run server, with the frozen protocol records and their inputs at the relative paths the scripts expect (`formal/` = Moxitaidi, `lx/` = Longxi). |
| `pipeline/report/` | Scripts that turn the statistics files into tables, and `posthoc_ap.py`. |
| `results_tables/` | Tables generated from the statistics files. |
| `environment/` | `pip freeze` of the run environment and a system record. |
| `weights_metadata/` | Configs, licences and SHA-256 of the pretrained weights (the weights are not shipped). |
| `tools/verify_release.py` | Checks every shipped script and input against the SHA-256 values in the frozen protocol records. |
| `MANIFEST.sha256` | SHA-256 of every file in the archive. |

Run `python tools/verify_release.py` from the archive root (standard library only). For v1.0 every shipped script and
dependency matches its frozen record; the files reported as "not shipped" are checkpoints, histograms, pretrained
weights and one stray untracked file in `src/data_audit/__pycache__/`.

## Paper item → scripts → outputs

| Paper item | Entry scripts (in `pipeline/`) | Frozen record | Output |
| --- | --- | --- | --- |
| Sites and scenarios (Table 1); Longxi co-location check | `longxi_coloc_probe.py`, `lx_inventory.py`, `lx_split.py`, `make_source_manifests.py`, `ab_label_agreement.py`, `imgprops.py`, `lx_imgprops.py` | — | `lx/split.csv`, `lx/units/*.csv`, `manifests/`, `ab_agreement.json`, `lx/imgprops.json` |
| Collapse, threshold rules, R, AP at Moxitaidi (Sec. 3.1–3.2) | `formal_train.sh` → `run_pretest_student.sh` → `formal_prepare.sh` → `run_qsens.sh` → `formal_prepare2.sh` → `formal_prepare3.sh` → `formal_prereg.py` → `formal_run_test.sh` | `formal/PREREGISTRATION.json` | `formal/test/STATS.json` |
| The same at Longxi | `lx_train.sh` (+ `lx_retry.sh`) → `lx_pre_pipeline.sh` → `lx_run_test.sh` | `lx/PREREGISTRATION.json` | `lx/test/STATS.json` |
| Per-cell R for both sites | `cells_unified.py` (stored histograms only) | — | `cells_unified.json` |
| LOC on deployment imagery, per-block optimal threshold, longer training, source held-out blocks | `step1_posthoc.py`, `step1_gpu.sh`, `step1b_sf.sh`, `lx_src_heldout.py`, `src_heldout.py` | `step1_rules.md`, `step1b_rules.md` | `step1_posthoc.json`, `lx/check_summary.json`, `lx/src_heldout.json`, `formal/src_heldout.json` |
| Few labelled blocks: fine-tuning vs threshold-only vs labelled-only (Sec. 3.3) | `ft_prereg.py --draft` → `ft_dry.sh` → `ft_prereg.py` → `ft_queue.sh` | `lx/FT_PREREG.json` | `lx/ft/FT_STATS.json` |
| Model A fine-tuned on the same blocks (Sec. 3.3) | `fta_dry.sh` → `fta_prereg.py` → `fta_queue.sh` | `lx/FTA_PREREG.json` | `lx/fta/FTA_STATS.json` |
| Near vs far labels, AdaBN after far fine-tuning (Sec. 3.3); TENT + source-prior quantile threshold (Sec. 3.4) | `mp_prepare.py` (block inventory) → `ca_dry.sh` → `ca_prereg.py` → `ca_queue.sh` | `lx/CA_PREREG.json` | `lx/ca/CA_STATS.json`, `lx/ca/CA_REPORT.md` |
| Replication at Moxitaidi (Sec. 3.3) | `cb_dry.sh` → `cb_prereg.py` → `cb_queue.sh` (started by `cb_after_ca.sh`) | `formal/CB_PREREG.json` | `formal/cb/CB_STATS.json`, `formal/cb/CB_REPORT.md` |
| AP after fine-tuning | `report/posthoc_ap.py` (stored histograms only) | — | `results_tables/posthoc_ap.json` |
| DINOv3 linear head | `dino_formal.py` (Moxitaidi), `lx_dino.py` (Longxi) | main records | the two `STATS.json` |

`mp_run.py`, `mp2_run.py` and their rule files are the validation-band method trials that motivated the confirmatory
tests; no number in the paper comes from them.

## How the pipeline works

- **Training.** DeepLabV3+ (ResNet-50) and SegFormer-B2 are fully fine-tuned from ImageNet weights: batch 8, Adam 1e-4,
  flips and 90° rotations, BCE + soft Dice inside the valid mask, a fixed 400 (DeepLab) or 200 (SegFormer) updates, last
  checkpoint. DINOv3 ViT-L/16 (SAT-493M) is frozen with a 1 × 1 linear head: batch 4, Adam 1e-3, 6,400 updates.
- **Evaluation.** Overlapping tiles are fused by averaging probabilities; for every 833-px block the script stores a
  histogram of logits for positive and negative pixels. IoU at any threshold, AP, the predicted/true positive ratio and
  every threshold rule are computed from these histograms, so the test band is read once per model.
- **Threshold rules.** 0.5; threshold chosen on the labelled validation blocks; source-prior quantile threshold;
  LOC (Logit-Otsu, SCALAR appendix C), estimated on the unlabelled target pool in the main records and on the
  deployment imagery in the step-1 check; the optimal threshold on test labels, global and per block (diagnostic only).
- **Cell metric.** R = 1 − |IoU_u(rule) − IoU_A(rule)| / |IoU_u(0.5) − IoU_A(0.5)|; collapse = predicted/true positive
  ratio below 0.3 at 0.5.
- **Fine-tuning with k blocks.** 100 updates from the off-target model, Adam 1e-4, batch 8, loss inside the labelled
  blocks, BatchNorm in train mode. TENT adapts only the normalisation affine parameters by entropy minimisation (100
  updates) on deployment imagery. AdaBN re-estimates BatchNorm statistics on deployment imagery.
- **Statistics.** Joint bootstrap over 833-px blocks and seeds (10,000 block draws, seed 20261127); decision rules are
  written in each frozen record before the test band is read.
- **Test-band discipline.** Each addendum is frozen with the SHA-256 of its scripts and inputs; each job writes an
  atomic "opened" marker before it reads test data and is never started again. The Longxi test band was read four times
  and the Moxitaidi test area twice, each time under a newly frozen record (`*/test/ACCESS_LOG.json`,
  `lx/TEST_OPENED.json`).

## Environment

Python 3.12.3, PyTorch 2.8.0+cu128 (CUDA 12.8), segmentation_models_pytorch 0.5.0, transformers 4.57.1, timm 1.0.31
(full list: `environment/requirements-freeze.txt`). Main runs: NVIDIA GeForce RTX 5090 (2026-12-07). Confirmatory tests:
NVIDIA RTX 6000D (2026-12-08). The container had a 25-core CPU quota; the queue scripts set `OMP_NUM_THREADS` to 4–6
when several jobs share the GPU.

## Data and weights (not redistributed)

- CAS Landslide Dataset, Zenodo record 10294997 (CC BY-NC 4.0). Subsets used: Moxitaidi (UAV 0.6 m, SAT), Longxi River
  (UAV, SAT), Jiuzhai valley (UAV 0.5 m), Mengdong, Hokkaido Iburi-Tobu, Palu, Lombok. Paths are resolved in
  `student_project/src/project_paths.py`.
- ResNet-50 ImageNet encoder via segmentation_models_pytorch; MiT-B2 (source recorded in
  `student_project/configs/protocols/current/segformer_mit_b2_imagenet_v1.json`); DINOv3 ViT-L/16 SAT-493M and
  LVD-1689M (gated on Hugging Face; licence and SHA-256 in `weights_metadata/`).

## Re-running

The scripts keep the absolute paths of the run server so that their hashes still match the frozen records:
`/root/autodl-tmp/landslide_project` (= `student_project/`) and `/root/autodl-tmp/supervisor_pilot` (= `pipeline/`).
Place or symlink the two folders there, create the environment at
`/root/autodl-tmp/landslide_project/.venv/torch-gpu`, and put data and weights where `project_paths.py` expects them.
Then run the entry scripts in the order of the table above, from `/root/autodl-tmp/supervisor_pilot`. Each `*_prereg.py`
refuses to overwrite a frozen record, and each queue skips jobs that already have a result or an opened marker: to
repeat a stage, use a fresh copy of the folder.

To regenerate the tables from the shipped statistics (no GPU, no data):

```
cd pipeline
python -X utf8 report/formal_report.py formal/test/STATS.json formal/x1_eval.json > ../results_tables/moxitaidi_main_tables.md
python -X utf8 report/lx_report.py lx/test/STATS.json > ../results_tables/longxi_main_tables.md
python -X utf8 report/ft_report.py lx/ft/FT_STATS.json > ../results_tables/longxi_fewlabel_tables.md
python -X utf8 report/fta_report.py lx/fta/FTA_STATS.json > ../results_tables/longxi_A_control_tables.md
```

`formal_report.py` and `lx_report.py` need numpy; the other two use the standard library and reproduce the shipped
tables byte for byte. The tables have Chinese headings, hence `-X utf8` on Windows consoles.

On Windows, extract the archive to a short folder (for example `D:\rel`): the longest path inside is 157 characters,
under `student_project/reproducibility/sources/`.

## Licence

The authors will choose the licence of the project code before public release. Third-party data and weights remain under
their own terms (see `LICENSES.md`).
