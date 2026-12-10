# Step 1 post hoc analyses: rules fixed before computing (2026-12-07)

Both test sets were opened once (Moxitaidi 05:16 UTC, Longxi 12:28 UTC). None of the analyses below has been run.
They use the stored validation and test block histograms only (no inference on test tiles). All are reported as
post hoc. This file's SHA-256 is written into every output.

## 1. Label-free thresholds estimated on deployment imagery
- For every model, form the label-free score histogram of
  - (a) the validation band: sum of the label-0 and label-1 counts of the validation block histograms;
  - (b) the test band: the same, from the test block histograms (transductive, as SCALAR's inference-time
    recalibration).
- On each histogram compute:
  - **LOC** exactly as SCALAR Appendix C, using formal_common.otsu_scalar. The 0.01 logit histogram is placed on its
    [-40, 40] grid.
  - The **source-prevalence quantile** threshold, using formal_common.quantile with the model's source prevalence.
- Apply each threshold to the test band.
- **Cells**:
  - Longxi: the 5 preregistered collapsed cells.
  - Moxitaidi: DeepLab D, SegFormer D, DINO-lvd B (the post hoc cells of cells_unified).
- **Report** R(u - A), with A also thresholded by the same rule, and its joint block x seed bootstrap interval, next
  to the validation-threshold R and the pool LOC R.
- **Reading**:
  - **LOC works on deployment imagery** if the test-band LOC R is within 0.05 of the validation-threshold R, or
    above it, in at least 4 of the 5 Longxi cells.
  - **LOC insufficient even on deployment imagery** if it is more than 0.10 below in at least 4 of the 5.
  - **Mixed** otherwise.
  - The validation-band version is reported alongside, and read with the same cut-offs.

## 2. Per-block oracle upper bound (diagnostic, uses test labels)
- For every model, each 833-px test block takes the threshold that maximises its own IoU.
- TP, FP and FN are pooled over blocks.
- Report per cell the per-block-oracle R(u - A) next to the global-oracle R, and the A-unit gain.
- **Reading**:
  - If the per-block oracle R exceeds the global-oracle R by at least 0.30 in at least 4 of the 5 Longxi cells,
    write "much of the remaining loss is spatially varying calibration".
  - Otherwise write "the remaining loss is ranking loss (not recoverable by any threshold, global or per block)".

## 3. Label budget at Moxitaidi in the cell metric
- Same algorithm as the Longxi preregistration:
  - 16 validation blocks;
  - k = 1, 2, 4, 8, all;
  - 500 draws, seed 20261207;
  - draws without positives are redrawn.
- Targets: the DeepLab D and SegFormer D gaps to A.

## 4. Descriptive counts
- Collapsed off-target fine-tuned units (test predicted / true < 0.3), and collapsed models at Longxi.
- Arithmetic bound for Longxi B: training-label density relative to UAV labels on the same ground (0.62), times the
  test positive fraction, versus the observed predicted fraction.

## 5. Validation-only checks (no test data)
- **Longxi source held-out**:
  - predicted-positive fraction of each DeepLab and SegFormer model on held-out tiles of its own sources;
  - A uses pool tiles not in A;
  - B uses eligible SAT tiles not in B;
  - C and D use up to 60 positive tiles per source, outside the unit.
- **Training length and data volume**, DeepLab, seeds 17, 42 and 123, validation band only:
  - Longxi B and D at 1600 and 3200 updates with poly decay;
  - C_all and D_all (all available tiles of the off-target sources) at 3200 updates with poly decay, for both target
    sites.
  - Reading: **under-training or small-N artefact unlikely** if the mean validation predicted / true ratio stays
    below 0.3; otherwise report that the collapse depends on the training budget or data volume.
- **Longxi image sharpness**: grad and hf of imgprops.py, per unit and per source, and for the validation band.
