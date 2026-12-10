# Release notes

## v1.0 (2026-12-08)

First release, frozen at paper submission.

- Student project snapshot: commit `c4b59a509b6405b267c302e3ae92d7747c911e10` (2026-12-07 03:23 +0800).
- Pipeline: 77 scripts from the dependency closure of the paper's entry points, the rule files of every stage, and the
  validation-band trial scripts (`mp_*`, `mp2_*`) for reference.
- Frozen records (SHA-256 of the record file):

| Record | Frozen (UTC) | SHA-256 | Jobs |
| --- | --- | --- | --- |
| `formal/PREREGISTRATION.json` (Moxitaidi main) | 2026-12-07 05:15:41 | `baba5a48…` | 249 test inferences |
| `lx/PREREGISTRATION.json` (Longxi main) | 2026-12-07 12:28:22 | `1766742c…` | 92 test inferences |
| `lx/FT_PREREG.json` (few-label fine-tuning) | 2026-12-07 15:31:40 | `dbed9664…` | 245 |
| `lx/FTA_PREREG.json` (A fine-tuned on the same blocks) | 2026-12-07 19:09:27 | `01d5829a…` | 70 |
| `lx/CA_PREREG.json` (confirmatory test A, Longxi) | 2026-12-08 17:16:00 | `52b5864b…` | 130 |
| `formal/CB_PREREG.json` (confirmatory test B, Moxitaidi) | 2026-12-08 17:22:38 | `9a0eb770…` | 72 |

- `tools/verify_release.py`: all shipped scripts and inputs match these records.

### Known limitations

- Scripts keep the absolute paths of the run server (see README, "Re-running").
- Checkpoints, logit histograms, pretrained weights and data are not shipped, so the statistics can be inspected but not
  recomputed from this archive alone.
- `report/posthoc_ap.py` was run inline on 2026-12-07; it is saved here with its input paths adapted to this layout and
  needs the step-2 histograms.
- The step-2 queue was restarted once with CPU thread limits (`lx/ft/RESTART_NOTE.txt`); no job was interrupted or run
  twice.
