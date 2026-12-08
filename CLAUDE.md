# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Reproduction of the CAAF-ResUNet paper (`docs/PDF/medicina-61-01126.pdf`) for lung-nodule segmentation on 64×64 CT patches from LIDC-IDRI and LUNA16. Goal: reproduce Tables 5, 6, 7 and Figures 2, 3. Code comments, docstrings, docs and error messages are in **Vietnamese** — keep new ones in Vietnamese for consistency.

Planning documents are the source of truth and code references them by section (e.g. `SPECS §6.1`, `Phụ lục A`):
- `docs/PLANNING/SPECS.md` — detailed spec organized Phase 0 → Phase 9 + Appendices A (CLI), B (notebooks), C (tests).
- `docs/PLANNING/PLAN.md` — phase plan, success criteria, run matrix, risks, gate checklists (`CP-*`) and the standard prompts for each gate. Post-thesis Phases 10–14 (external validation, inference library + model bundles, FastAPI/Next.js app, Docker/CI, model lifecycle) are specified but not yet coded; Phases 11–14 run in stages: **A** = runnable local app + clinical evaluation (`CP-10` → `CP-11` → `CP-12` → `CP-13A`), **B** = GHCR deployment + model lifecycle (`CP-13B` → `CP-14`), **C** = optional extensions `M1–M8` that never block a gate (SPECS §11–14.0b).
- `docs/PLANNING/OPEN_ISSUES.md` — ambiguity log (IDs like B3–B17); `docs/SPEC_REVIEW.md` — rationale for decisions; `docs/ISSUES/` — bug reports (e.g. `CP6_ISSUE_REPORT_2026-11-30.md` for P6-BUG1).

Config comments tag every value: `[P]` from the paper, `[A]` team assumption, `[F]` fix of a paper error. Preserve these tags when editing configs.

LUNA16 is a subset of LIDC-IDRI → never cross-train or merge the two datasets.

## Status & gate conventions

- Progress is tracked by gates in `PLAN.md`. **All gates through the final `CP-9` are signed (2026-12-07)**: 26 runs (18 LUNA16 incl. seeds 7/123 and 8C sensitivity `S1/S3/imp`, 8 LIDC-IDRI), `reports/` (tables 5–7, `seed_variance.md`, `sensitivity.md`, `stats/*.json`, figures) is committed. `README.md` holds the audited numbers and takes precedence over `reports/thesis_synthesis.md` (Gemini's synthesis, which has known numeric errors listed in the CP-9 note in `PLAN.md`). Current work is post-thesis: the LaTeX thesis in `docs/PDF/latex/` (user's untracked WIP — do not commit it unless asked) and an external clinical test set (see below).
- Several AI models audit and sign gates. **Claude Opus signs only `CP-7` and the final `CP-9`** (and fixes code via `Prompt *-FIX`); never tick `[x]` on other gates. When ticking, record real numbers and the date; if a criterion is not met, say so explicitly (e.g. CP-7 7.2 is a documented *waiver*: CAAF+Hausdorff ≈ baseline on the patient-level split), never tick it as if met.
- **Code freeze:** tag `v3.3-phase8-freeze` (commit `93ea34b`, pushed) fixes the training/evaluation code for all Phase 8 runs (all runs in a gate must share one commit). Do not change anything in `src/models`, `src/losses`, `src/data`, `src/train.py`, `src/evaluate.py`, `src/metrics.py` or `configs/` that could alter numerics while Phase 8 is running; if a change is unavoidable, raise it with the user first (it means re-tagging and possibly re-running). Post-hoc analysis code (`stats_test`, `report`, `visualize`) reads only CSV/JSON outputs and can change without breaking run consistency.
- Main tables use the `[P]` config (StepLR 30/0.1, no augmentation, λ = 1). Do not tune configs based on test results; performance experiments (scheduler, λ, Hausdorff mode, slice-level split) belong to Phase 8C.

## Workflow (v3.3): Hybrid Local (`uv`, `D:\` → `E:\`) = code + Phase 1/5 preprocessing, Colab `L4` = GPU compute, GitHub = transport

- **Local Windows**, managed with **`uv`** (not bare `pip`/`venv`): `.venv` is CPython `3.12.10` on SSD `E:\` (repo root), created with `uv venv --python 3.12.10` and installed with `uv pip install -r requirements-local.txt` (no torch). Every Python/pytest invocation goes through `uv run ...` (e.g. `uv run pytest -q`, `uv run python -m src.<module>`), never bare `python`/`pytest`. Beyond editing code/docs and running torch-free tests, the local machine now also runs Phase 1 (`build_index`, `tools/local_survey_and_prep.py`) and Phase 5 (`preprocess_luna16`/`preprocess_lidc`, `make_splits`, `pack_h5`) reading raw data from HDD `D:\` and writing index/interim/processed outputs to SSD `E:\`, via `--raw-dir`/`--out-dir`/`--index-dir` CLI overrides of the Colab-default paths in `configs/data.yaml`. Commit and `git push` to `github.com/NguyenMinhTri24072005/MV_CAAFNet` (private, branch `main`) when done.
- **Google Drive** (`DRIVE_ROOT = /content/drive/MyDrive/COMPUTER SCIENCE/NAM4_HK1_(2026-2027)/CT208E/MV_CAAFNet`): still the handoff point to Colab — holds raw data (`data/raw/{LUNA16,LIDC-IDRI}`, ~233 GB) and every GPU-stage output (`data/processed`, `experiments/`, generated `reports/`); locally produced `data/index`/`data/interim` get uploaded there once vetted.
- **Colab Pro**: each notebook clones/pulls the repo (token from Colab Secrets `GH_TOKEN`), then reads/writes on Drive. GPU `L4` Standard RAM is preferred over `A100`/`T4` for `10_`, `11_`, `12_` (tests with torch, train, evaluate, stats/figures); `00_`, `01_` (survey, preprocessing) are now optional fallbacks since Phase 1/5 normally run locally.

Consequences: GPU results are produced on Drive; the user pastes Colab logs into the chat or copies run folders to `experiments/<ds>/<run>/` locally. All 26 Phase 7–8 runs are currently copied under `experiments/{luna16,lidc}/` and backed up with a SHA-256 list at `D:\BACKUP\MV_CAAFNet\{experiments,reports}`; `src.report`/`src.stats_test` can be re-run locally on them. Never try to download the full raw dataset locally. Code changes reach Colab only after commit + push. `/data/` and `/experiments/` are gitignored (leading `/` so `src/data/` is still tracked). `data/processed/luna16/{train,val,test}.h5` exist locally, so leakage/metric checks can be recomputed without a GPU.

Torch is **not** installed locally: the 36 torch tests (e2e train/evaluate, models, losses on tensors) skip locally and must be confirmed on Colab before a gate. Local analysis of checkpoints/preds uses numpy/pandas/h5py only. When printing Vietnamese from scripts on the Windows console, run `uv run python -X utf8 ...` (`-I` ignores `PYTHONIOENCODING`; cp1252 otherwise raises `UnicodeEncodeError`).

## External clinical test set (NSCLC-Radiogenomics, in progress)

`tools/download_external_nsclc.py` pulls CT-only data from NCI IDC (`uv run --with idc-index python tools/download_external_nsclc.py [--estimate-only | --dry-run]`; idc-index is not in `requirements-local.txt`). Output goes to `D:\GG_1\...\DATASET\NSCLC-Radiogenomics\{SEG,CT}` plus `nsclc_seg_survey.csv` / `nsclc_selected.csv`. Key facts behind its design:
- Only the collection's original tumor SEGs count as ground truth (144, all R01/Stanford, SEMIAUTOMATIC, 1 segment, on CT); the 371 AIMI SEGs are AI-generated or lung+tumor 2-segment and are excluded. Selection uses IDC's `seg_index`, not SeriesDescription keywords.
- Inclusion criteria were fixed before any model run (do not tune them on results): slice thickness/spacing ≤ 2.5 mm, ≥ 3 positive slices, 2D equivalent diameter ≤ 30 mm, mask fits a 64×64 crop around the fixed 3D centroid with ≥ 5 px margin (mirrors `center_mode: 3d`, native spacing), all eligible patients. Dry-run result: 144 → 139 → 83 → **66 patients, 1,073 slices, ~9.1 GB CT**. Kernel/contrast/manufacturer are recorded for stratified reporting, not filtered.
- Not yet wired into `src/data` (no `preprocess_nsclc`); a single-reader GT and single-site cohort are limitations to state. LIDC-overlap check reads `data/index/ct_scans.csv`.

## Commands

All scripts are run as modules from the repo root through `uv run` (environment managed by `uv`, not bare `pip`):

```powershell
# One-time setup
uv venv --python 3.12.10
uv pip install -r requirements-local.txt

# Tests (torch-dependent tests auto-skip via pytest.importorskip when torch is absent)
uv run pytest -q
uv run pytest tests/test_config.py tests/test_ct_utils.py      # the ones meaningful locally
uv run pytest tests/test_losses.py -k hausdorff                # single test subset

# Data pipeline — Phase 1/5 run locally (D:\ raw → E:\ outputs); Colab notebooks 00/01 are an optional fallback
uv run python -m src.data.build_index --lidc-dir D:\...\LIDC-IDRI --luna16-dir D:\...\LUNA16 --out-dir data/index
uv run python -m src.data.preprocess_luna16 --out-dir data/interim/luna16 --limit 3     # --limit for debugging
uv run python -m src.data.preprocess_lidc   --out-dir data/interim/lidc --limit 3
uv run python -m src.data.make_splits --index data/interim/luna16/patches.csv --out data/splits/luna16.json
uv run python -m src.data.pack_h5 --interim-dir data/interim/luna16 --splits data/splits/luna16.json --out-dir <dir>

# Train / evaluate / report (GPU, normally on Colab L4)
uv run python -m src.train --config configs/caaf_hausdorff.yaml --dataset luna16 --data-dir <processed> --out-dir <experiments>
uv run python -m src.train ... --max-batches 2 --epochs 2        # smoke test
uv run python -m src.train ... --overfit-steps 150               # 1-batch overfit sanity check (must reach Dice > 95%)
uv run python -m src.train ... --resume
uv run python -m src.evaluate --run-dir <experiments>/luna16/caaf_hausdorff_s42 [--ckpt last|best] [--split test|val]
uv run python -m src.stats_test --a <A>/per_patch_metrics.csv --b <B>/per_patch_metrics.csv --out <json>
uv run python -m src.report --exp-root <experiments> --out-dir reports --ckpt last --seed 42
uv run python -m src.visualize --run-dirs <run_dir> --kind {loss,dotplot,diffmap,gradcam,weights}
```

## Architecture

### Config system (`src/utils.py`)
- 11 experiment configs in `configs/` declare `base: base.yaml` and only list differences; `load_config` deep-merges, rejects duplicate YAML keys, and raises `KeyError` on unknown keys from `--set a.b.c=value`. `base.yaml` defaults to `loss.hausdorff_mode: bidir_soft` ([F] N2/A9), `model.shortcut_kernel: 3` ([A] N4), `loss.bce_weight: 0.2` and `loss.boundary_warmup_epochs: 5` ([F] P6-BUG1).
- `configs/data.yaml` is separate (preprocessing/splitting params, Colab Drive paths overridden locally for Phase 1/5) and is consumed by `src/data/*` scripts, not by training.
- `src/utils.py` must stay torch-free (lazy torch import in checkpoint helpers) so `tests/test_config.py` runs locally. It therefore duplicates `DATASETS`, `MODEL_NAMES`, `AAF_MODES`, `LOSS_NAMES` — keep them in sync with `src/models` and `src/losses`.
- Run naming is deterministic (`make_run_name`): `{config_stem}_s{seed}`, plus ordered tokens for the 11 train shortcut flags (`model, aaf, loss, lam, ep, bs, lr, wd, amp|noamp, aug|noaug`) when they differ from the config, plus `set-<sha1[:6]>` for other `--set` overrides. A shortcut flag and the equivalent `--set` produce the same name.
- Each run dir `<out-dir>/<dataset>/<run_name>/` holds `config_resolved.yaml` (includes `dataset`, which evaluate/visualize read back), `overrides.json`, `commit.txt`, `env.json` (env + params by module), `env_history.jsonl` (start/resume events), `train_log.csv`, `train.log`, `last.pt` (full state, atomic each epoch), `best.pt` (weights only, saved when `val_dice` improves), and `eval_<split>_<ckpt>/` after evaluation. On `--resume` only `train.epochs` (and `train.progress_bar`) may differ from the resolved config.

### Model (`src/models/`)
`ResUNetFamily` in `caaf_resunet.py` is one network parameterized by `enc_attn` ∈ {`se`, `pa`, `ca`, `static`, `adaptive`}; all ablations (Tables 5–7) and the ResUNet++ baseline (`se`) are variants of it. `build_model(cfg)` picks via `model.name` and `aaf.mode`.
- Encoder: stem → RCM ×3 (stride 2), channels 32/64/128/256; an encoder-attention block after stem, RCM1, RCM2.
- `AAC` (`aac.py`) computes per-sample fusion weights `w = (w1 PA, w2 CA)` once from the stem output; the same `w` is reused at all three `AAF` blocks. `pa`/`ca`/`static` use constant `w`.
- `PAM`/`CAM` (`attention.py`, DANet style) compute energies/softmax in fp32 and return `gamma·out + x` with `gamma` initialised to 0. Because `w1 + w2 = 1`, `AAF` = `Conv3×3(x + w1·γ_PA·PAM' + w2·γ_CA·CAM')`: `w` and `gamma` are not separately identifiable, so read `mean_w1/w2` together with the learned `gamma` values.
- Decoder uses `AttentionModule` (not AAF, no sigmoid by default [A] N5); skip connections take features **before** AAF. ASPP bridge and ASPP before the 1×1 head.
- `forward` returns a dict: `prob`, `logits`, `w`, `feats` (`aaf1..3`, used by Grad-CAM).
- Cost: any model with PAM runs PAM at full 64×64 resolution (N = 4096) and is ~4–5× slower than the SE baseline on L4 (≈50 s vs ≈11 s per epoch, ~84 vs ~18 min per 100-epoch LUNA16 run); the Hausdorff EDT is only ~4% of a step. Budget Compute Units accordingly.

### Losses (`src/losses/`)
`BoundaryAwareLoss(cfg)` = Dice + λ·boundary_scale·boundary + bce_weight·BCEWithLogits, `loss.name` ∈ {`dice`, `dice+sobel`, `dice+laplacian`, `dice+hausdorff`}. Always computed in fp32 with autocast disabled.
- The BCE anchor (`bce_weight`) and the linear boundary warmup (`boundary_warmup_epochs`; `warmup_scale(epoch)` passed by `train.py` in the train phase only, `validate` always uses scale 1.0) are the [F] P6-BUG1 fixes; set either to 0 to disable.
- `forward` returns `(total, parts)` with `parts` = `dice`, `boundary`, `bce` (raw), `boundary_scale`, `boundary_term = λ·s·boundary`, `bce_term = bce_weight·bce`, `total` (so `total = dice + boundary_term + bce_term`), plus `d_pg`, `d_gp`, `empty_pred_frac` (NaN unless Hausdorff).
- Hausdorff uses the precomputed EDT `dist` stored in the `.h5` (`D_G` = 0 inside G) and a detached CPU EDT `D_P` of the thresholded prediction (`empty_value` 90.51 when empty), 3 modes via `loss.hausdorff_mode`. In `bidir_soft` the FN push vanishes once a pixel crosses 0.5 while the FP penalty stays active, which biases toward under-segmentation (lower Pred/GT, lower sensitivity).

### Training & evaluation (`src/train.py`, `src/evaluate.py`)
- Schedulers: `steplr` [P] (default), `plateau` (on `val_loss`, S6), `cosine`. `--overfit-steps` uses its own warmup + single-cosine LR, `weight_decay = 0` (unless `--lr` overrides) and exits non-zero if batch Dice ≤ 95%.
- `train_log.csv`: the 13 original columns stay first and in order (`epoch, lr, train_loss, train_dice_loss, train_boundary_loss, val_loss, val_dice, train_mean_w1, train_mean_w2, d_pg, d_gp, empty_pred_frac, seconds` — unprefixed `d_pg/d_gp/empty_pred_frac` are train-phase) followed by 16 appended columns (`train_bce_loss, train_boundary_scale, train_boundary_term, train_bce_term, val_dice_loss, val_boundary_loss, val_bce_loss, val_d_pg, val_d_gp, val_iou, val_sensitivity, val_specificity, val_miss_rate, val_dice_global, val_pred_gt_ratio, val_empty_pred_frac`). Only append new columns at the end (old logs remain a valid prefix; `truncate_log` rewrites the header on `--resume`). Phase 7 runs (commit `b609fe5`) have only the 13 original columns.
- `validate()` returns a dict of `val_*` values; `val_dice` (per-patch mean at `eval.threshold`) is still the `best.pt` criterion. `train.log` prints two lines per epoch (`epoch_log_lines`): train `total = dice + bnd×(λ·s) (term) + bce×α (term) [d_pg, d_gp]`, and val with the same breakdown plus Dice (global), IoU, Sens, Spec, Miss, Pred/GT, empty-pred rate. The tqdm bar goes to stderr and never into `train.log`.
- `evaluate` writes `eval_<split>_<ckpt>/`: `per_patch_metrics.csv` (sorted by `patch_id`, includes tp/fp/fn/tn, areas, `w1/w2`), `results.json` (`metrics` mean ± std, plus `summary` = `dice_global`, `dice_patient_mean`, `n_patients`, `pred_gt_ratio`, `empty_pred`, `empty_pred_pct`, `fp_per_patch`, `fn_per_patch`, `dice_lt_50`, plus `loss` = loss components on that split with scale 1.0), and `preds.npz` (`prob` float16, `pred_bin` thresholded from fp32 — re-thresholding the fp16 `prob` can differ by a few pixels, so use `pred_bin`). Test data is never evaluated inside the training loop.

### Data (`src/data/`)
Pipeline: `build_index` (DICOM headers only) → `preprocess_luna16` / `preprocess_lidc` (per-scan `_DONE` markers for resume; LUNA16 reads `.mhd` CT + LIDC DICOM-SEG masks mapped via world coordinates, matched 1-1 to `annotations.csv`) → `make_splits` (patient-level, 0% leakage, exactly 1,200 test patches) → `pack_h5` (`{train,val,test}.h5` with `image`, `mask`, `dist`, `patch_id`, `patient_id`, `area_px`, `diameter_mm`, `touches_border` + SHA-256 manifest). Arrays are `(Z, Y, X)`; `ct_utils` functions must not mutate inputs and write atomically. `H5SegDataset` loads everything into RAM; optional D4 augmentation is applied identically to image/mask/dist and is deterministic in `(seed, epoch, index)` — call `set_epoch` each epoch.
- LUNA16 split: train 5,978 patches / 455 patients, val 755 / 51, test 1,200 / 94; no empty GT masks. `patch_id` = `<patient>_sNN_nNN_zNNN`, i.e. several slices per nodule (test: 1,200 patches from 168 nodules).

### Metrics & statistics convention
Per-patch CSVs store metrics in `[0, 1]`; JSON summaries store percentages (`pred_gt_ratio` is a plain ratio). Dice: both empty → 1, prediction-only empty → 0; sensitivity/specificity NaN-safe and skipped in means. Test patches are clustered (~7 per nodule), so patch-level paired tests (`stats_test`: paired t + Wilcoxon) overstate the sample size; for claims about differences, also report nodule- or patient-level aggregates.

## Notebook ↔ CLI contract
`tests/test_notebooks_contract.py` parses each script's `build_parser()` via AST and checks that the 5 notebooks (`00_colab_data_survey`, `01_colab_preprocess`, `10_colab_train`, `11_colab_evaluate`, `12_colab_stats_figures`) expose 100% of the CLI parameters in their first (parameter) cell and pass only flags that exist, and that no tokens/secrets are hardcoded. When adding/removing/renaming a CLI flag, update `build_parser()`, the corresponding notebook, and SPECS Appendix A together.
