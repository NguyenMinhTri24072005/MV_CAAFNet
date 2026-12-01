"""Kiểm thử tích hợp đầu-cuối: make_splits → pack_h5 → train → resume → evaluate → stats_test → report → visualize.

Dữ liệu tổng hợp nhỏ trong `tmp_path` (12 bệnh nhân × 4 patch 64×64), không đụng `data/raw/`.
Mọi bước gọi đúng `main(argv)` của script như notebook gọi `python -m src.<module>`. Phần train /
evaluate / gradcam cần torch (chạy CPU: `--epochs 2 --batch-size 4 --max-batches 2`).
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import make_splits, pack_h5  # noqa: E402
from src.data.compute_edt import edt_from_mask  # noqa: E402
from src.data.preprocess_lidc import PATCH_COLUMNS  # noqa: E402
from src.utils import load_config, save_yaml  # noqa: E402

N_PATIENTS, PER_PATIENT, TEST_PATCHES = 12, 4, 4
RUNS = {"caaf": "caaf_hausdorff", "pcam": "pcam_hausdorff"}
TRAIN_COLUMNS = [
    "epoch", "lr", "train_loss", "train_dice_loss", "train_boundary_loss", "val_loss", "val_dice",
    "train_mean_w1", "train_mean_w2", "d_pg", "d_gp", "empty_pred_frac", "seconds",
    "train_bce_loss", "train_boundary_scale", "train_boundary_term", "train_bce_term",
    "val_dice_loss", "val_boundary_loss", "val_bce_loss", "val_d_pg", "val_d_gp",
    "val_iou", "val_sensitivity", "val_specificity", "val_miss_rate",
    "val_dice_global", "val_pred_gt_ratio", "val_empty_pred_frac",
]
VAL_METRIC_COLUMNS = ("val_dice", "val_iou", "val_sensitivity", "val_specificity", "val_miss_rate",
                      "val_dice_global", "val_empty_pred_frac")


# ---------------------------------------------------------------------------
# Chuỗi dữ liệu (không cần torch)
# ---------------------------------------------------------------------------
def write_interim(d: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    n = N_PATIENTS * PER_PATIENT
    yy, xx = np.mgrid[:64, :64]
    hu = rng.normal(-800, 40, (n, 64, 64))
    masks = np.zeros((n, 64, 64), np.uint8)
    rows = []
    for i in range(n):
        p, z = divmod(i, PER_PATIENT)
        r = int(rng.integers(4, 11))
        cy, cx = 32 + rng.integers(-5, 6, 2)
        disk = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        masks[i][disk] = 1
        hu[i][disk] = rng.normal(40, 25, int(disk.sum()))
        pid = f"LIDC-IDRI-{p + 1:04d}"
        rows.append({
            "patch_id": f"{pid}_s00_n00_z{z:03d}", "patient_id": pid, "series_uid": f"1.2.826.0.{p}", "scan_idx": 0,
            "nodule_idx": 0, "z": z, "cx": int(cx), "cy": int(cy), "n_readers": 4, "diameter_mm": 2 * r * 0.7,
            "diameter_2d_mm": 2 * r * 0.7, "area_nodule_px": int(disk.sum()), "area_union_px": int(disk.sum()),
            "n_other_nodules": 0, "touches_border": False, "spacing_x": 0.7, "spacing_y": 0.7, "spacing_z": 2.5,
            "mean_hu": float(hu[i][disk].mean()), "min_hu": float(hu[i][disk].min()), "std_hu": float(hu[i][disk].std()),
            "solidity": 1.0,
        })
    d.mkdir(parents=True)
    np.save(d / "patches_hu.npy", np.clip(np.rint(hu), -1000, 3000).astype(np.int16))
    np.save(d / "masks.npy", masks)
    pd.DataFrame(rows, columns=PATCH_COLUMNS).to_csv(d / "patches.csv", index=False)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    data_cfg = load_config(ROOT / "configs" / "data.yaml")
    data_cfg["split"]["test_patches"] = TEST_PATCHES
    cfg_path = save_yaml(data_cfg, root / "data_small.yaml")
    interim = root / "interim" / "luna16"
    write_interim(interim)
    splits = root / "splits" / "luna16.json"
    assert make_splits.main(["--index", str(interim / "patches.csv"), "--out", str(splits), "--config", str(cfg_path),
                             "--mode", "patient"]) == 0
    processed = root / "processed"
    drive = root / "drive" / "data" / "processed" / "luna16"
    assert pack_h5.main(["--interim-dir", str(interim), "--splits", str(splits), "--out-dir", str(processed / "luna16"),
                         "--config", str(cfg_path), "--copy-to-drive-dir", str(drive)]) == 0
    return {"root": root, "interim": interim, "splits": splits, "processed": processed, "drive": drive,
            "exp": root / "experiments", "reports": root / "reports"}


class TestDataChain:
    def test_make_splits_patient_no_leak(self, pipeline):
        s = json.loads(pipeline["splits"].read_text(encoding="utf-8"))
        assert s["mode"] == "patient" and len(s["test"]) == TEST_PATCHES
        pid = {k: {p.split("_s")[0] for p in s[k]} for k in ("train", "val", "test")}
        assert pid["train"].isdisjoint(pid["val"]) and pid["train"].isdisjoint(pid["test"]) and pid["val"].isdisjoint(pid["test"])
        assert s["stats"]["patient_overlap"] == {"train_val": 0, "train_test": 0, "val_test": 0}
        total = sum(len(s[k]) for k in ("train", "val", "test", "dropped"))
        assert total == N_PATIENTS * PER_PATIENT and len(s["val"]) > 0

    def test_pack_and_copy_to_drive(self, pipeline):
        import h5py

        for d in (pipeline["processed"] / "luna16", pipeline["drive"]):
            names = sorted(p.name for p in d.iterdir())
            assert names == sorted(["train.h5", "val.h5", "test.h5", "patches.csv", "luna16.json", "manifest.json"])
            assert pack_h5.verify_manifest(d) == {}
        s = json.loads(pipeline["splits"].read_text(encoding="utf-8"))
        for split in ("train", "val", "test"):
            with h5py.File(pipeline["drive"] / f"{split}.h5", "r") as h5:
                assert h5["image"].shape == (len(s[split]), 1, 64, 64)
                m, dist = h5["mask"][...], h5["dist"][...]
                assert all(np.array_equal(dist[i, 0], edt_from_mask(m[i, 0])) for i in range(len(m)))


# ---------------------------------------------------------------------------
# Chuỗi huấn luyện (torch, CPU)
# ---------------------------------------------------------------------------
def train_argv(p: dict, key: str, *extra: str, epochs: int = 2) -> list[str]:
    cfg = RUNS[key]
    return ["--config", str(ROOT / "configs" / f"{cfg}.yaml"), "--dataset", "luna16", "--data-dir", str(p["processed"]),
            "--out-dir", str(p["exp"]), "--run-name", f"{cfg}_s42", "--epochs", str(epochs), "--batch-size", "4",
            "--max-batches", "2", "--set", "data.num_workers=0", *extra]


def run_dir(p: dict, key: str) -> Path:
    return p["exp"] / "luna16" / f"{RUNS[key]}_s42"


def read_log(rd: Path) -> list[dict]:
    with open(rd / "train_log.csv", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def trained(pipeline):
    pytest.importorskip("torch")
    from src import train

    for key in RUNS:
        assert train.main(train_argv(pipeline, key)) == 0
    return pipeline


class TestTrainChain:
    def test_run_outputs(self, trained):
        import torch

        for key in RUNS:
            rd = run_dir(trained, key)
            for name in ("config_resolved.yaml", "overrides.json", "commit.txt", "env.json", "env_history.jsonl",
                         "train_log.csv", "train.log", "last.pt", "best.pt"):
                assert (rd / name).is_file(), f"{key}: thiếu {name}"
            cfg = load_config(rd / "config_resolved.yaml")
            assert cfg["dataset"] == "luna16" and cfg["train"]["epochs"] == 2 and cfg["train"]["batch_size"] == 4
            assert cfg["data"]["num_workers"] == 0
            assert cfg["loss"]["bce_weight"] == 0.2 and cfg["loss"]["boundary_warmup_epochs"] == 5  # [F] P6-BUG1
            ov = json.loads((rd / "overrides.json").read_text(encoding="utf-8"))
            assert ov["run_name"] == f"{RUNS[key]}_s42" and ov["dataset"] == "luna16"
            log = read_log(rd)
            assert list(log[0]) == TRAIN_COLUMNS
            assert [int(r["epoch"]) for r in log] == [1, 2]
            assert float(log[0]["lr"]) == pytest.approx(1e-4)
            assert all(np.isfinite(float(r["train_loss"])) and np.isfinite(float(r["val_dice"])) for r in log)
            assert np.isfinite(float(log[0]["d_pg"]))  # loss Hausdorff có log d_pg
            for r in log:
                # thành phần loss: total = dice + boundary_term + bce_term (train và val)
                tr = {k: float(r[k]) for k in ("train_loss", "train_dice_loss", "train_boundary_loss",
                                               "train_bce_loss", "train_boundary_scale", "train_boundary_term",
                                               "train_bce_term")}
                assert tr["train_loss"] == pytest.approx(
                    tr["train_dice_loss"] + tr["train_boundary_term"] + tr["train_bce_term"], rel=1e-4)
                assert tr["train_boundary_term"] == pytest.approx(
                    tr["train_boundary_scale"] * tr["train_boundary_loss"], rel=1e-4)
                assert tr["train_bce_term"] == pytest.approx(0.2 * tr["train_bce_loss"], rel=1e-4)
                assert float(r["val_loss"]) == pytest.approx(
                    float(r["val_dice_loss"]) + float(r["val_boundary_loss"]) + 0.2 * float(r["val_bce_loss"]),
                    rel=1e-4)
                assert np.isfinite(float(r["val_d_pg"])) and np.isfinite(float(r["val_d_gp"]))
                for k in VAL_METRIC_COLUMNS:  # metric val thang [0, 1]
                    assert 0.0 <= float(r[k]) <= 1.0, k
                assert float(r["val_miss_rate"]) == pytest.approx(1.0 - float(r["val_sensitivity"]), abs=1e-9)
                assert float(r["val_pred_gt_ratio"]) >= 0.0
            assert [float(r["train_boundary_scale"]) for r in log] == pytest.approx([0.2, 0.4])
            text = (rd / "train.log").read_text(encoding="utf-8")
            # warmup biên theo epoch (warmup = 5): epoch 1 → ×0.20, epoch 2 → ×0.40; có log bce, dòng val đầy đủ
            assert re.search(r"train [\d.]+ = dice [\d.]+ \+ bnd [\d.]+×0\.20 \(", text), key
            assert re.search(r"bnd [\d.]+×0\.40 \([\d.]+\) \+ bce [\d.]+×0\.20", text), key
            assert re.search(r"val +[\d.]+ = dice [\d.]+ \+ bnd [\d.]+×1\.00", text), key
            assert all(t in text for t in ("| IoU ", "| Sens ", "| Spec ", "| Miss ", "Pred/GT", "(gộp ")), key
            last = torch.load(rd / "last.pt", map_location="cpu", weights_only=False)
            assert {"epoch", "model", "optimizer", "scheduler", "scaler", "best_val_dice", "rng", "cfg"} <= set(last)
            assert last["epoch"] == 2 and {"python", "numpy", "torch", "loader"} <= set(last["rng"])
            best = torch.load(rd / "best.pt", map_location="cpu", weights_only=False)
            assert set(best) == {"epoch", "model", "best_val_dice", "cfg"}
            assert not {"optimizer", "scaler", "rng", "scheduler"} & set(best)
        w_caaf = float(read_log(run_dir(trained, "caaf"))[0]["train_mean_w1"])
        w_pcam = float(read_log(run_dir(trained, "pcam"))[0]["train_mean_w1"])
        assert 0 < w_caaf < 1 and w_pcam == pytest.approx(0.5)

    def test_resume_truncates_and_continues(self, trained):
        from src import train

        rd = run_dir(trained, "caaf")
        with open(rd / "train_log.csv", "a", encoding="utf-8", newline="") as fh:
            fh.write("3,0.5,9,9,9,9,0,0,0,0,0,0,0\n")  # dòng rác giả lập phiên bị ngắt
        assert train.main(train_argv(trained, "caaf", "--resume", epochs=3)) == 0
        log = read_log(rd)
        assert [int(r["epoch"]) for r in log] == [1, 2, 3]
        assert float(log[2]["train_loss"]) != 9.0
        # warmup biên không có trạng thái: resume ở epoch 3 tiếp đúng ×0.60
        assert re.search(r"bnd [\d.]+×0\.60 \(", (rd / "train.log").read_text(encoding="utf-8"))
        assert float(log[2]["train_boundary_scale"]) == pytest.approx(0.6)
        events = [json.loads(line)["event"] for line in (rd / "env_history.jsonl").read_text(encoding="utf-8").splitlines()]
        assert events == ["start", "resume"]
        assert load_config(rd / "config_resolved.yaml")["train"]["epochs"] == 3
        import torch

        assert torch.load(rd / "last.pt", map_location="cpu", weights_only=False)["epoch"] == 3
        assert train.main(train_argv(trained, "caaf", "--resume", epochs=3)) == 0  # đã đủ epoch → thoát sớm
        assert [int(r["epoch"]) for r in read_log(rd)] == [1, 2, 3]

    def test_resume_rejects_other_config_changes(self, trained):
        from src import train

        with pytest.raises(SystemExit):
            train.main(train_argv(trained, "pcam", "--resume", "--lr", "0.001"))

    def test_refuses_to_overwrite_without_resume(self, trained):
        from src import train

        rd = run_dir(trained, "pcam")
        before = (rd / "last.pt").stat().st_mtime_ns
        with pytest.raises(SystemExit):
            train.main(train_argv(trained, "pcam"))
        assert (rd / "last.pt").stat().st_mtime_ns == before

    def test_overfit_does_not_touch_run_dir(self, trained):
        from src import train

        rd = run_dir(trained, "pcam")
        snapshot = {p.name: p.stat().st_mtime_ns for p in rd.iterdir()}
        # 4 bước chưa đủ học thuộc batch → mã thoát 1 (Dice ≤ 95%) là hợp lệ; điều cần kiểm là run_dir không đổi
        assert train.main(train_argv(trained, "pcam", "--overfit-steps", "4")) in (0, 1)
        assert {p.name: p.stat().st_mtime_ns for p in rd.iterdir()} == snapshot

    def test_overfit_with_lr_override(self, trained):
        """`--lr` ghi đè → overfit dùng đúng lr/wd của config (không cosine); vẫn không tạo run_dir mới."""
        from src import train

        before = sorted(p.name for p in (trained["exp"] / "luna16").iterdir())
        assert train.main(train_argv(trained, "caaf", "--overfit-steps", "3", "--lr", "0.0005")) in (0, 1)
        assert sorted(p.name for p in (trained["exp"] / "luna16").iterdir()) == before

    def test_lr_overridden_detection(self):
        pytest.importorskip("torch")
        from src import train

        key = "train.optimizer.lr"
        assert not train.lr_overridden_in({"shortcuts": {}, "changed": {}, "set": []})
        assert not train.lr_overridden_in({"shortcuts": {}, "changed": {}, "set": ["train.optimizer.weight_decay=0"]})
        assert train.lr_overridden_in({"shortcuts": {key: 1e-4}, "changed": {}, "set": []})  # --lr trùng config
        assert train.lr_overridden_in({"shortcuts": {}, "changed": {key: {}}, "set": []})
        assert train.lr_overridden_in({"shortcuts": {}, "changed": {}, "set": [f"{key}=1e-3"]})

    def test_overfit_lr_schedule_profile(self):
        pytest.importorskip("torch")
        from src import train

        peak, floor = train.OVERFIT_PEAK_LR, train.OVERFIT_FLOOR_LR
        assert (peak, floor) == (2.5e-3, 1e-5)  # [F] CP6-FIX-v4
        lrs = [train.overfit_lr_at(t, 150, peak, floor) for t in range(1, 151)]
        assert lrs[0] == pytest.approx(0.2 * peak)
        assert lrs[9] == pytest.approx(peak)  # hết warmup 10 bước
        # không có pha giữ đỉnh: giảm ngặt ngay từ bước 11 tới sàn ở bước cuối (cosine một nhịp)
        assert all(b < a for a, b in zip(lrs[9:], lrs[10:]))
        assert lrs[79] == pytest.approx(0.5 * (peak + floor))  # giữa nhịp cosine (bước 80)
        assert lrs[-1] == pytest.approx(floor)
        for small_t in (1, 2, 4):
            vals = [train.overfit_lr_at(t, small_t, peak, floor) for t in range(1, small_t + 1)]
            assert all(floor <= v <= peak for v in vals)

    def test_validate_always_full_boundary_scale(self):
        """`validate` gọi criterion với boundary_scale = 1.0; `train_one_epoch` truyền đúng giá trị warmup."""
        torch = pytest.importorskip("torch")
        from src import train

        seen: dict[str, list[float]] = {"scale": []}

        class Crit:
            def __call__(self, out, batch, *, boundary_scale=1.0):
                seen["scale"].append(boundary_scale)
                total = out["prob"].mean() * 0 + 1.0
                nan = float("nan")
                return total, {"total": 1.0, "dice": 1.0, "boundary": 0.0, "bce": 0.0, "d_pg": nan, "d_gp": nan,
                               "empty_pred_frac": nan}

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.k = torch.nn.Parameter(torch.zeros(()))

            def forward(self, x):
                prob = torch.sigmoid(x + self.k)
                return {"prob": prob, "logits": x + self.k, "w": None}

        data = [{"image": torch.zeros(2, 1, 64, 64), "mask": torch.zeros(2, 1, 64, 64),
                 "dist": torch.zeros(2, 1, 64, 64)}] * 2
        model, dev = Model(), torch.device("cpu")
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        train.train_one_epoch(model, data, Crit(), opt, train.make_scaler(False), dev, False, None, None,
                              boundary_scale=0.4)
        assert seen["scale"] == [0.4, 0.4]
        seen["scale"].clear()
        vm = train.validate(model, data, Crit(), dev, False, 0.5, None)
        assert seen["scale"] == [1.0, 1.0]
        # mask rỗng, prob = sigmoid(0) = 0.5 ≥ ngưỡng → dự đoán toàn ảnh: Dice = 0, không rỗng, Spec = 0
        assert vm["val_loss"] == pytest.approx(1.0) and vm["val_dice_loss"] == pytest.approx(1.0)
        assert vm["val_dice"] == 0.0 and vm["val_iou"] == 0.0 and vm["val_specificity"] == 0.0
        assert vm["val_empty_pred_frac"] == 0.0 and vm["val_dice_global"] == 0.0
        assert np.isnan(vm["val_sensitivity"]) and np.isnan(vm["val_pred_gt_ratio"]) and np.isnan(vm["val_d_pg"])

    def test_scheduler_plateau(self, pipeline):
        """`train.scheduler.name=plateau` (N3): ReduceLROnPlateau, lưu/khôi phục state_dict qua last.pt."""
        pytest.importorskip("torch")
        import torch

        from src import train

        argv = train_argv(pipeline, "pcam", "--set", "train.scheduler.name=plateau") + [
            "--run-name", "pcam_plateau_s42",
        ]
        assert train.main(argv) == 0
        rd = pipeline["exp"] / "luna16" / "pcam_plateau_s42"
        cfg = load_config(rd / "config_resolved.yaml")
        assert cfg["train"]["scheduler"]["name"] == "plateau"
        last = torch.load(rd / "last.pt", map_location="cpu", weights_only=False)
        assert "best" in last["scheduler"] and "num_bad_epochs" in last["scheduler"]
        log = read_log(rd)
        assert [int(r["epoch"]) for r in log] == [1, 2]


# ---------------------------------------------------------------------------
# Đánh giá, thống kê, báo cáo, hình
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def evaluated(trained):
    from src import evaluate

    for key in RUNS:
        for ck in ("last", "best"):
            assert evaluate.main(["--run-dir", str(run_dir(trained, key)), "--data-dir", str(trained["processed"]),
                                  "--ckpt", ck]) == 0
    return trained


class TestEvaluateReportVisualize:
    def test_evaluate_outputs(self, evaluated):
        for key in RUNS:
            for ck in ("last", "best"):
                ed = run_dir(evaluated, key) / f"eval_test_{ck}"
                df = pd.read_csv(ed / "per_patch_metrics.csv")
                assert len(df) == TEST_PATCHES
                for m in ("dice", "iou", "sensitivity", "miss_rate", "specificity"):
                    v = df[m].dropna()
                    assert ((v >= 0) & (v <= 1)).all(), m
                res = json.loads((ed / "results.json").read_text(encoding="utf-8"))
                assert res["dataset"] == "luna16" and res["ckpt"] == ck and res["split"] == "test" and res["n"] == TEST_PATCHES
                for m, s in res["metrics"].items():
                    if s["mean"] is not None:
                        assert 0 <= s["mean"] <= 100, m
                assert res["mean_w1"] is not None
                s, lo = res["summary"], res["loss"]
                assert 0 <= s["dice_global"] <= 100 and s["n_patients"] >= 1 and 0 <= s["empty_pred"] <= TEST_PATCHES
                assert lo["total"] == pytest.approx(lo["dice"] + lo["boundary_term"] + lo["bce_term"], rel=1e-4)
                assert lo["d_pg"] is not None and lo["d_gp"] is not None  # caaf/pcam_hausdorff
                with np.load(ed / "preds.npz") as z:
                    assert z["prob"].dtype == np.float16 and z["pred_bin"].dtype == np.uint8
                    assert z["prob"].shape == (TEST_PATCHES, 64, 64)
                    assert z["patch_id"].tolist() == df["patch_id"].tolist()

    def test_stats_test(self, evaluated):
        from src import stats_test

        out = evaluated["reports"] / "stats" / "caaf_vs_pcam.json"
        a = run_dir(evaluated, "caaf") / "eval_test_last" / "per_patch_metrics.csv"
        b = run_dir(evaluated, "pcam") / "eval_test_last" / "per_patch_metrics.csv"
        assert stats_test.main(["--a", str(a), "--b", str(b), "--metric", "dice", "--out", str(out)]) == 0
        res = json.loads(out.read_text(encoding="utf-8"))
        assert res["n"] == TEST_PATCHES and res["unit"] == "%" and res["metric"] == "dice"

    def test_report_with_partial_runs(self, evaluated):
        from src import report

        out = evaluated["reports"]
        assert report.main(["--exp-root", str(evaluated["exp"]), "--out-dir", str(out), "--ckpt", "last", "--seed", "42",
                            "--include-sensitivity"]) == 0
        for name in ("compare_table5.md", "compare_table6.md", "compare_table7.md", "seed_variance.md", "sensitivity.md"):
            assert (out / name).stat().st_size > 0, name
        t6 = (out / "compare_table6.md").read_text(encoding="utf-8")
        assert "`caaf_hausdorff` vs `pcam_hausdorff`" in t6 and "15.91" in t6
        assert "caaf_hausdorff_s42" in (out / "sensitivity.md").read_text(encoding="utf-8")  # S2 best vs last

    @pytest.mark.parametrize(
        "kind, extra",
        [("loss", []), ("dotplot", []), ("diffmap", []), ("weights", []),
         ("gradcam", ["--layer", "aaf1"]), ("gradcam", ["--layer", "aaf2"]), ("gradcam", ["--layer", "aaf3"])],
    )
    def test_visualize_all_kinds(self, evaluated, kind, extra):
        from src import visualize

        out = evaluated["reports"] / "figures"
        before = set(out.glob("*.png")) if out.exists() else set()
        runs = [str(run_dir(evaluated, k)) for k in RUNS]
        assert visualize.main(["--run-dirs", *runs, "--kind", kind, "--out-dir", str(out),
                               "--data-dir", str(evaluated["processed"]), *extra]) == 0
        new = set(out.glob("*.png")) - before
        expected = 1 if kind == "loss" else 2  # loss: cả 2 run cùng loss dice+hausdorff → 1 hình
        assert len(new) == expected, sorted(p.name for p in new)
        for p in new:
            assert p.stat().st_size > 0 and p.read_bytes()[:4] == b"\x89PNG"
        if kind == "gradcam":
            assert all(extra[1] in p.name for p in new)
