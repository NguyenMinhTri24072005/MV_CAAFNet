"""Backend thử cho Playwright (SPECS §13.3, §16.3): FastAPI với bundle ONNX tổng hợp + CT NIfTI mẫu (1 nốt cầu r = 6 mm).

    cd app/frontend && uv run --project ../backend python tests/e2e/serve_backend.py

Dùng lại tiện ích test của backend (`app/backend/tests/conftest.py`) nên không cần trọng số thật. Ghi CÙNG một khối
cầu (tâm nốt tại voxel z=20, y=48, x=48; spacing z/y/x = 1,0 / 0,7 / 0,7 mm; hướng LPS đơn vị) ở 3 định dạng tải lên:

- `tests/e2e/.tmp/ct_sample.nii.gz` (NIfTI, qua `caafseg.nifti.write_nifti`);
- `tests/e2e/.tmp/ct_sample_dicom.zip` (series DICOM tổng hợp, mỗi lát một tệp, không có thông tin định danh thật);
- `tests/e2e/.tmp/ct_sample.mhd` + `ct_sample.raw` (MetaImage, dữ liệu thô không nén);

rồi chạy uvicorn ở cổng `E2E_BACKEND_PORT` (mặc định 8765).

Ngoài bundle phân đoạn thử (`registry.yaml`), sinh thêm **Detector 3D ONNX tổng hợp** (Phase 16, `Z9`) bằng
`app/backend/tests/detect_helpers.py` + `registry_detect.yaml` (stage production) trong cùng `models/`: backend tìm thấy
qua `MODEL_STORE/registry_detect.yaml` (không cần đặt `DETECT_REGISTRY_PATH`). Detector "trọng tâm khối đặc" chỉnh ngưỡng
cho CT mẫu (nốt 0 HU trên nền −800 HU): `t0 = 0,6` (chỉ voxel > −160 HU có trọng số), bán kính hằng 6 mm → tìm đúng
tâm nốt `(z, y, x) = (20, 48, 48)` trong 1 cửa sổ `96³` (vài trăm ms), không cần trọng số thật — Playwright kịch bản 3
(`detect.spec.ts`) chạy được cả Local lẫn CI `compose-e2e`.

Chế độ chỉ sinh dữ liệu (CI chạy e2e trên docker compose, SPECS §13.3 — xem `.github/workflows/ci.yml`):

    uv run --project app/backend python app/frontend/tests/e2e/serve_backend.py --prepare-only app/deploy/.e2e

ghi `<DIR>/models/` (bundle thử + `registry.yaml`, Detector thử + `registry_detect.yaml`, gắn vào container backend qua `MODEL_STORE_HOST` /
`REGISTRY_FILE_HOST`) và 3 CT mẫu vào `<DIR>/` (đặt cho Playwright qua `E2E_CT_FIXTURE` / `E2E_CT_DICOM_ZIP` /
`E2E_CT_MHD`), không chạy server.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[2] / "backend"
REPO_ROOT = BACKEND.parents[1]
for p in (str(REPO_ROOT), str(BACKEND)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("CAAFSEG_REPO_ROOT", str(REPO_ROOT))

import importlib.util  # noqa: E402

import uvicorn  # noqa: E402

# nạp tiện ích test của backend theo đường dẫn (ở gốc repo cũng có một conftest.py khác, không dùng `import conftest`)
_spec = importlib.util.spec_from_file_location("backend_test_utils", BACKEND / "tests" / "conftest.py")
_utils = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(_utils)  # type: ignore[union-attr]
sphere_volume, write_ct_nifti = _utils.sphere_volume, _utils.write_ct_nifti
write_dicom_series, zip_dir = _utils.write_dicom_series, _utils.zip_dir
write_registry, write_test_bundle = _utils.write_registry, _utils.write_test_bundle
_dspec = importlib.util.spec_from_file_location("backend_detect_helpers", BACKEND / "tests" / "detect_helpers.py")
_det = importlib.util.module_from_spec(_dspec)  # type: ignore[arg-type]
_dspec.loader.exec_module(_det)  # type: ignore[union-attr]

from caafseg.bundle import bundle_digest  # noqa: E402
from caafseg_api.main import create_app  # noqa: E402
from caafseg_api.settings import Settings  # noqa: E402

TMP = HERE / ".tmp"
SPACING_ZYX = (1.0, 0.7, 0.7)
ORIGIN_XYZ = (-20.0, -30.0, -40.0)
# Detector thử cho CT mẫu: nốt 0 HU → x = 1000 / 1400 ≈ 0,714 > t0; nhu mô −800 HU → 0,143 (trọng số 0)
DETECTOR_ONNX = {"t0": 0.6, "b": 0.03, "k": 300.0, "radius": 6.0}
DETECTOR_SCORE_THRESH = 0.5


def write_detector(store: Path) -> Path:
    """Bundle Detector tổng hợp + `registry_detect.yaml` (production) trong `store`; trả thư mục bundle."""
    d = _det.write_detector_bundle(store, meta=_det.detector_meta(score_thresh=DETECTOR_SCORE_THRESH), **DETECTOR_ONNX)
    _det.write_detect_registry(store / "registry_detect.yaml", [_det.detect_registry_entry(d)])
    return d


def write_fixtures(out: Path, hu) -> None:
    """Cùng khối HU, cùng spacing / gốc / hướng → voxel (z, y, x) giống hệt nhau sau khi backend đọc mọi định dạng."""
    import SimpleITK as sitk

    write_ct_nifti(out / "ct_sample.nii.gz", hu, spacing_zyx=SPACING_ZYX, origin=ORIGIN_XYZ)
    series = write_dicom_series(out / "dicom" / "series", hu, spacing_zyx=SPACING_ZYX, origin=ORIGIN_XYZ)
    zip_dir(series, out / "ct_sample_dicom.zip")
    shutil.rmtree(out / "dicom")
    img = sitk.GetImageFromArray(hu)
    img.SetSpacing(tuple(float(s) for s in SPACING_ZYX[::-1]))
    img.SetOrigin(ORIGIN_XYZ)
    sitk.WriteImage(img, str(out / "ct_sample.mhd"), useCompression=False)   # → ct_sample.mhd + ct_sample.raw


def prepare(out: Path) -> Path:
    """Xóa rồi ghi `out/models/` (bundle ONNX tổng hợp + `registry.yaml`, Detector tổng hợp + `registry_detect.yaml`, cả hai
    stage production) và 3 CT mẫu; trả MODEL_STORE."""
    if out.exists():
        shutil.rmtree(out)
    store = out / "models"
    d = write_test_bundle(store)
    write_registry(store, [{"id": "caafseg-test-threshold", "version": "0.0.1", "uri": "file://caafseg-test-threshold/0.0.1",
                            "sha256": bundle_digest(d), "stage": "production"}])
    write_detector(store)
    hu, _ = sphere_volume(spacing_zyx=SPACING_ZYX)
    write_fixtures(out, hu)
    return store


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--prepare-only"]:
        if len(argv) != 2:
            raise SystemExit("cách dùng: serve_backend.py --prepare-only <thư_mục_ra>")
        out = Path(argv[1]).resolve()
        prepare(out)
        print(f"đã ghi bundle thử + Detector thử + CT mẫu vào {out}")
        return
    store = prepare(TMP)
    settings = Settings(model_store=store, session_dir=TMP / "sessions", session_ttl_min=60, purge_interval_s=3600,
                        log_level="WARNING")
    if os.environ.get("E2E_AUTH") == "1":                     # `auth.spec.ts`: tài khoản thử chỉ tồn tại trong .tmp
        from caafseg_api.services.auth import AuthService

        settings.auth_enabled, settings.auth_dir = True, TMP / "auth"
        auth = AuthService(settings.auth_dir).open()
        for name, role in (("e2e.admin", "admin"), ("e2e.an", "doctor"), ("e2e.binh", "doctor")):
            auth.create_user(name, f"mat-khau-thu-{name}", role)
        auth.close()
    port = int(os.environ.get("E2E_BACKEND_PORT", "8765"))
    uvicorn.run(create_app(settings), host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
