"""Phase 15–18 (Chặng D) — phát hiện nốt phổi tự động 3D `SCPM-Net` (SPECS §15, OPEN_ISSUES I5 `Z1–Z12`).

Module thuần NumPy/SimpleITK/SciPy (không import `torch`, dùng chung với `app/backend` — `Z8`):
`coords_3d`, `preprocess_3d`, `froc`, phần gán nhãn của `losses` và phần lấy mẫu của `dataset_3d`.
Phần cần `torch` (`model`, loss/huấn luyện/đánh giá/xuất bundle) import `torch` khi thực sự dùng.
"""
