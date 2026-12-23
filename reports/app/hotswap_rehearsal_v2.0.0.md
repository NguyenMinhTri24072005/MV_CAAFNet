# Biên bản diễn tập thay nóng cặp mô hình v2.0.0 (PLAN 20.3)

Sinh tự động bởi `tools/rehearse_hotswap.py` lúc 2026-12-23 20:11:03. Máy chủ `uvicorn` thật, bundle thật, ONNX Runtime CPU 4 luồng. Ca thử: một ca LUNA16 (`1.3.6.1.4.1.14519.5.2.1.6279.6001.952265563663939823135367733681`).

**Kết quả: đạt toàn bộ (15/15 mục).** Request nền trong lúc tráo: 430, lỗi: 0.

| | Bộ phát hiện | Bộ phân đoạn |
|---|---|---|
| v1 | `caafdet-luna16-scpm_baseline@1.0.0` | `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0` |
| v2 | `caafdet-luna16-scpm_full_aug3d_cos@2.0.0` | `caafseg-luna16-a3_gauss_prior@2.0.0` |

## Các mục kiểm

| Mục | Kết quả |
|---|---|
| Khởi động phục vụ cặp v1.0.0 | Đạt |
| v1.0.0 chạy thông detect → segment | Đạt |
| (a) Cả hai endpoint báo swapped = true | Đạt |
| (a) /api/v1/info trả D3@2.0.0 + a3_gauss_prior@2.0.0, interface_version 2 | Đạt |
| (a) detect → segment chạy thông, bán kính truyền từ Detector | Đạt |
| (a) Nhật ký máy chủ ghi has_radius = true cho lượt auto_detect của v2.0.0 | Đạt |
| (b) Cả hai endpoint từ chối (swapped = false) | Đạt |
| (b) Dịch vụ giữ nguyên cặp v2.0.0, /readyz = 200 | Đạt |
| (b) Phân đoạn cho đúng kết quả như trước khi thử tráo | Đạt |
| (c) Khôi phục nóng v1.0.0 | Đạt |
| (c) v1.0.0 phục vụ mặc định, v2.0.0 vẫn gọi được theo id@version | Đạt |
| (c) Tráo lại v2.0.0, kết quả phân đoạn trùng lượt trước | Đạt |
| Không request nền nào lỗi trong lúc tráo | Đạt |
| Cùng một tiến trình máy chủ từ đầu đến cuối | Đạt |
| 0 thay đổi ở app/frontend, app/deploy, openapi.json | Đạt |

## Các lần gọi reload

| Giây thứ | Bước | Endpoint | Kết quả | Đang phục vụ sau đó | Lỗi | Thời gian (giây) |
|---|---|---|---|---|---|---|
| 123,4 | (a) tráo v1.0.0 → v2.0.0 | `reload-registry` | đã tráo | `caafseg-luna16-a3_gauss_prior@2.0.0` | — | 0,67 |
| 123,4 | (a) tráo v1.0.0 → v2.0.0 | `reload-detect-registry` | đã tráo | `caafdet-luna16-scpm_full_aug3d_cos@2.0.0` | — | 14,98 |
| 406,5 | (b) registry trỏ tới bundle bị sửa 1 bit trong model.onnx | `reload-registry` | từ chối | `caafseg-luna16-a3_gauss_prior@2.0.0` | BundleError | 0,40 |
| 406,5 | (b) registry trỏ tới bundle bị sửa 1 bit trong model.onnx | `reload-detect-registry` | từ chối | `caafdet-luna16-scpm_full_aug3d_cos@2.0.0` | DetectorError | 0,73 |
| 425,8 | (c) khôi phục v1.0.0 | `reload-registry` | đã tráo | `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0` | — | 1,14 |
| 425,8 | (c) khôi phục v1.0.0 | `reload-detect-registry` | đã tráo | `caafdet-luna16-scpm_baseline@1.0.0` | — | 5,92 |
| 483,2 | (c) tráo lại v2.0.0 | `reload-registry` | đã tráo | `caafseg-luna16-a3_gauss_prior@2.0.0` | — | 1,20 |
| 483,2 | (c) tráo lại v2.0.0 | `reload-detect-registry` | đã tráo | `caafdet-luna16-scpm_full_aug3d_cos@2.0.0` | — | 14,42 |

## Luồng detect → segment

| Bước | Phát hiện (giây) | Ứng viên Top-1 (z, y, x), đường kính | Phân đoạn (giây) | Lát | Thể tích (mm³) |
|---|---|---|---|---|---|
| v1.0.0: detect → segment | 86,6 | (149, 429, 151), 6,2 mm | 9,64 | 141–157 | 168,8 |
| (a) v2.0.0: detect → segment trên ca đang mở | 258,8 | (149, 428, 151), 6,3 mm | 12,51 | 140–157 | 145,1 |

## Request nền trong lúc tráo

| Giai đoạn | Loại request | Số request | Lỗi | Chậm nhất (giây) | Đạt theo mô hình |
|---|---|---|---|---|---|
| tráo v1 → v2 | /readyz + /api/v1/info | 77 | 0 | 0,23 | `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0`: 12, `caafseg-luna16-a3_gauss_prior@2.0.0`: 65 |
| tráo v1 → v2 | phân đoạn click | 2 | 0 | 19,38 | `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0`: 1, `caafseg-luna16-a3_gauss_prior@2.0.0`: 1 |
| bundle hỏng → khôi phục → tráo lại | /readyz + /api/v1/info | 346 | 0 | 0,26 | `caafseg-luna16-a3_gauss_prior@2.0.0`: 168, `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0`: 178 |
| bundle hỏng → khôi phục → tráo lại | phân đoạn click | 5 | 0 | 31,88 | `caafseg-luna16-a3_gauss_prior@2.0.0`: 3, `caafseg-luna16-caaf_hausdorff-imp-karimi-aug-cos@1.0.0`: 2 |

Registry dùng để tráo, thư mục phiên và bundle hỏng nằm trong thư mục tạm và đã xóa sau khi chạy; `models/` chỉ được đọc.
