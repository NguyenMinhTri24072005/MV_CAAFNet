# Số tham số & tài nguyên mô hình (Phase 3.7)

Sinh bởi `10_colab_train.ipynb` — commit `17a46b3`, Tesla T4, PyTorch 2.14.1+cu130.

| Biến thể | Config | Số tham số | Tham số AAC | VRAM đỉnh batch 16 (GB) | AMP |
|---|---|---|---|---|---|
| ResUNet++ (SE) | `baseline_resunetpp` | 6,432,800 | 0 | 0.44 | False |
| PA | `pa_resunet` | 6,648,095 | 0 | 5.13 | False |
| CA | `ca_resunet` | 6,620,935 | 0 | 0.53 | False |
| PCAM tĩnh 0.5/0.5 | `pcam_dice` | 6,648,098 | 0 | 5.13 | False |
| CAAF (AAC thích nghi) | `caaf_hausdorff` | 6,651,732 | 3,634 | 5.13 | False |

## Tốc độ Hausdorff EDT (batch 16, `caaf_hausdorff`)

- Một bước train đầy đủ: **180.2 ms**; riêng `BoundaryAwareLoss` (gồm EDT trên CPU): **7.6 ms** = **4.2%**.
- ≤ 30% → không cần tối ưu EDT.
