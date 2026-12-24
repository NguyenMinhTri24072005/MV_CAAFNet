# RUNBOOK — Chạy, cập nhật và khôi phục ứng dụng caafseg

> Công cụ nghiên cứu, không dùng cho chẩn đoán. Kết nối trong mạng nội bộ **chưa mã hóa**, nên chỉ dùng dữ liệu CT công khai và không dùng lại mật khẩu của tài khoản khác.

## 1. Chọn cách chạy

| Cách | Lệnh | Ai mở được | Đăng nhập | Khi nào dùng |
|---|---|---|---|---|
| **Một mình trên laptop** | `.\app\start.bat` | Chỉ laptop này | Không | Phát triển, thuyết trình trên chính laptop |
| **Option 1: laptop làm máy chủ** | `.\app\start_lan.bat` | Máy khác cùng Wi-Fi / LAN | Có | Dùng chung trong phòng, không cần Internet |
| **Option 2: mô hình trên Colab GPU** | `.\app\start_lan.bat https://<link>` | Như Option 1 | Có | Buổi demo ngắn cần quét nhanh |
| **Docker** | mục 5 | Tùy `HTTP_BIND` | Tùy `AUTH_ENABLED` | Máy chủ cố định trong mạng nội bộ |

Người dùng không phải cài gì, chỉ cần trình duyệt. Laptop chạy ba cách đầu cần `uv`, Node.js, `pnpm` và thư mục `models/` ở gốc dự án.

## 2. Option 1: laptop làm máy chủ nội bộ

1. Mở PowerShell ở thư mục dự án rồi chạy `.\app\start_lan.bat`.
2. Lần đầu, script hỏi tên và mật khẩu của **quản trị viên đầu tiên** (ít nhất 10 ký tự), rồi build giao diện khoảng 1–2 phút. Các lần sau bỏ qua hai việc này.
3. Script in địa chỉ dạng `http://192.168.x.x:3000`. Gửi địa chỉ đó cho người dùng cùng mạng.
4. Windows hỏi tường lửa cho Node.js thì chọn **Allow** với mạng riêng.
5. Quản trị viên đăng nhập, tạo tài khoản **bác sĩ** cho từng người ở trang quản trị. Tài khoản quản trị không mở được ca CT, nên người vừa quản trị vừa đọc ca cần hai tài khoản.
6. Dừng: đóng hai cửa sổ `caafseg backend` và `caafseg frontend`.

Mỗi lúc chỉ quét được một ca. Người thứ hai bấm quét khi máy đang bận sẽ được báo thử lại. Giữ laptop không ngủ và cắm sạc.

## 3. Option 2: mô hình trên Colab GPU

Chuẩn bị một lần:

- Colab Secrets: `GH_TOKEN`, `ADMIN_PASSWORD` (ít nhất 10 ký tự), thêm `NGROK_AUTHTOKEN` và `NGROK_DOMAIN` nếu muốn link cố định qua `ngrok` (gói miễn phí: 1 GB và 20.000 yêu cầu mỗi tháng). Mở một ca 300 lát là tải sẵn khoảng 66 MB ảnh, nên khi tập dượt hãy dùng `cloudflared`.
- Hai bundle `production` nằm trong thư mục `models/` của dự án trên Drive.
- Mã mới nhất đã có trên GitHub, vì notebook lấy mã từ đó.

Mỗi buổi:

1. Mở `notebooks/21_colab_demo_server.ipynb`, chọn GPU `T4`, chạy lần lượt các cell.
2. Chép lệnh `.\app\start_lan.bat https://…` mà notebook in ra, chạy trên laptop. Link mới nên giao diện được build lại.
3. Xong thì bấm Stop ở cell giữ máy chủ rồi chạy cell cuối để trả GPU.

**Giao diện chạy bằng Docker:** ghi `COLAB_URL=https://<link>` vào `app/deploy/.env` (link cố định thì chỉ ghi một lần), rồi chạy:

```powershell
docker compose -f app/deploy/compose.yaml -f app/deploy/compose.colab.yaml up -d --wait
```

**Colab ngắt giữa chừng:** nếu dùng Docker, chạy `docker compose -f app/deploy/compose.yaml up -d --wait` để về mô hình trên laptop. Nếu không, đóng cửa sổ `caafseg frontend`, chạy `.\app\start_lan.bat` không kèm link. Ca đang mở trên Colab sẽ mất, nên tải gói kết quả về trước. Tài khoản tạo trên Colab nằm ở `private/auth/auth.db` trên Drive, **tách khỏi** tài khoản trên laptop.

Kiểm nhanh trước buổi demo (đặt mật khẩu vào biến môi trường `CAAFSEG_PASSWORD` trước):

```powershell
uv run python tools/check_server_case.py --base-url http://localhost:3000 --ct <ca.zip> --username <tài khoản bác sĩ> --mode option2 --max-detect-s 10
```

## 4. Tài khoản và nhật ký

| Việc | Cách làm |
|---|---|
| Tạo, khóa tài khoản, đặt lại mật khẩu | Trang quản trị |
| Xem hoặc tải nhật ký (CSV) | Trang quản trị |
| Quên mật khẩu quản trị | Trong `app/backend`: `uv run python -m caafseg_api.users reset-password <tên>` |
| Xem danh sách tài khoản không cần đăng nhập | Trong `app/backend`: `uv run python -m caafseg_api.users list` |

- Dữ liệu nằm ở `data/auth/auth.db`, không vào git. Mất tệp này là mất cả tài khoản lẫn nhật ký. **Chưa có sao lưu tự động.**
- Nhật ký giữ 365 ngày (`AUDIT_RETENTION_DAYS`). Nhật ký ghi ai làm gì với ca nào, không ghi tên bệnh nhân, tên tệp hay ghi chú.
- Sai mật khẩu 5 lần thì tài khoản bị khóa 5 phút.
- Người có quyền trên máy chủ vẫn sửa được tệp nhật ký.

## 5. Docker trên máy chủ cố định

Image có sẵn mới nhất là `0.1.2` (2026-12-17), **chưa có** bộ phát hiện nốt, mô hình v2.0.0 và đăng nhập. Cần phát hành `app-v0.2.0` (mục 7) trước khi dùng phần này.

**Cài lần đầu.** Tải `compose.prod.yaml`, `Caddyfile`, `env.example` từ GitHub Release vào một thư mục, đổi tên `env.example` thành `.env`, rồi sửa trong `.env`:

- `MODEL_STORE_HOST`: thư mục chứa các bundle.
- `REGISTRY_FILE_HOST`: đường dẫn tới `registry.yaml`.
- Chép `registry_detect.yaml` **vào trong thư mục bundle**. Thiếu tệp này thì ứng dụng vẫn chạy nhưng nút quét bị tắt.

Chỉ dùng trên chính máy đó:

```bash
docker compose -f compose.prod.yaml pull
docker compose -f compose.prod.yaml up -d --wait
```

Cho máy khác trong mạng dùng: tạo quản trị viên **trước**, rồi đặt `AUTH_ENABLED=true` và `HTTP_BIND=0.0.0.0` trong `.env`, sau đó chạy lại `up`.

```bash
docker compose -f compose.prod.yaml run --rm backend python -m caafseg_api.users ensure-admin
```

Tài khoản nằm trong volume `sessions`. Lệnh `down` giữ nguyên, lệnh `down -v` **xóa hết** tài khoản và nhật ký.

**Nâng cấp ứng dụng:** ghi lại `APP_TAG` đang dùng, đổi sang bản mới, chạy `pull` rồi `up -d --wait`. Ca đang mở bị mất khi khởi động lại, nên báo người dùng tải gói kết quả trước.

**Khôi phục ứng dụng:** đặt `APP_TAG` về bản cũ rồi chạy lại hai lệnh đó. Image cũ còn trên máy nên thường không phải tải lại.

## 6. Cách đưa một mô hình mới vào sản phẩm

Đổi mô hình **không** cần build lại ứng dụng. Tiêu chí G1–G6: SPECS §14.2.

### Người nghiên cứu mô hình

1. Huấn luyện, chọn cấu hình trên tập `val`, xuất bundle, ghi vào registry với `stage: candidate`.
2. Viết model card `app/models/MODEL_CARD_<id>_v<version>.md`.
3. Chạy đánh giá ngoại viện cho đúng hai mô hình (Colab GPU) rồi chấm sáu cổng:

   ```bash
   cd app/backend
   python -m caafseg.eval.evaluate_bundle --kind seg --candidate <id>@<version> \
     --model-store <models> --run-suite --nsclc-dir <NSCLC> --lndb-dir <LNDb> --cache-dir <cache> \
     --clinical-dir <thư mục báo cáo> --internal-candidate <csv mới> --internal-baseline <csv cũ> --ops <ops.json>
   ```

   Bộ phát hiện dùng `--kind det`. `ops.json` là số đo trên máy tham chiếu: `{"segment_p95_s": …}` cho bộ phân đoạn, `{"peak_rss_mb": …, "max_detect_s": …}` cho bộ phát hiện.
4. **Không đạt thì dừng.** Không đổi tiêu chí sau khi đã xem kết quả.
5. Đạt thì mở Pull Request: đổi bundle mới sang `production`, bundle cũ sang `archived`, kèm hai tệp trong `app/models/promotions/` hoặc `promotions_detect/`. Nêu lý do thay nếu mô hình chỉ *không kém hơn*. Không đưa bảng từng nốt của LNDb vào git.

### Người duyệt (không phải người huấn luyện)

1. `model-validate` phải xanh. CI tính lại từng cổng từ số trong báo cáo, nhưng **không biết số đó có đúng với lần chạy thật hay không**.
2. Đối chiếu báo cáo với kết quả gốc của lần đánh giá, xem nhóm in kèm và lượt dùng LNDb, rồi mới gộp.

### Người vận hành

1. Chép bundle vào thư mục mô hình của máy chủ và cập nhật registry từ `main`.
2. Nạp lại: nhờ quản trị viên bấm nút ở trang quản trị, hoặc gọi API với `ADMIN_TOKEN`:

   ```bash
   curl -X POST -H "Authorization: Bearer $ADMIN_TOKEN" http://localhost:8080/api/v1/admin/reload-registry
   ```

   Bộ phát hiện dùng `reload-detect-registry`. Bundle hỏng thì máy chủ từ chối và giữ mô hình cũ. Với Docker, `git pull` thay tệp registry bằng tệp mới nên container vẫn thấy bản cũ; khi đó chạy `docker compose -f compose.prod.yaml up -d --force-recreate --wait backend` thay cho nạp lại.
3. Kiểm phiên bản đang chạy ở `/api/v1/info`, rồi chạy `tools/check_server_case.py` với một ca mẫu.

**Khôi phục mô hình:** đổi chỗ `production` và `archived` trong registry rồi nạp lại. Khôi phục trước, tìm nguyên nhân sau.

### Quản trị viên ứng dụng

Quản lý tài khoản, xem nhật ký, bấm nạp lại khi người vận hành yêu cầu. Không cần biết về mô hình.

## 7. Phát hành phiên bản ứng dụng

1. Sửa mã trên nhánh, mở Pull Request, đợi `ci` xanh, gộp vào `main`.
2. Tăng phiên bản ở `app/backend/caafseg_api/__init__.py` và `app/frontend/package.json`, sinh lại `openapi.json`.
3. Đẩy tag. `release.yml` build, quét lỗ hổng và đẩy image lên GHCR:

   ```bash
   git tag -a app-v0.2.0 -m "caafseg 0.2.0"
   git push origin app-v0.2.0
   ```
4. Trên máy chủ, làm theo phần nâng cấp ở mục 5.

## 8. Khi có sự cố

| Hiện tượng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| Máy khác không mở được địa chỉ | Tường lửa, hoặc Wi-Fi khách chặn các máy thấy nhau | Cho phép Node.js qua tường lửa; đổi sang Wi-Fi phát từ điện thoại |
| Địa chỉ hôm trước không vào được | IP của laptop đổi khi đổi mạng | Chạy lại `start_lan.bat` và gửi địa chỉ mới |
| Quét báo lỗi sau 6 phút | Ca lớn vượt hạn chờ 360 giây trên CPU yếu | Bấm trực tiếp vào nốt thay cho quét, hoặc dùng Option 2 |
| Nút quét bị tắt | Thiếu `registry_detect.yaml` hoặc bundle phát hiện | Xem log backend, kiểm thư mục mô hình |
| `Backend đang chạy mà KHÔNG bật đăng nhập` | Cửa sổ của `start.bat` còn mở | Đóng cửa sổ đó rồi chạy lại |
| Báo hết chỗ khi tải ca lên | Đủ `MAX_SESSIONS = 8` ca đang mở | Xóa ca đã xong, hoặc đợi ca tự hết hạn sau 60 phút |
| Option 2 báo không kết nối được | Notebook đã dừng hoặc link đã đổi | Chạy lại cell bật máy chủ, dùng link mới, hoặc quay về Option 1 |
