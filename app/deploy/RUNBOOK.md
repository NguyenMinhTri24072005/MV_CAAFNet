# RUNBOOK — Chạy, cập nhật và khôi phục ứng dụng caafseg

> Công cụ nghiên cứu, không dùng cho chẩn đoán. Kết nối trong mạng nội bộ **chưa mã hóa**, nên chỉ dùng dữ liệu CT công khai và không dùng lại mật khẩu của tài khoản khác.

## 1. Chọn cách chạy

| Cách | Lệnh | Ai mở được | Đăng nhập | Khi nào dùng |
|---|---|---|---|---|
| **Một mình trên laptop** | `.\app\start.bat` | Chỉ laptop này | Không | Phát triển, thuyết trình trên chính laptop |
| **Option 1: laptop làm máy chủ** | `.\app\start_lan.bat` | Máy khác cùng Wi-Fi / LAN | Có | Dùng chung trong phòng, không cần Internet |
| **Option 2: mô hình trên Colab GPU** | `.\app\start_lan.bat https://<link>` | Như Option 1 | Có | Buổi demo ngắn cần quét nhanh |
| **Option 3: laptop quản lý, mượn GPU Colab** | mục 3b (Docker) | Như Option 1 | Có | Quét nhanh mà tài khoản và ca vẫn nằm trên laptop |
| **Docker** | mục 5 | Tùy `HTTP_BIND` | Tùy `AUTH_ENABLED` | Laptop (5.1) hoặc máy chủ cố định trong mạng nội bộ (5.2) |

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

**Giao diện chạy bằng Docker:** ghi `COLAB_URL=https://<link>` vào `app/deploy/.env` (link cố định thì chỉ ghi một lần). Cách cài, bật và tắt Docker ở mục 5.1. Lệnh bật:

```powershell
docker compose -f app/deploy/compose.yaml -f app/deploy/compose.colab.yaml up -d --wait
```

**Colab ngắt giữa chừng:** nếu dùng Docker, chạy `docker compose -f app/deploy/compose.yaml up -d --wait` để về mô hình trên laptop. Nếu không, đóng cửa sổ `caafseg frontend`, chạy `.\app\start_lan.bat` không kèm link. Ca đang mở trên Colab sẽ mất, nên tải gói kết quả về trước. Tài khoản tạo trên Colab nằm ở `private/auth/auth.db` trên Drive, **tách khỏi** tài khoản trên laptop (mục 4).

Kiểm nhanh trước buổi demo (đặt mật khẩu vào biến môi trường `CAAFSEG_PASSWORD` trước):

```powershell
uv run python tools/check_server_case.py --base-url http://localhost:3000 --ct <ca.zip> --username <tài khoản bác sĩ> --mode option2 --max-detect-s 10
```

## 3b. Option 3: laptop quản lý mọi thứ, chỉ mượn GPU Colab

Tài khoản, phân quyền, ca đang mở, mặt nạ và nhật ký nằm trong Docker trên laptop. Colab chỉ nhận ảnh CT, chạy hai mô hình rồi trả kết quả. **Colab tắt giữa chừng thì laptop tự quét bằng mô hình của nó**: không mất ca, không phải đổi lệnh, chỉ chậm hơn.

**Chuẩn bị một lần:**

1. Chạy khối lệnh sau trên laptop. Lệnh tạo khóa ngẫu nhiên, ghi vào `app/deploy/.env` và chép vào bộ nhớ tạm, không hiện khóa ra màn hình.

   ```powershell
   $k = [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N'); Add-Content app/deploy/.env "`nCOLAB_KEY=$k"; Set-Clipboard $k
   ```

2. Trên Colab, mở Secrets (biểu tượng chìa khóa), thêm secret tên `COLAB_KEY`, dán khóa vừa chép, bật quyền truy cập cho notebook. `GH_TOKEN`, `NGROK_AUTHTOKEN`, `NGROK_DOMAIN` dùng lại của mục 3.
3. `app/deploy/.env` có `COLAB_URL=https://<tên miền ngrok>` (dùng chung với mục 3).
4. Docker của laptop cần có tài khoản **bác sĩ** (mục 4.4), vì đăng nhập dùng kho của laptop chứ không phải kho trên Colab.

**Mỗi buổi:**

1. Tắt notebook 21 nếu đang chạy, vì hai notebook dùng chung tên miền ngrok. Mở `notebooks/22_colab_gpu_worker.ipynb`, chọn GPU `T4`, chạy lần lượt các cell.
2. Bật trên laptop:

   ```powershell
   docker compose -f app/deploy/compose.yaml -f app/deploy/compose.gpu.yaml up -d --wait
   ```

3. Khung "Gợi ý nốt tự động" hiện *Mô hình chạy trên GPU Colab*. Nếu hiện *GPU Colab chưa sẵn sàng* thì vẫn dùng được, nhưng quét bằng laptop.
4. Xong thì bấm Stop ở cell giữ dịch vụ và chạy cell cuối để trả GPU.

Bật laptop hay Colab trước đều được. Mở ca là ảnh CT được gửi sang Colab ngay (khoảng 90 MB cho 300 lát), nên đợi một lát rồi hãy bấm quét thì sẽ nhanh hơn. Vì sao backend không dùng được Colab: xem dòng `remote_down` hoặc `remote_fallback` trong log của backend (`reason`: `401 bad_worker_key` = hai khóa khác nhau, `đường hầm trả HTTP 404` = Colab chưa bật, `409 model_mismatch` = laptop và Colab dùng hai bản mô hình khác nhau).

## 4. Tài khoản và nhật ký

### 4.1. Đang dùng kho tài khoản nào

Mỗi nơi chạy backend có một kho tài khoản và nhật ký **riêng**. Tạo hay đổi mật khẩu ở nơi này không ảnh hưởng nơi khác.

| Cách chạy | Kho tài khoản | Lệnh quản lý |
|---|---|---|
| `start_lan.bat` không kèm link | `data/auth/auth.db` ở gốc dự án | Mục 4.3 |
| Docker, mô hình trên laptop hoặc Option 3 (mục 3b) | Volume Docker, đường dẫn `/sessions/_auth` | Mục 4.4 |
| Nối tới Colab, dù giao diện chạy bằng `start_lan.bat <link>` hay Docker | `/content/auth/auth.db` trên Colab, chép ra Drive ở `private/auth/auth.db` | Mục 4.5 |

**Khi đang nối với Colab, lệnh ở terminal hoặc Docker trên laptop không đổi được tài khoản Colab.** Lệnh vẫn báo thành công nhưng chỉ sửa kho của laptop.

### 4.2. Chọn cách làm

| Việc | Trang quản trị trên web | Lệnh trên laptop | Lệnh trên Colab |
|---|---|---|---|
| Xem danh sách | Có | `list` | Có |
| Tạo quản trị viên đầu tiên | Không | `ensure-admin` | Tự tạo từ secret `ADMIN_PASSWORD` |
| Thêm tài khoản | Có | `create` | Có |
| Đặt lại mật khẩu | Có | `reset-password` | Có |
| Khóa, mở khóa | Có | Chưa có | Có |
| Đổi vai trò, xóa hẳn | Chưa có | Chưa có | Chưa có |
| Xem, tải nhật ký (CSV) | Có | Chưa có | Chưa có |

- Trang quản trị luôn sửa đúng kho đang dùng, nên hãy ưu tiên cách này. Dòng lệnh dành cho lúc tạo quản trị viên đầu tiên hoặc quên mật khẩu quản trị.
- Người dùng tự đổi mật khẩu của mình bằng nút **Đổi mật khẩu** trên giao diện.
- Khóa thay cho xóa: người bị khóa bị đăng xuất ngay và không vào lại được, còn nhật ký vẫn rõ ai đã làm gì. Không khóa được quản trị viên cuối cùng.
- Cần đổi vai trò thì tạo tài khoản mới với vai trò đúng rồi khóa tài khoản cũ.

Quy tắc chung: tên đăng nhập dài 3–32 ký tự, gồm `a-z`, `0-9` và `.` `_` `-`; mật khẩu ít nhất 10 ký tự; vai trò là `doctor` (mở và đọc ca CT) hoặc `admin` (quản lý tài khoản, xem nhật ký, không mở được ca CT). Các ví dụ dưới dùng tên `bs.an`.

### 4.3. Laptop chạy bằng `start_lan.bat`

Vào thư mục backend trước:

```powershell
cd app/backend
```

Xem danh sách tài khoản, vai trò và trạng thái:

```powershell
uv run python -m caafseg_api.users list
```

Tạo quản trị viên đầu tiên (`start_lan.bat` tự gọi lệnh này; đã có quản trị viên thì lệnh không làm gì):

```powershell
uv run python -m caafseg_api.users ensure-admin
```

Thêm bác sĩ:

```powershell
uv run python -m caafseg_api.users create bs.an --role doctor
```

Thêm một quản trị viên nữa:

```powershell
uv run python -m caafseg_api.users create quantri2 --role admin
```

Đặt lại mật khẩu, kể cả khi quên mật khẩu quản trị:

```powershell
uv run python -m caafseg_api.users reset-password bs.an
```

- Mật khẩu được hỏi sau khi chạy lệnh và không hiện khi gõ. Không có tùy chọn ghi mật khẩu trên dòng lệnh, vì lịch sử lệnh sẽ lưu lại.
- Tài khoản mới dùng được ngay, không cần khởi động lại.
- Sau `reset-password`, đóng cửa sổ `caafseg backend` rồi chạy lại `start_lan.bat` để đăng xuất các phiên đang mở bằng mật khẩu cũ. Khởi động lại làm mất ca đang mở, nên tải gói kết quả trước.

### 4.4. Docker, mô hình trên laptop

Đứng ở gốc dự án. Các lệnh con giống mục 4.3, chỉ khác phần đầu:

```powershell
docker compose -f app/deploy/compose.yaml run --rm backend python -m caafseg_api.users list
```

```powershell
docker compose -f app/deploy/compose.yaml run --rm backend python -m caafseg_api.users ensure-admin
```

```powershell
docker compose -f app/deploy/compose.yaml run --rm backend python -m caafseg_api.users create bs.an --role doctor
```

```powershell
docker compose -f app/deploy/compose.yaml run --rm backend python -m caafseg_api.users reset-password bs.an
```

Sau `reset-password`, khởi động lại backend để đăng xuất các phiên cũ (ca đang mở sẽ mất):

```powershell
docker compose -f app/deploy/compose.yaml restart backend
```

- Máy chủ cố định dùng `compose.prod.yaml` thì thay tên tệp sau `-f`.
- Không thêm `compose.colab.yaml` vào các lệnh này: khi đó dịch vụ `backend` chỉ là bộ chuyển tiếp, không có công cụ tài khoản.
- `docker compose down` giữ tài khoản; `docker compose down -v` **xóa hết** tài khoản và nhật ký.

### 4.5. Nối với Colab

**Cách 1, trên web (nên dùng).** Mở giao diện trên laptop, đăng nhập bằng tài khoản quản trị của Colab, vào trang quản trị. Không phải dừng notebook.

**Cách 2, trong notebook 21** (khi quên mật khẩu quản trị). Bấm Stop ở cell giữ máy chủ (backend và đường hầm vẫn chạy), tạo ô mới, chạy đoạn cần dùng rồi chạy lại cell giữ máy chủ. Cell "Tài khoản & nhật ký" phải đã chạy trong phiên này.

Xem danh sách:

```python
for u in auth.users():
    print(u.username, u.role, "đang dùng" if u.active else "đã khóa")
```

Thêm tài khoản:

```python
import getpass
from caafseg_api.services.auth import SYSTEM_USER

ten, vai_tro = "bs.an", "doctor"          # vai trò: "doctor" hoặc "admin"
auth.create_user(ten, getpass.getpass("Mật khẩu: "), vai_tro)
auth.record(SYSTEM_USER, "account", detail=f"tạo {ten} ({vai_tro}) từ notebook")
save_auth()
```

Đặt lại mật khẩu:

```python
import getpass
from caafseg_api.services.auth import SYSTEM_USER

ten = "admin"
auth.set_password(auth.require_user(ten), getpass.getpass("Mật khẩu mới: "))
auth.record(SYSTEM_USER, "account", detail=f"đặt lại mật khẩu {ten} từ notebook")
save_auth()
```

Khóa hoặc mở khóa:

```python
from caafseg_api.services.auth import SYSTEM_USER

ten, dang_dung = "bs.an", False           # False = khóa, True = mở khóa
auth.set_active(auth.require_user(ten), dang_dung)
auth.record(SYSTEM_USER, "account", detail=f"{'mở khóa' if dang_dung else 'khóa'} {ten} từ notebook")
save_auth()
```

- Dòng `save_auth()` chép kho tài khoản ra Drive. Thiếu dòng này thì thay đổi có thể mất khi Colab ngắt.
- Thay đổi làm trên web được chép ra Drive mỗi 5 phút và khi bấm Stop ở cell giữ máy chủ. Bấm Stop trước khi ngắt Colab để chắc chắn đã lưu.
- Đặt lại mật khẩu bằng ô code không đăng xuất phiên đang mở. Muốn đăng xuất hết, chạy lại cell bật backend; ca đang mở sẽ mất và link `cloudflared` sẽ đổi.
- Sửa secret `ADMIN_PASSWORD` **không** đổi mật khẩu của quản trị viên đã có. Secret này chỉ dùng để tạo quản trị viên lần đầu.
- Không ghi mật khẩu thẳng vào ô code, vì notebook có thể được lưu hoặc chia sẻ.

### 4.6. Lưu ý chung

- Mất tệp `auth.db` là mất cả tài khoản lẫn nhật ký. **Chưa có sao lưu tự động** cho kho trên laptop. Tệp này không vào git.
- Sai mật khẩu 5 lần thì tài khoản bị khóa 5 phút.
- Nhật ký giữ 365 ngày (`AUDIT_RETENTION_DAYS`). Nhật ký ghi ai làm gì với ca nào, không ghi tên bệnh nhân, tên tệp hay ghi chú. Thay đổi bằng dòng lệnh được ghi với người thực hiện là hệ thống, vì dòng lệnh không biết ai đang ngồi trước máy.
- Người có quyền trên máy chủ vẫn sửa được tệp nhật ký.

## 5. Docker

### 5.1. Trên laptop: bật, tắt, kiểm tra

Mọi lệnh chạy ở gốc dự án, và Docker Desktop phải đang mở (báo **Engine running**).

**Cài lần đầu:**

1. Tạo `app/deploy/.env`. `HTTP_BIND=0.0.0.0` cho máy khác trong mạng mở được; chỉ dùng trên laptop thì đổi thành `127.0.0.1`. Lệnh này ghi đè tệp cũ, nên đã có `.env` thì bỏ qua.

   ```powershell
   Set-Content app/deploy/.env "HTTP_BIND=0.0.0.0", "HTTP_PORT=8080", "AUTH_ENABLED=true", "DETECT_TIMEOUT=900s"
   ```

2. Build. Chạy lại lệnh này mỗi khi mã nguồn thay đổi.

   ```powershell
   docker compose -f app/deploy/compose.yaml build
   ```

3. Tạo quản trị viên đầu tiên (mục 4.4).

Hai danh mục mô hình `registry.yaml` và `registry_detect.yaml` được đọc thẳng từ `app/models/`, không phải chép đi đâu. Trước đây hướng dẫn này có bước chép `registry_detect.yaml` vào `models/`; nếu còn bản chép đó thì nên xóa, vì khi chạy không qua Docker (`start.bat`) ứng dụng ưu tiên nó hơn bản trong git.

**Bật, mô hình trên laptop:**

```powershell
docker compose -f app/deploy/compose.yaml up -d --wait
```

**Bật, mô hình trên Colab** (notebook 21 đang chạy, `COLAB_URL` đã có trong `.env`, xem mục 3):

```powershell
docker compose -f app/deploy/compose.yaml -f app/deploy/compose.colab.yaml up -d --wait
```

**Bật, laptop quản lý và mượn GPU Colab** (notebook 22 đang chạy, xem mục 3b):

```powershell
docker compose -f app/deploy/compose.yaml -f app/deploy/compose.gpu.yaml up -d --wait
```

Mở `http://localhost:8080`; máy khác cùng mạng mở `http://<IP laptop>:8080`. Muốn đổi giữa các chế độ thì chạy thẳng lệnh bật của chế độ kia, không cần tắt trước. Đổi từ laptop sang Colab làm mất ca đang mở trên laptop.

**Tắt**, dùng chung cho mọi chế độ:

```powershell
docker compose -f app/deploy/compose.yaml down
```

- Tài khoản và nhật ký vẫn còn. Nếu mô hình chạy trên laptop thì ca đang mở sẽ mất, nên tải gói kết quả trước.
- **Không thêm `-v`**: `down -v` xóa hết tài khoản và nhật ký của Docker.
- Muốn trả lại RAM: bấm chuột phải biểu tượng Docker ở khay hệ thống, chọn **Quit Docker Desktop**.
- **Đang nối Colab:** tắt Docker không tắt Colab, GPU vẫn chạy. Bấm Stop ở cell giữ máy chủ, đợi báo đã chép tài khoản ra Drive, rồi chạy cell cuối để trả GPU.

**Kiểm tra đang chạy hay đã tắt** (đã tắt hết khi không còn dòng `caafseg-…`):

```powershell
docker ps
```

**Xem log của backend** (bấm `Ctrl+C` để thoát, máy chủ vẫn chạy):

```powershell
docker compose -f app/deploy/compose.yaml logs -f backend
```

Các dịch vụ không tự bật lại sau khi khởi động máy; phải gõ lại lệnh bật.

**Chạy y hệt trên máy khác** (máy x64 có Docker Desktop, không cần mã nguồn, Python hay Node.js). Đóng gói trên laptop này:

```powershell
docker save -o caafseg-images.tar caafseg-backend:0.1.0-dev caafseg-frontend:0.1.0-dev caddy:2.10-alpine
```

Chép sang máy kia tệp `caafseg-images.tar` và các tệp sau, giữ nguyên cấu trúc thư mục:

```text
app/deploy/compose.yaml
app/deploy/Caddyfile
app/deploy/.env
app/models/registry.yaml
app/models/registry_detect.yaml
models/caafseg-luna16-a3_gauss_prior/
models/caafdet-luna16-scpm_full_aug3d_cos/
```

Trên máy kia, ở thư mục chứa `app` và `models`:

```powershell
docker load -i caafseg-images.tar
```

Rồi tạo quản trị viên (mục 4.4) và bật bằng `up -d --wait` như trên, **không** chạy `build`. Tài khoản của laptop không đi theo.

Đo ngày 2026-12-24 trên laptop tham chiếu (4 nhân, Docker có 9,6 GB RAM), ca 129 lát: quét 286 giây, phân đoạn 2 giây. Bộ tệp tối thiểu ở trên đã chạy trọn luồng tải ca, phân đoạn, sửa, xuất gói qua địa chỉ mạng nội bộ.

### 5.2. Trên máy chủ cố định

Dùng `APP_TAG=0.2.0` trở lên. Các bản `0.1.x` **chưa có** bộ phát hiện nốt, mô hình v2.0.0 và đăng nhập. Image không kèm mô hình: hai thư mục mô hình (danh sách ở mục 5.1) phải nhận riêng từ nhóm.

**Cài lần đầu.** Tải `compose.prod.yaml`, `Caddyfile`, `env.example` từ GitHub Release vào một thư mục, đổi tên `env.example` thành `.env`, rồi sửa trong `.env`:

- `MODEL_STORE_HOST`: thư mục chứa các bundle.
- `REGISTRY_DIR_HOST`: thư mục chứa **cả hai** tệp `registry.yaml` và `registry_detect.yaml` (`app/models/` nếu máy chủ có bản sao của kho mã). Thiếu `registry_detect.yaml` thì ứng dụng vẫn chạy nhưng nút quét bị tắt.

Gói cài đặt 0.2.0 đã phát hành dùng biến cũ `REGISTRY_FILE_HOST` và để `registry_detect.yaml` trong thư mục bundle. Cứ giữ nguyên tệp `compose.prod.yaml` đi kèm gói đó thì vẫn chạy. Khi thay bằng `compose.prod.yaml` mới: đặt hai tệp registry vào cùng một thư mục, rồi đổi biến cũ thành `REGISTRY_DIR_HOST=<thư mục đó>`.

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
2. Tạo model card `app/models/MODEL_CARD_<id>_v<version>.md` bằng `uv run python -X utf8 tools/make_model_cards_v2.py`, rồi bổ sung nhận xét. Dòng tiêu đề phải có `<id>@<version>`: giao diện dựa vào đó để mở đúng hồ sơ. Sau đó chạy `node app/frontend/scripts/sync-model-cards.mjs` để cập nhật danh sách của giao diện.
3. Chấm Dice 3D nội bộ của cả hai mô hình trên LUNA16 test và LIDC-IDRI test (khoảng 20 phút trên laptop, chạy lại thì tiếp tục):

   ```bash
   cd app/backend
   python -m caafseg.eval.internal_click --models <id>@<version> <production> \
     --luna16-dir <LUNA16> --lidc-dir <LIDC-IDRI> --model-store <models> --out <noi_bo.csv>
   ```

   Bộ phát hiện bỏ qua bước này: dùng thẳng hai thư mục `eval_det_luna16_test_*` của `src.detect.eval_det`.
4. Đo tốc độ trên máy tham chiếu, khi máy không chạy việc khác. Bộ phân đoạn: `tools/check_server_case.py --click … --repeat 20 --out ops.json` với máy chủ đang dùng ứng viên. Bộ phát hiện: `tools/bench_detect_rss.py --detector <id>@<version> --out-json ops.json`.
5. Chạy đánh giá ngoại viện cho đúng hai mô hình (Colab GPU) rồi chấm sáu cổng:

   ```bash
   cd app/backend
   python -m caafseg.eval.evaluate_bundle --kind seg --candidate <id>@<version> \
     --model-store <models> --run-suite --nsclc-dir <NSCLC> --lndb-dir <LNDb> --cache-dir <cache> \
     --clinical-dir <thư mục báo cáo> --internal-candidate <noi_bo.csv> --internal-baseline <noi_bo.csv> --ops <ops.json>
   ```

   Bộ phát hiện dùng `--kind det`. Bảng nội bộ có nhiều mô hình thì script tự lọc theo `<id>@<version>`; bảng ghi mô hình bằng mã khác thì viết `<csv>::<mã>`. Script từ chối bảng thiếu mô hình cần chấm và số đo của mô hình khác.

   Trước khi so, có thể kiểm bộ số của cặp đang dùng: thêm `--reproduce` (bỏ `--candidate`) để tính lại và đối chiếu với `eval/` trong bundle và `clinical_eval.json`.
6. **Không đạt thì dừng.** Không đổi tiêu chí sau khi đã xem kết quả.
7. Đạt thì mở Pull Request: đổi bundle mới sang `production`, bundle cũ sang `archived`, kèm hai tệp trong `app/models/promotions/` hoặc `promotions_detect/`. Nêu lý do thay nếu mô hình chỉ *không kém hơn*. Không đưa bảng từng nốt của LNDb vào git. Đổi `production` thì cập nhật luôn `DET`, `SEG` và `REF` ở đầu `app/backend/tests/test_golden_production_v2.py` cho đúng cặp mới; test này cần bundle thật nên chỉ chạy ở máy, CI bỏ qua.

### Người duyệt (không phải người huấn luyện)

1. `model-validate` phải xanh. CI tính lại từng cổng từ số trong báo cáo, nhưng **không biết số đó có đúng với lần chạy thật hay không**.
2. Đối chiếu báo cáo với kết quả gốc của lần đánh giá, xem nhóm in kèm và lượt dùng LNDb, rồi mới gộp.

### Người vận hành

1. Chép bundle vào thư mục mô hình của máy chủ và cập nhật registry từ `main` (`git pull`).
2. Nạp lại: nhờ quản trị viên bấm nút ở trang quản trị, hoặc gọi API với `ADMIN_TOKEN`:

   ```bash
   curl -X POST -H "Authorization: Bearer $ADMIN_TOKEN" http://localhost:8080/api/v1/admin/reload-registry
   ```

   Bộ phát hiện dùng `reload-detect-registry`. Bundle hỏng thì máy chủ từ chối và giữ mô hình cũ. Trong Docker cũng vậy, không cần khởi động lại hay tạo lại container: compose gắn cả thư mục registry nên container thấy ngay tệp mới sau `git pull`.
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
4. Trên máy chủ, làm theo phần nâng cấp ở mục 5.2.

## 8. Khi có sự cố

| Hiện tượng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| Máy khác không mở được địa chỉ | Tường lửa, hoặc Wi-Fi khách chặn các máy thấy nhau | Cho phép Node.js (`start_lan.bat`) hoặc Docker Desktop Backend (Docker) qua tường lửa cho **cả mạng Public lẫn Private**; đổi sang Wi-Fi phát từ điện thoại |
| Địa chỉ hôm trước không vào được | IP của laptop đổi khi đổi mạng | Chạy lại `start_lan.bat` và gửi địa chỉ mới |
| Quét báo lỗi sau 6 phút | Ca lớn vượt hạn chờ 360 giây trên CPU yếu | Bấm trực tiếp vào nốt thay cho quét, hoặc dùng Option 2 |
| `failed to connect to the docker API` | Docker Desktop chưa mở | Mở Docker Desktop, đợi **Engine running** rồi chạy lại lệnh |
| Nút quét bị tắt | Thiếu `registry_detect.yaml` trong thư mục registry, hoặc thiếu bundle phát hiện | Xem log backend, kiểm `REGISTRY_DIR_HOST` và thư mục mô hình |
| `bind source path does not exist` khi bật bản prod | `.env` còn biến cũ `REGISTRY_FILE_HOST` | Đặt `REGISTRY_DIR_HOST` như ở mục 5.2 |
| `Backend đang chạy mà KHÔNG bật đăng nhập` | Cửa sổ của `start.bat` còn mở | Đóng cửa sổ đó rồi chạy lại |
| Báo hết chỗ khi tải ca lên | Đủ `MAX_SESSIONS = 8` ca đang mở | Xóa ca đã xong, hoặc đợi ca tự hết hạn sau 60 phút |
| Option 2 báo không kết nối được | Notebook đã dừng hoặc link đã đổi | Chạy lại cell bật máy chủ, dùng link mới, hoặc quay về Option 1 |
