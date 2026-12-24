# RUNBOOK — Chạy, cập nhật và khôi phục ứng dụng caafseg

> Công cụ nghiên cứu, không dùng cho chẩn đoán. Kết nối trong mạng nội bộ **chưa mã hóa**, nên chỉ dùng dữ liệu CT công khai và không dùng lại mật khẩu của tài khoản khác.

## 1. Hướng dẫn chạy

Có hai cách chính, **đều chạy bằng Docker trên laptop**. Giao diện, tài khoản, ca chụp, mặt nạ và nhật ký luôn nằm trên laptop. Hai cách chỉ khác nơi chạy mô hình.

| | Cách 1: chỉ dùng laptop | Cách 2: laptop + GPU Colab |
|---|---|---|
| Hai mô hình chạy ở | Laptop (CPU) | Colab (GPU), laptop dự phòng |
| Internet | Không cần | Cần |
| Notebook | Không | `notebooks/22_colab_gpu_worker.ipynb` |
| Thời gian quét một ca (đo 24/12/2026) | 6–7 phút (hai ca) | Dưới 1 phút, tính từ lúc tải ca xong tới khi có kết quả (một ca) |
| Colab tắt giữa chừng | Không ảnh hưởng | Laptop tự quét tiếp, không mất ca |
| Tài khoản đăng nhập | Kho trên laptop | Cùng kho với Cách 1 |

Mọi lệnh chạy bằng PowerShell ở thư mục dự án, và Docker Desktop phải đang mở (báo **Engine running**).

### 1.1. Chuẩn bị một lần, dùng cho cả hai cách

1. Đặt hai mô hình `production` vào thư mục `models/` ở gốc dự án (danh sách ở mục 5.1).
2. Tạo `app/deploy/.env`. **Đã có tệp này thì bỏ qua**, vì lệnh ghi đè tệp cũ.

   ```powershell
   Set-Content app/deploy/.env "HTTP_BIND=0.0.0.0", "HTTP_PORT=8080", "AUTH_ENABLED=true", "DETECT_TIMEOUT=900s"
   ```

   `HTTP_BIND=0.0.0.0` cho máy khác cùng mạng mở được. Chỉ dùng trên laptop thì đổi thành `127.0.0.1`.
3. Build. Chạy lại lệnh này mỗi khi mã nguồn thay đổi.

   ```powershell
   docker compose -f app/deploy/compose.yaml build
   ```

4. Tạo quản trị viên đầu tiên:

   ```powershell
   docker compose -f app/deploy/compose.yaml run --rm backend python -m caafseg_api.users ensure-admin
   ```

5. Tạo tài khoản bác sĩ để mở ca, vì quản trị viên không mở được ca CT:

   ```powershell
   docker compose -f app/deploy/compose.yaml run --rm backend python -m caafseg_api.users create bs.an --role doctor
   ```

### 1.2. Cách 1: chỉ dùng laptop

**Bật:**

```powershell
docker compose -f app/deploy/compose.yaml up -d --wait
```

Trên laptop, mở `http://localhost:8080` và đăng nhập bằng tài khoản bác sĩ.

**Lấy địa chỉ cho máy khác** cùng Wi-Fi / LAN: chạy lệnh sau trên laptop, rồi gõ nguyên dòng nó in ra (ví dụ `http://172.20.10.2:8080`) vào trình duyệt máy kia. Không mở được thì xem mục 2.

```powershell
Get-NetIPConfiguration | Where-Object IPv4DefaultGateway | ForEach-Object { "http://$($_.IPv4Address.IPAddress):8080" }
```

**Tắt** (tải gói kết quả trước, vì ca đang mở sẽ mất; tài khoản vẫn còn):

```powershell
docker compose -f app/deploy/compose.yaml down
```

### 1.3. Cách 2: laptop + GPU Colab

**Chuẩn bị thêm, một lần:**

1. Ghi link cố định của ngrok vào `.env` (thay bằng tên miền của bạn):

   ```powershell
   Add-Content app/deploy/.env "`nCOLAB_URL=https://<tên miền>.ngrok-free.dev"
   ```

2. Tạo khóa chung giữa laptop và Colab. Lệnh ghi khóa vào `.env` và chép vào bộ nhớ tạm, không hiện ra màn hình:

   ```powershell
   $k = [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N'); Add-Content app/deploy/.env "`nCOLAB_KEY=$k"; Set-Clipboard $k
   ```

3. Trên Colab, mở Secrets (biểu tượng chìa khóa), thêm bốn mục và bật quyền truy cập cho notebook:
   - `COLAB_KEY`: dán khóa vừa chép.
   - `GH_TOKEN`: để tải mã nguồn.
   - `NGROK_AUTHTOKEN` và `NGROK_DOMAIN`: để có link cố định.
4. Hai mô hình `production` cũng phải có trong thư mục `models/` của dự án trên Drive.

**Mỗi buổi:**

1. Mở `notebooks/22_colab_gpu_worker.ipynb` trên Colab, chọn GPU `T4`, chạy lần lượt tới cell giữ dịch vụ. `BRANCH` ở cell đầu phải là nhánh laptop đang dùng, và mã phải đã được đẩy lên GitHub.
2. Bật trên laptop:

   ```powershell
   docker compose -f app/deploy/compose.yaml -f app/deploy/compose.gpu.yaml up -d --wait
   ```

3. Mở `http://localhost:8080`, đăng nhập và mở ca. Khung "Gợi ý nốt tự động" hiện *Mô hình chạy trên GPU Colab* là đúng.
4. Đợi notebook báo *đã nhận đủ ảnh CT từ laptop* rồi bấm quét. Mỗi ca 300 lát gửi khoảng 90 MB, một lần.
5. Máy khác cùng Wi-Fi / LAN vẫn mở **địa chỉ của laptop**, không mở link ngrok. Lấy địa chỉ bằng lệnh sau trên laptop:

   ```powershell
   Get-NetIPConfiguration | Where-Object IPv4DefaultGateway | ForEach-Object { "http://$($_.IPv4Address.IPAddress):8080" }
   ```

**Tắt, làm đủ cả hai phía:**

1. Trên Colab: bấm Stop ở cell giữ dịch vụ, rồi **chạy cell cuối** để trả GPU. Chỉ bấm Stop hoặc đóng tab thì GPU vẫn có thể chạy và tốn Compute Unit.
2. Trên laptop (tải gói kết quả trước, vì ca đang mở sẽ mất; tài khoản vẫn còn):

   ```powershell
   docker compose -f app/deploy/compose.yaml down
   ```

Chỉ tắt Colab mà để laptop chạy thì ứng dụng vẫn dùng được như Cách 1. Chỉ tắt Docker thì Colab **không** tự tắt.

**Ghi chú:**

- Bật laptop hay Colab trước đều được.
- Nếu hiện *GPU Colab chưa sẵn sàng* thì vẫn dùng được, chỉ là đang quét bằng laptop. Cách tìm nguyên nhân ở mục 8.
- Gói ngrok miễn phí có 1 GB và 20.000 yêu cầu mỗi tháng.

## 2. Dùng hằng ngày, chung cho cả hai cách

**Đổi giữa Cách 1 và Cách 2:** chạy thẳng lệnh bật của cách kia, không cần tắt trước. Tài khoản giữ nguyên, **ca đang mở sẽ mất**, nên tải gói kết quả trước.

**Địa chỉ cho máy khác cùng Wi-Fi / LAN:** lệnh sau in địa chỉ hiện tại, ví dụ `http://172.20.10.2:8080`. Địa chỉ đổi khi laptop đổi mạng, nên chạy lại trước mỗi buổi.

```powershell
Get-NetIPConfiguration | Where-Object IPv4DefaultGateway | ForEach-Object { "http://$($_.IPv4Address.IPAddress):8080" }
```

- Hai máy phải cùng một mạng, và máy kia gõ đủ cả `http://` lẫn `:8080`.
- Tường lửa của laptop phải cho Docker qua với loại mạng đang dùng (Public hoặc Private). Không mở được thì xem mục 8.

**Tắt**, dùng chung cho cả hai cách; riêng Cách 2 còn phải tắt Colab (mục 1.3):

```powershell
docker compose -f app/deploy/compose.yaml down
```

- Tài khoản và nhật ký vẫn còn. Ca đang mở sẽ mất, nên tải gói kết quả trước.
- **Không thêm `-v`**: `down -v` xóa hết tài khoản và nhật ký.
- Muốn trả lại RAM: bấm chuột phải biểu tượng Docker ở khay hệ thống, chọn **Quit Docker Desktop**.

**Kiểm tra đang chạy hay đã tắt** (đã tắt hết khi không còn dòng `caafseg-…`):

```powershell
docker ps
```

**Xem log của backend** (bấm `Ctrl+C` để thoát, máy chủ vẫn chạy):

```powershell
docker compose -f app/deploy/compose.yaml logs -f backend
```

- Mỗi lúc chỉ quét được một ca. Người thứ hai bấm quét khi máy đang bận sẽ được báo thử lại.
- Giữ laptop không ngủ và cắm sạc. Các dịch vụ không tự bật lại sau khi khởi động máy; phải gõ lại lệnh bật.

## 3. Các cách phụ

Không cần cho việc sử dụng hay demo thường ngày. Giữ lại để phát triển và dự phòng.

| Cách phụ | Lệnh | Địa chỉ | Tài khoản |
|---|---|---|---|
| 3.1. Phát triển, không Docker | `.\app\start.bat` | Chỉ laptop này | Không đăng nhập |
| 3.2. Máy chủ mạng nội bộ, không Docker | `.\app\start_lan.bat` | `http://<IP laptop>:3000` | Kho riêng ở `data/auth/` |
| 3.3. Đưa toàn bộ backend lên Colab | Notebook 21 + `compose.colab.yaml` | `http://localhost:8080` | Kho riêng trên Colab |

Hai cách không dùng Docker cần `uv`, Node.js, `pnpm` và thư mục `models/`. Dừng bằng cách đóng hai cửa sổ `caafseg backend` và `caafseg frontend`.

### 3.1. Phát triển: `start.bat`

Chạy giao diện ở chế độ phát triển, không đăng nhập, chỉ mở được trên chính laptop.

### 3.2. Máy chủ mạng nội bộ không Docker: `start_lan.bat`

Lệnh hỏi tên và mật khẩu quản trị viên ở lần đầu, build giao diện khoảng 1–2 phút, rồi in địa chỉ cho máy khác. Windows hỏi tường lửa cho Node.js thì chọn **Allow**.

### 3.3. Đưa toàn bộ backend lên Colab (notebook 21)

Tài khoản, ca chụp và mô hình đều nằm trên Colab; laptop chỉ chạy giao diện. **Colab tắt là mất ca đang mở và không đăng nhập được.** Không chạy cùng lúc với notebook 22, vì hai notebook dùng chung link ngrok.

1. Colab Secrets cần thêm `ADMIN_PASSWORD` (ít nhất 10 ký tự) để tạo quản trị viên lần đầu.
2. Mở `notebooks/21_colab_demo_server.ipynb`, chọn GPU `T4`, chạy lần lượt các cell.
3. Bật giao diện trên laptop (`COLAB_URL` đã có trong `.env`):

   ```powershell
   docker compose -f app/deploy/compose.yaml -f app/deploy/compose.colab.yaml up -d --wait
   ```

   Không dùng Docker thì chạy `.\app\start_lan.bat https://<link>`.
4. Xong buổi: bấm Stop ở cell giữ máy chủ, đợi báo đã chép tài khoản ra Drive, rồi chạy cell cuối.

Mở một ca 300 lát tải khoảng 66 MB ảnh qua ngrok, chưa tính tệp CT tải lên. Colab ngắt giữa chừng thì chuyển về Cách 1.

## 4. Tài khoản và nhật ký

### 4.1. Đang dùng kho tài khoản nào

Mỗi nơi chạy backend có một kho tài khoản và nhật ký **riêng**. Tạo hay đổi mật khẩu ở nơi này không ảnh hưởng nơi khác.

| Cách chạy | Kho tài khoản | Lệnh quản lý |
|---|---|---|
| **Cách 1 và Cách 2** (dùng chung một kho) | Volume Docker trên laptop, đường dẫn `/sessions/_auth` | Mục 4.4 |
| Cách phụ 3.2, `start_lan.bat` không kèm link | `data/auth/auth.db` ở gốc dự án | Mục 4.3 |
| Cách phụ 3.3, notebook 21 | `/content/auth/auth.db` trên Colab, chép ra Drive ở `private/auth/auth.db` | Mục 4.5 |

**Khi đang chạy theo cách phụ 3.3 (notebook 21), lệnh ở terminal hoặc Docker trên laptop không đổi được tài khoản Colab.** Lệnh vẫn báo thành công nhưng chỉ sửa kho của laptop.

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

### 4.3. Cách phụ 3.2: `start_lan.bat`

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

### 4.4. Cách 1 và Cách 2: Docker trên laptop

Đứng ở gốc dự án. Mật khẩu được hỏi sau khi chạy lệnh và không hiện khi gõ. Lần lượt: xem danh sách, tạo quản trị viên đầu tiên, thêm bác sĩ, đặt lại mật khẩu.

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

### 4.5. Cách phụ 3.3: notebook 21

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

## 5. Docker trên máy khác

### 5.1. Chép sang laptop khác

Máy kia là x64 có Docker Desktop, không cần mã nguồn, Python hay Node.js. Đóng gói trên laptop này:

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

Rồi tạo quản trị viên (mục 4.4) và bật theo Cách 1 (mục 1.2), **không** chạy `build`. Muốn dùng Cách 2 thì chép thêm `app/deploy/compose.gpu.yaml`. Tài khoản của laptop không đi theo.

Đo ngày 2026-12-24 trên laptop tham chiếu (4 nhân, Docker có 9,6 GB RAM), ca 129 lát: quét 286 giây, phân đoạn 2 giây. Bộ tệp tối thiểu ở trên đã chạy trọn luồng tải ca, phân đoạn, sửa, xuất gói qua địa chỉ mạng nội bộ.

Hai danh mục mô hình `registry.yaml` và `registry_detect.yaml` được đọc thẳng từ `app/models/`. Nếu còn bản chép `registry_detect.yaml` trong `models/` thì nên xóa, vì khi chạy bằng `start.bat` ứng dụng ưu tiên nó hơn bản trong git.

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
| Địa chỉ hôm trước không vào được | IP của laptop đổi khi đổi mạng | Chạy lệnh in địa chỉ ở mục 2 và gửi địa chỉ mới |
| Quét báo lỗi sau 6 phút | Ca lớn vượt hạn chờ mặc định 360 giây trên CPU yếu | Đặt `DETECT_TIMEOUT=900s` trong `.env` rồi chạy lại lệnh bật, bấm trực tiếp vào nốt thay cho quét, hoặc dùng Cách 2 |
| Cách 2 hiện *GPU Colab chưa sẵn sàng* | Xem `reason` ở dòng `remote_down` hoặc `remote_fallback` trong log backend | `đường hầm trả HTTP 404`: notebook 22 chưa chạy. `401 bad_worker_key`: `COLAB_KEY` trong `.env` khác Colab Secrets. `409 model_mismatch`: laptop và Colab dùng hai bản mô hình khác nhau |
| Báo `ghi COLAB_KEY vào app/deploy/.env` khi bật Cách 2 | Chưa làm phần chuẩn bị thêm | Mục 1.3 |
| `failed to connect to the docker API` | Docker Desktop chưa mở | Mở Docker Desktop, đợi **Engine running** rồi chạy lại lệnh |
| Nút quét bị tắt | Thiếu `registry_detect.yaml` trong thư mục registry, hoặc thiếu bundle phát hiện | Xem log backend, kiểm `REGISTRY_DIR_HOST` và thư mục mô hình |
| `bind source path does not exist` khi bật bản prod | `.env` còn biến cũ `REGISTRY_FILE_HOST` | Đặt `REGISTRY_DIR_HOST` như ở mục 5.2 |
| `Backend đang chạy mà KHÔNG bật đăng nhập` | Cửa sổ của `start.bat` còn mở | Đóng cửa sổ đó rồi chạy lại |
| Báo hết chỗ khi tải ca lên | Đủ `MAX_SESSIONS = 8` ca đang mở | Xóa ca đã xong, hoặc đợi ca tự hết hạn sau 60 phút |
| Cách phụ 3.3 báo không kết nối được | Notebook 21 đã dừng hoặc link đã đổi | Chạy lại cell bật máy chủ, dùng link mới, hoặc quay về Cách 1 |
