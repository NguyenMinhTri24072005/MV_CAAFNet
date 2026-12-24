@echo off
chcp 65001 >nul
setlocal EnableExtensions
REM ============================================================================
REM  Laptop làm máy chủ trong mạng nội bộ (SPECS §21.2). Máy khác chỉ cần trình duyệt.
REM    Option 1 - mô hình chạy trên laptop:   .\app\start_lan.bat
REM    Option 2 - mô hình chạy trên Colab:    .\app\start_lan.bat https://<link do notebook 21 in ra>
REM  Luôn bật đăng nhập. Chỉ dùng dữ liệu nghiên cứu công khai (kết nối chưa mã hóa).
REM  Chạy một mình trên laptop, không cần đăng nhập: dùng start.bat.
REM  Đổi cổng: set BACKEND_PORT=8001 / FRONTEND_PORT=3001 trước khi chạy.
REM ============================================================================

set "APP=%~dp0"
if not defined BACKEND_PORT set "BACKEND_PORT=8000"
if not defined FRONTEND_PORT set "FRONTEND_PORT=3000"
set "PORT=%FRONTEND_PORT%"
set "REMOTE=%~1"
if defined REMOTE (set "BACKEND_URL=%REMOTE%") else (set "BACKEND_URL=http://127.0.0.1:%BACKEND_PORT%")
if "%BACKEND_URL:~-1%"=="/" set "BACKEND_URL=%BACKEND_URL:~0,-1%"

where uv >nul 2>&1 || (echo [LỖI] Không tìm thấy uv. Cài uv rồi chạy lại. & goto :fail)
where node >nul 2>&1 || (echo [LỖI] Không tìm thấy Node.js. Cài Node.js rồi chạy lại. & goto :fail)
where pnpm >nul 2>&1 || (echo [LỖI] Không tìm thấy pnpm. Cài pnpm rồi chạy lại. & goto :fail)
where curl >nul 2>&1 || (echo [LỖI] Không tìm thấy curl.exe ^(có sẵn từ Windows 10^). & goto :fail)

curl -s -o nul "http://127.0.0.1:%FRONTEND_PORT%/" >nul 2>&1
if not errorlevel 1 (
    echo [LỖI] Cổng %FRONTEND_PORT% đang có giao diện chạy. Đóng cửa sổ "caafseg frontend" cũ rồi chạy lại.
    goto :fail
)

REM ---------------------------------------------------------------- 1) Backend
curl -s -f "%BACKEND_URL%/healthz" -H "ngrok-skip-browser-warning: 1" >nul 2>&1
if not errorlevel 1 goto :check_auth
if defined REMOTE (
    echo [LỖI] Không kết nối được %BACKEND_URL%
    echo       Kiểm tra notebook 21 còn chạy và link đã chép đúng. Muốn quay về laptop: chạy start_lan.bat không kèm link.
    goto :fail
)
pushd "%APP%backend"
uv run python -m caafseg_api.users ensure-admin
if errorlevel 1 (popd & goto :fail)
popd
set "AUTH_ENABLED=1"
echo [backend] Khởi động FastAPI ở %BACKEND_URL% (chỉ máy này gọi trực tiếp được) ...
start "caafseg backend :%BACKEND_PORT%" cmd /k "cd /d "%APP%backend" && uv run uvicorn --factory caafseg_api.main:create_app --host 127.0.0.1 --port %BACKEND_PORT% --workers 1"

echo [backend] Đợi nạp mô hình (/readyz) ...
set /a tries=0
:wait_backend
curl -s -f "%BACKEND_URL%/readyz" >nul 2>&1
if not errorlevel 1 goto :check_auth
set /a tries+=1
if %tries% geq 90 (
    echo [LỖI] Backend chưa sẵn sàng sau 3 phút. Xem lỗi trong cửa sổ "caafseg backend".
    goto :fail
)
REM ping thay cho timeout: timeout báo lỗi khi script được gọi không có bàn phím
ping -n 3 127.0.0.1 >nul
goto :wait_backend

:check_auth
curl -s "%BACKEND_URL%/api/v1/auth/me" -H "ngrok-skip-browser-warning: 1" | findstr /C:"\"auth_enabled\":true" >nul
if errorlevel 1 (
    echo [LỖI] Backend ở %BACKEND_URL% đang chạy mà KHÔNG bật đăng nhập, nên không mở ra mạng.
    echo       Đóng cửa sổ "caafseg backend" cũ ^(do start.bat mở^) rồi chạy lại.
    goto :fail
)
echo [backend] Sẵn sàng, đăng nhập đang bật.

REM ---------------------------------------------------------------- 2) Frontend
if not exist "%APP%frontend\node_modules" (
    echo [frontend] Lần đầu: cài thư viện bằng pnpm install ...
    pushd "%APP%frontend"
    call pnpm install || (popd & echo [LỖI] pnpm install thất bại. & goto :fail)
    popd
)
node "%APP%frontend\scripts\lan.mjs" build
if errorlevel 1 (echo [LỖI] Build giao diện thất bại, xem thông báo ở trên. & goto :fail)
start "caafseg frontend :%FRONTEND_PORT%" cmd /k "node "%APP%frontend\scripts\lan.mjs" serve"

set /a tries=0
:wait_frontend
curl -s -o nul "http://127.0.0.1:%FRONTEND_PORT%/" >nul 2>&1
if not errorlevel 1 goto :open
set /a tries+=1
if %tries% geq 30 (
    echo [LỖI] Frontend chưa lên sau 1 phút. Xem lỗi trong cửa sổ "caafseg frontend".
    goto :fail
)
REM ping thay cho timeout: timeout báo lỗi khi script được gọi không có bàn phím
ping -n 3 127.0.0.1 >nul
goto :wait_frontend

:open
echo.
echo  Trên máy này:            http://localhost:%FRONTEND_PORT%
echo  Trên máy khác cùng mạng, mở một trong các địa chỉ:
node "%APP%frontend\scripts\lan.mjs" urls
echo.
if defined REMOTE (echo  Mô hình chạy trên Colab: %BACKEND_URL%) else (echo  Mô hình chạy trên máy này.)
echo  Máy khác không mở được: Windows hỏi tường lửa cho Node.js thì chọn Allow; Wi-Fi công cộng hoặc Wi-Fi khách
echo  có thể chặn các máy thấy nhau, khi đó hãy phát Wi-Fi từ điện thoại. Laptop không được ngủ.
echo  Công cụ nghiên cứu, không dùng cho chẩn đoán. Chỉ dùng dữ liệu công khai.
echo  Dừng: đóng 2 cửa sổ "caafseg backend" và "caafseg frontend".
if not defined LAN_NO_BROWSER start "" "http://localhost:%FRONTEND_PORT%"
endlocal
exit /b 0

:fail
echo.
if not defined LAN_NO_BROWSER pause
endlocal
exit /b 1
