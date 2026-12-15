@echo off
chcp 65001 >nul
setlocal EnableExtensions
REM ============================================================================
REM  Khởi động ứng dụng caafseg cục bộ (SPECS §12): backend FastAPI + frontend Next.js.
REM  Chạy: bấm đúp start.bat, hoặc từ PowerShell:  .\app\start.bat
REM  Mỗi tiến trình mở trong một cửa sổ riêng; đóng cửa sổ (hoặc Ctrl+C) để dừng.
REM  Đổi cổng: set BACKEND_PORT=8001 / FRONTEND_PORT=3001 trước khi chạy.
REM ============================================================================

set "APP=%~dp0"
if not defined BACKEND_PORT set "BACKEND_PORT=8000"
if not defined FRONTEND_PORT set "FRONTEND_PORT=3000"
REM frontend chuyển /api tới backend qua biến này (next.config.ts); cửa sổ con kế thừa
set "BACKEND_URL=http://127.0.0.1:%BACKEND_PORT%"

where uv >nul 2>&1 || (echo [LỖI] Không tìm thấy uv. Cài uv rồi chạy lại. & goto :fail)
where pnpm >nul 2>&1 || (echo [LỖI] Không tìm thấy pnpm. Cài pnpm rồi chạy lại. & goto :fail)
where curl >nul 2>&1 || (echo [LỖI] Không tìm thấy curl.exe ^(có sẵn từ Windows 10^). & goto :fail)

REM ---------------------------------------------------------------- 1) Backend
curl -s -f "%BACKEND_URL%/readyz" >nul 2>&1
if not errorlevel 1 (
    echo [backend] Đã chạy sẵn ở %BACKEND_URL% - dùng lại.
    goto :frontend
)
echo [backend] Khởi động FastAPI ở %BACKEND_URL% ...
start "caafseg backend :%BACKEND_PORT%" cmd /k "cd /d "%APP%backend" && uv run uvicorn --factory caafseg_api.main:create_app --host 127.0.0.1 --port %BACKEND_PORT% --workers 1"

echo [backend] Đợi nạp mô hình (/readyz) ...
set /a tries=0
:wait_backend
curl -s -f "%BACKEND_URL%/readyz" >nul 2>&1
if not errorlevel 1 goto :backend_ready
set /a tries+=1
if %tries% geq 90 (
    echo [LỖI] Backend chưa sẵn sàng sau 3 phút. Xem lỗi trong cửa sổ "caafseg backend".
    echo       /readyz trả 503 thường do thiếu bundle trong thư mục models\ ở gốc repo.
    goto :fail
)
timeout /t 2 /nobreak >nul
goto :wait_backend
:backend_ready
echo [backend] Sẵn sàng.

REM ---------------------------------------------------------------- 2) Frontend
:frontend
if not exist "%APP%frontend\node_modules" (
    echo [frontend] Lần đầu: cài thư viện bằng pnpm install ...
    pushd "%APP%frontend"
    call pnpm install || (popd & echo [LỖI] pnpm install thất bại. & goto :fail)
    popd
)
echo [frontend] Khởi động Next.js ở http://localhost:%FRONTEND_PORT% ...
start "caafseg frontend :%FRONTEND_PORT%" cmd /k "cd /d "%APP%frontend" && pnpm dev -p %FRONTEND_PORT%"

echo [frontend] Đợi biên dịch trang đầu tiên ...
set /a tries=0
:wait_frontend
curl -s -o nul "http://127.0.0.1:%FRONTEND_PORT%/" >nul 2>&1
if not errorlevel 1 goto :open
set /a tries+=1
if %tries% geq 90 (
    echo [LỖI] Frontend chưa lên sau 3 phút. Xem lỗi trong cửa sổ "caafseg frontend".
    goto :fail
)
timeout /t 2 /nobreak >nul
goto :wait_frontend

:open
echo.
echo  Ứng dụng đã chạy:  http://localhost:%FRONTEND_PORT%
echo  Công cụ nghiên cứu, không dùng cho chẩn đoán.
echo  Dừng: đóng 2 cửa sổ "caafseg backend" và "caafseg frontend".
start "" "http://localhost:%FRONTEND_PORT%"
endlocal
exit /b 0

:fail
echo.
pause
endlocal
exit /b 1
