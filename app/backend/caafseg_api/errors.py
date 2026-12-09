"""Lỗi API thống nhất (SPECS §12.2): `400` sai dạng, `404` không có, `409` xung đột `revision`, `413` vượt dung lượng,
`415` định dạng không hỗ trợ, `422` gói / mặt nạ không qua kiểm tra toàn vẹn / schema / hình học, hoặc không thấy nốt,
`503` chưa có mô hình / quá số phiên. Thân lỗi: `{"error": {"code", "message"}, "request_id"}` — thông điệp không chứa
PHI (không tên tệp, không ghi chú)."""
from __future__ import annotations

from contextlib import contextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from caafseg.edit import EditError, RevisionConflict
from caafseg.io import UnsupportedFormatError, VolumeError, ZipLimitError
from caafseg.nifti import NiftiError
from caafseg.package import PackageError
from caafseg_api.observability import get_logger, request_id_var


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.headers = status, code, message, headers


def error_body(code: str, message: str) -> dict:
    return {"error": {"code": code, "message": message}, "request_id": request_id_var.get()}


@contextmanager
def map_errors():
    """Đổi lỗi của thư viện `caafseg` sang `ApiError` với mã HTTP thống nhất."""
    try:
        yield
    except ApiError:
        raise
    except RevisionConflict as exc:
        raise ApiError(409, "revision_conflict", str(exc)) from exc
    except EditError as exc:
        raise ApiError(400, "invalid_edit", str(exc)) from exc
    except PackageError as exc:
        raise ApiError(exc.status, exc.code, str(exc)) from exc
    except NiftiError as exc:
        raise ApiError(exc.status, exc.code, str(exc)) from exc
    except UnsupportedFormatError as exc:
        raise ApiError(415, "unsupported_format", str(exc)) from exc
    except ZipLimitError as exc:
        raise ApiError(413, "too_large", str(exc)) from exc
    except VolumeError as exc:
        raise ApiError(400, "invalid_image", str(exc)) from exc


def install_handlers(app: FastAPI) -> None:
    log = get_logger()

    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError):
        log.info("lỗi API", extra={"code": exc.code, "status": exc.status, "event": "api_error"})
        return JSONResponse(error_body(exc.code, exc.message), status_code=exc.status, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        # Không lặp lại giá trị đầu vào (có thể là ghi chú chứa PHI) — chỉ vị trí + loại lỗi.
        locs = sorted({".".join(str(p) for p in e.get("loc", ())) + f" ({e.get('type')})" for e in exc.errors()})
        log.info("request sai dạng", extra={"code": "invalid_request", "status": 400, "event": "api_error"})
        return JSONResponse(error_body("invalid_request", "dữ liệu gửi lên sai dạng: " + "; ".join(locs[:8])),
                            status_code=400)

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException):
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        msg = "không tìm thấy" if exc.status_code == 404 else str(exc.detail)
        return JSONResponse(error_body(code, msg), status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        # Chỉ ghi loại ngoại lệ, không ghi thông điệp (có thể chứa đường dẫn / dữ liệu người dùng).
        log.error("lỗi không lường trước", extra={"code": "internal_error", "status": 500,
                                                  "exc_type": type(exc).__name__, "event": "unhandled"})
        return JSONResponse(error_body("internal_error", "lỗi máy chủ"), status_code=500)
