"""caafseg_api — backend FastAPI của công cụ phân đoạn & chỉnh sửa mặt nạ nốt phổi (SPECS §12.1–12.2).

Chạy (một tiến trình, OPEN_ISSUES Y7):

    cd app/backend && uv run uvicorn caafseg_api.main:app --workers 1 --port 8000

Công cụ nghiên cứu, không phải thiết bị y tế, không dùng cho chẩn đoán.
"""
__version__ = "0.1.0"
API_PREFIX = "/api/v1"
