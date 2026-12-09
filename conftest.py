"""Pytest gốc repo: chỉ thu test của phía nghiên cứu (`tests/`).

`app/backend` là project uv riêng (onnxruntime, không torch) với `pyproject.toml` + `uv.lock` riêng — chạy test của nó bằng
`cd app/backend && uv run pytest -q` (SPECS §12.1). Hợp đồng không-torch của backend vẫn được kiểm ở
`tests/test_notebooks_contract.py`.
"""
collect_ignore_glob = ["app/*"]
