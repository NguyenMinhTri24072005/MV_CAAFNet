#!/usr/bin/env bash
# Quét lỗ hổng + xuất SBOM cho một image đã có trong Docker daemon cục bộ (SPECS §13.3 / §13.5 chặng B, PLAN 13.5).
# Dùng chung cho ci.yml (image build cục bộ, không push) và release.yml (quét TRƯỚC khi đẩy lên GHCR).
#
#   app/deploy/trivy_scan.sh <image:tag> <thư mục đầu ra>
#
# Đầu ra trong <thư mục>: trivy-<tên>.txt (bảng), trivy-<tên>.json (máy đọc), sbom-<tên>.cdx.json (CycloneDX),
# với <tên> = tên image không kèm registry/owner, ':' đổi thành '_'.
# Mã thoát ≠ 0 khi còn lỗ hổng HIGH/CRITICAL đã có bản vá mà không nằm trong app/deploy/.trivyignore (ngoại lệ phải ghi
# lý do + ngày xem lại), hoặc khi phát hiện bí mật trong image.
#
# Chạy Trivy bằng image chính thức ghim phiên bản (TRIVY_IMAGE) thay cho aquasecurity/trivy-action: không phụ thuộc
# tag của một action bên thứ ba (các tag trivy-action từng bị ghi đè đầu 2026). Ghim thêm digest khi có thể:
#   TRIVY_IMAGE=aquasec/trivy:0.69.3@sha256:<digest>
set -euo pipefail

image="${1:?thiếu image (vd caafseg-backend:0.1.0)}"
out="${2:?thiếu thư mục đầu ra}"
TRIVY_IMAGE="${TRIVY_IMAGE:-aquasec/trivy:0.69.3}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cache="${TRIVY_CACHE_DIR:-$HOME/.cache/trivy}"

mkdir -p "$out" "$cache"
out="$(cd "$out" && pwd)"
name="${image##*/}"
name="${name//:/_}"

trivy() {
  docker run --rm \
    -v /var/run/docker.sock:/var/run/docker.sock \
    -v "$cache:/root/.cache/trivy" \
    -v "$out:/out" \
    -v "$here/.trivyignore:/work/.trivyignore:ro" \
    -w /work \
    -e TRIVY_NO_PROGRESS=true \
    "$TRIVY_IMAGE" "$@"
}

echo "== Trivy $TRIVY_IMAGE — $image"
# 1) SBOM CycloneDX (toàn bộ gói hệ điều hành + Python + Node trong image), không chặn
trivy image --quiet --format cyclonedx --output "/out/sbom-$name.cdx.json" "$image"
# 2) báo cáo đầy đủ (mọi mức, kể cả chưa có bản vá) để lưu vết, không chặn
trivy image --quiet --scanners vuln --format json --output "/out/trivy-$name.json" "$image"
# 3) cổng chặn: HIGH/CRITICAL đã có bản vá, trừ ngoại lệ trong .trivyignore; bí mật trong image
set +e
trivy image --quiet --skip-db-update --scanners vuln,secret --severity HIGH,CRITICAL --ignore-unfixed \
  --ignorefile /work/.trivyignore --exit-code 1 --format table --output "/out/trivy-$name.txt" "$image"
rc=$?
set -e
cat "$out/trivy-$name.txt"
if [[ $rc -ne 0 ]]; then
  echo "::error::$image còn lỗ hổng HIGH/CRITICAL (đã có bản vá) chưa có ngoại lệ trong app/deploy/.trivyignore"
fi
exit "$rc"
