import type { NextConfig } from "next";

// Backend FastAPI (SPECS §12.2). Trong Docker, reverse proxy (Caddy) định tuyến /api → backend nên rewrite này
// chỉ phục vụ chạy dev / e2e cục bộ. Đặt BACKEND_URL khi `next build` nếu backend không ở 127.0.0.1:8000.
const BACKEND_URL = process.env.BACKEND_URL ?? "http://127.0.0.1:8000";

const config: NextConfig = {
  output: "standalone",
  reactStrictMode: true,
  poweredByHeader: false,
  // backend ở sau ngrok (Option 2, SPECS §21.3): client gửi thêm header bỏ trang cảnh báo của ngrok
  env: { NEXT_PUBLIC_VIA_NGROK: /ngrok/i.test(BACKEND_URL) ? "1" : "" },
  // e2e / dev mở bằng 127.0.0.1 (Next 16 chặn tài nguyên dev từ origin lạ)
  allowedDevOrigins: ["127.0.0.1", "localhost"],
  // segment AI có thể mất tới ~15 s, tải/xuất gói lớn lâu hơn (SPECS §13.1: timeout ≥ 120 s / 300 s); quét gợi ý nốt
  // trên CPU 2–4 phút → 360 s khớp DETECT_TIMEOUT của Caddy (SPECS §16.2)
  // mặc định Next 16 cắt body proxy ở 10 MB → nâng lên 1 GB khớp MAX_UPLOAD_MB=1024 của backend
  experimental: { proxyTimeout: 360_000, proxyClientMaxBodySize: "1gb" },
  async rewrites() {
    return [
      { source: "/api/:path*", destination: `${BACKEND_URL}/api/:path*` },
      { source: "/healthz", destination: `${BACKEND_URL}/healthz` },
      { source: "/readyz", destination: `${BACKEND_URL}/readyz` },
    ];
  },
};

export default config;
