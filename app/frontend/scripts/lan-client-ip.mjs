// Nạp trước server.js bằng `node --import` (SPECS §21.4). Next chuyển /api tới backend mà không kèm địa chỉ người dùng, lại giữ
// nguyên `X-Forwarded-For` do người dùng tự gửi. Ở đây luôn ghi đè bằng địa chỉ thật của kết nối để nhật ký không bị giả.
import http from "node:http";

const emit = http.Server.prototype.emit;
http.Server.prototype.emit = function (event, ...args) {
  if (event === "request") {
    const req = args[0];
    delete req.headers.forwarded;
    req.headers["x-forwarded-for"] = (req.socket.remoteAddress ?? "").replace(/^::ffff:/, "");
  }
  return emit.call(this, event, ...args);
};
