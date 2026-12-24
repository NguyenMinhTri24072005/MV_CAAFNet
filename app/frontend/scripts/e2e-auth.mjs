// `pnpm e2e:auth`: Playwright cho phần đăng nhập, mở bản build thật qua IP mạng nội bộ của máy này (SPECS §21.5).
import { spawnSync } from "node:child_process";
import { lanAddresses } from "./lan.mjs";

const env = {
  E2E_BACKEND_PORT: "8766", E2E_FRONTEND_PORT: "3101", E2E_HOST: lanAddresses()[0]?.address ?? "127.0.0.1",
  ...process.env, E2E_AUTH: "1",
};
console.log(`mở giao diện qua http://${env.E2E_HOST}:${env.E2E_FRONTEND_PORT}`);
process.exitCode = spawnSync("playwright test", { stdio: "inherit", shell: true, env }).status ?? 1;
