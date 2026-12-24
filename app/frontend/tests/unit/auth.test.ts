import { afterEach, describe, expect, it, vi as vitest } from "vitest";
import { api, onUnauthenticated } from "@/lib/api/client";
import { AUDIT_ACTIONS } from "@/lib/audit";
import { vi } from "@/lib/i18n/vi";
import { lanAddresses } from "../../scripts/lan.mjs";

afterEach(() => vitest.unstubAllGlobals());

const reply = (status: number, code: string) => new Response(JSON.stringify({ error: { code, message: "" }, request_id: "r" }), { status });

describe("đăng nhập (SPECS §21.4)", () => {
  it("mọi yêu cầu có header CSRF, kể cả yêu cầu có thân JSON", async () => {
    const f = vitest.fn(async () => new Response("{}", { status: 200 }));
    vitest.stubGlobal("fetch", f);
    await api.login("a", "b");
    const init = (f.mock.calls as unknown as [string, RequestInit][])[0]![1];
    expect(init.headers).toMatchObject({ "X-CAAFSEG-CSRF": "1", "Content-Type": "application/json" });
  });

  it("chỉ 401 not_authenticated mới báo hết phiên, sai mật khẩu thì không", async () => {
    const seen = vitest.fn();
    const off = onUnauthenticated(seen);
    vitest.stubGlobal("fetch", async () => reply(401, "bad_credentials"));
    await expect(api.login("a", "b")).rejects.toMatchObject({ status: 401, code: "bad_credentials" });
    expect(seen).not.toHaveBeenCalled();
    vitest.stubGlobal("fetch", async () => reply(401, "not_authenticated"));
    await expect(api.info()).rejects.toMatchObject({ status: 401 });
    expect(seen).toHaveBeenCalledOnce();
    off();
  });

  it("mọi hành động trong nhật ký đều có nhãn", () => {
    for (const a of AUDIT_ACTIONS) expect(vi).toHaveProperty([`audit.action.${a}`]);
  });
});

describe("địa chỉ mạng nội bộ", () => {
  it("bỏ loopback, IPv6 và địa chỉ tự gán; card ảo xuống cuối", () => {
    const a = (address: string, family = "IPv4", internal = false) => ({ address, family, internal });
    const got = lanAddresses({
      "vEthernet (WSL)": [a("172.20.0.1")], Loopback: [a("127.0.0.1", "IPv4", true)],
      "Wi-Fi": [a("fe80::1", "IPv6"), a("192.168.1.5")], Ethernet: [a("169.254.3.4")],
    } as never);
    expect(got.map((x) => x.address)).toEqual(["192.168.1.5", "172.20.0.1"]);
  });
});
