import { afterEach, describe, expect, it, vi } from "vitest";

import { ApiError, api, queryString } from "../src/api/client";

function respond(status: number, body: unknown, json = true) {
  return vi.fn(async () =>
    json
      ? new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
      : new Response(String(body), { status }),
  );
}

afterEach(() => vi.unstubAllGlobals());

describe("接口层", () => {
  it("出错时带出后端的说明和提示", async () => {
    vi.stubGlobal("fetch", respond(409, { message: "模型没有阈值", hint: "先选阈值" }));
    const error = await api.switchModel({ ref: "x" }).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 409, message: "模型没有阈值", hint: "先选阈值" });
  });

  it("出错的响应不是 JSON 时给出通用说明", async () => {
    vi.stubGlobal("fetch", respond(502, "<html>Bad Gateway</html>", false));
    await expect(api.health()).rejects.toMatchObject({ status: 502, message: "后端返回了 502" });
  });

  it("连不上后端时说明怎么办", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("Failed to fetch"))));
    await expect(api.health()).rejects.toMatchObject({ status: 0, message: "连不上后端" });
  });

  it("单图上传用字段 file，批量用 files", async () => {
    const fetch = respond(201, { id: "r1" });
    vi.stubGlobal("fetch", fetch);
    const a = new File(["a"], "a.jpg", { type: "image/jpeg" });
    const b = new File(["b"], "b.png", { type: "image/png" });
    await api.detect(a);
    await api.createBatch([a, b]);
    const [, first] = fetch.mock.calls[0] as unknown as [string, RequestInit];
    const [url, second] = fetch.mock.calls[1] as unknown as [string, RequestInit];
    expect((first.body as FormData).getAll("file")).toHaveLength(1);
    expect(url).toBe("/api/v1/batches");
    expect((second.body as FormData).getAll("files").map((f) => (f as File).name)).toEqual(["a.jpg", "b.png"]);
  });

  it("地址里的编号做了转义；查询字符串不带空值", async () => {
    const fetch = respond(200, {});
    vi.stubGlobal("fetch", fetch);
    await api.record("a/b");
    expect((fetch.mock.calls[0] as unknown as [string])[0]).toBe("/api/v1/records/a%2Fb");
    expect(queryString({ from: "2026-12-01", to: "", model: undefined, violation: false, page: 2 })).toBe(
      "?from=2026-12-01&violation=false&page=2",
    );
    expect(api.recordsCsvUrl({})).toBe("/api/v1/exports/records.csv");
  });
});
