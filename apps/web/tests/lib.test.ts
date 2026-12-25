import { afterEach, describe, expect, it, vi } from "vitest";

import { bytes, daysAgo, percent, shortTime } from "../src/lib/format";
import { poll } from "../src/lib/poll";

describe("格式", () => {
  it("比例、大小、日期", () => {
    expect(percent(0.125)).toBe("12.5%");
    expect(percent(null)).toBe("—");
    expect(bytes(3.2 * 1024 * 1024)).toBe("3.2 MB");
    expect(daysAgo(29, new Date(2026, 11, 14))).toBe("2026-11-15");
    expect(shortTime("2026-12-14T15:03:21", new Date(2026, 0, 1))).toBe("12-14 15:03");
    expect(shortTime("2025-12-14T15:03:21", new Date(2026, 0, 1))).toBe("2025-12-14 15:03");
  });
});

describe("轮询", () => {
  afterEach(() => vi.useRealTimers());

  it("每秒一次，结束后不再查", async () => {
    vi.useFakeTimers();
    const states = ["running", "running", "finished"];
    const load = vi.fn(async () => states.shift() ?? "finished");
    const seen: string[] = [];
    poll({ load, done: (s) => s === "finished", onValue: (s) => seen.push(s), onError: () => {} });
    await vi.advanceTimersByTimeAsync(5000);
    expect(seen).toEqual(["running", "running", "finished"]);
    expect(load).toHaveBeenCalledTimes(3);
  });

  it("停止之后不再查；出错时交给 onError", async () => {
    vi.useFakeTimers();
    const load = vi.fn(async () => "running");
    const stop = poll({ load, done: () => false, onValue: () => {}, onError: () => {} });
    await vi.advanceTimersByTimeAsync(1500);
    stop();
    await vi.advanceTimersByTimeAsync(5000);
    expect(load).toHaveBeenCalledTimes(2);
    const errors: unknown[] = [];
    poll({ load: async () => Promise.reject(new Error("x")), done: () => false, onValue: () => {}, onError: (e) => errors.push(e) });
    await vi.advanceTimersByTimeAsync(10);
    expect(errors).toHaveLength(1);
  });
});
