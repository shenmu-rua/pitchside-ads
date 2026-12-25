import { mount } from "@vue/test-utils";
import { describe, expect, it } from "vitest";

import type { DetectionRecord, StatPoint } from "../src/api/client";
import DropZone from "../src/components/DropZone.vue";
import ErrorNotice from "../src/components/ErrorNotice.vue";
import RecordView from "../src/components/RecordView.vue";
import StatsChart from "../src/components/StatsChart.vue";
import DetectPage from "../src/pages/DetectPage.vue";
import { health } from "../src/lib/session";

const stubs = { RouterLink: { template: "<a><slot /></a>" } };

function record(violation: boolean): DetectionRecord {
  return {
    id: "r1", created_at: "2026-12-14T15:03:21+08:00", filename: "site.jpg", batch_id: null,
    model: { ref: "helmet/train/x", display_name: "helmet-yolo11n", backend: "onnx" },
    thresholds: { helmet: 0.52, head: 0.3 }, alarm_class: "head",
    detections: violation
      ? [{ cls: "helmet", display_name: "已戴安全帽", score: 0.97, box: [1, 2, 3, 4] },
         { cls: "head", display_name: "未戴安全帽", score: 0.81, box: [5, 6, 7, 8] }]
      : [{ cls: "helmet", display_name: "已戴安全帽", score: 0.97, box: [1, 2, 3, 4] }],
    display_names: { helmet: "已戴安全帽", head: "未戴安全帽" },
    violation, width: 640, height: 480,
    image_url: "/api/v1/images/r1/original", rendered_url: "/api/v1/images/r1/rendered",
  };
}

describe("检测记录", () => {
  it("检出时写明发现什么、几处；阈值用显示名", () => {
    const view = mount(RecordView, { props: { record: record(true) }, global: { stubs } });
    expect(view.find(".verdict.bad").text()).toContain("发现未戴安全帽");
    expect(view.find(".verdict.bad").text()).toContain("1 处");
    expect(view.text()).toContain("未戴安全帽 0.3");
    expect(view.findAll("tr.violation")).toHaveLength(1);
  });

  it("没有检出时说没有发现；可以切换看原图", async () => {
    const view = mount(RecordView, { props: { record: record(false) }, global: { stubs } });
    expect(view.find(".verdict.good").text()).toContain("没有发现未戴安全帽");
    expect(view.find("img").attributes("src")).toBe("/api/v1/images/r1/rendered");
    await view.findAll(".segmented button")[1]!.trigger("click");
    expect(view.find("img").attributes("src")).toBe("/api/v1/images/r1/original");
  });
});

describe("统计图", () => {
  it("每段一根柱子；没有检测的日子检出率断开", () => {
    const points: StatPoint[] = [
      { period: "2026-12-07", images: 4, violations: 2, rate: 0.5 },
      { period: "2026-12-08", images: 2, violations: 0, rate: 0 },
      { period: "2026-12-09", images: 0, violations: 0, rate: null },
      { period: "2026-12-10", images: 3, violations: 1, rate: 0.3333 },
    ];
    const chart = mount(StatsChart, { props: { points } });
    expect(chart.findAll("rect")).toHaveLength(4);
    expect(chart.findAll("polyline")).toHaveLength(2);
    expect(chart.findAll("circle")).toHaveLength(3);
    expect(chart.find("svg").attributes("aria-label")).toBe("共 4 段，检测 9 张，检出 3 张");
  });
});

describe("出错说明与选文件", () => {
  it("显示说明和提示", () => {
    const notice = mount(ErrorNotice, { props: { error: { message: "模型没有阈值", hint: "先选阈值" } } });
    expect(notice.text()).toContain("模型没有阈值");
    expect(notice.text()).toContain("先选阈值");
    expect(mount(ErrorNotice, { props: { error: null } }).html()).toBe("<!--v-if-->");
  });

  it("单选时只交出第一个文件", async () => {
    const zone = mount(DropZone, { props: { accept: "image/*", title: "t", detail: "d" } });
    const files = [new File(["a"], "a.jpg"), new File(["b"], "b.jpg")];
    await zone.find(".drop").trigger("drop", { dataTransfer: { files } });
    expect(zone.emitted("pick")?.[0]).toEqual([[files[0]]]);
  });

  it("检测页在上传之前就拦下超过上限、格式不对的文件", async () => {
    health.value = {
      status: "ok", version: "0.1.0", core_version: "1.0.0", current_model: null,
      limits: { max_image_bytes: 4, max_batch_images: 500, max_batch_bytes: 100 },
    };
    const page = mount(DetectPage, { global: { stubs } });
    page.findComponent(DropZone).vm.$emit("pick", [new File(["123456"], "big.jpg", { type: "image/jpeg" })]);
    await page.vm.$nextTick();
    expect(page.text()).toContain("big.jpg 有 6 B，超过 4 B 的上限");
    page.findComponent(DropZone).vm.$emit("pick", [new File(["1"], "a.gif", { type: "image/gif" })]);
    await page.vm.$nextTick();
    expect(page.text()).toContain("a.gif 不是 jpg、png 图片");
    expect(page.text()).toContain("还没有可用的模型");
  });
});
