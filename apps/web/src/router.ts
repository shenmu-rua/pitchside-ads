// 页面路由。用 # 形式的地址（/#/history?from=…）：后端只要原样提供 index.html，不用为每个页面配置转发。
import { createRouter, createWebHashHistory } from "vue-router";

import BatchPage from "./pages/BatchPage.vue";
import DetectPage from "./pages/DetectPage.vue";
import HistoryPage from "./pages/HistoryPage.vue";
import ModelsPage from "./pages/ModelsPage.vue";
import RecordPage from "./pages/RecordPage.vue";
import StatsPage from "./pages/StatsPage.vue";

export const router = createRouter({
  history: createWebHashHistory(),
  routes: [
    { path: "/", component: DetectPage, meta: { title: "检测" } },
    { path: "/batch", component: BatchPage, meta: { title: "批量检测" } },
    { path: "/batch/:id", component: BatchPage, meta: { title: "批量检测" } },
    { path: "/history", component: HistoryPage, meta: { title: "历史" } },
    { path: "/history/:id", component: RecordPage, meta: { title: "检测记录" } },
    { path: "/stats", component: StatsPage, meta: { title: "统计" } },
    { path: "/models", component: ModelsPage, meta: { title: "模型" } },
    { path: "/:rest(.*)*", redirect: "/" },
  ],
});

router.afterEach((to) => {
  document.title = `${String(to.meta.title ?? "足球广告栏检测")} · Pitchside Ads`;
});
