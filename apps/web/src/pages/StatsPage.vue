<script setup lang="ts">
// 统计：按天（或按周）的检测张数与检出率，看检出率是不是在下降（FR-W8）。默认最近 30 天。
import { computed, onMounted, ref, watch } from "vue";
import { useRoute, useRouter } from "vue-router";

import { ApiError, api, type RecordedModel, type StatPoint, type StatsQuery } from "../api/client";
import ErrorNotice from "../components/ErrorNotice.vue";
import StatsChart from "../components/StatsChart.vue";
import { daysAgo, isoDay, percent, runId } from "../lib/format";

const route = useRoute();
const router = useRouter();
const points = ref<StatPoint[]>([]);
const models = ref<RecordedModel[]>([]);
const error = ref<ApiError | null>(null);

const text = (v: unknown) => (typeof v === "string" ? v : "");
const query = computed<StatsQuery>(() => ({
  from: text(route.query.from) || daysAgo(29),
  to: text(route.query.to) || isoDay(new Date()),
  model: text(route.query.model) || null,
  by: route.query.by === "week" ? "week" : "day",
}));
const totals = computed(() => {
  const images = points.value.reduce((s, p) => s + p.images, 0);
  const violations = points.value.reduce((s, p) => s + p.violations, 0);
  return { images, violations, rate: images ? violations / images : null };
});

function update(change: Record<string, string | null>) {
  const next: Record<string, string> = {};
  for (const [k, v] of Object.entries({ ...route.query, ...change })) {
    if (typeof v === "string" && v) next[k] = v;
  }
  void router.push({ path: "/stats", query: next });
}
function onInput(key: string, event: Event) {
  update({ [key]: (event.target as HTMLInputElement | HTMLSelectElement).value || null });
}

watch(
  query,
  async (q) => {
    error.value = null;
    try {
      points.value = await api.stats(q);
    } catch (e) {
      error.value = e instanceof ApiError ? e : new ApiError(0, String(e), null);
    }
  },
  { immediate: true },
);
onMounted(async () => {
  try {
    models.value = await api.recordedModels();
  } catch {
    // 没有筛选项时照常显示全部模型的统计
  }
});
</script>

<template>
  <div class="stack">
    <header class="page-head">
      <div>
        <h1>统计</h1>
        <p>按上传日期汇总图片检测结果，不代表曝光时长。</p>
      </div>
      <a class="btn" :href="api.statsCsvUrl(query)" download>导出 CSV</a>
    </header>

    <form class="filters panel" @submit.prevent>
      <label class="field">从<input type="date" :value="query.from ?? ''" @change="onInput('from', $event)" /></label>
      <label class="field">到<input type="date" :value="query.to ?? ''" @change="onInput('to', $event)" /></label>
      <label class="field">
        模型
        <select :value="query.model ?? ''" @change="onInput('model', $event)">
          <option value="">全部模型</option>
          <option v-for="m in models" :key="m.ref" :value="m.ref">{{ m.display_name }}（{{ runId(m.ref) }}）</option>
        </select>
      </label>
      <div class="field">
        汇总
        <div class="segmented" role="group" aria-label="汇总方式">
          <button type="button" :aria-pressed="query.by === 'day'" @click="update({ by: null })">按天</button>
          <button type="button" :aria-pressed="query.by === 'week'" @click="update({ by: 'week' })">按周</button>
        </div>
      </div>
    </form>

    <ErrorNotice :error="error" />

    <section class="panel stack">
      <div class="figures">
        <div><strong>{{ totals.images }}</strong><span>检测张数</span></div>
        <div class="bad"><strong>{{ totals.violations }}</strong><span>检出张数</span></div>
        <div><strong>{{ percent(totals.rate) }}</strong><span>检出率</span></div>
      </div>
      <StatsChart v-if="points.length" :points="points" />
      <p v-if="points.length && !totals.images" class="empty">这段时间没有检测记录。</p>
    </section>

    <section v-if="totals.images" class="panel">
      <h2>明细</h2>
      <div class="table-wrap">
        <table class="data">
          <thead>
            <tr>
              <th>{{ query.by === "week" ? "周（从星期一起）" : "日期" }}</th>
              <th class="right">检测张数</th><th class="right">检出张数</th><th class="right">检出率</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="p in points" :key="p.period" :class="{ muted: !p.images }">
              <td class="num">{{ p.period }}</td>
              <td class="right num">{{ p.images }}</td>
              <td class="right num">{{ p.violations }}</td>
              <td class="right num">{{ percent(p.rate) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </div>
</template>

<style scoped>
h2 { margin-bottom: 8px; }
</style>
