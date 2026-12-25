<script setup lang="ts">
// 历史：按时间、模型、是否检出筛选，分页（FR-W6）。筛选条件写在地址里：刷新、后退、发给别人都还是这一页。
import { computed, onMounted, ref, watch } from "vue";
import { useRoute, useRouter } from "vue-router";

import { ApiError, api, type RecordPage, type RecordQuery, type RecordedModel } from "../api/client";
import ErrorNotice from "../components/ErrorNotice.vue";
import VerdictTag from "../components/VerdictTag.vue";
import { runId, shortTime } from "../lib/format";

const SIZE = 20;
const route = useRoute();
const router = useRouter();
const page = ref<RecordPage | null>(null);
const models = ref<RecordedModel[]>([]);
const error = ref<ApiError | null>(null);
const loading = ref(false);

const text = (v: unknown) => (typeof v === "string" ? v : "");
const query = computed<RecordQuery>(() => ({
  from: text(route.query.from) || null,
  to: text(route.query.to) || null,
  model: text(route.query.model) || null,
  violation: route.query.violation === "true" ? true : route.query.violation === "false" ? false : null,
  page: Number(text(route.query.page)) || 1,
  size: SIZE,
}));
const pages = computed(() => (page.value ? Math.max(1, Math.ceil(page.value.total / SIZE)) : 1));
const filtered = computed(() => Boolean(query.value.from || query.value.to || query.value.model || query.value.violation !== null));

function update(change: Record<string, string | null>) {
  const next: Record<string, string> = {};
  for (const [k, v] of Object.entries({ ...route.query, page: null, ...change })) {
    if (typeof v === "string" && v) next[k] = v;
  }
  void router.push({ path: "/history", query: next });
}
function onInput(key: string, event: Event) {
  update({ [key]: (event.target as HTMLInputElement | HTMLSelectElement).value || null });
}

watch(
  query,
  async (q) => {
    loading.value = true;
    error.value = null;
    try {
      page.value = await api.records(q);
    } catch (e) {
      error.value = e instanceof ApiError ? e : new ApiError(0, String(e), null);
    } finally {
      loading.value = false;
    }
  },
  { immediate: true },
);
onMounted(async () => {
  try {
    models.value = await api.recordedModels();
  } catch {
    // 筛选项拿不到时只是少一个下拉框，列表照常
  }
});
</script>

<template>
  <div class="stack">
    <header class="page-head">
      <div>
        <h1>历史</h1>
        <p>每一次检测的照片、判定和当时用的模型。</p>
      </div>
      <a class="btn" :href="api.recordsCsvUrl({ ...query, page: undefined, size: undefined })" download>导出 CSV</a>
    </header>

    <form class="filters panel" @submit.prevent>
      <label class="field">从<input type="date" :value="query.from ?? ''" @change="onInput('from', $event)" /></label>
      <label class="field">到<input type="date" :value="query.to ?? ''" @change="onInput('to', $event)" /></label>
      <label class="field">
        模型
        <select :value="query.model ?? ''" @change="onInput('model', $event)">
          <option value="">全部模型</option>
          <option v-for="m in models" :key="m.ref" :value="m.ref">{{ m.display_name }}（{{ runId(m.ref) }}，{{ m.records }} 条）</option>
        </select>
      </label>
      <label class="field">
        结果
        <select :value="query.violation === null ? '' : String(query.violation)" @change="onInput('violation', $event)">
          <option value="">全部</option>
          <option value="true">只看检出</option>
          <option value="false">只看未检出</option>
        </select>
      </label>
      <button v-if="filtered" type="button" class="btn" @click="router.push('/history')">清除筛选</button>
    </form>

    <ErrorNotice :error="error" />

    <section class="panel" :aria-busy="loading">
      <div v-if="page && !page.items.length" class="empty">
        <p>{{ filtered ? "没有符合条件的记录。" : "还没有检测记录。" }}</p>
        <p><RouterLink to="/">去检测一张照片</RouterLink></p>
      </div>
      <div v-else-if="page" class="table-wrap">
        <table class="data">
          <thead>
            <tr><th>照片</th><th>时间</th><th>文件</th><th>模型</th><th>结果</th><th class="right">框数</th></tr>
          </thead>
          <tbody>
            <tr
              v-for="r in page.items"
              :key="r.id"
              class="clickable"
              :class="{ violation: r.violation }"
              tabindex="0"
              @click="router.push(`/history/${r.id}`)"
              @keydown.enter="router.push(`/history/${r.id}`)"
            >
              <td><img class="thumb" :src="r.rendered_url" :alt="r.filename" loading="lazy" /></td>
              <td class="num">{{ shortTime(r.created_at) }}</td>
              <td class="name">{{ r.filename }}<span v-if="r.batch_id" class="muted small">（批量）</span></td>
              <td class="small">{{ r.model.display_name }}<div class="mono muted">{{ runId(r.model.ref) }}</div></td>
              <td><VerdictTag :state="r.violation ? 'bad' : 'good'" /></td>
              <td class="right num">{{ r.detections.length }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <nav v-if="page && page.total > SIZE" class="pager" aria-label="翻页">
        <button type="button" class="btn" :disabled="(query.page ?? 1) <= 1" @click="update({ page: String((query.page ?? 1) - 1) })">上一页</button>
        <span class="muted num">第 {{ query.page }} / {{ pages }} 页，共 {{ page.total }} 条</span>
        <button type="button" class="btn" :disabled="(query.page ?? 1) >= pages" @click="update({ page: String((query.page ?? 1) + 1) })">下一页</button>
      </nav>
    </section>
  </div>
</template>

<style scoped>
.thumb { width: 88px; height: 60px; object-fit: cover; border-radius: 3px; background: var(--rule-soft); }
.name { word-break: break-all; max-width: 280px; }
.pager { display: flex; align-items: center; justify-content: center; gap: 16px; margin-top: 16px; }
</style>
