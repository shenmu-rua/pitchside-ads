<script setup lang="ts">
// 批量检测：选多张图或一个 zip，交给后台慢慢检测；每秒查一次进度，任务结束后停止（FR-W5）。
// 地址里带着任务编号（/batch/编号），刷新页面或者把地址发给别人，都能接着看进度。
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { useRoute, useRouter } from "vue-router";

import { ApiError, api, type BatchStatus } from "../api/client";
import DropZone from "../components/DropZone.vue";
import ErrorNotice from "../components/ErrorNotice.vue";
import VerdictTag from "../components/VerdictTag.vue";
import { bytes, fullTime } from "../lib/format";
import { poll } from "../lib/poll";
import { health } from "../lib/session";

const route = useRoute();
const router = useRouter();
const picked = ref<File[]>([]);
const error = ref<ApiError | null>(null);
const sending = ref(false);
const status = ref<BatchStatus | null>(null);
let stop: (() => void) | null = null;

const limits = computed(() => health.value?.limits ?? { max_image_bytes: 10 << 20, max_batch_images: 500, max_batch_bytes: 1 << 30 });
const totalSize = computed(() => picked.value.reduce((s, f) => s + f.size, 0));
const isZip = (f: File) => /\.zip$/i.test(f.name);
const batchId = computed(() => (typeof route.params.id === "string" ? route.params.id : null));
const violations = computed(() => status.value?.items.filter((i) => i.violation).length ?? 0);
const progress = computed(() => (status.value && status.value.total ? status.value.done / status.value.total : 0));
const running = computed(() => status.value !== null && ["queued", "running"].includes(status.value.status));
const show = ref<"all" | "bad" | "failed">("all");
const shown = computed(() =>
  (status.value?.items ?? []).filter((i) =>
    show.value === "bad" ? i.violation === true : show.value === "failed" ? i.status === "failed" : true,
  ),
);

function problem(files: File[]): ApiError | null {
  const zips = files.filter(isZip);
  if (zips.length && files.length > 1) return new ApiError(400, "zip 只能单独上传", "要么选多张图片，要么只选一个 zip");
  if (!zips.length && files.length > limits.value.max_batch_images) {
    return new ApiError(413, `一次最多 ${limits.value.max_batch_images} 张，这次选了 ${files.length} 张`, "分成几批提交");
  }
  const size = files.reduce((s, f) => s + f.size, 0);
  if (size > limits.value.max_batch_bytes) {
    return new ApiError(413, `一共 ${bytes(size)}，超过一次上传 ${bytes(limits.value.max_batch_bytes)} 的上限`, "分成几批提交");
  }
  return null;
}

function pick(files: File[]) {
  error.value = problem(files);
  picked.value = error.value ? [] : files;
}

async function submit() {
  sending.value = true;
  error.value = null;
  try {
    const created = await api.createBatch(picked.value);
    picked.value = [];
    await router.push(`/batch/${created.id}`);
  } catch (e) {
    error.value = e instanceof ApiError ? e : new ApiError(0, String(e), null);
  } finally {
    sending.value = false;
  }
}

function itemState(item: BatchStatus["items"][number]): "bad" | "good" | "failed" | "pending" {
  if (item.status === "failed") return "failed";
  if (item.status === "pending") return "pending";
  return item.violation ? "bad" : "good";
}

watch(
  batchId,
  (id) => {
    stop?.();
    stop = null;
    status.value = null;
    if (!id) return;
    stop = poll({
      load: () => api.batch(id),
      done: (s) => s.status === "finished" || s.status === "failed",
      onValue: (s) => (status.value = s),
      onError: (e) => (error.value = e instanceof ApiError ? e : new ApiError(0, String(e), null)),
    });
  },
  { immediate: true },
);
onBeforeUnmount(() => stop?.());
</script>

<template>
  <div class="stack">
    <header class="page-head">
      <div>
        <h1>批量检测</h1>
        <p>一次交给后台检测很多张：多张图片，或者一个 zip。每张图各记一条历史。</p>
      </div>
      <RouterLink v-if="batchId" to="/batch" class="btn">再提交一批</RouterLink>
    </header>
    <ErrorNotice :error="error" />

    <template v-if="!batchId">
      <DropZone
        accept=".jpg,.jpeg,.png,.zip,image/jpeg,image/png,application/zip"
        multiple
        :compact="picked.length > 0"
        title="把多张照片或一个 zip 拖到这里，或点击选择"
        :detail="`最多 ${limits.max_batch_images} 张，每张不超过 ${bytes(limits.max_image_bytes)}。坏图只记为失败，不影响其余的图。`"
        @pick="pick"
      />
      <div v-if="picked.length" class="panel chosen">
        <p>
          已选 <strong class="num">{{ picked.length }}</strong> 个文件，共 {{ bytes(totalSize) }}
          <span v-if="picked.some(isZip)" class="muted">（zip 里的图片张数由后端清点）</span>
        </p>
        <div class="actions">
          <button type="button" class="btn" @click="picked = []">重新选择</button>
          <button type="button" class="btn btn-primary" :disabled="sending" @click="submit">
            {{ sending ? "正在上传…" : "开始检测" }}
          </button>
        </div>
      </div>
    </template>

    <template v-else-if="status">
      <section class="panel stack">
        <div class="progress-head">
          <h2>
            {{ { queued: "排队中", running: "正在检测", finished: "检测完成", failed: "任务中断" }[status.status] }}
          </h2>
          <span class="muted small num">提交于 {{ fullTime(status.created_at) }}</span>
        </div>
        <div
          class="bar"
          role="progressbar"
          aria-label="已处理"
          :aria-valuenow="status.done"
          aria-valuemin="0"
          :aria-valuemax="status.total"
        >
          <span :style="{ width: `${progress * 100}%` }" :class="{ live: running }" />
        </div>
        <div class="figures">
          <div><strong>{{ status.done }} / {{ status.total }}</strong><span>已处理</span></div>
          <div class="bad"><strong>{{ violations }}</strong><span>检出</span></div>
          <div><strong>{{ status.failed }}</strong><span>失败</span></div>
        </div>
        <p v-if="status.status === 'failed'" class="muted">
          这一批没有做完（例如后端重启了）。没做的图已标为失败，可以重新提交。
        </p>
      </section>

      <section class="panel stack">
        <div class="segmented" role="group" aria-label="显示哪些图">
          <button type="button" :aria-pressed="show === 'all'" @click="show = 'all'">全部 {{ status.total }}</button>
          <button type="button" :aria-pressed="show === 'bad'" @click="show = 'bad'">检出 {{ violations }}</button>
          <button type="button" :aria-pressed="show === 'failed'" @click="show = 'failed'">失败 {{ status.failed }}</button>
        </div>
        <p v-if="!shown.length" class="empty">没有这样的图。</p>
        <div v-else class="table-wrap">
          <table class="data">
            <thead>
              <tr><th class="right">序号</th><th>文件</th><th>结果</th><th>说明</th><th /></tr>
            </thead>
            <tbody>
              <tr v-for="item in shown" :key="item.index" :class="{ violation: item.violation }">
                <td class="right num muted">{{ item.index + 1 }}</td>
                <td class="name">{{ item.filename }}</td>
                <td><VerdictTag :state="itemState(item)" /></td>
                <td class="small muted">{{ item.error ?? "" }}</td>
                <td class="right">
                  <RouterLink v-if="item.record_id" :to="`/history/${item.record_id}`">查看</RouterLink>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </template>
  </div>
</template>

<style scoped>
.chosen { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }
.actions { display: flex; gap: 10px; }
.progress-head { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; }
.bar { height: 10px; background: var(--rule-soft); border-radius: 5px; overflow: hidden; }
.bar span { display: block; height: 100%; background: var(--ink); transition: width 0.4s ease; }
.bar span.live { background: var(--amber); }
.name { word-break: break-all; }
</style>
