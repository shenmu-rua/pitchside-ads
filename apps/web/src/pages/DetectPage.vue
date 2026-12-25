<script setup lang="ts">
// 检测：拖一张现场照片进来，看画好框的图、结果和判定；同时记进历史（FR-W4）。
import { computed, onBeforeUnmount, ref } from "vue";

import { ApiError, api, type DetectionRecord } from "../api/client";
import DropZone from "../components/DropZone.vue";
import ErrorNotice from "../components/ErrorNotice.vue";
import RecordView from "../components/RecordView.vue";
import { bytes } from "../lib/format";
import { health } from "../lib/session";

const record = ref<DetectionRecord | null>(null);
const error = ref<ApiError | null>(null);
const busy = ref(false);
const preview = ref<string | null>(null);
const maxBytes = computed(() => health.value?.limits.max_image_bytes ?? 10 * 1024 * 1024);
const noModel = computed(() => health.value !== null && !health.value.current_model);

function release() {
  if (preview.value) URL.revokeObjectURL(preview.value);
  preview.value = null;
}
onBeforeUnmount(release);

async function detect(files: File[]) {
  const file = files[0];
  if (!file) return;
  error.value = null;
  if (!/\.(jpe?g|png)$/i.test(file.name) && !["image/jpeg", "image/png"].includes(file.type)) {
    error.value = new ApiError(415, `${file.name} 不是 jpg、png 图片`, "批量检测页可以上传 zip");
    return;
  }
  if (file.size > maxBytes.value) {
    error.value = new ApiError(413, `${file.name} 有 ${bytes(file.size)}，超过 ${bytes(maxBytes.value)} 的上限`, "压缩或缩小后再上传");
    return;
  }
  release();
  preview.value = URL.createObjectURL(file);
  record.value = null;
  busy.value = true;
  try {
    record.value = await api.detect(file);
  } catch (e) {
    error.value = e instanceof ApiError ? e : new ApiError(0, String(e), null);
  } finally {
    busy.value = false;
    release();
  }
}
</script>

<template>
  <div class="stack">
    <header class="page-head">
      <div>
        <h1>检测一张现场照片</h1>
        <p>上传足球转播截图，检查场边广告栏。</p>
      </div>
      <button v-if="record" type="button" class="btn btn-primary" @click="record = null">检测下一张</button>
    </header>

    <ErrorNotice :error="error" />
    <p v-if="noModel" class="panel">
      还没有可用的模型，现在上传会失败。先到<RouterLink to="/models">模型</RouterLink>页选一个。
    </p>

    <div v-if="busy" class="busy panel">
      <img v-if="preview" :src="preview" alt="正在检测的照片" />
      <p>正在检测…</p>
    </div>
    <template v-else-if="record">
      <RecordView :record="record" />
      <p class="small muted">
        已记进历史。<RouterLink :to="`/history/${record.id}`">在历史中查看</RouterLink>
      </p>
    </template>
    <DropZone
      v-else
      accept=".jpg,.jpeg,.png,image/jpeg,image/png"
      title="把现场照片拖到这里，或点击选择"
      :detail="`一次一张，jpg 或 png，不超过 ${bytes(maxBytes)}。很多张请用批量检测。`"
      @pick="detect"
    />
  </div>
</template>

<style scoped>
.busy { display: flex; flex-direction: column; align-items: center; gap: 12px; }
.busy img { max-height: 50vh; opacity: 0.55; border-radius: 4px; }
.busy p { color: var(--muted); }
</style>
