<script setup lang="ts">
// 历史详情：原图、画好框的图、检测结果、当时的模型与阈值（FR-W6、FR-W7）。
import { ref, watch } from "vue";
import { useRoute, useRouter } from "vue-router";

import { ApiError, api, type DetectionRecord } from "../api/client";
import ErrorNotice from "../components/ErrorNotice.vue";
import RecordView from "../components/RecordView.vue";

const route = useRoute();
const router = useRouter();
const record = ref<DetectionRecord | null>(null);
const error = ref<ApiError | null>(null);

watch(
  () => route.params.id,
  async (id) => {
    if (typeof id !== "string") return;
    record.value = null;
    error.value = null;
    try {
      record.value = await api.record(id);
    } catch (e) {
      error.value = e instanceof ApiError ? e : new ApiError(0, String(e), null);
    }
  },
  { immediate: true },
);
function back() {
  if (window.history.length > 1) router.back();
  else void router.push("/history");
}
</script>

<template>
  <div class="stack">
    <header class="page-head">
      <div>
        <h1>检测记录</h1>
        <p v-if="record" class="mono">{{ record.id }}</p>
      </div>
      <button type="button" class="btn" @click="back">返回</button>
    </header>
    <ErrorNotice :error="error" />
    <RecordView v-if="record" :record="record" />
  </div>
</template>
