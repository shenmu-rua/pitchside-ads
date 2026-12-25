<script setup lang="ts">
// 模型：列出全部模型（只读模型说明），标出当前模型；切换当前模型。阈值不齐、后端用不了的模型不能选，写明原因（FR-W9）。
import { onMounted, reactive, ref } from "vue";

import { ApiError, api, type ModelInfo } from "../api/client";
import ErrorNotice from "../components/ErrorNotice.vue";
import { runId } from "../lib/format";
import { refreshHealth } from "../lib/session";

const models = ref<ModelInfo[] | null>(null);
const error = ref<ApiError | null>(null);
const done = ref<string | null>(null);
const switching = ref<string | null>(null);
const backends = reactive<Record<string, string>>({});

async function load() {
  try {
    models.value = await api.models();
  } catch (e) {
    error.value = e instanceof ApiError ? e : new ApiError(0, String(e), null);
  }
}
onMounted(load);

const title = (m: ModelInfo) => m.aliases[0] ?? m.display_name;
const usable = (m: ModelInfo) => m.backends.filter((b) => b.available);

async function choose(m: ModelInfo) {
  switching.value = m.ref;
  error.value = null;
  done.value = null;
  try {
    const current = await api.switchModel({ ref: m.ref, backend: backends[m.ref] || null });
    done.value = `已切换到 ${current.display_name}（${runId(current.ref)}，后端 ${current.backend}）。之后的检测都用它；已有的历史记录不变。`;
    await Promise.all([load(), refreshHealth()]);
  } catch (e) {
    error.value = e instanceof ApiError ? e : new ApiError(0, String(e), null);
  } finally {
    switching.value = null;
  }
}
</script>

<template>
  <div class="stack">
    <header class="page-head">
      <div>
        <h1>模型</h1>
        <p>检测用哪个模型。切换之后，新的检测用新模型，已有的历史记录保持原样。</p>
      </div>
    </header>
    <ErrorNotice :error="error" />
    <p v-if="done" class="panel ok" role="status">{{ done }}</p>

    <div v-if="models && !models.length" class="panel empty">
      <p>还没有模型。</p>
      <p>在服务器上用命令行训练（odp train run）、在验证集上选好阈值之后，模型会出现在这里。</p>
    </div>

    <ul v-else-if="models" class="models">
      <li v-for="m in models" :key="m.ref" class="panel" :class="{ current: m.is_current }">
        <div class="head">
          <div>
            <h2>{{ title(m) }} <span v-if="m.is_current" class="tag tag-current">当前模型</span></h2>
            <p class="muted small">{{ m.display_name }}，数据集 {{ m.dataset }}</p>
          </div>
          <div class="metric">
            <strong class="num">{{ m.metrics.mAP50 !== undefined ? m.metrics.mAP50.toFixed(3) : "—" }}</strong>
            <span class="muted small">mAP50（训练时）</span>
          </div>
        </div>
        <dl class="facts">
          <dt>阈值</dt>
          <dd>
            <template v-if="m.thresholds_ready">
              <span v-for="cls in m.classes" :key="cls" class="num item">{{ m.display_names[cls] ?? cls }} {{ m.thresholds[cls] }}</span>
            </template>
            <span v-else class="missing">不齐</span>
          </dd>
          <dt>后端</dt>
          <dd>
            <span v-for="b in m.backends" :key="b.name" class="item" :class="{ off: !b.available }" :title="b.reason ?? ''">
              {{ b.name }}{{ b.available ? "" : "（不可用）" }}
            </span>
          </dd>
          <dt>引用</dt>
          <dd class="mono muted">{{ m.ref }}</dd>
        </dl>
        <p v-if="!m.selectable" class="reason">{{ m.reason }}</p>
        <div v-else-if="!m.is_current" class="actions">
          <label v-if="usable(m).length > 1" class="field">
            后端
            <select v-model="backends[m.ref]">
              <option value="">{{ m.predictor }}（模型说明里的）</option>
              <option v-for="b in usable(m).filter((b) => b.name !== m.predictor)" :key="b.name" :value="b.name">{{ b.name }}</option>
            </select>
          </label>
          <button type="button" class="btn btn-primary" :disabled="switching !== null" @click="choose(m)">
            {{ switching === m.ref ? "正在加载模型…" : "设为当前模型" }}
          </button>
        </div>
      </li>
    </ul>
  </div>
</template>

<style scoped>
.models { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 12px; }
.models li.current { border-color: var(--amber); box-shadow: inset 4px 0 0 var(--amber); }
.head { display: flex; justify-content: space-between; gap: 16px; align-items: start; }
.head h2 { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.metric { display: flex; flex-direction: column; align-items: end; }
.metric strong { font-size: 22px; }
.facts { display: grid; grid-template-columns: 48px 1fr; gap: 4px 12px; margin: 12px 0 0; font-size: 14px; }
.facts dt { color: var(--muted); }
.facts dd { margin: 0; min-width: 0; }
.item { display: inline-block; margin-right: 14px; }
.item.off { color: var(--faint); text-decoration: line-through; }
.missing { color: var(--danger); font-weight: 600; }
.reason { margin-top: 12px; padding: 10px 12px; background: #f6f7f8; border-radius: var(--radius); color: var(--muted); font-size: 14px; }
.actions { display: flex; align-items: end; gap: 12px; margin-top: 14px; }
.ok { border-left: 4px solid var(--ok); color: var(--ok); }
</style>
