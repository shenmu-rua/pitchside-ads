<script setup lang="ts">
// 一条检测记录：画好框的图（可以切换原图）、判定、检测结果、当时的模型与阈值。检测页和历史详情共用。
import { computed, ref } from "vue";

import type { DetectionRecord } from "../api/client";
import { fullTime } from "../lib/format";

const props = defineProps<{ record: DetectionRecord }>();
const showOriginal = ref(false);

const alarmBoxes = computed(() => props.record.detections.filter((d) => d.cls === props.record.alarm_class));
const alarmName = computed(() => props.record.display_names[props.record.alarm_class] ?? props.record.alarm_class);
const names = computed(() => props.record.display_names);
</script>

<template>
  <div class="record">
    <figure class="picture">
      <img
        :src="showOriginal ? record.image_url : record.rendered_url"
        :alt="showOriginal ? `原图：${record.filename}` : `检测结果：${record.filename}`"
        :width="record.width"
        :height="record.height"
      />
      <figcaption>
        <span class="muted small">{{ record.filename }}，{{ record.width }}×{{ record.height }}</span>
        <div class="segmented" role="group" aria-label="显示哪张图">
          <button type="button" :aria-pressed="!showOriginal" @click="showOriginal = false">画好框的图</button>
          <button type="button" :aria-pressed="showOriginal" @click="showOriginal = true">原图</button>
        </div>
      </figcaption>
    </figure>

    <div class="side stack">
      <div v-if="record.violation" class="verdict bad">
        <strong>发现{{ alarmName }}</strong>
        <span class="num">{{ alarmBoxes.length }} 处</span>
      </div>
      <div v-else class="verdict good">
        <strong>没有发现{{ alarmName }}</strong>
        <span>告警类别：{{ record.alarm_class }}</span>
      </div>

      <section>
        <h3>检测结果</h3>
        <p v-if="!record.detections.length" class="muted small">这张图上没有超过阈值的目标。</p>
        <table v-else class="data">
          <thead>
            <tr><th>类别</th><th class="right">置信度</th></tr>
          </thead>
          <tbody>
            <tr v-for="(d, i) in record.detections" :key="i" :class="{ violation: d.cls === record.alarm_class }">
              <td>{{ d.display_name }}</td>
              <td class="right">
                <span class="score"><span :style="{ width: `${d.score * 100}%` }" /></span>
                <span class="num">{{ d.score.toFixed(2) }}</span>
              </td>
            </tr>
          </tbody>
        </table>
      </section>

      <section>
        <h3>当时的设置</h3>
        <dl class="facts">
          <dt>检测时间</dt><dd class="num">{{ fullTime(record.created_at) }}</dd>
          <dt>模型</dt><dd>{{ record.model.display_name }}<div class="mono muted">{{ record.model.ref }}</div></dd>
          <dt>后端</dt><dd>{{ record.model.backend }}</dd>
          <dt>阈值</dt>
          <dd>
            <span v-for="(value, cls) in record.thresholds" :key="cls" class="threshold num">{{ names[cls] ?? cls }} {{ value }}</span>
          </dd>
          <template v-if="record.batch_id">
            <dt>批量任务</dt><dd><RouterLink :to="`/batch/${record.batch_id}`">查看这一批</RouterLink></dd>
          </template>
        </dl>
        <p class="muted small">之后切换模型，这条记录的模型、阈值和判定都不会变。</p>
      </section>
    </div>
  </div>
</template>

<style scoped>
.record { display: grid; grid-template-columns: minmax(0, 1fr) 340px; gap: 24px; align-items: start; }
.picture { margin: 0; background: var(--paper); border: 1px solid var(--rule); border-radius: var(--radius); padding: 12px; }
.picture img { width: 100%; height: auto; max-height: 70vh; object-fit: contain; background: #101418; border-radius: 4px; }
.picture figcaption { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; margin-top: 10px; }
.side section { background: var(--paper); border: 1px solid var(--rule); border-radius: var(--radius); padding: 16px; }
.side h3 { margin-bottom: 8px; }
.verdict { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; padding: 16px 18px; border-radius: var(--radius); }
.verdict strong { font-size: 20px; }
/* 警戒带：只用在检出上 */
.verdict.bad { color: #fff; background: var(--danger); border-left: 14px solid transparent; border-image: var(--stripe) 1; }
.verdict.good { background: var(--ok-wash); color: var(--ok); border: 1px solid #c4e0cf; }
.verdict.good span { font-size: 13px; }
.score { display: inline-block; width: 64px; height: 6px; margin-right: 8px; background: var(--rule-soft); border-radius: 3px; vertical-align: middle; overflow: hidden; }
.score span { display: block; height: 100%; background: var(--ink); }
.facts { display: grid; grid-template-columns: 72px 1fr; gap: 6px 12px; margin: 0 0 10px; font-size: 14px; }
.facts dt { color: var(--muted); }
.facts dd { margin: 0; min-width: 0; }
.threshold { display: inline-block; margin-right: 12px; }
@media (max-width: 960px) { .record { grid-template-columns: minmax(0, 1fr); } }
</style>
