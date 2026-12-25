<script setup lang="ts">
// 统计图：柱子是每天（或每周）的检测张数，折线是检出率。没有检测的日子没有检出率，折线在那里断开，不把两边直接连起来。
// 不用图表库：一张 SVG 就够，也少一个依赖。下面的表格是同样的数据，读屏软件和要抄数字的人都用得上。
import { computed } from "vue";

import type { StatPoint } from "../api/client";
import { percent } from "../lib/format";

const props = defineProps<{ points: StatPoint[] }>();
const W = 760;
const H = 260;
const M = { top: 16, right: 52, bottom: 30, left: 44 };
const plotW = W - M.left - M.right;
const plotH = H - M.top - M.bottom;

function nice(max: number): number {
  if (max <= 4) return 4;
  const step = 10 ** Math.floor(Math.log10(max));
  for (const k of [1, 2, 2.5, 5, 10]) if (k * step >= max) return k * step;
  return 10 * step;
}

const maxImages = computed(() => nice(Math.max(0, ...props.points.map((p) => p.images))));
const maxRate = computed(() => {
  const top = Math.max(0, ...props.points.map((p) => p.rate ?? 0));
  return top <= 0.25 ? 0.25 : top <= 0.5 ? 0.5 : 1;
});
const slot = computed(() => plotW / Math.max(1, props.points.length));
const x = (i: number) => M.left + slot.value * (i + 0.5);
const yImages = (n: number) => M.top + plotH - (n / maxImages.value) * plotH;
const yRate = (r: number) => M.top + plotH - (r / maxRate.value) * plotH;

const bars = computed(() =>
  props.points.map((p, i) => {
    const w = Math.max(2, Math.min(28, slot.value * 0.6));
    return { x: x(i) - w / 2, y: yImages(p.images), w, h: M.top + plotH - yImages(p.images), p };
  }),
);
/** 检出率折线：遇到没有检测的日子就断开，分成几段。 */
const segments = computed(() => {
  const out: string[] = [];
  let current: string[] = [];
  props.points.forEach((p, i) => {
    if (p.rate === null) {
      if (current.length) out.push(current.join(" "));
      current = [];
    } else {
      current.push(`${x(i).toFixed(1)},${yRate(p.rate).toFixed(1)}`);
    }
  });
  if (current.length) out.push(current.join(" "));
  return out;
});
const dots = computed(() =>
  props.points.flatMap((p, i) => (p.rate === null ? [] : [{ cx: x(i), cy: yRate(p.rate), p }])),
);
const every = computed(() => Math.max(1, Math.ceil(props.points.length / 10)));
const ticks = computed(() => [0, 0.5, 1].map((k) => ({ y: M.top + plotH - k * plotH, images: maxImages.value * k, rate: maxRate.value * k })));
const label = (period: string) => period.slice(5);
const summary = computed(() => {
  const total = props.points.reduce((s, p) => s + p.images, 0);
  const bad = props.points.reduce((s, p) => s + p.violations, 0);
  return `共 ${props.points.length} 段，检测 ${total} 张，检出 ${bad} 张`;
});
</script>

<template>
  <figure class="chart">
    <div class="legend small">
      <span><i class="key bar" />检测张数（左轴）</span>
      <span><i class="key line" />检出率（右轴）</span>
    </div>
    <svg :viewBox="`0 0 ${W} ${H}`" role="img" :aria-label="summary">
      <g class="grid">
        <line v-for="t in ticks" :key="t.y" :x1="M.left" :x2="W - M.right" :y1="t.y" :y2="t.y" />
      </g>
      <g class="axis">
        <text v-for="t in ticks" :key="`l${t.y}`" :x="M.left - 8" :y="t.y + 4" text-anchor="end">{{ t.images }}</text>
        <text v-for="t in ticks" :key="`r${t.y}`" :x="W - M.right + 8" :y="t.y + 4">{{ percent(t.rate, Number.isInteger(t.rate * 100) ? 0 : 1) }}</text>
        <template v-for="(p, i) in points" :key="p.period">
          <text v-if="i % every === 0" :x="x(i)" :y="H - 8" text-anchor="middle">{{ label(p.period) }}</text>
        </template>
      </g>
      <g class="bars">
        <rect v-for="b in bars" :key="b.p.period" :x="b.x" :y="b.y" :width="b.w" :height="b.h" rx="2">
          <title>{{ b.p.period }}：检测 {{ b.p.images }} 张，检出 {{ b.p.violations }} 张，检出率 {{ percent(b.p.rate) }}</title>
        </rect>
      </g>
      <g class="rate">
        <polyline v-for="(s, i) in segments" :key="i" :points="s" />
        <circle v-for="d in dots" :key="d.p.period" :cx="d.cx" :cy="d.cy" r="3.5">
          <title>{{ d.p.period }}：检出率 {{ percent(d.p.rate) }}</title>
        </circle>
      </g>
    </svg>
  </figure>
</template>

<style scoped>
.chart { margin: 0; }
.legend { display: flex; gap: 20px; color: var(--muted); margin-bottom: 6px; }
.key { display: inline-block; width: 14px; margin-right: 6px; vertical-align: middle; }
.key.bar { height: 10px; background: #8796a3; border-radius: 2px; }
.key.line { height: 3px; background: var(--danger); }
svg { width: 100%; height: auto; display: block; }
.grid line { stroke: var(--rule-soft); }
.axis text { fill: var(--faint); font-size: 11px; font-variant-numeric: tabular-nums; }
.bars rect { fill: #8796a3; }
.rate polyline { fill: none; stroke: var(--danger); stroke-width: 2.5; stroke-linejoin: round; }
.rate circle { fill: var(--paper); stroke: var(--danger); stroke-width: 2; }
</style>
