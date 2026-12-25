<script setup lang="ts">
// 一张图的判定，小标签：检出、未检出、失败、等待中。
defineProps<{ state: "bad" | "good" | "failed" | "pending" }>();
const text = { bad: "检出", good: "未检出", failed: "失败", pending: "等待中" } as const;
const cls = { bad: "tag-bad", good: "tag-good", failed: "tag-fail", pending: "tag-wait" } as const;
</script>

<template>
  <span class="tag" :class="cls[state]">{{ text[state] }}</span>
</template>
