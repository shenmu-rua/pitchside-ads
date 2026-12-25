<script setup lang="ts">
// 出错时的说明：后端给的 message 加粗，hint 是怎么改（IF-APP-03）。
defineProps<{ error: { message: string; hint?: string | null } | null }>();
</script>

<template>
  <div v-if="error" class="notice" role="alert">
    <strong>{{ error.message }}</strong>
    <span v-if="error.hint">{{ error.hint }}</span>
  </div>
</template>

<style scoped>
.notice { display: flex; flex-direction: column; gap: 2px; padding: 12px 16px; border-left: 4px solid var(--danger); background: var(--danger-wash); border-radius: 0 var(--radius) var(--radius) 0; }
.notice strong { color: var(--danger); }
.notice span { color: var(--ink); font-size: 14px; }
</style>
