<script setup lang="ts">
// 选文件：拖进来，或者点一下打开文件选择框（键盘按回车、空格也行）。
import { ref } from "vue";

const props = defineProps<{ accept: string; multiple?: boolean; title: string; detail: string; compact?: boolean }>();
const emit = defineEmits<{ pick: [files: File[]] }>();
const input = ref<HTMLInputElement | null>(null);
const over = ref(false);

function take(list: FileList | null | undefined) {
  const files = Array.from(list ?? []);
  if (files.length) emit("pick", props.multiple ? files : files.slice(0, 1));
}
function onDrop(event: DragEvent) {
  over.value = false;
  take(event.dataTransfer?.files);
}
function onChange(event: Event) {
  const target = event.target as HTMLInputElement;
  take(target.files);
  target.value = ""; // 同一个文件再选一次也能触发
}
</script>

<template>
  <div
    class="drop"
    :class="{ over, compact }"
    role="button"
    tabindex="0"
    @click="input?.click()"
    @keydown.enter.prevent="input?.click()"
    @keydown.space.prevent="input?.click()"
    @dragover.prevent="over = true"
    @dragleave="over = false"
    @drop.prevent="onDrop"
  >
    <svg viewBox="0 0 48 32" width="48" height="32" aria-hidden="true">
      <path d="M6 24a18 18 0 0 1 36 0z" fill="none" stroke="currentColor" stroke-width="2.5" />
      <path d="M2 24h44v4H2z" fill="currentColor" />
      <path d="M24 6v12M19 11l5-5 5 5" fill="none" stroke="currentColor" stroke-width="2.5" />
    </svg>
    <strong>{{ title }}</strong>
    <span>{{ detail }}</span>
    <input ref="input" type="file" :accept="accept" :multiple="multiple" hidden @change="onChange" />
  </div>
</template>

<style scoped>
.drop { display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 6px; min-height: 260px; padding: 32px; border: 2px dashed #b8c1c8; border-radius: var(--radius); background: var(--paper); color: var(--muted); cursor: pointer; text-align: center; }
.drop.compact { min-height: 140px; }
.drop svg { color: var(--faint); margin-bottom: 6px; }
.drop strong { color: var(--ink); font-size: 17px; }
.drop.over, .drop:hover { border-color: var(--amber); background: var(--amber-wash); }
.drop.over svg, .drop:hover svg { color: #b57a00; }
</style>
