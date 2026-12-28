<script setup lang="ts">
// 外框：左侧导航与当前模型，右侧是页面。
import { onMounted } from "vue";

import ErrorNotice from "./components/ErrorNotice.vue";
import { runId } from "./lib/format";
import { health, healthError, refreshHealth } from "./lib/session";

onMounted(refreshHealth);
const links = [
  { to: "/", label: "检测", exact: true },
  { to: "/batch", label: "批量检测", exact: false },
  { to: "/history", label: "历史", exact: false },
  { to: "/stats", label: "统计", exact: false },
  { to: "/models", label: "模型", exact: false },
];
</script>

<template>
  <div class="shell">
    <aside class="rail">
      <RouterLink to="/" class="brand">
        <svg viewBox="0 0 32 24" width="32" height="24" aria-hidden="true">
          <rect x="1" y="3" width="30" height="18" rx="2" fill="none" stroke="#f2a516" stroke-width="2"/><path d="M16 3v18" stroke="#f2a516"/><circle cx="16" cy="12" r="4" fill="none" stroke="#f2a516"/></svg>
        <span>
          <strong>足球广告栏检测</strong>
          <small>Pitchside Ads</small>
        </span>
      </RouterLink>
      <nav aria-label="页面">
        <RouterLink
          v-for="link in links"
          :key="link.to"
          :to="link.to"
          :class="{ active: link.exact ? $route.path === link.to : $route.path.startsWith(link.to) }"
          :aria-current="(link.exact ? $route.path === link.to : $route.path.startsWith(link.to)) ? 'page' : undefined"
        >
          {{ link.label }}
        </RouterLink>
      </nav>
      <section class="current" aria-live="polite">
        <h2>当前模型</h2>
        <template v-if="health?.current_model">
          <p class="model">{{ health.current_model.display_name }}</p>
          <p class="detail mono">{{ runId(health.current_model.ref) }}</p>
          <p class="detail">后端 {{ health.current_model.backend }}</p>
          <p class="detail num">
            阈值
            <span v-for="(v, cls) in health.current_model.thresholds" :key="cls">
              {{ health.current_model.display_names[cls] ?? cls }} {{ v }}
            </span>
          </p>
          <p v-if="!health.current_model.alarm_class_known" class="warn">
            告警类别 {{ health.current_model.alarm_class }} 不在这个模型的类别里，无法判断是否检出
          </p>
        </template>
        <p v-else-if="health" class="warn">
          还没有可用的模型。<RouterLink to="/models">去选一个</RouterLink>
        </p>
        <p v-else-if="healthError" class="warn">{{ healthError.message }}</p>
      </section>
    </aside>
    <main class="main">
      <ErrorNotice v-if="healthError && !health" :error="healthError" class="top-error" />
      <RouterView />
    </main>
  </div>
</template>

<style scoped>
/* 导航栏跟着视口吸顶；左边一列整列铺成深色，页面再长也不会在导航栏下面露出一截浅色 */
.shell { display: grid; grid-template-columns: 220px minmax(0, 1fr); min-height: 100vh; background: linear-gradient(to right, var(--rail) 220px, transparent 220px); }
.rail { background: var(--rail); color: var(--rail-ink); padding: 20px 14px; display: flex; flex-direction: column; gap: 24px; position: sticky; top: 0; height: 100vh; }
.brand { display: flex; gap: 10px; align-items: center; color: #fff; text-decoration: none; padding: 0 6px; }
.brand strong { display: block; font-size: 15px; }
.brand small { display: block; color: #8b97a3; font-size: 12px; }
nav { display: flex; flex-direction: column; gap: 2px; }
nav a { color: var(--rail-ink); text-decoration: none; padding: 8px 12px; border-radius: 4px; border-left: 3px solid transparent; }
nav a:hover { background: #29323b; color: #fff; }
nav a.active { background: #2b343e; color: #fff; border-left-color: var(--amber); font-weight: 600; }
.current { margin-top: auto; border-top: 1px solid #333d47; padding: 14px 6px 0; font-size: 13px; }
.current h2 { font-size: 12px; font-weight: 600; color: #8b97a3; margin-bottom: 6px; }
.current .model { color: #fff; font-weight: 600; word-break: break-all; }
.current .detail { color: #9aa6b1; }
.current .detail span { margin-left: 6px; }
.current .warn { color: #f5c86a; }
.current .warn a { color: #f5c86a; }
.main { padding: 28px 32px 48px; max-width: 1280px; width: 100%; }
.top-error { margin-bottom: 20px; }
@media (max-width: 860px) {
  .shell { grid-template-columns: minmax(0, 1fr); background: none; } /* 1fr 会被宽表格撑开；minmax(0, …) 让表格在自己的框里横向滚动 */
  .rail { position: static; height: auto; flex-direction: row; flex-wrap: wrap; align-items: center; gap: 12px; padding: 12px; }
  nav { flex-direction: row; flex-wrap: wrap; }
  nav a { border-left: 0; border-bottom: 3px solid transparent; }
  nav a.active { border-bottom-color: var(--amber); }
  .current { margin-top: 0; border-top: 0; width: 100%; padding: 0 6px; }
  .main { padding: 20px 16px 40px; }
}
</style>
