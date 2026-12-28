// Vite 配置：开发时把 /api 转给本机的后端（uv run pitchside-api），浏览器只和同一个地址打交道，不用处理跨域。
// 构建结果在 dist/，交给后端一并提供页面：uv run pitchside-api --web apps/web/dist
/// <reference types="vitest/config" />
import vue from "@vitejs/plugin-vue";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [vue()],
  server: {
    host: "127.0.0.1",
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
  test: {
    environment: "happy-dom",
    include: ["tests/**/*.test.ts"],
  },
});
