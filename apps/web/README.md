# Pitchside Ads · Web 前端

Vue 3 + TypeScript（严格模式）+ Vite。五个页面：检测、批量、历史（含详情）、统计、模型。只通过 `/api/v1/` 访问后端，不读工作区里的文件。

```bash
npm ci                 # 按 package-lock.json 安装（版本都已锁定）
npm run dev            # 开发：http://127.0.0.1:5173 ，/api 转给 http://127.0.0.1:8000（另开终端 uv run pitchside-api）
npm run build          # 构建到 dist/，交给后端提供：uv run pitchside-api --web apps/web/dist
npm run typecheck      # vue-tsc --noEmit
npm test               # Vitest
npm run gen:api        # 由后端重新生成 openapi.json 与 src/api/schema.d.ts（需要 uv）
npm run check:api      # 重新生成并和仓库里的比较：后端改了接口而前端没跟上时失败
```

## 接口约定

`src/api/schema.d.ts` 由后端的接口文档生成，提交进仓库，不要手改；`src/api/client.ts` 是访问后端的唯一入口，类型全部取自它。
后端改了一个字段名，重新生成之后 `npm run typecheck` 会在每个用到旧名字的地方报错（D9-web AC-5）。

## 设计

浅色的阅读区，左侧深色导航栏与桌面端同色系，强调色是安全帽的橙黄。只有“违规”用斜纹警戒带标出来，其余保持安静。
字体用系统自带的中文字体（内网部署，不从外网取字体），数字等宽。宽度到 390 像素的手机上也不横向滚动。
