// 各页面共用的“当前状态”：后端版本、当前模型、上传上限。启动时取一次，切换模型之后再取一次。
import { ref } from "vue";

import { ApiError, api, type Health } from "../api/client";

export const health = ref<Health | null>(null);
export const healthError = ref<ApiError | null>(null);

export async function refreshHealth(): Promise<void> {
  try {
    health.value = await api.health();
    healthError.value = null;
  } catch (error) {
    healthError.value = error instanceof ApiError ? error : new ApiError(0, String(error), null);
  }
}
