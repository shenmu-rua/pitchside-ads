// 轮询：每隔一段时间查一次，直到 done 说结束了（批量任务的进度，D9-web 第 9 节：每 1 秒查一次，结束后停止）。
// 上一次请求回来之后才排下一次：网络慢的时候不会堆起一串请求。

export interface PollOptions<T> {
  load: () => Promise<T>;
  done: (value: T) => boolean;
  onValue: (value: T) => void;
  onError: (error: unknown) => void;
  intervalMs?: number;
}

/** 开始轮询，返回停止函数（页面离开时调用）。出错时停止并交给 onError。 */
export function poll<T>({ load, done, onValue, onError, intervalMs = 1000 }: PollOptions<T>): () => void {
  let stopped = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const tick = async () => {
    try {
      const value = await load();
      if (stopped) return;
      onValue(value);
      if (!done(value)) timer = setTimeout(tick, intervalMs);
    } catch (error) {
      if (!stopped) onError(error);
    }
  };
  void tick();
  return () => {
    stopped = true;
    if (timer !== undefined) clearTimeout(timer);
  };
}
