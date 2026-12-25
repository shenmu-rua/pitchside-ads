// 显示用的格式：时间、比例、文件大小。只管怎么写给人看，不改数据。

/** 检测时间（后端给的是带时区的 ISO 8601）→ “12-14 15:03”；不同年份时带上年份。 */
export function shortTime(iso: string, now: Date = new Date()): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  const pad = (n: number) => String(n).padStart(2, "0");
  const day = `${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
  return date.getFullYear() === now.getFullYear() ? day : `${date.getFullYear()}-${day}`;
}

/** 完整时间：“2026-12-14 15:03:21”。 */
export function fullTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

/** 0～1 的比例 → “12.5%”；空值写“—”。 */
export function percent(rate: number | null | undefined, digits = 1): string {
  return rate === null || rate === undefined ? "—" : `${(rate * 100).toFixed(digits)}%`;
}

/** 字节 → “3.2 MB”。 */
export function bytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

/** 本地日期 → “2026-12-14”（给 input type=date 和接口的 from、to 用）。 */
export function isoDay(date: Date): string {
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

/** n 天前（含今天算第 1 天：daysAgo(29) 和今天一起是 30 天）。 */
export function daysAgo(n: number, from: Date = new Date()): string {
  const date = new Date(from);
  date.setDate(date.getDate() - n);
  return isoDay(date);
}

/** 模型的运行编号（引用的最后一段）。同一分钟训练的两个模型显示名相同，靠它区分。 */
export function runId(ref: string): string {
  return ref.split("/").pop() ?? ref;
}
