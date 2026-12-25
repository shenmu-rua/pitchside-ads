// 前端访问后端的唯一入口（FR-W11）：页面只调用这里的函数，不自己拼地址、不读工作区里的文件。
//
// 类型全部来自 schema.d.ts（由后端的接口文档生成，npm run gen:api），这里一个接口都不手写：
// 后端改了字段名或路径，重新生成类型之后，用到旧名字的地方在 npm run typecheck 时报错（AC-5）。
import type { components, paths } from "./schema";

export type Schemas = components["schemas"];
export type Health = Schemas["Health"];
export type CurrentModel = Schemas["CurrentModel"];
export type ModelInfo = Schemas["ModelInfo"];
export type DetectionRecord = Schemas["Record"];
export type DetectionBox = Schemas["DetectionBox"];
export type RecordPage = Schemas["RecordPage"];
export type RecordedModel = Schemas["RecordedModel"];
export type BatchCreated = Schemas["BatchCreated"];
export type BatchStatus = Schemas["BatchStatus"];
export type StatPoint = Schemas["StatPoint"];
export type ErrorBody = Schemas["ErrorBody"];

type QueryOf<P extends keyof paths> = paths[P] extends { get: { parameters: { query?: infer Q } } }
  ? NonNullable<Q>
  : never;
export type RecordQuery = QueryOf<"/api/v1/records">;
export type StatsQuery = QueryOf<"/api/v1/stats">;

/** 接口文档里有的路径：写错或后端改了路径，类型检查就报错。 */
function path<P extends keyof paths>(p: P): P {
  return p;
}

/** 后端返回的错误：说明（message）和提示（hint）原样显示给使用者（IF-APP-03）。 */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly hint: string | null,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

type QueryValue = string | number | boolean | null | undefined;

/** 查询字符串：空值不带上（后端按“不筛选”处理）。 */
export function queryString(query: object): string {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query) as [string, QueryValue][]) {
    if (value !== undefined && value !== null && value !== "") params.set(key, String(value));
  }
  const text = params.toString();
  return text ? `?${text}` : "";
}

async function toError(response: Response): Promise<ApiError> {
  try {
    const body = (await response.json()) as Partial<ErrorBody>;
    if (typeof body.message === "string") {
      return new ApiError(response.status, body.message, body.hint ?? null);
    }
  } catch {
    // 不是 JSON（比如代理服务器的出错页）：用下面的通用说明
  }
  return new ApiError(response.status, `后端返回了 ${response.status}`, "稍后再试；一直这样时查看后端日志");
}

async function call<T>(url: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, init);
  } catch {
    throw new ApiError(0, "连不上后端", "确认后端在运行（uv run odp-api），然后刷新页面");
  }
  if (!response.ok) throw await toError(response);
  return (await response.json()) as T;
}

function upload(field: string, files: File[]): FormData {
  const form = new FormData();
  for (const file of files) form.append(field, file, file.name);
  return form;
}

export const api = {
  health: () => call<Health>(path("/api/v1/health")),
  models: () => call<ModelInfo[]>(path("/api/v1/models")),
  switchModel: (body: Schemas["SwitchModel"]) =>
    call<CurrentModel>(path("/api/v1/models/current"), {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  detect: (file: File) =>
    call<DetectionRecord>(path("/api/v1/detections"), { method: "POST", body: upload("file", [file]) }),
  createBatch: (files: File[]) =>
    call<BatchCreated>(path("/api/v1/batches"), { method: "POST", body: upload("files", files) }),
  batch: (id: string) =>
    call<BatchStatus>(path("/api/v1/batches/{batch_id}").replace("{batch_id}", encodeURIComponent(id))),
  records: (query: RecordQuery) => call<RecordPage>(path("/api/v1/records") + queryString(query)),
  record: (id: string) =>
    call<DetectionRecord>(path("/api/v1/records/{record_id}").replace("{record_id}", encodeURIComponent(id))),
  recordedModels: () => call<RecordedModel[]>(path("/api/v1/records/models")),
  stats: (query: StatsQuery) => call<StatPoint[]>(path("/api/v1/stats") + queryString(query)),
  /** 导出地址：给下载链接用，浏览器直接下载，不经过 fetch。 */
  recordsCsvUrl: (query: RecordQuery) => path("/api/v1/exports/records.csv") + queryString(query),
  statsCsvUrl: (query: StatsQuery) => path("/api/v1/exports/stats.csv") + queryString(query),
};
