//! Blocking, loopback-only transport. GUI workers own calls and decode images away from the UI thread.
use crate::{timeline::Timeline, wire::*};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{Cursor, Read},
    net::{Ipv4Addr, SocketAddrV4},
    path::Path,
    sync::Arc,
    time::Duration,
};

const MB: u64 = 1024 * 1024;
const MAX_JSON: u64 = 128 * MB;
const MAX_SAMPLES: usize = 18_000;
const MAX_TRANSFER: u64 = 8 * 1024 * MB;
const PAGE_SIZE: usize = 200;

pub type Result<T> = std::result::Result<T, String>;
fn secret(v: &str) -> Result<()> {
    if v.len() > 512 || !v.bytes().all(|c| c.is_ascii_graphic()) {
        return Err("密钥只能使用不含空格的可见 ASCII 字符".into());
    }
    Ok(())
}
fn id(value: &str) -> Result<&str> {
    if value.len() == 32 && value.bytes().all(|c| matches!(c,b'0'..=b'9'|b'a'..=b'f')) {
        Ok(value)
    } else {
        Err("任务编号无效".into())
    }
}
pub(crate) fn path(job: &str) -> Result<String> {
    Ok(format!("/jobs/{}", id(job)?))
}
pub(crate) fn bounded(response: ureq::Response, limit: u64) -> Result<Vec<u8>> {
    let expected = response
        .header("Content-Length")
        .map(str::parse::<u64>)
        .transpose()
        .map_err(|_| "响应长度无效")?;
    if expected.is_some_and(|n| n > limit) {
        return Err("响应超过本地读取上限".into());
    }
    let mut bytes = Vec::new();
    response
        .into_reader()
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "读取本地服务响应失败")?;
    if bytes.len() as u64 > limit || expected.is_some_and(|n| n != bytes.len() as u64) {
        return Err("响应过长或未传输完整".into());
    }
    Ok(bytes)
}

fn error_message(code: u16) -> &'static str {
    match code {
        400 | 422 => "参数未通过校验",
        401 => "请检查本机访问密钥",
        403 => "角色权限或签认身份不足",
        404 => "记录或证据不存在",
        409 => "状态冲突，请刷新并核对版本",
        413 => "资料超出容量上限",
        416 => "回放位置越界",
        429 => "本机队列忙，请稍后重试",
        503 => "服务未就绪，请检查本机配置",
        _ => "本机请求未完成",
    }
}
pub(crate) fn receive(
    result: std::result::Result<ureq::Response, ureq::Error>,
) -> Result<ureq::Response> {
    match result {
        Ok(r) if (200..300).contains(&r.status()) => Ok(r),
        Ok(r) => Err(format!("HTTP {} · 已拒绝意外响应或重定向", r.status())),
        Err(ureq::Error::Status(code, r)) => {
            let body = bounded(r, 16 * 1024)
                .ok()
                .and_then(|d| serde_json::from_slice::<Value>(&d).ok());
            let message = body
                .as_ref()
                .and_then(|o| o.get("message"))
                .and_then(Value::as_str)
                .filter(|v| {
                    !v.is_empty()
                        && v.chars().count() <= 200
                        && !v.chars().any(char::is_control)
                        && !v.contains("://")
                });
            let msg = if code == 401 || code == 403 {
                error_message(code)
            } else {
                message.unwrap_or_else(|| error_message(code))
            };
            Err(format!("HTTP {code} · {msg}"))
        }
        Err(ureq::Error::Transport(_)) => {
            Err("无法连接本机服务或请求超时。请刷新任务记录，核对是否已受理。".into())
        }
    }
}
pub(crate) fn json_response<T: DeserializeOwned>(response: ureq::Response) -> Result<T> {
    if response.content_type() != "application/json" {
        return Err("本机服务返回了非 JSON 内容".into());
    }
    let bytes = bounded(response, MAX_JSON)?;
    serde_json::from_slice(&bytes).map_err(|e| {
        format!(
            "响应字段与接口版本不符（第 {} 行，第 {} 列）",
            e.line(),
            e.column()
        )
    })
}
#[derive(Clone)]
pub struct Client {
    agent: ureq::Agent,
    root: Arc<str>,
    key: Arc<str>,
}

fn gallery_tail(boundary: &str, gallery: Option<&Path>) -> Result<Vec<u8>> {
    let mut tail = Vec::new();
    if let Some(path) = gallery {
        let f = File::open(path).map_err(|_| "无法打开品牌图库")?;
        let mut data = Vec::new();
        f.take(16 * 1024 * 1024 + 1)
            .read_to_end(&mut data)
            .map_err(|_| "读取图库失败")?;
        if data.is_empty() || data.len() > 16 * 1024 * 1024 || !data.starts_with(b"PK\x03\x04") {
            return Err("请选择 16 MiB 以内的品牌图库 ZIP".into());
        }
        tail.extend_from_slice(format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"gallery\"; filename=\"gallery.zip\"\r\nContent-Type: application/zip\r\n\r\n").as_bytes());
        tail.extend(data);
    }
    tail.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    Ok(tail)
}

pub fn validate_live(address: &str) -> Result<()> {
    let Some((scheme, rest)) = address.split_once("://") else {
        return Err("请输入直播 URL，例如 https://直播主机/live.m3u8".into());
    };
    if !matches!(scheme, "http" | "https" | "rtsp")
        || rest.split('/').next().is_none_or(str::is_empty)
        || address.chars().count() > 2048
        || address
            .chars()
            .any(|c| c.is_control() || c.is_whitespace() || "\\@?#%;".contains(c))
    {
        return Err("仅支持不含账号、查询参数和片段的 HTTP、HTTPS、RTSP 直链。".into());
    }
    Ok(())
}

impl Client {
    pub fn new(port: u16, key: &str) -> Result<Self> {
        secret(key)?;
        if port == 0 {
            return Err("端口不能为零".into());
        }
        let root = format!(
            "http://{}/api/v1/football",
            SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)
        );
        Ok(Self {
            agent: ureq::AgentBuilder::new()
                .redirects(0)
                .timeout_connect(Duration::from_secs(4))
                .timeout(Duration::from_secs(60))
                .build(),
            root: root.into(),
            key: key.into(),
        })
    }
    pub(crate) fn request(&self, method: &str, route: &str) -> ureq::Request {
        let req = self.agent.request(method, &format!("{}{route}", self.root));
        if self.key.is_empty() {
            req
        } else {
            req.set("X-API-Key", &self.key)
        }
    }
    pub(crate) fn get<T: DeserializeOwned>(&self, route: &str) -> Result<T> {
        json_response(receive(self.request("GET", route).call())?)
    }
    pub(crate) fn post<T: DeserializeOwned>(
        &self,
        route: &str,
        value: &impl Serialize,
        credential: &str,
    ) -> Result<T> {
        secret(credential)?;
        let mut r = self
            .request("POST", route)
            .set("Content-Type", "application/json")
            .timeout(Duration::from_secs(240));
        if !credential.is_empty() {
            r = r.set("X-Football-Credential", credential)
        }
        let bytes = serde_json::to_vec(value).map_err(|_| "请求字段无法编码")?;
        json_response(receive(r.send_bytes(&bytes))?)
    }
    pub fn catalog(&self) -> Result<Catalog> {
        self.get("/catalog")
    }
    pub fn jobs(&self, offset: usize, limit: usize) -> Result<Jobs> {
        if !(1..=100).contains(&limit) {
            return Err("查询页大小无效".into());
        }
        self.get(&format!("/jobs?limit={limit}&offset={offset}"))
    }
    pub fn progress(&self, job: &str) -> Result<Job> {
        self.get(&path(job)?)
    }
    pub fn detail(&self, job: &str) -> Result<Detail> {
        let item: Detail = self.get(&format!("{}/detail", path(job)?))?;
        if item.job.id != job {
            return Err("服务返回了其他任务".into());
        }
        Ok(item)
    }
    pub fn acceptance(&self, job: &str) -> Result<Acceptance> {
        let a: Acceptance = self.get(&format!("{}/acceptance", path(job)?))?;
        if a.job_id != job {
            return Err("签认记录与当前任务不符".into());
        }
        Ok(a)
    }
    pub fn report(&self, job: &str, revision: u64) -> Result<Value> {
        self.get(&format!("{}/report?revision={revision}", path(job)?))
    }
    pub fn revisions(&self, job: &str) -> Result<Vec<Value>> {
        self.get(&format!("{}/revisions", path(job)?))
    }
    pub fn preview_revision(&self, job: &str, body: &Value) -> Result<Value> {
        self.post(&format!("{}/revisions/preview", path(job)?), body, "")
    }
    pub fn revise(&self, job: &str, revision: &Value) -> Result<Detail> {
        self.post(&format!("{}/revisions", path(job)?), revision, "")
    }
    pub fn contract(
        &self,
        job: &str,
        op: ContractAction,
        body: &Value,
        credential: &str,
    ) -> Result<Acceptance> {
        self.post(&format!("{}/{}", path(job)?, op.path()), body, credential)
    }
    pub fn publication(&self, job: &str, version: u64) -> Result<Value> {
        self.get(&format!("{}/publication?version={version}", path(job)?))
    }
    pub fn verify(&self, snapshot: &Value) -> Result<Value> {
        self.post("/verify", snapshot, "")
    }
    pub fn release(&self, job: &str, revision: u64, seq: u64, assist: bool) -> Result<Archive> {
        self.post(
            &format!("{}/exports", path(job)?),
            &json!({"expected_revision":revision,"expected_seq":seq,"approve_assist":assist}),
            "",
        )
    }
    pub fn cancel(&self, job: &str) -> Result<Job> {
        self.post(&format!("{}/cancel", path(job)?), &json!({}), "")
    }
    pub fn stop(&self, job: &str) -> Result<Job> {
        self.post(&format!("{}/stop", path(job)?), &json!({}), "")
    }
    pub fn direct_stream(
        &self,
        address: &str,
        selection: &Selection,
        gallery: Option<&Path>,
    ) -> Result<Job> {
        selection.validate()?;
        validate_live(address)?;
        let mut random = [0u8; 16];
        getrandom::fill(&mut random).map_err(|_| "无法创建请求")?;
        let boundary = format!("live-{:032x}", u128::from_be_bytes(random));
        let options = serde_json::to_string(selection).map_err(|_| "无法编码分析选项")?;
        let mut body=format!("--{boundary}\r\nContent-Disposition: form-data; name=\"options\"\r\n\r\n{options}\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"address\"\r\n\r\n{address}").into_bytes();
        body.extend(gallery_tail(&boundary, gallery)?);
        let req = self
            .request("POST", "/streams/direct")
            .set("X-Pitchside-Native", "live")
            .set(
                "Content-Type",
                &format!("multipart/form-data; boundary={boundary}"),
            );
        json_response(receive(req.send_bytes(&body))?)
    }
    pub fn live_preview(&self, id: &str) -> Result<Vec<u8>> {
        let r = receive(
            self.request("GET", &format!("{}/live-preview", path(id)?))
                .timeout(Duration::from_secs(5))
                .call(),
        )?;
        if r.status() == 204 {
            return Err("等待直播采样…".into());
        }
        const SIZE: usize = 768 * 432 * 3;
        let data = bounded(r, SIZE as u64)?;
        if data.len() != SIZE {
            return Err("直播画面不完整".into());
        }
        Ok(data)
    }
    pub fn stream(&self, alias: &str, selection: &Selection) -> Result<Job> {
        selection.validate()?;
        if alias.is_empty()
            || alias.len() > 64
            || !alias
                .bytes()
                .all(|c| matches!(c,b'a'..=b'z'|b'0'..=b'9'|b'-'|b'_'))
        {
            return Err("请从本机允许列表选择直播源".into());
        }
        let mut v = serde_json::to_value(selection).map_err(|_| "配置编码失败")?;
        v["stream_id"] = json!(alias);
        self.post("/streams", &v, "")
    }
    pub fn upload(&self, source: &Path, selection: &Selection, max_bytes: u64) -> Result<Job> {
        self.upload_with_gallery(source, selection, max_bytes, None)
    }
    pub fn upload_with_gallery(
        &self,
        source: &Path,
        selection: &Selection,
        max_bytes: u64,
        gallery: Option<&Path>,
    ) -> Result<Job> {
        selection.validate()?;
        let ext = extension(source)?;
        let file = File::open(source).map_err(|_| "无法打开本机素材，请核对文件位置和读取权限")?;
        let meta = file.metadata().map_err(|_| "读取素材属性失败")?;
        let size = meta.len();
        if !meta.is_file() || size == 0 || size > max_bytes.min(MAX_TRANSFER) {
            return Err("素材为空、超过上传限制或不是常规文件".into());
        }
        let mut random = [0u8; 16];
        getrandom::fill(&mut random).map_err(|_| "不可生成上传分隔符")?;
        let boundary = format!("sideline-{:032x}", u128::from_be_bytes(random));
        let options = serde_json::to_string(selection).map_err(|_| "无法编码分析选项")?;
        let front = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"options\"\r\n\r\n{options}\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"record.{ext}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
        );
        let tail = gallery_tail(&boundary, gallery)?;
        let length = size + (front.len() + tail.len()) as u64;
        let body = Cursor::new(front)
            .chain(file.take(size))
            .chain(Cursor::new(tail));
        let request = self
            .request("POST", "/jobs")
            .set(
                "Content-Type",
                &format!("multipart/form-data; boundary={boundary}"),
            )
            .set("Content-Length", &length.to_string())
            .timeout(Duration::from_secs(900));
        json_response(receive(request.send(body))?)
    }
    pub fn timeline(&self, job: &str, still: bool, keep: impl Fn() -> bool) -> Result<Timeline> {
        let base = path(job)?;
        let mut samples = Vec::new();
        let mut total = None;
        loop {
            if !keep() {
                return Err("已停止读取上一任务".into());
            }
            let page: Samples = self.get(&format!(
                "{base}/frames?limit={PAGE_SIZE}&offset={}",
                samples.len()
            ))?;
            if page.total > MAX_SAMPLES
                || total.is_some_and(|n| n != page.total)
                || page.items.is_empty()
                || page.items.len() > PAGE_SIZE
                || page.items.len() + samples.len() > page.total
            {
                return Err("帧清单为空、发生变化或超过本地上限".into());
            }
            total = Some(page.total);
            samples.extend(page.items);
            if samples.len() == page.total {
                break;
            }
        }
        Timeline::new(samples, still)
    }
}
pub fn extension(source: &Path) -> Result<String> {
    let text = source.to_str().ok_or("素材路径无法表示")?;
    if text.starts_with("//")
        || text.starts_with(r"\\")
        || text.contains("://")
        || text.contains(['\r', '\n', '\0'])
    {
        return Err("只接收本机文件，直播请从许可列表选择".into());
    }
    let ext = source
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if !matches!(
        ext.as_str(),
        "webm" | "mov" | "mp4" | "m4v" | "mkv" | "avi" | "jpg" | "jpeg" | "png"
    ) {
        return Err("不支持这种素材格式".into());
    }
    Ok(ext)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::Write, net::TcpListener, thread};
    fn endpoint(status: &'static str, body: &'static str) -> (Client, thread::JoinHandle<Vec<u8>>) {
        let sock = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = sock.local_addr().unwrap().port();
        let t = thread::spawn(move || {
            let (mut stream, _) = sock.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(4)))
                .unwrap();
            let mut data = Vec::new();
            while !data.ends_with(b"\r\n\r\n") {
                let mut byte = [0];
                stream.read_exact(&mut byte).unwrap();
                data.push(byte[0]);
                assert!(data.len() < 8192);
            }
            let len = String::from_utf8_lossy(&data)
                .to_lowercase()
                .lines()
                .find_map(|s| {
                    s.strip_prefix("content-length: ")
                        .and_then(|n| n.parse::<usize>().ok())
                })
                .unwrap_or(0);
            let mut input = vec![0; len];
            stream.read_exact(&mut input).unwrap();
            data.extend_from_slice(&input);
            write!(stream,"HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
            data
        });
        (Client::new(port, "local-test").unwrap(), t)
    }
    #[test]
    fn llm_settings_use_local_admin_transport_and_no_error_echo() {
        use crate::llm::{Input, Origin};
        let mut input = Input {
            url: "https://example.org/v1/chat/completions".into(),
            model: "model".into(),
            key: Some("provider-fixture".into()),
        };
        let saved = r#"{"source":"saved","url":"https://example.org/v1/chat/completions","model":"model","has_key":true}"#;
        let (c, t) = endpoint("200 OK", saved);
        assert!(c.save_llm(&input).unwrap().source == Origin::Saved);
        let req = String::from_utf8(t.join().unwrap()).unwrap();
        let (hdr, body) = req.split_once("\r\n\r\n").unwrap();
        assert!(hdr.starts_with("PUT /api/v1/football/llm-settings "));
        assert!(hdr.to_lowercase().contains("x-api-key: local-test"));
        assert!(!hdr.contains("provider-fixture"));
        assert_eq!(
            serde_json::from_str::<Value>(body).unwrap()["key"],
            "provider-fixture"
        );
        input.key = None;
        let (c, t) = endpoint("200 OK", r#"{"ok":true,"message":"connected"}"#);
        assert!(c.probe_llm(&input).unwrap().ok);
        let req = String::from_utf8(t.join().unwrap()).unwrap();
        assert!(req.starts_with("POST /api/v1/football/llm-settings/test "));
        assert!(!req.contains("\"key\""));
        let (c, t) = endpoint("422 Invalid", r#"{"message":"provider-fixture"}"#);
        assert!(!c.llm_settings().err().unwrap().contains("provider-fixture"));
        t.join().unwrap();
        let (c, t) = endpoint(
            "200 OK",
            r#"{"source":"none","url":"","model":"","has_key":false}"#,
        );
        assert!(!c.clear_llm().unwrap().has_key);
        assert!(
            t.join()
                .unwrap()
                .starts_with(b"DELETE /api/v1/football/llm-settings ")
        );
    }
    #[test]
    fn analysis_requires_explicit_consent_and_an_exact_snapshot() {
        let id = "1234567890abcdef1234567890abcdef";
        let local = r#"{"revision":7,"seq":1,"mode":"local","reason":"disabled","ready":false,"text":"summary","facts":{"observed_ms":90,"board_visible_ms":50,"known_ms":10,"unknown_ms":15,"brand_count":1}}"#;
        let (c, t) = endpoint("200 OK", local);
        let report = c.analysis_report(id, 7, 1, None).unwrap();
        assert!(report.approval().is_none());
        assert!(report.document(id).contains("R07 / E01"));
        let request = String::from_utf8(t.join().unwrap()).unwrap();
        assert!(request.starts_with(&format!("POST /api/v1/football/jobs/{id}/analysis-report ")));
        let body: Value = serde_json::from_str(request.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(
            body,
            json!({"expected_revision":7,"expected_seq":1,"approve_llm":false})
        );
        let (c, t) = endpoint("200 OK", local);
        assert!(c.analysis_report(id, 7, 2, None).is_err());
        t.join().unwrap();
        let remote = r#"{"revision":7,"seq":1,"mode":"llm","reason":"ok","ready":true,"model":"test","provider_host":"example.org","text":"draft","facts":{"observed_ms":90,"board_visible_ms":50,"known_ms":10,"unknown_ms":15,"brand_count":1}}"#;
        let (c, t) = endpoint("200 OK", remote);
        assert!(c.analysis_report(id, 7, 1, None).is_err());
        t.join().unwrap();
        let (c, t) = endpoint("200 OK", remote);
        let token = "f".repeat(64);
        let report = c.analysis_report(id, 7, 1, Some(&token)).unwrap();
        let request = String::from_utf8(t.join().unwrap()).unwrap();
        assert!(request.contains(&token));
        assert!(request.contains(r#""approve_llm":true"#));
        assert!(!report.document(id).contains(&token));
    }
    #[test]
    fn inputs_cannot_change_origin() {
        for v in ["../..", "a?b", "http://elsewhere", "", "ABC"] {
            assert!(path(v).is_err())
        }
        for v in [
            "https://elsewhere/a.mp4",
            r"\\host\file.mp4",
            "x\n.mp4",
            "a.mp4.exe",
        ] {
            assert!(extension(Path::new(v)).is_err())
        }
        assert_eq!(extension(Path::new("clip.M4V")).unwrap(), "m4v");
        assert!(Client::new(8000, "a\nb").is_err());
        assert!(Client::new(0, "").is_err());
    }
    #[test]
    fn no_credentials_in_url_or_body() {
        let (client, worker) = endpoint("403 Forbidden", r#"{"message":"private-test"}"#);
        let reason = client
            .contract(
                &"b".repeat(32),
                ContractAction::Publish,
                &json!({"actor":"demo"}),
                "private-test",
            )
            .unwrap_err();
        assert!(reason.contains("403") && !reason.contains("private-test"));
        let data = String::from_utf8(worker.join().unwrap())
            .unwrap()
            .to_lowercase();
        assert_eq!(data.matches("private-test").count(), 1);
        assert!(data.contains("x-api-key: local-test\r\n"));
        assert!(data.contains("x-football-credential: private-test\r\n"));
        assert!(data.ends_with(r#"{"actor":"demo"}"#));
    }
    #[test]
    fn upload_sends_only_a_fixed_basename() {
        let p = std::env::temp_dir().join(format!("private-dialog-{}.MOV", std::process::id()));
        let mut f = File::create_new(&p).unwrap();
        f.write_all(b"abc\0xyz").unwrap();
        drop(f);
        let options = Selection {
            board: "bundle:fixed".into(),
            ..Selection::default()
        };
        let (client, worker) = endpoint(
            "202 Accepted",
            r#"{"id":"12345678901234567890123456789012","video_id":"video","title":"录像","source_kind":"file","match_id":"match","match_name":"title","status":"queued","revision":0,"processed_frames":0,"processed_ms":0,"summary":{},"created_at":"date","updated_at":"date"}"#,
        );
        assert!(client.upload(&p, &options, 2).is_err());
        let reply = client.upload(&p, &options, 100);
        std::fs::remove_file(&p).unwrap();
        assert_eq!(reply.unwrap().status, Status::Queued);
        let raw = String::from_utf8(worker.join().unwrap()).unwrap();
        assert!(raw.starts_with("POST /api/v1/football/jobs "));
        assert!(raw.contains("filename=\"record.mov\"") && raw.contains("abc\0xyz"));
        assert_eq!(raw.matches("name=\"options\"").count(), 1);
        assert!(!raw.contains("private-dialog"));
    }
    #[test]
    fn rejects_bad_pagination_and_redirects() {
        let (client, t) = endpoint("200 OK", r#"{"items":[],"total":2}"#);
        assert!(client.timeline(&"a".repeat(32), false, || true).is_err());
        t.join().unwrap();
        let (client, t) = endpoint("302 Found\r\nLocation: http://127.0.0.1:7/", "{}");
        assert!(client.jobs(0, 10).unwrap_err().contains("302"));
        let req = String::from_utf8(t.join().unwrap()).unwrap();
        assert!(req.starts_with("GET /api/v1/football/jobs?limit=10&offset=0 "));
    }
}
