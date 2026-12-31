//! A report is an unverified draft for one snapshot, separate from signed exports.
use crate::client::{Client, Result, json_response, path, receive};
use serde::Deserialize;
use serde_json::json;
use std::time::Duration;

#[derive(Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Facts {
    pub observed_ms: u64,
    pub board_visible_ms: u64,
    pub known_ms: u64,
    pub unknown_ms: u64,
    pub brand_count: u64,
}
#[derive(Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Local,
    Llm,
}

#[derive(Deserialize)]
pub struct Report {
    pub revision: u64,
    pub seq: u64,
    pub mode: Mode,
    pub reason: String,
    pub ready: bool,
    pub provider_host: Option<String>,
    pub model: Option<String>,
    approval_token: Option<String>,
    pub facts: Facts,
    pub text: String,
}
impl Report {
    pub fn approval(&self) -> Option<&str> {
        if !self.ready
            || self.provider_host.as_deref().is_none_or(str::is_empty)
            || self.model.as_deref().is_none_or(str::is_empty)
        {
            return None;
        }
        self.approval_token
            .as_deref()
            .filter(|s| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit()))
    }
    pub fn document(&self, job: &str) -> String {
        let source = match self.mode {
            Mode::Local => "本机摘要".to_owned(),
            Mode::Llm => format!(
                "AI 分析草稿 · {} / {}",
                self.provider_host.as_deref().unwrap_or_default(),
                self.model.as_deref().unwrap_or_default()
            ),
        };
        format!(
            "{source} · 仅供复核，不能作为签认或结算依据\n任务 {job} · R{:02} / E{:02}\n\n{}\n",
            self.revision, self.seq, self.text
        )
    }
}

impl Client {
    pub fn analysis_report(
        &self,
        job: &str,
        revision: u64,
        seq: u64,
        approval: Option<&str>,
    ) -> Result<Report> {
        self.analysis_edit(job, revision, seq, approval, "", "")
    }
    pub fn analysis_edit(
        &self,
        job: &str,
        revision: u64,
        seq: u64,
        approval: Option<&str>,
        edit: &str,
        previous: &str,
    ) -> Result<Report> {
        let mut body = json!({"expected_revision":revision,"expected_seq":seq,"approve_llm":approval.is_some()});
        if !edit.trim().is_empty() {
            body["edit"] = json!(edit);
            body["previous"] = json!(previous);
        }
        if let Some(token) = approval {
            body["approval_token"] = json!(token);
        }
        if body.to_string().len() + if approval.is_none() { 96 } else { 0 } > 8192 {
            return Err("草稿和修改要求合计超过 8 KiB，请缩短后重新预览。".into());
        }
        let req = self
            .request("POST", &format!("{}/analysis-report", path(job)?))
            .set("Content-Type", "application/json")
            .timeout(Duration::from_secs(35));
        let report: Report = json_response(receive(req.send_string(&body.to_string()))?)?;
        if report.revision != revision
            || report.seq != seq
            || report.text.trim().is_empty()
            || (report.mode == Mode::Llm && (approval.is_none() || report.reason != "ok"))
        {
            return Err("报告与本次请求不一致，请刷新任务。".into());
        }
        Ok(report)
    }
}
