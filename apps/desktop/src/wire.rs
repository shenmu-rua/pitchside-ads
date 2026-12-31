//! Typed boundaries for the local football service. Nullable measurements are never defaulted to zero.
use crate::timeline::Sample;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Read,
    Operate,
    Admin,
}

impl Role {
    pub fn can_write(self) -> bool {
        self != Self::Read
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Read => "只读",
            Self::Operate => "操作员",
            Self::Admin => "管理员",
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Choice {
    pub id: String,
    pub label: Option<String>,
    pub model: Option<String>,
    pub calibration: Option<String>,
    pub dataset: Option<String>,
    pub arch: Option<String>,
    pub imgsz: Option<u32>,
    pub threshold: Option<f64>,
    pub weights_sha256: Option<String>,
    #[serde(flatten)]
    pub details: BTreeMap<String, Value>,
}
impl Choice {
    pub fn title(&self) -> &str {
        self.label.as_deref().unwrap_or(&self.id)
    }
}

#[derive(Debug, Deserialize)]
pub struct Limits {
    pub max_pending: u32,
    pub max_upload_bytes: u64,
    pub max_image_bytes: u64,
    pub max_evidence_bytes: u64,
    pub max_duration_ms: u64,
    pub max_frames: usize,
    pub max_sample_fps: f64,
    pub video_extensions: Vec<String>,
    pub image_extensions: Vec<String>,
}

#[derive(Debug, Deserialize)]
pub struct Catalog {
    pub board: Vec<Choice>,
    pub logo: Vec<Choice>,
    pub brand: Vec<Choice>,
    pub streams: Vec<String>,
    pub limits: Limits,
    pub role: Role,
    pub services: BTreeMap<String, bool>,
    pub acceptance_ready: bool,
    pub recovered: usize,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Queued,
    Running,
    Cancelled,
    Failed,
    Finished,
}
impl Status {
    pub fn active(self) -> bool {
        matches!(self, Self::Queued | Self::Running)
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Queued => "排队中",
            Self::Running => "分析中",
            Self::Cancelled => "已取消",
            Self::Failed => "失败",
            Self::Finished => "已完成",
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Job {
    pub id: String,
    pub video_id: String,
    pub title: String,
    pub source_kind: String,
    pub match_id: String,
    pub match_name: String,
    pub status: Status,
    pub revision: u64,
    pub processed_frames: u64,
    pub processed_ms: u64,
    pub progress_ratio: Option<f32>,
    pub error: Option<String>,
    pub summary: Value,
    pub created_at: String,
    pub updated_at: String,
}
impl Job {
    pub fn source_label(&self) -> &'static str {
        match self.source_kind.as_str() {
            "file" => "录像",
            "stream" => "直播",
            "image" => "单图",
            _ => "未知",
        }
    }
    pub fn done(&self) -> bool {
        self.status == Status::Finished
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Archive {
    pub archive: String,
    pub archive_sha256: String,
    pub revision: u64,
    pub acceptance_seq: u64,
    pub acceptance_status: Option<String>,
    pub pdf: Option<bool>,
    #[serde(flatten)]
    pub other: BTreeMap<String, Value>,
}
#[derive(Debug, Deserialize)]
pub struct Detail {
    #[serde(default)]
    pub segment_values: Value,
    #[serde(flatten)]
    pub job: Job,
    pub config: Value,
    pub exports: Vec<Archive>,
    pub export_status: String,
    pub audit: Vec<Value>,
    pub report: Option<Value>,
}
impl Detail {
    pub fn latest_archive(&self, seq: u64) -> Option<&Archive> {
        self.exports
            .iter()
            .rev()
            .find(|a| a.acceptance_seq == seq && a.revision == self.job.revision)
    }
}

#[derive(Debug, Deserialize)]
pub struct Page<T> {
    pub total: usize,
    pub items: Vec<T>,
}
pub type Jobs = Page<Job>;
pub type Samples = Page<Sample>;

#[derive(Debug, Deserialize)]
pub struct Acceptance {
    pub revision: u64,
    pub seq: u64,
    pub ready: bool,
    pub events: Vec<Value>,
    pub limitations: Vec<String>,
    pub job_id: String,
    pub terms: Option<Value>,
    pub state: String,
    pub result: Option<Value>,
    pub current: Option<Value>,
    pub disputes: Vec<Value>,
    pub history: Vec<Value>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Selection {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rates: Option<Value>,
    pub board: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logo: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub brand: Option<String>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub title: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub match_id: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub match_name: String,
    pub device: String,
    pub sample_fps: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_duration_ms: Option<u64>,
}
impl Default for Selection {
    fn default() -> Self {
        Self {
            rates: None,
            board: String::new(),
            logo: None,
            brand: None,
            title: String::new(),
            match_id: String::new(),
            match_name: String::new(),
            device: "cpu".into(),
            sample_fps: 4.,
            max_duration_ms: None,
        }
    }
}
impl Selection {
    pub fn validate(&self) -> Result<(), String> {
        if self.board.is_empty() {
            return Err("请选择经过验证的栏面模型".into());
        }
        if self.brand.is_some() && self.logo.is_none() {
            return Err("品牌检索需要先选择标志模型".into());
        }
        if self.device != "cpu"
            && (self.device.is_empty()
                || self.device.len() > 4
                || !self.device.bytes().all(|c| c.is_ascii_digit())
                || self.device.len() > 1 && self.device.starts_with('0'))
        {
            return Err("请指定 CPU 或数字设备编号".into());
        }
        if !self.sample_fps.is_finite()
            || self.sample_fps <= 0.
            || self.sample_fps > 30.
            || self
                .max_duration_ms
                .is_some_and(|v| v == 0 || v > 10_800_000)
        {
            return Err("采样率或时限超出接口范围".into());
        }
        for value in [&self.title, &self.match_id, &self.match_name] {
            if value.chars().count() > 200
                || value.chars().any(char::is_control)
                || value.contains("://")
            {
                return Err("请缩短名称或移除网址与控制字符".into());
            }
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContractAction {
    Terms,
    Publish,
    Dispute,
    Resolve,
    Decide,
}
impl ContractAction {
    pub(crate) fn path(self) -> &'static str {
        match self {
            Self::Terms => "terms",
            Self::Publish => "publish",
            Self::Dispute => "disputes",
            Self::Resolve => "resolve",
            Self::Decide => "decisions",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selection_requires_real_choice() {
        let mut selected = Selection::default();
        assert!(selected.validate().is_err());
        selected.board = "bundle:board".into();
        selected.validate().unwrap();
        let obj = serde_json::to_value(&selected).unwrap();
        assert_eq!(obj.as_object().unwrap().len(), 3);
        assert!(obj.get("brand").is_none());
        selected.sample_fps = f64::NAN;
        assert!(selected.validate().is_err());
        selected.sample_fps = 2.;
        selected.brand = Some("gallery:a".into());
        assert!(selected.validate().is_err());
        selected.logo = Some("bundle:logo".into());
        selected.validate().unwrap();
    }
    #[test]
    fn unknown_states_do_not_gain_permissions() {
        assert!(serde_json::from_str::<Role>("\"owner\"").is_err());
        assert!(serde_json::from_str::<Status>("\"ok\"").is_err());
        assert!(!Role::Read.can_write());
        assert!(!Status::Failed.active());
    }
}
