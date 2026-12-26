//! Strictly local report lookups. Query text is sent in the body, never in a URL.
use crate::{
    agreement::Stamp,
    client::{Client, Result, path},
};
use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

#[derive(Debug, Deserialize)]
pub struct Citation {
    pub field: String,
    pub excerpt: String,
    pub revision: u64,
    pub seq: u64,
}
#[derive(Debug, Deserialize)]
pub struct Answer {
    pub job_id: String,
    pub revision: Option<u64>,
    pub seq: Option<u64>,
    pub intent: String,
    pub answered: bool,
    pub answer: String,
    pub sources: Vec<Citation>,
    pub limitations: Vec<String>,
}
impl Answer {
    fn check(&self, stamp: &Stamp) -> Result<()> {
        let live = self.revision == Some(stamp.revision) && self.seq == Some(stamp.seq);
        // An unsupported question is rejected before opening the database.
        let refused = !self.answered
            && self.sources.is_empty()
            && self.revision.is_none()
            && self.seq.is_none();
        if self.job_id != stamp.job
            || !(live || refused)
            || self.answer.trim().is_empty()
            || self.intent.is_empty()
            || self.sources.len() > 32
            || (self.answered && self.sources.is_empty())
            || self.sources.iter().any(|s| {
                s.field.is_empty()
                    || s.excerpt.is_empty()
                    || s.excerpt.chars().count() > 128
                    || s.revision > stamp.revision
                    || s.seq > stamp.seq
            })
        {
            return Err("答复与当前报告或来源记录不符，请刷新任务".into());
        }
        Ok(())
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Lookup {
    #[default]
    ContractId,
    VideoId,
    JobId,
    Sha256,
    Reference,
}
impl Lookup {
    pub const ALL: [Self; 5] = [
        Self::ContractId,
        Self::VideoId,
        Self::JobId,
        Self::Sha256,
        Self::Reference,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Self::ContractId => "合同编号",
            Self::VideoId => "播出编号",
            Self::JobId => "任务编号",
            Self::Sha256 => "发布摘要",
            Self::Reference => "验收引用",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize)]
pub struct Query {
    pub by: Lookup,
    pub value: String,
    pub revision: Option<u64>,
    pub version: Option<u64>,
}
#[derive(Deserialize, Debug, Clone, Copy, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Vote {
    Pending,
    Confirm,
    Return,
}
impl Vote {
    pub fn label(self) -> &'static str {
        match self {
            Self::Pending => "未签认",
            Self::Confirm => "确认",
            Self::Return => "退回",
        }
    }
}
#[derive(Deserialize, Debug)]
pub struct Registration {
    pub revision: u64,
    pub acceptance_version: u64,
    pub acceptance_seq: u64,
    pub acceptance_status: String,
    pub archive_sha256: String,
    pub manifest_sha256: String,
    pub current: bool,
}
#[derive(Deserialize, Debug)]
pub struct Publication {
    pub job_id: String,
    pub video_id: String,
    pub contract_id: String,
    pub revision: u64,
    pub version: u64,
    pub sha256: String,
    pub reference: String,
    pub current: bool,
    pub status: String,
    pub current_status: String,
    pub decision_state: String,
    pub party_a: Vote,
    pub party_b: Vote,
    pub package: Option<Registration>,
}
#[derive(Deserialize, Debug)]
pub struct Matches {
    pub items: Vec<Publication>,
    pub truncated: bool,
}

fn digest(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|c| c.is_ascii_hexdigit())
}
/// Offline transcription check. The reference is public and grants no access.
pub fn reference(sha: &str) -> Result<String> {
    if !digest(sha) {
        return Err("请输入完整的发布快照 SHA-256".into());
    }
    let mut payload = [0u8; 35];
    for (i, v) in payload[..32].iter_mut().enumerate() {
        *v = u8::from_str_radix(&sha[i * 2..i * 2 + 2], 16).map_err(|_| "发布摘要无效")?;
    }
    let checksum = Sha256::new()
        .chain_update(b"fba1-")
        .chain_update(&payload[..32])
        .finalize();
    payload[32..].copy_from_slice(&checksum[..3]);
    Ok(format!("fba1-{}", URL_SAFE_NO_PAD.encode(payload)))
}

impl Query {
    pub fn validate(&self) -> Result<()> {
        let value = self.value.as_str();
        if value.trim().is_empty()
            || value.trim() != value
            || value.chars().count() > 256
            || value.chars().any(char::is_control)
            || [self.revision, self.version]
                .into_iter()
                .flatten()
                .any(|v| v == 0 || v > i64::MAX as u64)
        {
            return Err("请填写一个完整标识，修订号与发布版次需为正整数或留空".into());
        }
        match self.by {
            Lookup::JobId => {
                path(value)?;
            }
            Lookup::Sha256 if !digest(value) => return Err("请使用完整发布摘要".into()),
            Lookup::Reference => {
                let invalid = "验收引用无效，请核对抄录内容";
                let data = URL_SAFE_NO_PAD
                    .decode(value.strip_prefix("fba1-").ok_or(invalid)?)
                    .map_err(|_| invalid)?;
                if data.len() != 35
                    || Sha256::new()
                        .chain_update(b"fba1-")
                        .chain_update(&data[..32])
                        .finalize()[..3]
                        != data[32..]
                {
                    return Err(invalid.into());
                }
            }
            _ => {}
        }
        Ok(())
    }
    fn check(&self, result: &Matches) -> Result<()> {
        if result.items.len() > 10 || (result.truncated && result.items.len() != 10) {
            return Err("返回的记录数量不符合查询条件".into());
        }
        let mut keys = std::collections::HashSet::new();
        for item in &result.items {
            let hit = match self.by {
                Lookup::ContractId => item.contract_id == self.value,
                Lookup::JobId => item.job_id == self.value,
                Lookup::VideoId => item.video_id == self.value,
                Lookup::Reference => item.reference == self.value,
                Lookup::Sha256 => item.sha256.eq_ignore_ascii_case(&self.value),
            };
            if !hit
                || path(&item.job_id).is_err()
                || item.video_id.is_empty()
                || item.contract_id.is_empty()
                || item.revision == 0
                || item.version == 0
                || !keys.insert((&item.job_id, item.version))
                || self.revision.is_some_and(|v| v != item.revision)
                || self.version.is_some_and(|v| v != item.version)
                || reference(&item.sha256)? != item.reference
                || item.package.as_ref().is_some_and(|p| {
                    p.revision != item.revision
                        || p.acceptance_version != item.version
                        || p.acceptance_seq == 0
                        || !digest(&p.archive_sha256)
                        || !digest(&p.manifest_sha256)
                        || (p.current && (!item.current || p.acceptance_status != item.status))
                })
            {
                return Err("追溯记录与标识、版本或导出登记不符".into());
            }
        }
        Ok(())
    }
}

impl Client {
    pub fn inquire(&self, stamp: &Stamp, question: &str) -> Result<Answer> {
        if question.trim().is_empty()
            || question.chars().count() > 120
            || question.chars().any(char::is_control)
        {
            return Err("请输入 1 至 120 字的单个问题".into());
        }
        let reply: Answer = self.post(
            &format!("{}/inquiry", path(&stamp.job)?),
            &json!({
                "question": question,
                "expected_revision": stamp.revision,
                "expected_seq": stamp.seq,
            }),
            "",
        )?;
        reply.check(stamp)?;
        Ok(reply)
    }

    pub fn trace_publications(&self, query: &Query) -> Result<Matches> {
        query.validate()?;
        let result: Matches = self.post("/trace", query, "")?;
        query.check(&result)?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn test_stamp() -> Stamp {
        Stamp {
            job: "a".repeat(32),
            revision: 3,
            seq: 4,
            version: None,
            sha256: None,
        }
    }
    #[test]
    fn an_answer_must_belong_to_its_view_and_have_evidence() {
        let stamp = test_stamp();
        let mut a = Answer {
            job_id: stamp.job.clone(),
            revision: None,
            seq: None,
            intent: "unsupported".into(),
            answered: false,
            answer: "未匹配".into(),
            sources: vec![],
            limitations: vec![],
        };
        a.check(&stamp).unwrap();
        a.answered = true;
        assert!(a.check(&stamp).is_err());
        a.revision = Some(3);
        a.seq = Some(4);
        assert!(a.check(&stamp).is_err());
        a.sources.push(Citation {
            field: "terms".into(),
            excerpt: "1.00".into(),
            revision: 1,
            seq: 2,
        });
        a.check(&stamp).unwrap();
        a.sources[0].seq = 5;
        assert!(a.check(&stamp).is_err());
        a.sources[0].seq = 3;
        a.job_id = "b".repeat(32);
        assert!(a.check(&stamp).is_err());
    }
    #[test]
    fn corrupted_and_truncated_references_are_rejected_locally() {
        let sha = "23".repeat(32);
        let value = reference(&sha).unwrap();
        assert_eq!(value.len(), 52);
        assert_eq!(reference(&sha.to_uppercase()).unwrap(), value);
        let mut q = Query {
            by: Lookup::Reference,
            value,
            ..Default::default()
        };
        q.validate().unwrap();
        q.value.replace_range(10..11, "z");
        assert!(q.validate().is_err());
        for sample in ["fba1-", "fba1-AA", " ", "abc  ", "http://invalid.example"] {
            q.value = sample.into();
            assert!(q.validate().is_err());
        }
        q.by = Lookup::ContractId;
        q.value = "合作 01".into();
        q.validate().unwrap();
        q.revision = Some(0);
        assert!(q.validate().is_err());
    }
    #[test]
    fn reject_duplicate_mismatched_or_wrong_archive_hits() {
        let sha = "ab".repeat(32);
        let mut row = json!({"job_id":"0".repeat(32),"contract_id":"unit","video_id":"v","version":2,
            "revision":1,"sha256":sha,"reference":reference(&sha).unwrap(),"status":"stale","current":false,
            "current_status":"pending","decision_state":"accepted","party_a":"confirm","party_b":"confirm",
            "package":null});
        let q = Query {
            value: "unit".into(),
            ..Default::default()
        };
        let hits = |x: serde_json::Value| {
            serde_json::from_value::<Matches>(json!({"items":x,"truncated":false})).unwrap()
        };
        q.check(&hits(json!([row]))).unwrap();
        assert!(q.check(&hits(json!([row, row]))).is_err());
        row["package"] = json!({"revision":1,"acceptance_version":2,"acceptance_seq":4,
            "archive_sha256":sha,"manifest_sha256":sha,"acceptance_status":"accepted","current":true});
        assert!(q.check(&hits(json!([row]))).is_err());
        row["package"]["current"] = json!(false);
        row["package"]["acceptance_version"] = json!(1);
        assert!(q.check(&hits(json!([row]))).is_err());
        row["package"] = json!(null);
        row["contract_id"] = json!("other");
        assert!(q.check(&hits(json!([row]))).is_err());
    }
}
