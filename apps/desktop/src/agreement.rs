//! Prepare requests from the version actually inspected by the operator.
//! Domain state, authentication and business decisions are checked again by the service.
use crate::{
    client::Result,
    wire::{Acceptance, ContractAction},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Clone, Default, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Party {
    pub id: String,
    pub name: String,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Terms {
    pub contract_id: String,
    pub video_id: String,
    pub brand_id: String,
    pub party_a: Party,
    pub party_b: Party,
    pub metric: String,
    pub condition: String,
    pub minimum_seconds: String,
}
impl Terms {
    pub fn load(a: &Acceptance, video: &str) -> Result<Self> {
        if let Some(existing) = &a.terms {
            let t: Self = serde_json::from_value(existing.clone())
                .map_err(|_| "无法完整读取现有条款，已阻止修改")?;
            if t.video_id != video {
                return Err("合同与播出编号不匹配".into());
            }
            return Ok(t);
        }
        Ok(Self {
            video_id: video.into(),
            brand_id: String::new(),
            contract_id: String::new(),
            party_a: Party::default(),
            party_b: Party::default(),
            metric: String::new(),
            condition: String::new(),
            minimum_seconds: String::new(),
        })
    }
    fn validate(&self, video: &str) -> Result<()> {
        for (name, s) in [
            ("合同编号", &self.contract_id),
            ("目标品牌", &self.brand_id),
            ("播出编号", &self.video_id),
            ("甲方账号", &self.party_a.id),
            ("甲方名称", &self.party_a.name),
            ("乙方账号", &self.party_b.id),
            ("乙方名称", &self.party_b.name),
        ] {
            field(name, s, 200)?;
        }
        if self.video_id != video {
            return Err("播出编号已变更，请重新读取".into());
        }
        if self.party_a.id.eq_ignore_ascii_case(&self.party_b.id) {
            return Err("甲乙双方必须使用不同账号".into());
        }
        let s = &self.minimum_seconds;
        let (whole, frac) = s.split_once('.').unwrap_or((s.as_str(), "0"));
        if s.len() > 64
            || whole.is_empty()
            || frac.is_empty()
            || !whole
                .bytes()
                .chain(frac.bytes())
                .all(|ch| ch.is_ascii_digit())
        {
            return Err("门槛秒数须为非负十进制数，最多 64 个字符".into());
        }
        if !matches!(
            self.metric.as_str(),
            "effective_seconds" | "equivalent_seconds"
        ) || !matches!(self.condition.as_str(), "gte" | "gt")
        {
            return Err("请明确选定计时口径和比较条件".into());
        }
        Ok(())
    }
}
pub(crate) fn field(name: &str, s: &str, max: usize) -> Result<()> {
    if s.is_empty()
        || s.trim() != s
        || s.chars().count() > max
        || s.chars().any(char::is_control)
        || s.contains("://")
    {
        return Err(format!(
            "{name}不能为空、包含首尾空白、控制字符或网址，最多 {max} 字符"
        ));
    }
    Ok(())
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Stamp {
    pub job: String,
    pub revision: u64,
    pub seq: u64,
    pub version: Option<u64>,
    pub sha256: Option<String>,
}
impl Stamp {
    pub fn of(a: &Acceptance) -> Self {
        Self {
            job: a.job_id.clone(),
            revision: a.revision,
            seq: a.seq,
            version: a.current.as_ref().and_then(|p| p["version"].as_u64()),
            sha256: a
                .current
                .as_ref()
                .and_then(|p| p["sha256"].as_str())
                .map(str::to_owned),
        }
    }
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Intent {
    #[default]
    Terms,
    Publish,
    Confirm,
    Return,
    Dispute,
    Correct,
    Dismiss,
}
impl Intent {
    pub fn label(self) -> &'static str {
        match self {
            Self::Terms => "保存条款",
            Self::Publish => "出具快照",
            Self::Confirm => "确认此版",
            Self::Return => "退回此版",
            Self::Dispute => "提出争议",
            Self::Correct => "更正后结案",
            Self::Dismiss => "驳回争议",
        }
    }
    pub fn party(self) -> bool {
        matches!(self, Self::Confirm | Self::Return | Self::Dispute)
    }
    pub fn reason(self) -> bool {
        !matches!(self, Self::Terms | Self::Publish)
    }
}
#[derive(Clone, Debug)]
pub struct Form {
    pub stamp: Stamp,
    pub terms: Terms,
    pub intent: Intent,
    pub actor: String,
    pub reason: String,
    pub candidate: String,
    pub dispute: Option<u64>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub action: ContractAction,
    pub body: Value,
    pub signed: bool,
}
impl Form {
    pub fn load(a: &Acceptance, video: &str) -> Result<Self> {
        Ok(Self {
            stamp: Stamp::of(a),
            terms: Terms::load(a, video)?,
            intent: Intent::Terms,
            actor: String::new(),
            reason: String::new(),
            candidate: String::new(),
            dispute: None,
        })
    }
    pub fn prepare(&self, a: &Acceptance, video: &str) -> Result<Request> {
        if self.stamp != Stamp::of(a) || a.revision == 0 {
            return Err("报告、验收记录或发布摘要已更新，请重新核对。".into());
        }
        let anonymous = !a.ready && self.intent == Intent::Terms;
        if !a.ready && !anonymous {
            return Err("签认身份未配置，当前只可保存无署名草稿".into());
        }
        if anonymous && a.events.iter().any(|e| e["role"] != "DRAFT") {
            return Err("已认证记录不能由无署名草稿覆盖".into());
        }
        let actor = if anonymous {
            ""
        } else {
            field("本次账号", &self.actor, 256)?;
            &self.actor
        };
        if self.intent != Intent::Terms {
            let terms = a.terms.as_ref().ok_or("请先保存合同条款")?;
            if terms["video_id"] != video || json!(&self.terms) != *terms {
                return Err("条款与正式记录不一致，请先保存条款或还原编辑".into());
            }
            let party = [&self.terms.party_a.id, &self.terms.party_b.id]
                .iter()
                .any(|id| id.as_str() == actor);
            if party != self.intent.party() {
                return Err("本次操作与所填账号的合同角色不符".into());
            }
        }
        if self.intent.reason() && (self.intent != Intent::Confirm || !self.reason.is_empty()) {
            field("处理说明", &self.reason, 512)?;
        }
        let mut body = json!({"expected_revision":a.revision,"expected_seq":a.seq,"actor":actor});
        let action = match self.intent {
            Intent::Terms => {
                self.terms.validate(video)?;
                if a.state == "disputed" {
                    return Err("请先处理未决争议".into());
                }
                let value = json!(&self.terms);
                if a.terms.as_ref() == Some(&value) {
                    return Err("合同条款没有变化".into());
                }
                body["terms"] = value;
                ContractAction::Terms
            }
            Intent::Publish => {
                if !matches!(a.state.as_str(), "draft" | "stale") {
                    return Err("仅可出具已保存的草稿或有变更的新版本".into());
                }
                ContractAction::Publish
            }
            Intent::Confirm | Intent::Return => {
                let now = a.current.as_ref().ok_or("尚未出具发布快照")?;
                if a.state != "pending"
                    || now["state"] != "pending"
                    || now["revision"] != a.revision
                {
                    return Err("当前版不在待确认状态".into());
                }
                let version = self
                    .stamp
                    .version
                    .filter(|v| *v > 0)
                    .ok_or("缺少发布版次")?;
                let digest = self
                    .stamp
                    .sha256
                    .as_deref()
                    .filter(|s| {
                        s.len() == 64 && s.bytes().all(|b| matches!(b,b'a'..=b'f'|b'0'..=b'9'))
                    })
                    .ok_or("发布摘要无效")?;
                let votes = now["decisions"].as_array().ok_or("意见列表缺失")?;
                let role = if self.terms.party_a.id == actor {
                    "A"
                } else {
                    "B"
                };
                if votes
                    .iter()
                    .any(|v| v["actor"] == actor || v["role"] == role)
                {
                    return Err("本方已经对这一版提交意见".into());
                }
                body["version"] = version.into();
                body["sha256"] = digest.into();
                body["decision"] = if self.intent == Intent::Confirm {
                    "confirm"
                } else {
                    "return"
                }
                .into();
                body["reason"] = self.reason.clone().into();
                ContractAction::Decide
            }
            Intent::Dispute => {
                body["reason"] = self.reason.clone().into();
                if !self.candidate.is_empty() {
                    field("候选编号", &self.candidate, 200)?;
                    body["candidate_id"] = self.candidate.clone().into();
                }
                ContractAction::Dispute
            }
            Intent::Correct | Intent::Dismiss => {
                let id = self
                    .dispute
                    .filter(|id| *id > 0)
                    .ok_or("请选择待处置的争议")?;
                let d = a
                    .disputes
                    .iter()
                    .find(|d| d["dispute_id"] == id && d.get("resolution") == Some(&Value::Null))
                    .ok_or("争议不存在或已经处理")?;
                let corrected = self.intent == Intent::Correct;
                if corrected && d["revision"].as_u64().is_none_or(|rev| rev >= a.revision) {
                    return Err("更正结案须先提交新的报告修订".into());
                }
                body["dispute_id"] = id.into();
                body["resolution"] = if corrected { "corrected" } else { "dismissed" }.into();
                body["reason"] = self.reason.clone().into();
                ContractAction::Resolve
            }
        };
        Ok(Request {
            action,
            body,
            signed: !anonymous,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn current() -> Acceptance {
        serde_json::from_value(json!({
            "job_id":"x","seq":3,"revision":2,"state":"pending","ready":true,
            "terms":{"contract_id":"A0001","video_id":"clip","party_a":{"id":"a","name":"甲"},
            "party_b":{"id":"b","name":"乙"},"brand_id":"brand","minimum_seconds":"30.001",
            "condition":"gt","metric":"effective_seconds"},
            "current":{"state":"pending","revision":2,"version":1,"sha256":"a".repeat(64),"decisions":[{"role":"A","actor":"a"}]},
            "events":[],"history":[],"disputes":[],"limitations":[]
        })).unwrap()
    }
    #[test]
    fn opinions_cannot_be_replayed_or_changed_into_terms() {
        let mut a = current();
        let mut f = Form::load(&a, "clip").unwrap();
        f.intent = Intent::Confirm;
        f.actor = "a".into();
        assert!(f.prepare(&a, "clip").is_err());
        f.actor = "b".into();
        let request = f.prepare(&a, "clip").unwrap();
        assert!(request.signed);
        assert_eq!(
            request.body,
            json!({"expected_revision":2,"expected_seq":3,"actor":"b","version":1,
            "sha256":"a".repeat(64),"decision":"confirm","reason":""})
        );
        f.intent = Intent::Return;
        assert!(f.prepare(&a, "clip").is_err());
        f.reason = "需复核".into();
        assert!(f.prepare(&a, "clip").is_ok());
        a.seq += 1;
        assert!(f.prepare(&a, "clip").is_err());
        a.seq -= 1;
        a.current.as_mut().unwrap()["sha256"] = json!("b".repeat(64));
        assert!(f.prepare(&a, "clip").is_err());
    }
    #[test]
    fn anonymous_draft_never_carries_an_actor_or_guesses_the_contract() {
        let mut a = current();
        let terms = Terms::load(&a, "clip").unwrap();
        a.ready = false;
        a.terms = None;
        a.current = None;
        a.state = "draft".into();
        let mut f = Form::load(&a, "clip").unwrap();
        f.actor = "issuer".into();
        assert!(f.prepare(&a, "clip").is_err());
        f.terms = terms;
        let r = f.prepare(&a, "clip").unwrap();
        assert!(!r.signed);
        assert_eq!(r.body["actor"], "");
        assert_eq!(r.body["terms"]["minimum_seconds"], "30.001");
        for bad in ["3e4", ".5", "-1", "0.", ".", "三十", "3.2.1", " 23"] {
            f.terms.minimum_seconds = bad.into();
            assert!(f.prepare(&a, "clip").is_err());
        }
        f.terms.minimum_seconds = "1.0".into();
        a.events.push(json!({"role":"ISSUER"}));
        assert!(f.prepare(&a, "clip").is_err());
        f.intent = Intent::Publish;
        assert!(f.prepare(&a, "clip").is_err());
    }
    #[test]
    fn a_dispute_requires_an_explanation_and_correction_requires_a_later_revision() {
        let mut a = current();
        let mut f = Form::load(&a, "clip").unwrap();
        f.actor = "b".into();
        f.intent = Intent::Dispute;
        f.candidate = "c1".into();
        assert!(f.prepare(&a, "clip").is_err());
        f.reason = "遮挡".into();
        assert_eq!(f.prepare(&a, "clip").unwrap().body["candidate_id"], "c1");
        a.state = "disputed".into();
        a.disputes
            .push(json!({"resolution":null,"dispute_id":2,"revision":2}));
        f.intent = Intent::Confirm;
        assert!(f.prepare(&a, "clip").is_err());
        f.intent = Intent::Correct;
        f.actor = "issuer".into();
        f.dispute = Some(2);
        assert!(f.prepare(&a, "clip").is_err());
        f.intent = Intent::Dismiss;
        assert_eq!(
            f.prepare(&a, "clip").unwrap().body["resolution"],
            "dismissed"
        );
        a.revision = 3;
        f.stamp = Stamp::of(&a);
        f.intent = Intent::Correct;
        assert_eq!(
            f.prepare(&a, "clip").unwrap().body["resolution"],
            "corrected"
        );
        a.disputes[0]["resolution"] = json!("corrected");
        assert!(f.prepare(&a, "clip").is_err());
    }
}
