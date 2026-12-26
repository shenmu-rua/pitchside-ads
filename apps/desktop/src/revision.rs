//! A revision is made from a complete existing set, never just the visible row.
//! Sending no field inherits the current set. Sending [] explicitly clears it.
use crate::{
    agreement::{Stamp, field},
    client::{Client, Result},
    wire::{Acceptance, Detail},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;

const LIMIT: u64 = 1 << 53;
pub const RULE_FIELDS: [(&str, &str); 7] = [
    ("min_score", "最低置信度"),
    ("min_area_ratio", "最小面积占比"),
    ("min_clarity", "最低清晰度"),
    ("min_duration_ms", "最短连续毫秒"),
    ("full_area_ratio", "满分面积占比"),
    ("position_floor", "位置权重下限"),
    ("clutter_penalty", "同屏干扰系数"),
];
fn whole(s: &str) -> Option<u64> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<u64>().ok().filter(|v| *v <= LIMIT)
}
fn decimal(s: &str) -> bool {
    let (whole, digits) = s.split_once('.').unwrap_or((s, "0"));
    s.len() <= 512
        && !whole.is_empty()
        && !digits.is_empty()
        && whole
            .bytes()
            .chain(digits.bytes())
            .all(|b| b.is_ascii_digit())
}
#[derive(Clone, Debug, PartialEq)]
pub struct Policy {
    pub version: String,
    pub values: Vec<String>,
}
impl Policy {
    fn load(v: &Value) -> Result<Self> {
        let version = v["version"].as_str().ok_or("规则没有版本")?.to_owned();
        let values = RULE_FIELDS
            .iter()
            .map(|(key, _)| {
                let entry = &v[key];
                if !entry.is_number() {
                    return Err("规则缺少完整的数值".into());
                }
                Ok(entry.to_string())
            })
            .collect::<Result<_>>()?;
        Ok(Self { version, values })
    }
    fn build(&self) -> Result<Value> {
        field("规则版本", &self.version, 200)?;
        if self.values.len() != RULE_FIELDS.len() {
            return Err("规则项不完整".into());
        }
        let mut object = json!({"version":self.version});
        for (raw, (key, label)) in self.values.iter().zip(RULE_FIELDS) {
            if key == "min_duration_ms" {
                object[key] = json!(whole(raw).ok_or("最短连续时长须为非负整数毫秒")?);
                continue;
            }
            let n = raw.parse::<f64>().map_err(|_| format!("{label}须为数字"))?;
            let limit = if key == "clutter_penalty" {
                LIMIT as f64
            } else {
                1.
            };
            if !(0.0..=limit).contains(&n) || key == "full_area_ratio" && n == 0. {
                return Err(format!("{label}超出范围"));
            }
            object[key] = json!(n);
        }
        Ok(object)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Rate {
    pub start_ms: u64,
    pub end_ms: u64,
    pub price: String,
    pub reference_ms: u64,
    pub currency: String,
    pub source: String,
    pub scenario: bool,
}
impl Rate {
    pub fn new(start_ms: u64, end_ms: u64) -> Self {
        Self {
            start_ms,
            end_ms,
            price: String::new(),
            reference_ms: 30_000,
            currency: "CNY".into(),
            source: String::new(),
            scenario: true,
        }
    }
    fn validate(&self) -> Result<()> {
        if self.end_ms <= self.start_ms
            || self.end_ms > LIMIT
            || self.reference_ms == 0
            || self.reference_ms > LIMIT
        {
            return Err("费率起止毫秒或计价单位有误".into());
        }
        if !decimal(&self.price) {
            return Err("单价应为非负十进制文本，保留原始小数位".into());
        }
        field("币种", &self.currency, 512)?;
        if !self.scenario || !self.source.is_empty() {
            field("费率来源", &self.source, 512)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Action {
    Identify,
    Unknown,
    Exclude,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Edit {
    pub candidate_id: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub brand_id: Option<String>,
    pub operator: String,
    pub reason: String,
    pub exclude: bool,
    pub asset_id: Option<String>,
}
impl Edit {
    pub fn action(&self) -> Action {
        if self.exclude {
            Action::Exclude
        } else if self.brand_id.is_some() {
            Action::Identify
        } else {
            Action::Unknown
        }
    }
    pub fn new(id: &str, start_ms: u64, end_ms: u64) -> Self {
        Self {
            candidate_id: id.into(),
            start_ms,
            end_ms,
            brand_id: None,
            operator: String::new(),
            reason: String::new(),
            exclude: false,
            asset_id: None,
        }
    }
    fn validate(&self, r: &Value) -> Result<()> {
        field("候选编号", &self.candidate_id, 200)?;
        let c = &r["evidence"][&self.candidate_id];
        let (Some(a), Some(b)) = (c["start_ms"].as_u64(), c["end_ms"].as_u64()) else {
            return Err("缺少原候选或观察区间".into());
        };
        if c["id"] != self.candidate_id
            || self.start_ms < a
            || self.end_ms > b
            || self.end_ms <= self.start_ms
            || self.end_ms > LIMIT
        {
            return Err("复核区间必须完整落在原候选观察时间内".into());
        }
        if let Some(name) = &self.brand_id {
            field("品牌编号", name, 200)?;
        }
        if let Some(name) = &self.asset_id {
            field("素材编号", name, 200)?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Inputs {
    pub rules: Policy,
    pub rates: Vec<Rate>,
    pub reviews: Vec<Edit>,
}
impl Inputs {
    pub fn read(r: &Value) -> Result<Self> {
        let original = Inputs {
            rules: Policy::load(&r["rules"])?,
            rates: serde_json::from_value(r["rates"].clone())
                .map_err(|_| "费率记录无法完整还原，已阻止编辑")?,
            reviews: serde_json::from_value(r["reviews"].clone())
                .map_err(|_| "历史复核无法完整还原，已阻止编辑")?,
        };
        ordered(&original.reviews, r)?;
        Ok(original)
    }
}
fn ordered(edits: &[Edit], report: &Value) -> Result<()> {
    if edits.len() > 2000 {
        return Err("复核不能超过 2000 条".into());
    }
    let mut list: Vec<&Edit> = edits.iter().collect();
    list.sort_by_key(|e| e.start_ms);
    let mut last = HashMap::new();
    for e in list {
        e.validate(report)?;
        if last
            .insert(e.candidate_id.as_str(), e.end_ms)
            .is_some_and(|z| z > e.start_ms)
        {
            return Err("同一候选复核区间重叠，请先移除或调整对应记录".into());
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct Draft {
    pub stamp: Stamp,
    pub video: String,
    pub operator: String,
    pub reason: String,
    original: Inputs,
    pub edits: Inputs,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prepared {
    pub stamp: Stamp,
    pub video: String,
    pub body: Value,
}
impl Draft {
    pub fn load(a: &Acceptance, r: &Value) -> Result<Self> {
        if r["schema"] != "football-exposure-v1" || a.revision == 0 || !r["evidence"].is_object() {
            return Err("此报告不支持时间复核".into());
        }
        let video = r["video_id"].as_str().ok_or("未记录播出编号")?.to_owned();
        let original = Inputs::read(r)?;
        Ok(Self {
            stamp: Stamp::of(a),
            video,
            operator: String::new(),
            reason: String::new(),
            edits: original.clone(),
            original,
        })
    }
    pub fn old(&self) -> &Inputs {
        &self.original
    }
    pub fn dirty(&self) -> bool {
        self.edits != self.original
    }
    pub fn set_edit(&mut self, index: Option<usize>, mut edit: Edit, report: &Value) -> Result<()> {
        edit.operator.clear();
        edit.reason.clear();
        if edit.exclude {
            edit.brand_id = None;
        }
        if edit.brand_id.is_none() {
            edit.asset_id = None;
        }
        let mut next = self.edits.reviews.clone();
        if let Some(i) = index {
            let old = next.get_mut(i).ok_or("旧复核已移除")?;
            if old.candidate_id != edit.candidate_id {
                return Err("不能把一条复核转给其他候选".into());
            }
            *old = edit;
        } else {
            next.push(edit);
        }
        ordered(&next, report)?;
        self.edits.reviews = next;
        Ok(())
    }
    pub fn prepare(&self, a: &Acceptance, r: &Value) -> Result<Prepared> {
        if Stamp::of(a) != self.stamp || r["video_id"] != self.video {
            return Err("签认、报告或播出已改变，请重新读取".into());
        }
        if !self.dirty() {
            return Err("尚无拟提交的修改".into());
        }
        field("操作人", &self.operator, 96)?;
        field("修改理由", &self.reason, 512)?;
        let mut body = json!({"expected_revision":a.revision,"expected_seq":a.seq,"operator":self.operator,"reason":self.reason});
        if self.edits.rules != self.original.rules {
            body["rules"] = self.edits.rules.build()?;
        }
        if self.edits.rates != self.original.rates {
            if self.edits.rates.len() > 256 {
                return Err("费率不能超过 256 段".into());
            }
            let mut list = self.edits.rates.clone();
            list.sort_by_key(|rate| rate.start_ms);
            let mut previous = 0;
            for rate in &list {
                rate.validate()?;
                if rate.start_ms < previous {
                    return Err("同一版的费率区间不能重叠".into());
                }
                previous = rate.end_ms;
            }
            body["rates"] = json!(list);
        }
        if self.edits.reviews != self.original.reviews {
            let mut edits = self.edits.reviews.clone();
            ordered(&edits, r)?;
            for e in &mut edits {
                if e.operator.is_empty() && e.reason.is_empty() {
                    e.operator.clone_from(&self.operator);
                    e.reason.clone_from(&self.reason);
                } else if !self.original.reviews.contains(e) {
                    return Err("新增或调整的复核必须使用本次操作人和理由".into());
                }
            }
            body["reviews"] = json!(edits);
        }
        Ok(Prepared {
            stamp: self.stamp.clone(),
            video: self.video.clone(),
            body,
        })
    }
}

#[derive(Debug)]
pub struct Preview {
    request: Prepared,
    pub digest: String,
    pub report: Value,
}
impl Preview {
    pub fn inspect(client: &Client, request: Prepared) -> Result<Self> {
        let response = client.preview_revision(&request.stamp.job, &request.body)?;
        Self::checked(request, response)
    }
    fn checked(request: Prepared, mut response: Value) -> Result<Self> {
        let digest = response["preview_sha256"]
            .as_str()
            .filter(|s| s.len() == 64 && s.bytes().all(|c| matches!(c,b'0'..=b'9'|b'a'..=b'f')))
            .ok_or("预览缺少合法的版本摘要")?
            .to_owned();
        if response["job_id"] != request.stamp.job
            || response["report"]["schema"] != "football-exposure-v1"
            || response["report"]["video_id"] != request.video
            || ["operator", "reason", "expected_revision", "expected_seq"]
                .iter()
                .any(|k| response[k] != request.body[k])
        {
            return Err("重算结果不属于当前任务、操作人或签认事件".into());
        }
        Ok(Self {
            request,
            digest,
            report: response["report"].take(),
        })
    }
    pub fn matches(&self, request: &Prepared) -> bool {
        self.request == *request
    }
    pub fn commit(self, client: &Client, mut live: Prepared) -> Result<Detail> {
        if !self.matches(&live) {
            return Err("表单或版本已改变，请重新预览".into());
        }
        live.body["preview_sha256"] = json!(self.digest);
        let item = client.revise(&live.stamp.job, &live.body)?;
        if item.job.id != live.stamp.job
            || item.job.video_id != live.video
            || Some(item.job.revision) != live.stamp.revision.checked_add(1)
            || item.report.as_ref() != Some(&self.report)
        {
            return Err("提交响应与预览不同，请重新读取，勿重复提交".into());
        }
        Ok(item)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn input() -> (Acceptance, Value, Draft) {
        let a: Acceptance = serde_json::from_value(json!({
            "job_id":"job","revision":3,"seq":7,"state":"draft","ready":false,
            "events":[],"limitations":[],"disputes":[],"history":[]
        }))
        .unwrap();
        let r = json!({
            "schema":"football-exposure-v1","video_id":"v",
            "rules":{"version":"v1","min_score":0.8,"min_area_ratio":0.001,"min_clarity":0.4,"min_duration_ms":1000,"full_area_ratio":0.01,"position_floor":0.4,"clutter_penalty":0.25},
            "rates":[{"start_ms":0,"end_ms":123,"price":"1.0500","reference_ms":30000,"currency":"CNY","source":"q","scenario":false}],
            "reviews":[{"candidate_id":"a","start_ms":0,"end_ms":40,"asset_id":null,"brand_id":null,"operator":"first","reason":"原记录","exclude":false,"before":{"brand_id":"logo"},"after":{"brand_id":null,"status":"unknown"}}],
            "evidence":{"a":{"id":"a","start_ms":0,"end_ms":50},"b":{"id":"b","start_ms":0,"end_ms":50}}
        });
        let mut d = Draft::load(&a, &r).unwrap();
        d.operator = "second".into();
        d.reason = "本次修订".into();
        (a, r, d)
    }
    #[test]
    fn boundaries_distinguish_omission_from_explicit_clear() {
        let (a, r, mut d) = input();
        assert!(d.prepare(&a, &r).is_err());
        d.edits.rates.clear();
        let p = d.prepare(&a, &r).unwrap();
        assert_eq!(p.body["rates"], json!([]));
        assert!(p.body.get("reviews").is_none() && p.body.get("rules").is_none());
        d.edits.reviews.clear();
        assert_eq!(d.prepare(&a, &r).unwrap().body["reviews"], json!([]));
    }
    #[test]
    fn complete_edits_keep_prior_authorship_and_never_send_derived_fields() {
        let (a, r, mut d) = input();
        let mut e = Edit::new("a", 40, 50);
        e.brand_id = Some("name".into());
        d.set_edit(None, e, &r).unwrap();
        d.set_edit(None, Edit::new("b", 0, 50), &r).unwrap();
        let body = d.prepare(&a, &r).unwrap().body;
        assert_eq!(body["reviews"][0]["operator"], "first");
        assert_eq!(body["reviews"][1]["operator"], "second");
        assert_eq!(body["reviews"][2]["reason"], "本次修订");
        assert!(body["reviews"][0].get("after").is_none());
        assert!(body["reviews"][0]["brand_id"].is_null());
        d.edits.reviews[0].operator = "impersonator".into();
        assert!(d.prepare(&a, &r).is_err());
    }
    #[test]
    fn edits_validate_original_bounds_and_reject_overlaps_without_mutation() {
        let (_, r, mut d) = input();
        for bad in [
            Edit::new("a", 39, 41),
            Edit::new("a", 40, 51),
            Edit::new("c", 0, 1),
            Edit::new("b", 4, 4),
        ] {
            assert!(d.set_edit(None, bad, &r).is_err());
            assert!(!d.dirty());
        }
        assert!(d.set_edit(Some(0), Edit::new("b", 0, 1), &r).is_err());
        let mut e = d.edits.reviews[0].clone();
        e.exclude = true;
        e.brand_id = Some("discard".into());
        e.asset_id = Some("discard".into());
        d.set_edit(Some(0), e, &r).unwrap();
        assert_eq!(d.edits.reviews[0].action(), Action::Exclude);
        assert!(d.edits.reviews[0].brand_id.is_none() && d.edits.reviews[0].asset_id.is_none());
    }
    #[test]
    fn numbers_reject_non_finite_and_preserve_exact_price() {
        let (a, r, mut d) = input();
        for (i, bad) in [
            (0, "-1"),
            (1, "inf"),
            (3, "1.25"),
            (4, "0"),
            (5, "1.1"),
            (6, "NaN"),
        ] {
            d.edits = d.original.clone();
            d.edits.rules.values[i] = bad.into();
            assert!(d.prepare(&a, &r).is_err());
        }
        d.edits = d.original.clone();
        let mut e = Rate::new(123, 5050);
        e.price = "9999999999999.000001".into();
        d.edits.rates.push(e);
        let prepared = d.prepare(&a, &r).unwrap();
        assert_eq!(prepared.body["rates"][0]["price"], "1.0500");
        assert_eq!(prepared.body["rates"][1]["price"], "9999999999999.000001");
        d.edits.rates[1].scenario = false;
        assert!(d.prepare(&a, &r).is_err());
        d.edits.rates[1].source = "合同第九条".into();
        d.edits.rates[1].start_ms = 122;
        assert!(d.prepare(&a, &r).is_err());
        d.edits.rates[1].start_ms = 123;
        for bad in ["", ".5", "1.", "1e9", "-0.1", "0,100"] {
            d.edits.rates[1].price = bad.into();
            assert!(d.prepare(&a, &r).is_err());
        }
    }
    #[test]
    fn preview_cannot_move_to_another_task_revision_or_form() {
        let (mut a, r, mut d) = input();
        d.edits.rules.version = "v2".into();
        let p = d.prepare(&a, &r).unwrap();
        let mut out = json!({"job_id":"job","expected_revision":3,"expected_seq":7,"operator":d.operator,"reason":d.reason,"preview_sha256":"a".repeat(64),"report":r});
        let approved = Preview::checked(p.clone(), out.clone()).unwrap();
        d.reason = "不同理由".into();
        assert!(!approved.matches(&d.prepare(&a, &r).unwrap()));
        a.seq += 1;
        assert!(d.prepare(&a, &r).is_err());
        for k in [
            "job_id",
            "expected_revision",
            "expected_seq",
            "operator",
            "reason",
            "preview_sha256",
        ] {
            let prev = out[k].take();
            assert!(Preview::checked(p.clone(), out.clone()).is_err());
            out[k] = prev;
        }
    }
}
