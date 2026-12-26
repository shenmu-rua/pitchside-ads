//! Only original accounting candidates can be reviewed. Values shown here come
//! from the server's report; the desktop never calculates contract outcomes.
use crate::{
    client::{Client, Result},
    profile::valuation,
    timeline::{Logo, Sample, Timeline},
};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct Cue {
    pub id: String,
    pub from: u64,
    pub to: u64,
    pub brand: Option<String>,
    pub asset: Option<String>,
    pub reference: String,
}
impl Cue {
    /// Associate by original identity, time and source reference. A nearby
    /// sample, a decoder gap, or a rejected proposal is not evidence.
    pub fn source<'a>(&self, timeline: &'a Timeline) -> Option<(usize, &'a Sample, &'a Logo)> {
        let index = timeline.index_at(self.from)?;
        let frame = timeline.frames().get(index)?;
        if frame.start_ms != self.from
            || frame.end_ms != self.to
            || self.reference != format!("frame:{}", frame.frame_index)
        {
            return None;
        }
        let mut all = frame.logos.iter().filter(|l| l.id == self.id);
        let found = all.next()?;
        if all.next().is_some() || !found.reasons.is_empty() || found.brand_id != self.brand {
            return None;
        }
        Some((index, frame, found))
    }
}
pub fn cues(r: &Value) -> Result<Vec<Cue>> {
    let data = r["evidence"].as_object().ok_or("缺少候选索引")?;
    let mut cues = Vec::with_capacity(data.len());
    for (id, row) in data {
        let from = row["start_ms"].as_u64().ok_or("候选没有起始时间")?;
        let to = row["end_ms"].as_u64().ok_or("候选没有结束时间")?;
        if id.is_empty()
            || row["id"] != *id
            || from >= to
            || to > 1 << 53
            || !(row["brand_id"].is_null() || row["brand_id"].is_string())
            || !(row["asset_id"].is_null() || row["asset_id"].is_string())
        {
            return Err("候选编号、品牌或时间范围有误".into());
        }
        cues.push(Cue {
            id: id.clone(),
            from,
            to,
            brand: row["brand_id"].as_str().map(str::to_owned),
            asset: row["asset_id"].as_str().map(str::to_owned),
            reference: row["evidence_ref"]
                .as_str()
                .ok_or("缺少候选证据引用")?
                .into(),
        });
    }
    cues.sort_by(|a, b| (a.from, a.to, &a.id).cmp(&(b.from, b.to, &b.id)));
    Ok(cues)
}
#[derive(Debug, PartialEq, Clone)]
pub struct Brand {
    pub duration: u64,
    pub equivalent: f64,
    pub count: u64,
    pub price: String,
}
#[derive(Debug, PartialEq, Eq, Clone)]
pub struct Basis {
    video: String,
    observed: u64,
    board: u64,
    evidence: [u8; 32],
}
#[derive(Debug, PartialEq)]
pub struct Totals {
    pub basis: Basis,
    pub known: u64,
    pub unknown: u64,
    pub empty: u64,
    pub filtered: usize,
    pub short: usize,
    pub reviews: usize,
    pub rates: usize,
    pub rule_version: String,
    pub rules_fp: String,
    pub rates_fp: String,
    pub brands: BTreeMap<String, Brand>,
}
fn number(r: &Value, key: &str) -> Result<u64> {
    r[key]
        .as_u64()
        .ok_or_else(|| format!("报告数值无效  {key}"))
}
fn string(r: &Value, key: &str) -> Result<String> {
    r[key]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| format!("报告未记录  {key}"))
}
fn rows<'a>(r: &'a Value, key: &str) -> Result<&'a [Value]> {
    r[key]
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| format!("报告缺少明细  {key}"))
}
impl Totals {
    pub fn read(r: &Value) -> Result<Self> {
        if r["schema"] != "football-exposure-v1" || !r["evidence"].is_object() {
            return Err("报告类型或证据不完整".into());
        }
        // A local equality check, independent of the report's acceptance hash.
        let mut h = Sha256::new();
        serde_json::to_writer(&mut h, &r["evidence"]).map_err(|_| "无法比对证据清单")?;
        let observed = number(r, "observed_ms")?;
        let board = number(r, "board_visible_ms")?;
        let unknown = number(r, "unknown_ms")?;
        let known = number(r, "known_ms")?;
        let empty = number(r, "empty_board_ms")?;
        if [board, unknown, known, empty].iter().any(|v| *v > observed) {
            return Err("报告时间超出已观察范围".into());
        }
        let mut brands = BTreeMap::new();
        for row in rows(r, "brands")? {
            let id = string(row, "brand_id")?;
            let duration = number(row, "duration_ms")?;
            let equivalent = row["equivalent_ms"]
                .as_f64()
                .filter(|n| n.is_finite() && *n >= 0.)
                .ok_or("品牌等效时长无效")?;
            let count = number(row, "count")?;
            let price = valuation(&row["valuation"]);
            if duration > known
                || brands
                    .insert(
                        id,
                        Brand {
                            duration,
                            equivalent,
                            count,
                            price,
                        },
                    )
                    .is_some()
            {
                return Err("品牌时长或品牌编号重复，请检查报告".into());
            }
        }
        Ok(Self {
            basis: Basis {
                video: string(r, "video_id")?,
                observed,
                board,
                evidence: h.finalize().into(),
            },
            known,
            unknown,
            empty,
            filtered: rows(r, "filtered")?.len(),
            short: rows(r, "short")?.len(),
            reviews: rows(r, "reviews")?.len(),
            rates: rows(r, "rates")?.len(),
            rule_version: string(&r["rules"], "version")?,
            rules_fp: string(r, "rules_fp")?,
            rates_fp: string(r, "rates_fp")?,
            brands,
        })
    }
    pub fn compare(r: &Value, basis: &Basis) -> Result<Self> {
        let row = Self::read(r)?;
        if &row.basis != basis {
            return Err("播出、原始候选或观察范围不同，已阻止跨来源比较".into());
        }
        Ok(row)
    }
}
#[derive(Debug, Deserialize)]
pub struct Entry {
    pub revision: u64,
    pub at: String,
    pub action: String,
    pub operator: Option<String>,
    pub reason: Option<String>,
}
pub fn history(c: &Client, job: &str, current: u64) -> Result<Vec<Entry>> {
    entries(c.revisions(job)?, current)
}
fn entries(list: Vec<Value>, current: u64) -> Result<Vec<Entry>> {
    if current == 0 || list.len() as u64 != current {
        return Err("修订数量已变化或记录不完整，请刷新当前任务".into());
    }
    let mut rows = Vec::with_capacity(list.len());
    for (n, row) in list.into_iter().enumerate() {
        let item: Entry = serde_json::from_value(row).map_err(|_| "修订日志缺少必要字段")?;
        if item.revision != n as u64 + 1
            || item.action != if n == 0 { "finished" } else { "revised" }
        {
            return Err("修订次序或类型无效".into());
        }
        rows.push(item);
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn before() -> Value {
        json!({"schema":"football-exposure-v1","video_id":"a","observed_ms":800,"board_visible_ms":600,
        "known_ms":200,"unknown_ms":400,"empty_board_ms":0,"filtered":[],"reviews":[],"rates":[],"short":[],
        "rules":{"version":"a"},"rules_fp":"x","rates_fp":"y","brands":[
            {"brand_id":"t","duration_ms":200,"equivalent_ms":120.346,"count":1,"valuation":{"kind":"partial"}}],
        "evidence":{"z":{"id":"z","brand_id":null,"start_ms":0,"end_ms":4,"evidence_ref":"frame:1"},
                    "a":{"id":"a","brand_id":"one","start_ms":30,"end_ms":50,"evidence_ref":"frame:2"}}})
    }
    #[test]
    fn unresolved_is_not_a_match_and_sort_is_chronological() {
        let mut r = before();
        let list = cues(&r).unwrap();
        assert_eq!(list[0].id, "z");
        assert!(list[0].brand.is_none());
        assert_eq!(list[1].brand.as_deref(), Some("one"));
        r["evidence"]["z"]["id"] = json!("q");
        assert!(cues(&r).is_err());
    }
    #[test]
    fn changed_evidence_or_different_sources_prevent_comparison() {
        let mut r = before();
        let b = Totals::read(&r).unwrap();
        assert_eq!(b.brands["t"].equivalent, 120.346);
        assert_eq!(b.brands["t"].price, "覆盖不全");
        r["rules"]["version"] = json!("b");
        r["known_ms"] = json!(300);
        assert!(Totals::compare(&r, &b.basis).is_ok());
        for (key, next) in [
            ("observed_ms", json!(810)),
            ("video_id", json!("wrong")),
            ("board_visible_ms", json!(599)),
            ("evidence", json!({})),
        ] {
            let mut v = r.clone();
            v[key] = next;
            assert!(Totals::compare(&v, &b.basis).is_err());
        }
        r["known_ms"] = json!(90);
        assert!(Totals::read(&r).is_err());
    }
    #[test]
    fn audit_requires_complete_contiguous_chain() {
        let before = json!({"revision":1,"action":"finished","at":"2026"});
        let after =
            json!({"revision":2,"action":"revised","at":"2026","operator":"a","reason":"b"});
        assert!(entries(vec![before.clone(), after.clone()], 2).is_ok());
        assert!(entries(vec![before.clone()], 2).is_err());
        assert!(entries(vec![after, before], 2).is_err());
    }
}
