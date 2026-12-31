//! Descriptive statistics for the overview, independent of pricing or acceptance.
//! Bins integrate the observed part of every half-open sample. Gaps are not zeroes.
use crate::timeline::{Sample, Timeline};
use serde_json::Value;

#[derive(Debug)]
pub struct Slice {
    pub start: u64,
    pub end: u64,
    pub observed: u64,
    pub visible: u64,
    pub estimated: bool,
    pub missing: bool,
    area_ms: f64,
    pub peak: f64,
}
impl Slice {
    pub fn mean(&self) -> Option<f64> {
        if self.observed == 0 {
            None
        } else {
            Some(self.area_ms / self.observed as f64)
        }
    }
    pub fn gap(&self) -> u64 {
        self.end - self.start - self.observed
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Finding {
    Missing,
    Interrupted,
    Estimated,
    Unmatched,
    Cut,
    Absent,
    Largest,
}
impl Finding {
    pub fn label(self) -> &'static str {
        match self {
            Self::Missing => "采样缺图",
            Self::Interrupted => "间断后首帧",
            Self::Estimated => "尾端估时",
            Self::Unmatched => "原始待识别",
            Self::Cut => "切镜首帧",
            Self::Absent => "未检出栏面",
            Self::Largest => "面积峰值",
        }
    }
}
#[derive(Debug)]
pub struct Location {
    pub finding: Finding,
    pub sample: usize,
    pub count: usize,
}
#[derive(Debug)]
pub struct Profile {
    pub bins: Vec<Slice>,
    pub observed: u64,
    pub visible: u64,
    pub average: f64,
    pub peak_index: Option<usize>,
    pub locations: Vec<Location>,
}
fn point(start: u64, len: u64, i: usize, n: usize) -> u64 {
    start + ((u128::from(len) * i as u128) / n as u128) as u64
}
fn locations(frames: &[Sample], peak: Option<usize>) -> Vec<Location> {
    let mut list = Vec::new();
    for finding in [
        Finding::Missing,
        Finding::Interrupted,
        Finding::Estimated,
        Finding::Unmatched,
        Finding::Absent,
        Finding::Largest,
        Finding::Cut,
    ] {
        let mut item = None;
        for (i, row) in frames.iter().enumerate() {
            let hit = match finding {
                Finding::Missing => !row.has_evidence(),
                Finding::Interrupted => {
                    row.gap_before_ms > 0 || (i > 0 && row.start_ms > frames[i - 1].end_ms)
                }
                Finding::Estimated => row.end_estimated,
                Finding::Unmatched => row.needs_review(),
                Finding::Absent => !row.board_visible,
                Finding::Largest => Some(i) == peak,
                Finding::Cut => i > 0 && row.cut_id != frames[i - 1].cut_id,
            };
            if hit {
                item.get_or_insert(Location {
                    finding,
                    sample: i,
                    count: 0,
                })
                .count += 1;
            }
        }
        list.extend(item);
    }
    list
}
impl Profile {
    pub fn new(t: &Timeline, columns: usize) -> Option<Self> {
        if t.is_still() || columns == 0 {
            return None;
        }
        let full = t.full();
        let len = full.end - full.start;
        let n = columns
            .min(1024)
            .min(usize::try_from(len).unwrap_or(usize::MAX));
        let mut bins: Vec<Slice> = (0..n)
            .map(|i| Slice {
                start: point(full.start, len, i, n),
                end: point(full.start, len, i + 1, n),
                observed: 0,
                visible: 0,
                estimated: false,
                missing: false,
                area_ms: 0.,
                peak: 0.,
            })
            .collect();
        let mut index = 0;
        let mut peak: f64 = 0.;
        let mut peak_index = None;
        for (i, f) in t.frames().iter().enumerate() {
            if f.area_ratio > peak {
                peak = f.area_ratio;
                peak_index = Some(i);
            }
            while index < n && bins[index].end <= f.start_ms {
                index += 1;
            }
            for b in &mut bins[index..] {
                if b.start >= f.end_ms {
                    break;
                }
                let ms = b.end.min(f.end_ms) - b.start.max(f.start_ms);
                b.observed += ms;
                if f.board_visible {
                    b.visible += ms;
                }
                b.area_ms += ms as f64 * f.area_ratio;
                b.peak = b.peak.max(f.area_ratio);
                b.estimated |= f.end_estimated;
                b.missing |= !f.has_evidence();
            }
        }
        let observed = bins.iter().map(|b| b.observed).sum::<u64>();
        let visible = bins.iter().map(|b| b.visible).sum();
        let average = bins.iter().map(|b| b.area_ms).sum::<f64>() / observed as f64;
        Some(Profile {
            bins,
            observed,
            visible,
            average,
            peak_index,
            locations: locations(t.frames(), peak_index),
        })
    }
    pub fn agrees(&self, summary: &Value) -> bool {
        summary["observed_ms"].as_u64() == Some(self.observed)
            && summary["board_visible_ms"].as_u64() == Some(self.visible)
    }
}

#[derive(Debug, Eq, PartialEq)]
pub enum Attribution {
    NoLogo,
    NoGallery,
    Manual,
    Search,
    Unspecified,
}
pub fn attribution(s: &Value, report: &Value) -> Attribution {
    let manual = report["reviews"].as_array().is_some_and(|rows| {
        rows.iter()
            .any(|r| r["brand_id"].as_str().is_some() && r["exclude"] != true)
    });
    match s["stages"]["brand"].as_str() {
        Some("brand-dino" | "commercial-template-v1") => Attribution::Search,
        Some("no_logo_model") => Attribution::NoLogo,
        Some("no_gallery") if manual => Attribution::Manual,
        Some("no_gallery") => Attribution::NoGallery,
        _ => Attribution::Unspecified,
    }
}
/// Amounts are computed server-side from exact fractions. Never recompute from display values.
pub fn valuation(v: &Value) -> String {
    let label = match v["kind"].as_str() {
        Some("scenario") => "情景",
        Some("reference") => "参考",
        Some("partial") => return "覆盖不全".into(),
        Some("mixed") => return "口径混合".into(),
        Some("none") => return "未计价".into(),
        _ => return "未记录".into(),
    };
    match (v["currency"].as_str(), v["amount"].as_str()) {
        (Some(unit), Some(value)) => format!("{label}  {unit} {value}"),
        _ => "缺少金额或币种".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn row(i: u64, start: u64, end: u64, pixels: u64) -> Sample {
        serde_json::from_value(json!({
            "frame_index":i, "start_ms":start, "end_ms":end,"source_ms":start,
            "gap_before_ms":0,"end_estimated":i==2,"cut_id":i/2,"width":10,"height":10,
            "board_visible":pixels>0,"area_ratio":pixels as f64/100.,"board_pixels":pixels,
            "brand_status":"no_logo_model","logo_status":"no_model","logos":[],
            "original_sha256":"a","overlay_sha256":"b","mask_sha256":"c"
        }))
        .unwrap()
    }
    #[test]
    fn exact_weighting_preserves_gaps_peak_and_time_offset() {
        let t = Timeline::new(
            vec![
                row(0, 50, 150, 30),
                row(1, 150, 250, 0),
                row(2, 450, 1050, 5),
            ],
            false,
        )
        .unwrap();
        for width in [1, 3, 7, 10, 199, 1024, usize::MAX] {
            let p = Profile::new(&t, width).unwrap();
            assert_eq!(p.observed, 800);
            assert_eq!(p.visible, 700);
            assert_eq!(p.peak_index, Some(0));
            assert_eq!(p.bins.first().unwrap().start, 50);
            assert_eq!(p.bins.last().unwrap().end, 1050);
            assert_eq!(p.bins.iter().map(Slice::gap).sum::<u64>(), 200);
            assert!((p.average - 0.075).abs() < 1e-10);
            assert!(
                p.locations
                    .iter()
                    .any(|l| l.finding == Finding::Interrupted && l.sample == 2)
            );
            assert!(p.agrees(&json!({"observed_ms":800,"board_visible_ms":700})));
            assert!(!p.agrees(&json!({"observed_ms":1000,"board_visible_ms":700})));
        }
        let p = Profile::new(&t, 10).unwrap();
        assert_eq!(p.bins[1].mean(), Some(0.));
        assert_eq!(p.bins[2].mean(), None);
        assert!(p.bins[4].estimated);
    }
    #[test]
    fn no_fake_time_for_stills_or_peak_for_absent_boards() {
        assert!(Profile::new(&Timeline::new(vec![row(0, 0, 0, 4)], true).unwrap(), 15).is_none());
        let t = Timeline::new(vec![row(0, 0, 1, 0)], false).unwrap();
        let p = Profile::new(&t, 512).unwrap();
        assert_eq!(p.peak_index, None);
        assert_eq!(p.bins.len(), 1);
    }
    #[test]
    fn disabled_gallery_does_not_mean_zero_exposure() {
        assert_eq!(
            attribution(
                &json!({"stages":{"brand":"commercial-template-v1"}}),
                &json!({})
            ),
            Attribution::Search
        );
        let s = json!({"stages":{"brand":"no_gallery"}});
        assert_eq!(
            attribution(&s, &json!({"known_ms":0})),
            Attribution::NoGallery
        );
        assert_eq!(
            attribution(&s, &json!({"reviews":[{"brand_id":"x","exclude":false}]})),
            Attribution::Manual
        );
        assert_eq!(
            attribution(&json!({}), &json!({})),
            Attribution::Unspecified
        );
        assert_eq!(
            valuation(&json!({"kind":"mixed","amount":"5.00"})),
            "口径混合"
        );
        assert_eq!(
            valuation(&json!({"kind":"reference","currency":"CNY","amount":"0.00"})),
            "参考  CNY 0.00"
        );
    }
}
