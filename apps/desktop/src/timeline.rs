//! Review transport. Time always comes from the API, never from assumed FPS.
//! Markers and the in/out range only change the viewer, never the reported exposure.
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

#[derive(Clone, Debug, Deserialize)]
pub struct Logo {
    pub id: String,
    pub score: f64,
    pub coverage: f64,
    pub review_reason: Option<String>,
    pub template_hint: Option<String>,
    pub vote_coverage: Option<f64>,
    pub brand_id: Option<String>,
    #[serde(rename = "match")]
    pub recognition: Option<Value>,
    pub quality: Option<Value>,
    pub reasons: Vec<String>,
    pub quad: Vec<f64>,
}

impl Logo {
    pub fn excluded_word(&self) -> Option<&str> {
        let m = self.recognition.as_ref()?;
        let word = m["excluded_text"]["word"].as_str()?;
        let score = m["excluded_text"]["score"].as_f64()?;
        if self.withheld_message().is_none()
            || !(0.0..=1.0).contains(&score)
            || !(3..=64).contains(&word.chars().count())
            || !word.chars().all(char::is_alphanumeric)
            || [
                "text_hint",
                "ocr",
                "temporal",
                "graphic_hint",
                "graphic_anchor",
            ]
            .iter()
            .any(|k| !m[*k].is_null())
        {
            return None;
        }
        Some(word)
    }

    pub fn suggested_brand(&self) -> Option<&str> {
        if self.brand_id.is_some() || self.excluded_word().is_some() {
            return None;
        }
        if let Some((name, _, _)) = self.graphic() {
            return Some(name);
        }
        if self.text_message().is_some() {
            return self.recognition.as_ref()?["text_hint"]["brand_id"].as_str();
        }
        self.template_name()
    }
    pub fn template_name(&self) -> Option<&str> {
        if !self.reasons.is_empty()
            || self.brand_id.is_some()
            || self
                .recognition
                .as_ref()
                .is_some_and(|v| !v["excluded_text"].is_null())
        {
            return None;
        }
        self.template_hint
            .as_deref()
            .filter(|name| !name.trim().is_empty() && name.chars().count() <= 100)
    }

    pub fn graphic(&self) -> Option<(&str, &str, f64)> {
        let m = self.recognition.as_ref()?;
        let hint = &m["graphic_hint"];
        let name = hint["brand_id"].as_str()?;
        let source = hint["source_id"].as_str()?;
        let score = hint["similarity"].as_f64()?;
        let margin = hint["margin"].as_f64()?;
        if self.withheld_message().is_none()
            || source == self.id
            || source.trim().is_empty()
            || name.trim().is_empty()
            || !(0.0..=1.0).contains(&score)
            || !(0.0..=score).contains(&margin)
            || ["text_hint", "ocr", "temporal", "graphic_anchor"]
                .iter()
                .any(|k| !m[*k].is_null())
        {
            return None;
        }
        Some((name, source, score))
    }

    pub fn graphic_message(&self) -> Option<String> {
        let (name, source, score) = self.graphic()?;
        if let Some(index) = source.strip_prefix("shape:") {
            return Some(format!(
                "几何模板 {index} · {name} · 相似度 {score:.2} · 待复核，不计时"
            ));
        }
        Some(format!(
            "图形相似 · {name} · {score:.2} · 文字来源 {source} · 待复核，不计时"
        ))
    }

    pub fn withheld_message(&self) -> Option<&'static str> {
        Some(match self.recognition.as_ref()?["withheld"].as_str()? {
            "unverified_visual" => "未知品牌 · 视觉近邻未获确认",
            "low_score" => "未知品牌 · 图库相似度不足",
            "low_margin" => "未知品牌 · 前两名分差过小",
            "color_conflict" => "未知品牌 · 画面与参考图颜色冲突",
            _ => "未知品牌 · 近邻提示已隐藏",
        })
    }

    pub fn text_message(&self) -> Option<String> {
        let m = self.recognition.as_ref()?;
        if self.withheld_message().is_none() || !m["temporal"].is_null() || !m["ocr"].is_null() {
            return None;
        }
        let t = &m["text_hint"];
        let brand = t["brand_id"].as_str()?;
        let word = t["word"].as_str()?;
        let score = t["score"].as_f64()?;
        let label = match t["action"].as_str()? {
            "agrees" => "文字与视觉一致",
            "corrects" => "文字纠错",
            "adds" => "文字补充",
            _ => return None,
        };
        if brand.trim().is_empty() || word.trim().is_empty() || !(0.0..=1.0).contains(&score) {
            return None;
        }
        Some(format!(
            "{label} · {brand} · 读到 {word} · OCR {score:.2} · 待复核，不计时"
        ))
    }

    pub fn ocr_message(&self) -> Option<String> {
        let m = self.recognition.as_ref()?;
        if !matches!(m["withheld"].as_str(), Some("low_score" | "low_margin"))
            || !m["temporal"].is_null()
        {
            return None;
        }
        let hint = &m["ocr"];
        let brand = hint["brand_id"].as_str()?;
        let word = hint["word"].as_str()?;
        let frames = hint["evidence"].as_array()?;
        if brand.trim().is_empty() || word.trim().is_empty() || !(1..=2).contains(&frames.len()) {
            return None;
        }
        let ids = frames
            .iter()
            .map(|v| v["frame_index"].as_u64().map(|n| n.to_string()))
            .collect::<Option<Vec<_>>>()?
            .join("、");
        Some(format!(
            "OCR 提示 {brand} · 读到 {word} · 源帧 {ids} · 待复核，不计时"
        ))
    }

    pub fn temporal_message(&self) -> Option<String> {
        let m = self.recognition.as_ref()?;
        if !matches!(m["withheld"].as_str(), Some("low_score" | "low_margin")) {
            return None;
        }
        let hint = &m["temporal"];
        let brand = hint["brand_id"].as_str()?;
        let source = hint["source_id"].as_str()?;
        let similarity = hint["similarity"].as_f64()?;
        if brand.trim().is_empty()
            || source.trim().is_empty()
            || source == self.id
            || !(0.0..=1.0).contains(&similarity)
        {
            return None;
        }
        Some(format!(
            "跨帧提示 {brand} · 相似度 {similarity:.2} · 来源 {source} · 待复核，不计时"
        ))
    }

    pub fn supplemental(&self) -> bool {
        self.review_reason.as_deref() == Some("board_vote")
    }

    fn valid_origin(&self) -> bool {
        let matched = self.recognition.as_ref();
        if matched.is_some_and(|m| !m["excluded_text"].is_null()) && self.excluded_word().is_none()
        {
            return false;
        }
        if matched.is_some_and(|m| !m["graphic_hint"].is_null()) && self.graphic().is_none() {
            return false;
        }
        if matched.is_some_and(|m| !m["text_hint"].is_null()) && self.text_message().is_none() {
            return false;
        }
        if matched.is_some_and(|m| !m["ocr"].is_null()) && self.ocr_message().is_none() {
            return false;
        }
        if matched.is_some_and(|m| !m["temporal"].is_null()) && self.temporal_message().is_none() {
            return false;
        }
        if self.withheld_message().is_some()
            && (self.brand_id.is_some()
                || matched.is_some_and(|m| {
                    ["best_id", "second_id", "reference_sha256", "brand_id"]
                        .iter()
                        .any(|key| !m[*key].is_null())
                }))
        {
            return false;
        }
        if self.reasons.iter().any(|reason| reason == "scoreboard")
            && (self.brand_id.is_some() || matched.is_some() || self.quality.is_some())
        {
            return false;
        }
        let vote = matched.is_some_and(|m| m["reason"] == "vote_review");
        if !self.supplemental() {
            return !vote && self.vote_coverage.is_none();
        }
        vote && self.brand_id.is_none()
            && matched.is_some_and(|m| m["brand_id"].is_null())
            && self.reasons.is_empty()
            && self.vote_coverage.is_some_and(|v| (0.0..=1.).contains(&v))
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Sample {
    pub frame_index: u64,
    pub start_ms: u64,
    pub end_ms: u64,
    pub source_ms: Option<u64>,
    pub gap_before_ms: u64,
    pub end_estimated: bool,
    pub cut_id: Value,
    pub width: u32,
    pub height: u32,
    pub board_visible: bool,
    pub area_ratio: f64,
    pub board_pixels: u64,
    pub brand_status: String,
    pub logo_status: String,
    pub logos: Vec<Logo>,
    pub original_sha256: Option<String>,
    pub overlay_sha256: Option<String>,
    pub mask_sha256: Option<String>,
}
impl Sample {
    pub fn has_evidence(&self) -> bool {
        self.original_sha256.is_some()
            && self.overlay_sha256.is_some()
            && self.mask_sha256.is_some()
    }
    pub fn needs_review(&self) -> bool {
        self.logos
            .iter()
            .any(|x| x.reasons.is_empty() && x.brand_id.is_none())
    }
}

pub fn timecode(ms: u64) -> String {
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

pub fn parse_timecode(code: &str) -> Option<u64> {
    let code = code.trim();
    let (whole, millis) = code.split_once('.').unwrap_or((code, "0"));
    if millis.is_empty() || millis.len() > 3 || !millis.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let digits: Vec<_> = whole.split(':').collect();
    if digits.len() > 3
        || digits
            .iter()
            .any(|s| s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    let mut secs = 0u64;
    for (i, chunk) in digits.iter().enumerate() {
        let component = chunk.parse::<u64>().ok()?;
        if i > 0 && component >= 60 {
            return None;
        }
        secs = secs.checked_mul(60)?.checked_add(component)?;
    }
    secs.checked_mul(1000)?
        .checked_add(millis.parse::<u64>().ok()? * 10_u64.pow(3 - millis.len() as u32))
}

#[derive(Debug)]
pub struct Timeline {
    frames: Vec<Sample>,
    supplemental_frames: Box<[usize]>,
    graphic_frames: Box<[usize]>,
    review_frames: Box<[usize]>,
    gap_starts: Box<[u64]>,
    has_event_words: bool,
    anchors: BTreeMap<String, u64>,
    full: Range<u64>,
    viewport: Range<u64>,
    cursor: u64,
    in_point: Option<u64>,
    out_point: Option<u64>,
    pub marks: BTreeSet<u64>,
    pub playing: bool,
    pub looping: bool,
    pub rate: f64,
    fractional_ms: f64,
    image: bool,
}

impl Timeline {
    pub fn new(frames: Vec<Sample>, image: bool) -> Result<Self, String> {
        let Some(first) = frames.first() else {
            return Err("帧清单为空".into());
        };
        let start = first.start_ms;
        if image && (frames.len() != 1 || start != 0 || first.end_ms != 0) {
            return Err("单图时间无效".into());
        }
        for row in &frames {
            if row.logos.iter().any(|l| !l.valid_origin()) {
                return Err("补检来源与品牌状态不一致，请核对原始任务".into());
            }
            if (!image && row.start_ms >= row.end_ms)
                || row.width == 0
                || row.height == 0
                || !(0.0..=1.0).contains(&row.area_ratio)
                || row.board_pixels > u64::from(row.width) * u64::from(row.height)
                || row.board_visible != (row.board_pixels > 0)
                || row
                    .logos
                    .iter()
                    .any(|l| l.quad.len() != 8 || !l.quad.iter().all(|x| x.is_finite()))
                || (!row.cut_id.is_number() && !row.cut_id.is_string())
            {
                return Err("帧几何或时间区间无效".into());
            }
        }
        if frames
            .windows(2)
            .any(|ab| ab[0].frame_index >= ab[1].frame_index || ab[0].end_ms > ab[1].start_ms)
        {
            return Err("帧号重复、时间倒退或区间重叠，请重新读取".into());
        }
        // A still has a single display slot and no measurable interval.
        let end = if image {
            1
        } else {
            frames.last().unwrap().end_ms
        };
        let mut sources = BTreeMap::new();
        for f in &frames {
            for logo in &f.logos {
                if let Some(m) = &logo.recognition
                    && !m["graphic_anchor"].is_null()
                    && (logo.text_message().is_none()
                        || sources
                            .insert(
                                logo.id.clone(),
                                (f.start_ms, m["text_hint"]["brand_id"].as_str()),
                            )
                            .is_some())
                {
                    return Err("图形参考缺少文字证据或来源重复".into());
                }
            }
        }
        let mut graphic_frames = Vec::new();
        for (i, f) in frames.iter().enumerate() {
            for (name, id, _) in f.logos.iter().filter_map(Logo::graphic) {
                let template = id
                    .strip_prefix("shape:")
                    .and_then(|s| s.parse::<usize>().ok())
                    .is_some_and(|i| i < 64 && id == format!("shape:{i}"));
                if !template && sources.get(id).and_then(|v| v.1) != Some(name) {
                    return Err("图形提示与原始文字来源不符".into());
                }
                if graphic_frames.last() != Some(&i) {
                    graphic_frames.push(i);
                }
            }
        }
        Ok(Self {
            graphic_frames: graphic_frames.into_boxed_slice(),
            review_frames: frames
                .iter()
                .enumerate()
                .filter_map(|(i, f)| f.needs_review().then_some(i))
                .collect(),
            gap_starts: frames
                .windows(2)
                .filter_map(|ab| (ab[0].end_ms < ab[1].start_ms).then_some(ab[0].end_ms))
                .collect(),
            has_event_words: frames
                .iter()
                .any(|row| row.logos.iter().any(|l| l.excluded_word().is_some())),
            anchors: sources.into_iter().map(|(id, (ms, _))| (id, ms)).collect(),
            supplemental_frames: frames
                .iter()
                .enumerate()
                .filter_map(|(i, f)| f.logos.iter().any(Logo::supplemental).then_some(i))
                .collect(),
            frames,
            full: start..end,
            viewport: start..end,
            cursor: start,
            in_point: None,
            out_point: None,
            marks: BTreeSet::new(),
            playing: false,
            looping: false,
            rate: 1.0,
            fractional_ms: 0.,
            image,
        })
    }
    pub fn is_still(&self) -> bool {
        self.image
    }
    pub fn supplemental_count(&self) -> usize {
        self.supplemental_frames.len()
    }
    /// Select a distinct archived sample even when the playhead is inside a gap.
    pub fn adjacent_supplement(&self, forward: bool) -> Option<u64> {
        self.adjacent(&self.supplemental_frames, forward)
    }
    pub fn graphic_count(&self) -> usize {
        self.graphic_frames.len()
    }
    pub fn has_event_words(&self) -> bool {
        self.has_event_words
    }
    pub fn graphic_source(&self, id: &str) -> Option<u64> {
        self.anchors.get(id).copied()
    }
    pub fn adjacent_graphic(&self, forward: bool) -> Option<u64> {
        self.adjacent(&self.graphic_frames, forward)
    }
    pub fn adjacent_review(&self, forward: bool) -> Option<u64> {
        self.adjacent(&self.review_frames, forward)
    }
    pub fn adjacent_gap(&self, forward: bool) -> Option<u64> {
        let index = if forward {
            self.gap_starts.partition_point(|&at| at <= self.cursor)
        } else {
            self.gap_starts
                .partition_point(|&at| at < self.cursor)
                .checked_sub(1)?
        };
        self.gap_starts.get(index).copied()
    }
    fn adjacent(&self, ids: &[usize], forward: bool) -> Option<u64> {
        let index = if forward {
            ids.partition_point(|&i| self.frames[i].start_ms <= self.cursor)
        } else {
            ids.partition_point(|&i| self.frames[i].end_ms <= self.cursor)
                .checked_sub(1)?
        };
        ids.get(index).map(|&i| self.frames[i].start_ms)
    }
    pub fn frames(&self) -> &[Sample] {
        &self.frames
    }
    pub fn full(&self) -> Range<u64> {
        self.full.clone()
    }
    pub fn view(&self) -> Range<u64> {
        self.viewport.clone()
    }
    pub fn cursor(&self) -> u64 {
        self.cursor
    }
    pub fn points(&self) -> (Option<u64>, Option<u64>) {
        (self.in_point, self.out_point)
    }
    pub fn range(&self) -> Range<u64> {
        self.in_point.unwrap_or(self.full.start)..self.out_point.unwrap_or(self.full.end)
    }
    /// Look up the half-open interval containing the source time. Never hold a stale frame in a gap.
    pub fn index_at(&self, ms: u64) -> Option<usize> {
        if !self.full.contains(&ms) {
            return None;
        }
        if self.image {
            return Some(0);
        }
        let i = self
            .frames
            .partition_point(|f| f.start_ms <= ms)
            .checked_sub(1)?;
        (ms < self.frames[i].end_ms).then_some(i)
    }
    pub fn current(&self) -> Option<&Sample> {
        self.index_at(self.cursor).map(|i| &self.frames[i])
    }
    pub fn visible_indices(&self) -> Range<usize> {
        if self.image {
            return 0..1;
        }
        self.frames
            .partition_point(|f| f.end_ms <= self.viewport.start)
            ..self
                .frames
                .partition_point(|f| f.start_ms < self.viewport.end)
    }
    pub fn position(&self, relative: f32) -> u64 {
        let len = self.viewport.end - self.viewport.start;
        self.viewport.start
            + ((relative.clamp(0., 1.) as f64 * len as f64).floor() as u64).min(len - 1)
    }
    pub fn fraction(&self, ms: u64) -> f32 {
        (ms as f64 - self.viewport.start as f64) as f32
            / (self.viewport.end - self.viewport.start) as f32
    }
    fn window(&mut self, start: u64, len: u64) {
        let size = len.clamp(1, self.full.end - self.full.start);
        let left = start.clamp(self.full.start, self.full.end - size);
        self.viewport = left..left + size;
    }
    pub fn zoom(&mut self, factor: f64, anchor: f32) {
        if !factor.is_finite() || factor <= 0. || !anchor.is_finite() {
            return;
        }
        let anchor = anchor.clamp(0., 1.);
        let t = self.position(anchor);
        let width = self.viewport.end - self.viewport.start;
        let n = ((width as f64 / factor).round() as u64)
            .max(250)
            .min(self.full.end - self.full.start);
        self.window(
            t.saturating_sub((n as f64 * anchor as f64).round() as u64),
            n,
        );
    }
    pub fn zoom_cursor(&mut self, factor: f64) {
        self.follow();
        self.zoom(factor, self.fraction(self.cursor));
    }
    pub fn pan(&mut self, delta_ms: i64) {
        self.window(
            self.viewport.start.saturating_add_signed(delta_ms),
            self.viewport.end - self.viewport.start,
        );
    }
    pub fn fit_all(&mut self) {
        self.viewport = self.full.clone();
    }
    pub fn fit_range(&mut self) {
        self.viewport = self.range();
    }
    fn follow(&mut self) {
        if !self.viewport.contains(&self.cursor) {
            let len = self.viewport.end - self.viewport.start;
            self.window(self.cursor.saturating_sub(len / 5), len);
        }
    }
    pub fn seek(&mut self, ms: u64) {
        self.playing = false;
        self.fractional_ms = 0.;
        self.cursor = ms.clamp(self.full.start, self.full.end - 1);
        self.follow();
    }
    pub fn step(&mut self, forward: bool) {
        let i = if forward {
            self.frames
                .partition_point(|f| f.start_ms <= self.cursor)
                .min(self.frames.len() - 1)
        } else {
            self.frames
                .partition_point(|f| f.start_ms < self.cursor)
                .saturating_sub(1)
        };
        self.seek(self.frames[i].start_ms);
    }
    pub fn set_in(&mut self) {
        if self.image {
            return;
        }
        let ms = self.cursor;
        self.in_point = Some(ms);
        if self.out_point.is_some_and(|o| o <= ms) {
            self.out_point = None;
        }
    }
    pub fn set_out(&mut self) {
        if self.image {
            return;
        }
        // O includes the visible sample, so the stored endpoint is its exclusive end.
        let ms = self.current().map_or(self.cursor + 1, |f| f.end_ms);
        self.out_point = Some(ms);
        if self.in_point.is_some_and(|i| i >= ms) {
            self.in_point = None;
        }
    }
    pub fn clear_range(&mut self) {
        self.in_point = None;
        self.out_point = None;
    }
    pub fn mark(&mut self) {
        if !self.marks.remove(&self.cursor) {
            self.marks.insert(self.cursor);
        }
    }
    pub fn jump_mark(&mut self, forward: bool) {
        let next = if forward {
            self.marks.range(self.cursor + 1..).next()
        } else {
            self.marks.range(..self.cursor).next_back()
        };
        if let Some(&t) = next {
            self.seek(t)
        }
    }
    pub fn toggle(&mut self) {
        if self.image {
            return;
        }
        if self.playing {
            self.playing = false;
            return;
        }
        let r = self.range();
        if !r.contains(&self.cursor) || self.cursor == r.end - 1 {
            self.seek(r.start);
        }
        self.playing = true;
    }
    /// Advance by elapsed monotonic time. Fractional milliseconds are carried between redraws.
    pub fn advance(&mut self, elapsed_seconds: f64) {
        if self.image || !self.playing || !elapsed_seconds.is_finite() || elapsed_seconds <= 0. {
            return;
        }
        let exact = self.fractional_ms + elapsed_seconds * 1000. * self.rate.clamp(0.125, 8.);
        self.fractional_ms = exact.fract();
        let r = self.range();
        let next = self.cursor.max(r.start).saturating_add(exact as u64);
        if next >= r.end {
            if self.looping {
                self.cursor = r.start + (next - r.start) % (r.end - r.start);
            } else {
                self.cursor = r.end - 1;
                self.playing = false;
            }
        } else {
            self.cursor = next;
        }
        self.follow();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(i: u64, start: u64, end: u64) -> Sample {
        Sample {
            frame_index: i,
            start_ms: start,
            end_ms: end,
            source_ms: Some(start),
            gap_before_ms: 0,
            end_estimated: false,
            cut_id: Value::from(1),
            width: 1280,
            height: 720,
            board_visible: false,
            board_pixels: 0,
            area_ratio: 0.,
            brand_status: "no_board".into(),
            logo_status: "no_board".into(),
            logos: vec![],
            original_sha256: None,
            overlay_sha256: None,
            mask_sha256: None,
        }
    }
    fn video() -> Timeline {
        Timeline::new(
            vec![
                sample(0, 40, 437),
                sample(12, 437, 880),
                sample(73, 2000, 2600),
                sample(100, 2600, 3100),
            ],
            false,
        )
        .unwrap()
    }
    #[test]
    fn hidden_neighbours_and_scoreboard_never_expose_brand_hints() {
        let mut logo: Logo = serde_json::from_value(serde_json::json!({
            "id":"x","score":0.8,"coverage":0.9,"reasons":[],
            "quad":[0,0,20,0,20,10,0,10],
            "match":{"reason":"uncalibrated","withheld":"low_margin"}
        }))
        .unwrap();
        assert!(logo.valid_origin());
        assert!(logo.withheld_message().unwrap().contains("分差"));
        logo.recognition.as_mut().unwrap()["temporal"] =
            serde_json::json!({"brand_id":"A","source_id":"frame:99:logo:0","similarity":0.85});
        assert!(logo.valid_origin());
        assert!(logo.temporal_message().unwrap().contains("待复核"));
        logo.recognition.as_mut().unwrap()["temporal"]["source_id"] = Value::from(logo.id.clone());
        assert!(!logo.valid_origin());
        logo.recognition.as_mut().unwrap()["temporal"] = Value::Null;
        logo.recognition.as_mut().unwrap()["ocr"] =
            serde_json::json!({"brand_id":"ebro","word":"ebro","evidence":[{"frame_index":18}]});
        assert!(logo.valid_origin());
        assert!(logo.ocr_message().unwrap().contains("源帧 18"));
        logo.recognition.as_mut().unwrap()["ocr"]["evidence"] = serde_json::json!([]);
        assert!(!logo.valid_origin());
        logo.recognition.as_mut().unwrap()["ocr"] = Value::Null;
        logo.recognition.as_mut().unwrap()["text_hint"] =
            serde_json::json!({"brand_id":"visa","word":"visa","score":0.91,"action":"adds"});
        assert!(logo.valid_origin());
        assert!(logo.text_message().unwrap().contains("文字补充"));
        logo.recognition.as_mut().unwrap()["text_hint"]["score"] = Value::from(1.1);
        assert!(!logo.valid_origin());
        logo.recognition.as_mut().unwrap()["text_hint"] = Value::Null;
        logo.recognition.as_mut().unwrap()["best_id"] = Value::from("unsafe");
        assert!(!logo.valid_origin());
        logo.reasons.push("scoreboard".into());
        logo.recognition = None;
        assert!(logo.valid_origin());
        logo.brand_id = Some("unsafe".into());
        assert!(!logo.valid_origin());
    }

    #[test]
    fn event_exclusions_and_templates_have_distinct_review_actions() {
        let mut row = sample(1, 100, 210);
        let mut logo:Logo=serde_json::from_value(serde_json::json!({"id":"a","score":0.8,"coverage":0.9,"reasons":[],
        "quad":[0,0,20,0,20,10,0,10],"match":{"withheld":"low_score","excluded_text":{"word":"fifa","score":0.99}}})).unwrap();
        assert_eq!(logo.excluded_word(), Some("fifa"));
        assert_eq!(logo.suggested_brand(), None);
        row.logos.push(logo.clone());
        let m = logo.recognition.as_mut().unwrap();
        m["graphic_hint"] = serde_json::json!({"brand_id":"adidas","source_id":"shape:1","similarity":0.83,"margin":0.2});
        assert!(!logo.valid_origin());
        logo.recognition.as_mut().unwrap()["excluded_text"] = Value::Null;
        logo.id = "b".into();
        assert_eq!(logo.suggested_brand(), Some("adidas"));
        assert!(logo.graphic_message().unwrap().contains("几何模板"));
        row.logos.push(logo);
        let t = Timeline::new(vec![row], false).unwrap();
        assert!(t.has_event_words());
        assert_eq!(t.graphic_count(), 1);
        assert_eq!(t.graphic_source("shape:1"), None);
    }
    #[test]
    fn jump_targets_use_source_boundaries_in_variable_duration_video() {
        let mut t = video();
        assert_eq!(t.adjacent_gap(false), None);
        assert_eq!(t.adjacent_gap(true), Some(880));
        t.seek(880);
        assert!(t.current().is_none());
        assert_eq!(t.adjacent_gap(true), None);
        t.seek(2000);
        assert_eq!(t.adjacent_gap(false), Some(880));
        assert_eq!(t.adjacent_review(false), None);
        assert_eq!(t.adjacent_review(true), None);
    }
    #[test]
    fn graphic_navigation_requires_a_matching_text_source() {
        let mut a = sample(1, 10, 100);
        let mut b = sample(4, 200, 300);
        let mut raw = serde_json::json!({"id":"a","score":0.8,"coverage":0.9,"reasons":[],
        "quad":[0,0,20,0,20,10,0,10],"match":{"withheld":"low_score","graphic_anchor":"code",
        "text_hint":{"brand_id":"visa","word":"visa","score":0.95,"action":"adds"}}});
        a.logos.push(serde_json::from_value(raw.clone()).unwrap());
        raw["id"] = Value::from("b");
        raw["match"] = serde_json::json!({"withheld":"low_score","graphic_hint":{"brand_id":"visa","source_id":"a","similarity":0.8,"margin":0.09}});
        b.logos.push(serde_json::from_value(raw).unwrap());
        assert!(Timeline::new(vec![b.clone()], false).is_err());
        let mut t = Timeline::new(vec![a.clone(), b.clone()], false).unwrap();
        assert_eq!(t.adjacent_graphic(true), Some(200));
        assert_eq!(t.adjacent_review(true), Some(200));
        t.seek(200);
        assert_eq!(t.adjacent_review(false), Some(10));
        assert_eq!(t.adjacent_graphic(false), None);
        assert_eq!(t.graphic_source("a"), Some(10));
        b.logos[0].recognition.as_mut().unwrap()["graphic_hint"]["brand_id"] = Value::from("other");
        assert!(Timeline::new(vec![a, b], false).is_err());
    }

    #[test]
    fn supplemental_navigation_preserves_gaps_and_skips_current_frame() {
        let raw = serde_json::json!({"id":"first","score":0.9,"coverage":0.25,
            "match":{"reason":"vote_review","brand_id":null,"best_id":"hint"},
            "reasons":[],"quad":[0,0,20,0,20,10,0,10],"review_reason":"board_vote",
            "vote_coverage":0.85});
        let mut a = sample(4, 100, 200);
        a.logos.push(serde_json::from_value(raw.clone()).unwrap());
        let mut b = sample(8, 350, 450);
        b.logos.push(a.logos[0].clone());
        b.logos[0].id = "second".into();
        let mut t = Timeline::new(vec![a.clone(), b], false).unwrap();
        assert_eq!(t.supplemental_count(), 2);
        assert_eq!(t.adjacent_supplement(false), None);
        assert_eq!(t.adjacent_supplement(true), Some(350));
        t.seek(200);
        assert_eq!(t.adjacent_supplement(false), Some(100));
        assert_eq!(t.adjacent_supplement(true), Some(350));
        t.seek(360);
        assert_eq!(t.adjacent_supplement(true), None);
        assert_eq!(t.adjacent_supplement(false), Some(100));
        for field in ["brand_id", "review_reason", "vote_coverage"] {
            let mut bad = raw.clone();
            bad[field] = if field == "brand_id" {
                Value::from("unsafe")
            } else {
                Value::Null
            };
            a.logos[0] = serde_json::from_value(bad).unwrap();
            assert!(Timeline::new(vec![a.clone()], false).is_err());
        }
        let mut legacy = raw;
        legacy["match"]["reason"] = "uncalibrated".into();
        legacy.as_object_mut().unwrap().remove("review_reason");
        legacy.as_object_mut().unwrap().remove("vote_coverage");
        a.logos[0] = serde_json::from_value(legacy).unwrap();
        assert_eq!(
            Timeline::new(vec![a], false).unwrap().supplemental_count(),
            0
        );
    }
    #[test]
    fn half_open_gaps_and_vfr() {
        let mut t = video();
        assert_eq!(t.index_at(39), None);
        assert_eq!(t.index_at(436), Some(0));
        assert_eq!(t.index_at(437), Some(1));
        assert_eq!(t.index_at(880), None);
        assert_eq!(t.index_at(3100), None);
        t.seek(1999);
        assert!(t.current().is_none());
        t.step(true);
        assert_eq!(t.cursor(), 2000);
        t.step(false);
        assert_eq!(t.cursor(), 437);
    }
    #[test]
    fn no_fake_duration_for_images() {
        let mut t = Timeline::new(vec![sample(0, 0, 0)], true).unwrap();
        t.toggle();
        t.set_in();
        t.set_out();
        assert!(!t.playing);
        assert_eq!(t.points(), (None, None));
        assert_eq!(t.current().unwrap().end_ms, 0);
        assert!(Timeline::new(vec![sample(0, 0, 1)], true).is_err());
    }
    #[test]
    fn refuse_bad_order_and_overlap() {
        assert!(Timeline::new(vec![], false).is_err());
        assert!(Timeline::new(vec![sample(1, 10, 100), sample(2, 90, 105)], false).is_err());
        assert!(Timeline::new(vec![sample(2, 0, 10), sample(2, 10, 15)], false).is_err());
        assert!(Timeline::new(vec![sample(0, 0, 0)], false).is_err());
    }
    #[test]
    fn marks_never_rewrite_evidence() {
        let mut t = video();
        t.mark();
        t.seek(437);
        t.mark();
        t.jump_mark(false);
        assert_eq!(t.cursor(), 40);
        t.jump_mark(true);
        assert_eq!(t.cursor(), 437);
        t.mark();
        assert_eq!(t.marks.len(), 1);
        assert_eq!(t.frames().len(), 4);
    }
    #[test]
    fn loop_crosses_gap_without_filling_it() {
        let mut t = video();
        t.seek(437);
        t.set_in();
        t.seek(2000);
        t.set_out();
        assert_eq!(t.range(), 437..2600);
        t.seek(437);
        t.looping = true;
        t.toggle();
        t.advance(1.);
        assert_eq!(t.cursor(), 1437);
        assert!(t.current().is_none());
        t.advance(1.2);
        assert_eq!(t.cursor(), 474);
        t.clear_range();
        t.looping = false;
        t.advance(4.);
        assert!(!t.playing);
        assert_eq!(t.cursor(), 3099);
    }
    #[test]
    fn pan_zoom_clamp_at_both_edges() {
        let mut t = video();
        let anchor = t.position(0.5);
        t.zoom(4., 0.5);
        assert!(t.position(0.5).abs_diff(anchor) <= 1);
        t.pan(i64::MAX);
        assert_eq!(t.view().end, 3100);
        t.pan(i64::MIN);
        assert_eq!(t.view().start, 40);
        t.fit_all();
        assert_eq!(t.visible_indices(), 0..4);
        assert_eq!(t.position(1.), 3099);
        t.seek(1200);
        t.zoom_cursor(80.);
        assert!(t.visible_indices().is_empty());
        t.seek(99999);
        assert!(t.view().contains(&3099));
    }
    #[test]
    fn no_rounding_drift_or_invalid_ranges() {
        let mut t = video();
        t.toggle();
        t.rate = 0.25;
        for _ in 0..400 {
            t.advance(0.001);
        }
        assert_eq!(t.cursor(), 140);
        t.set_out();
        t.seek(2000);
        t.set_in();
        assert_eq!(t.range(), 2000..3100);
        t.seek(40);
        t.set_out();
        assert_eq!(t.range(), 40..437);
    }
    #[test]
    fn timecode_round_trip() {
        for ms in [0, 47, 500, 1001, 3_600_020, u64::MAX] {
            assert_eq!(parse_timecode(&timecode(ms)), Some(ms));
        }
        for s in [
            "-1",
            "1:60",
            "a:12",
            "1.1111",
            "0.",
            "12::4",
            "1:2:3:4",
            "18446744073709552",
        ] {
            assert_eq!(parse_timecode(s), None);
        }
        assert_eq!(parse_timecode("1:03.2"), Some(63200));
    }
}
