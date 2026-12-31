use super::*;
use egui::{Pos2, Rect, Stroke, pos2};
use pitchside_desktop::{
    evidence::Layer,
    monitor::{Key, Monitor},
};
use std::collections::BTreeMap;
use std::time::Duration;

// A manual "unknown" also counts as a decision. Automatic predictions never do.
fn first_gap(c: &Cue, ranges: &[(u64, u64)]) -> Option<(u64, u64)> {
    let mut start = c.from;
    for &(a, b) in ranges {
        if start >= c.to {
            return None;
        }
        if a > start {
            return Some((start, a.min(c.to)));
        }
        start = start.max(b);
    }
    (start < c.to).then_some((start, c.to))
}

fn pending_spans(cues: &[Cue], edits: &[Edit]) -> Vec<Option<(u64, u64)>> {
    let mut by_id = BTreeMap::new();
    for e in edits {
        by_id
            .entry(e.candidate_id.as_str())
            .or_insert_with(Vec::new)
            .push((e.start_ms, e.end_ms));
    }
    for spans in by_id.values_mut() {
        spans.sort_unstable();
    }
    cues.iter()
        .map(|c| first_gap(c, by_id.get(c.id.as_str()).map_or(&[], Vec::as_slice)))
        .collect()
}
/// The cursor must fall inside the recorded half-open interval.
fn at_cursor(cues: &[Cue], at: u64) -> Option<usize> {
    cues.iter()
        .take_while(|c| c.from <= at)
        .position(|c| at < c.to)
}

#[derive(Default)]
pub(super) struct Selection {
    pos: usize,
    filter: String,
    only_unknown: bool,
    only_pending: bool,
    only_supplemental: bool,
    only_graphic: bool,
    only_event: bool,
    editor: Option<Zone>,
    times: Vec<(String, Duration)>,
    zoomed: bool,
}
impl Selection {
    pub(super) fn editing(&self) -> bool {
        self.editor.is_some()
    }
    pub(super) fn target(&mut self, n: usize) {
        if !self.editing() {
            self.filter.clear();
            self.only_unknown = false;
            self.only_pending = false;
            self.only_supplemental = false;
            self.only_graphic = false;
            self.only_event = false;
            self.pos = n;
        }
    }
    fn select(
        &mut self,
        ui: &mut Ui,
        cues: &[Cue],
        gaps: &[Option<(u64, u64)>],
        timeline: Option<&pitchside_desktop::timeline::Timeline>,
    ) -> Vec<usize> {
        let cursor = timeline.map(|t| t.cursor());
        ui.add_enabled_ui(!self.editing(), |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    TextEdit::singleline(&mut self.filter)
                        .hint_text("编号、品牌提示或赛事词")
                        .desired_width(174.)
                        .char_limit(200),
                );
                ui.checkbox(&mut self.only_unknown, "仅原始未知");
                ui.checkbox(&mut self.only_pending, "仅未复核完")
                    .on_hover_text(
                        "包含部分复核，按本版记录和已应用草稿统计。人工标为未知或排除也算已处理。",
                    );
                if self.only_supplemental || timeline.is_some_and(|t| t.supplemental_count() > 0) {
                    ui.checkbox(&mut self.only_supplemental, "仅补检")
                        .on_hover_text("按原始来源筛选，已复核的补检候选也会保留");
                }
                if (self.only_graphic || timeline.is_some_and(|t| t.graphic_count() > 0))
                    && ui
                        .checkbox(&mut self.only_graphic, "仅图形提示")
                        .on_hover_text("只筛选原始提示，复核后仍可定位")
                        .changed()
                    && self.only_graphic
                {
                    self.only_event = false;
                }
                if (self.only_event || timeline.is_some_and(|t| t.has_event_words()))
                    && ui
                        .checkbox(&mut self.only_event, "仅赛事文字")
                        .on_hover_text("查看被排除的文字，核对是否存在误拒识")
                        .changed()
                    && self.only_event
                {
                    self.only_graphic = false;
                }
                if ui.small_button("清除筛选").clicked() {
                    self.filter.clear();
                    self.only_unknown = false;
                    self.only_pending = false;
                    self.only_supplemental = false;
                    self.only_graphic = false;
                    self.only_event = false;
                }
                let hit = cursor.and_then(|at| at_cursor(cues, at));
                if ui
                    .add_enabled(hit.is_some(), egui::Button::new("定位播放头").small())
                    .clicked()
                    && let Some(i) = hit
                {
                    self.target(i);
                }
                if cursor.is_some() && hit.is_none() {
                    ui.label(text("播放头处无候选", 12., DIM));
                }
            });
        });
        let filter = self.filter.trim();
        let normalized = filter.to_lowercase();
        let keep = |c: &Cue| {
            let logo = || timeline.and_then(|t| c.source(t)).map(|(_, _, logo)| logo);
            let graphic = || logo().and_then(|l| l.graphic());
            (!self.only_unknown || c.brand.is_none())
                && (!self.only_supplemental || logo().is_some_and(|l| l.supplemental()))
                && (!self.only_graphic || graphic().is_some())
                && (!self.only_event || logo().and_then(|l| l.excluded_word()).is_some())
                && (filter.is_empty()
                    || c.id.contains(filter)
                    || logo()
                        .and_then(|l| l.excluded_word().or_else(|| l.suggested_brand()))
                        .is_some_and(|name| name.contains(&normalized))
                    || c.brand.as_deref().is_some_and(|s| s.contains(filter)))
        };
        let list: Vec<usize> = cues
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                (keep(c) && (!self.only_pending || gaps[i].is_some())).then_some(i)
            })
            .collect();
        if let Some(first) = list.first().copied() {
            let n = list.binary_search(&self.pos).unwrap_or_else(|_| {
                self.pos = first;
                0
            });
            ui.add_enabled_ui(!self.editing(), |ui| {
                ui.horizontal_wrapped(|ui| {
                    if ui.add_enabled(n > 0, egui::Button::new("上一项")).clicked() {
                        self.pos = list[n - 1]
                    }
                    if ui
                        .add_enabled(n + 1 < list.len(), egui::Button::new("下一项"))
                        .clicked()
                    {
                        self.pos = list[n + 1]
                    }
                    let mut selected = n + 1;
                    if ui
                        .add(egui::DragValue::new(&mut selected).range(1..=list.len()))
                        .changed()
                    {
                        self.pos = list[selected - 1];
                    }
                    ui.label(text(format!("/  {} 个候选", list.len()), 12., DIM));
                    let page = n / 25 * 25;
                    egui::ComboBox::from_id_salt("choose_cue")
                        .width(222.)
                        .selected_text(&cues[self.pos].id)
                        .show_ui(ui, |ui| {
                            for i in list.iter().skip(page).take(25) {
                                let c = &cues[*i];
                                ui.selectable_value(
                                    &mut self.pos,
                                    *i,
                                    format!("{}    {}", timecode(c.from), c.id),
                                );
                            }
                        })
                        .response
                        .on_hover_text("当前页 25 项，可直接输入左边的候选序号跳转");
                });
            });
        }
        list
    }
}
struct Zone {
    index: Option<usize>,
    edit: Edit,
    mode: Action,
    brand: String,
    asset: String,
    started: Instant,
}
impl Zone {
    fn from(index: Option<usize>, edit: Edit) -> Self {
        Self {
            index,
            mode: edit.action(),
            brand: edit.brand_id.clone().unwrap_or_default(),
            asset: edit.asset_id.clone().unwrap_or_default(),
            edit,
            started: Instant::now(),
        }
    }
    fn build(&self) -> Edit {
        let mut e = self.edit.clone();
        e.exclude = self.mode == Action::Exclude;
        e.brand_id = (self.mode == Action::Identify).then(|| self.brand.clone());
        e.asset_id =
            (self.mode == Action::Identify && !self.asset.is_empty()).then(|| self.asset.clone());
        e
    }
    fn draw(&mut self, ui: &mut Ui, c: &Cue) {
        let elapsed = self.started.elapsed().as_secs();
        caption(
            ui,
            if self.index.is_some() {
                "修改区间"
            } else {
                "新增区间"
            },
            &format!("本次编辑    {elapsed} s"),
        );
        ui.ctx().request_repaint_after(Duration::from_secs(1));
        ui.horizontal_wrapped(|ui| {
            ui.label(text("起点", 12., DIM));
            ui.add(egui::DragValue::new(&mut self.edit.start_ms).range(c.from..=c.to - 1));
            ui.label(text("终点", 12., DIM));
            ui.add(egui::DragValue::new(&mut self.edit.end_ms).range(c.from + 1..=c.to));
            ui.label(text("毫秒，含起点不含终点", 12., DIM));
        });
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut self.mode, Action::Identify, "确认品牌");
            ui.selectable_value(&mut self.mode, Action::Unknown, "未知");
            ui.selectable_value(&mut self.mode, Action::Exclude, "排除");
        });
        if self.mode == Action::Identify {
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add(
                        TextEdit::singleline(&mut self.brand)
                            .desired_width(134.)
                            .hint_text("品牌编号")
                            .char_limit(200),
                    )
                    .changed()
                {
                    self.asset.clear();
                }
                ui.add(
                    TextEdit::singleline(&mut self.asset)
                        .desired_width(132.)
                        .hint_text("素材编号（可选）")
                        .char_limit(200),
                );
            });
            ui.label(text(
                "更换品牌会清空手填素材。面积、清晰度与连续时长仍须达标。",
                12.,
                DIM,
            ));
        }
    }
}

fn padded_quad(quad: &[f64], w: f32, h: f32) -> Option<([Pos2; 4], Rect)> {
    if w <= 0.
        || h <= 0.
        || !w.is_finite()
        || !h.is_finite()
        || quad.len() != 8
        || quad.iter().any(|n| !n.is_finite())
    {
        return None;
    }
    let points: [Pos2; 4] =
        std::array::from_fn(|i| pos2(quad[i * 2] as f32 / w, quad[i * 2 + 1] as f32 / h));
    let unit = Rect::from_min_max(Pos2::ZERO, pos2(1., 1.));
    if points.iter().any(|p| !unit.contains(*p)) {
        return None;
    }
    let bounds = Rect::from_points(&points);
    if bounds.width() <= 0. || bounds.height() <= 0. {
        return None;
    }
    let pad = (bounds.size() * 0.36).max(vec2(4. / w, 4. / h));
    Some((points, bounds.expand2(pad).intersect(unit)))
}
fn source(ui: &mut Ui, c: &Cue, mon: &mut Monitor, client: &Client, zoomed: &mut bool) {
    let Some(t) = mon.timeline.as_ref() else {
        if let Some(e) = &mon.error {
            ui.label(text(e, 13., GOLD));
        } else {
            ui.spinner();
        }
        return;
    };
    let Some((index, frame, logo)) = c.source(t) else {
        ui.label(text("候选与帧索引未能对应，请核对原始证据。", 13., GOLD));
        return;
    };
    let (w, h) = (frame.width as f32, frame.height as f32);
    let Some((pts, window)) = padded_quad(&logo.quad, w, h) else {
        ui.label(text("缺少有效的原帧四角坐标。", 13., GOLD));
        return;
    };
    let number = frame.frame_index;
    if let Some(hint) = logo
        .text_message()
        .or_else(|| logo.graphic_message())
        .or_else(|| logo.ocr_message())
        .or_else(|| logo.temporal_message())
    {
        ui.label(text(hint, 12., GOLD).strong());
    }
    if let Some(word) = logo.excluded_word() {
        ui.label(text(
            format!("赛事文字 · {word} · 已阻止品牌提示"),
            12.,
            AQUA,
        ));
    } else if let Some(message) = logo.withheld_message() {
        ui.label(text(message, 12., GOLD));
    }
    if logo.supplemental() {
        ui.label(text("三模型补检  ·  未经确认不计入品牌曝光", 12., GOLD).strong());
        if let Some(hint) = logo
            .recognition
            .as_ref()
            .and_then(|m| m["best_id"].as_str())
        {
            pair(ui, "图库近邻（仅供参考）", hint);
        }
    }
    let has = frame.original_sha256.is_some();
    let score = logo.score;
    ui.horizontal_wrapped(|ui| {
        ui.label(text(
            format!("原图   F{number}    ·    定位 {:.1}%", score * 100.),
            12.,
            AQUA,
        ));
        ui.checkbox(zoomed, "局部放大");
    });
    if !has {
        ui.label(text("该帧未留存原图，不能从邻帧代替。", 13., GOLD));
        return;
    }
    let key = Key::Evidence(index, Layer::Original);
    match mon.picture(key, client, ui.ctx()) {
        Some(Ok(pic)) => {
            let uv = if *zoomed {
                window
            } else {
                Rect::from_min_max(Pos2::ZERO, pos2(1., 1.))
            };
            let size = vec2(w * uv.width(), h * uv.height());
            let len = (ui.available_width() / size.x).min(268. / size.y);
            let (rect, resp) = ui.allocate_exact_size(size * len, egui::Sense::click());
            let p = ui.painter_at(rect);
            p.image(pic.texture.id(), rect, uv, egui::Color32::WHITE);
            let map = egui::emath::RectTransform::from_to(uv, rect);
            p.add(egui::Shape::closed_line(
                pts.map(|v| map * v).to_vec(),
                Stroke::new(1.65_f32, LIME),
            ));
            if resp
                .on_hover_text("点击切换全帧与局部，四角框仅用于定位")
                .clicked()
            {
                *zoomed = !*zoomed
            }
        }
        Some(Err(e)) => {
            ui.label(text(e, 13., GOLD));
            if ui.small_button("重试读取原图").clicked() {
                mon.retry(key);
            }
        }
        None => {
            ui.spinner();
        }
    }
}
fn kind(e: &Edit) -> &str {
    if e.exclude {
        "排除"
    } else {
        e.brand_id.as_deref().unwrap_or("未知")
    }
}
fn stat(r: &Value, k: &str) -> String {
    r[k].as_f64()
        .map_or_else(|| "—".into(), |v| format!("{:.2}%", v * 100.))
}

impl Session {
    pub(super) fn candidate_ui(
        &mut self,
        ui: &mut Ui,
        r: &Value,
        review: &mut review::Review,
        client: &Client,
        write: bool,
        reply: &mut Option<Next>,
    ) {
        if self.cues.is_empty() {
            caption(ui, "原始候选索引", "0  /  0");
            ui.label(text("无可复核的标志候选", 18., GOLD).strong());
            ui.label("本版没有进入品牌核算的原始候选。可在“证据复核”查看栏面和检出情况，或调整规则、费率并核对历史。");
            ui.label(text(
                "栏面出现时长不能直接认作任何品牌的曝光时长。",
                13.,
                DIM,
            ));
            return;
        }
        let gaps = pending_spans(&self.cues, &self.draft.edits.reviews);
        let remaining = gaps.iter().flatten().count();
        caption(
            ui,
            "已完整复核（含已应用草稿）",
            &format!(
                "{} / {}    剩余 {remaining}",
                self.cues.len() - remaining,
                self.cues.len()
            ),
        );
        let list = self
            .picks
            .select(ui, &self.cues, &gaps, review.monitor.timeline.as_ref());
        if list.is_empty() {
            ui.label("没有符合条件的候选。");
            return;
        }
        let cue = self.cues[self.picks.pos].clone();
        let next = list
            .binary_search(&self.picks.pos)
            .ok()
            .and_then(|i| list.get(i + 1).copied());
        let Some(row) = r["evidence"].get(&cue.id) else {
            ui.label(text("当前报告缺少此候选，已禁止编辑。", 13., GOLD));
            return;
        };
        let original = review.monitor.timeline.as_ref().and_then(|t| cue.source(t));
        let enabled = write && original.is_some();
        let suggestion = original
            .and_then(|(_, _, l)| l.suggested_brand())
            .map(str::to_owned);
        let mut left = |ui: &mut Ui, p: &mut Selection, reply: &mut Option<Next>| {
            frame(PANEL, 10, 8).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        text(
                            format!("{}  →  {}", timecode(cue.from), timecode(cue.to)),
                            13.,
                            TYPE,
                        )
                        .monospace(),
                    );
                    if ui.small_button("回时间轴").clicked() {
                        *reply = Some(Next::Jump(cue.from))
                    }
                });
                source(ui, &cue, &mut review.monitor, client, &mut p.zoomed);
                pair(ui, "原候选", &cue.id);
                pair(ui, "原品牌", cue.brand.as_deref().unwrap_or("尚未确认"));
                if let Some(asset) = &cue.asset {
                    pair(ui, "原素材", asset);
                }
                pair(
                    ui,
                    "原始面积 / 清晰度",
                    format!("{}   /   {}", stat(row, "area_ratio"), stat(row, "clarity")),
                );
                if cue.brand.is_some() {
                    pair(ui, "品牌核算分数", stat(row, "score"));
                }
                ui.label(text(
                    "定位置信度只反映标志位置。近邻推荐不会自动确认为品牌。",
                    12.,
                    DIM,
                ));
            });
        };
        if ui.available_width() >= 777. {
            ui.columns(2, |cols| {
                left(&mut cols[0], &mut self.picks, reply);
                self.zone(&mut cols[1], r, &cue, next, enabled, suggestion.as_deref());
            });
        } else {
            left(ui, &mut self.picks, reply);
            self.zone(ui, r, &cue, next, enabled, suggestion.as_deref());
        }
    }
    fn zone(
        &mut self,
        ui: &mut Ui,
        r: &Value,
        c: &Cue,
        next: Option<usize>,
        enabled: bool,
        suggestion: Option<&str>,
    ) {
        let mut change = None;
        let mut del = None;
        let editing = self.picks.editing();
        caption(ui, "本候选的复核区间", "DRAFT");
        for (i, e) in self
            .draft
            .edits
            .reviews
            .iter()
            .enumerate()
            .filter(|(_, e)| e.candidate_id == c.id)
        {
            frame(ALT, 8, 5).show(ui, |ui| {
                ui.set_width(ui.available_width());
                pair(ui, &format!("[{}, {}) ms", e.start_ms, e.end_ms), kind(e));
                if !e.operator.is_empty() {
                    pair(ui, &e.operator, &e.reason);
                } else {
                    ui.label(text("按本次操作人和理由保存", 12., AQUA));
                }
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(enabled && !editing, egui::Button::new("修改").small())
                        .clicked()
                    {
                        change = Some(Zone::from(Some(i), e.clone()));
                    }
                    if ui
                        .add_enabled(enabled && !editing, egui::Button::new("移除").small())
                        .clicked()
                    {
                        del = Some(i);
                    }
                });
            });
        }
        if let Some(i) = del {
            let old = self.draft.edits.clone();
            self.draft.edits.reviews.remove(i);
            self.remember(old);
        }
        let mut spans: Vec<_> = self
            .draft
            .edits
            .reviews
            .iter()
            .filter(|e| e.candidate_id == c.id)
            .map(|e| (e.start_ms, e.end_ms))
            .collect();
        spans.sort_unstable();
        if let Some((start, end)) = first_gap(c, &spans) {
            if !editing
                && ui
                    .add_enabled(
                        enabled,
                        egui::Button::new(format!("+  复核未处理区间  [{start}, {end}) ms")),
                    )
                    .clicked()
            {
                let mut e = Edit::new(&c.id, start, end);
                e.brand_id = c.brand.clone();
                e.asset_id = c.asset.clone();
                change = Some(Zone::from(None, e));
            }
        } else if !editing {
            ui.label(text("此候选已完整复核。可修改已有区间。", 12., AQUA));
        }
        if let Some(zone) = change {
            self.invalidate();
            self.picks.editor = Some(zone);
        }
        let mut cancel = false;
        let mut apply = false;
        let mut skip = false;
        if let Some(z) = &mut self.picks.editor {
            if let Some(brand) = suggestion
                && z.index.is_none()
                && z.brand.is_empty()
                && ui
                    .add_enabled(enabled, egui::Button::new(format!("填入提示品牌 {brand}")))
                    .on_hover_text("只填入当前编辑框，请核对画面、起止时间和理由后再应用")
                    .clicked()
            {
                z.mode = Action::Identify;
                z.brand = brand.to_owned();
                z.asset.clear();
            }
            ui.add_enabled_ui(enabled, |ui| z.draw(ui, c));
            ui.horizontal_wrapped(|ui| {
                cancel = ui.button("取消编辑").clicked();
                apply = ui
                    .add_enabled(enabled, egui::Button::new("应用到草稿"))
                    .clicked();
                skip = ui
                    .add_enabled(enabled && next.is_some(), action("应用并下一项"))
                    .clicked();
            });
            if skip || apply {
                let old = self.draft.edits.clone();
                match self.draft.set_edit(z.index, z.build(), r) {
                    Ok(()) => {
                        self.picks.times.push((c.id.clone(), z.started.elapsed()));
                        cancel = true;
                        self.remember(old);
                        if let Some(to) = next.filter(|_| skip) {
                            self.picks.pos = to;
                        }
                    }
                    Err(e) => self.problem = Some(e),
                }
            }
        }
        if cancel {
            self.picks.editor = None;
        }
        let times = &self.picks.times;
        if let Some((last, elapsed)) = times.last() {
            ui.separator();
            pair(
                ui,
                "本次会话",
                format!(
                    "已应用 {} 次    /    总用时 {:.1} s",
                    times.len(),
                    times.iter().map(|p| p.1.as_secs_f64()).sum::<f64>()
                ),
            );
            pair(ui, last, format!("上次 {:.1} s", elapsed.as_secs_f64()));
            ui.collapsing("逐项耗时（含停顿，仅本机本轮）", |ui| {
                for (id, delta) in times.iter().rev() {
                    pair(ui, id, format!("{:.1} s", delta.as_secs_f64()));
                }
            });
        }
        ui.label(text(
            "同一候选的不同区间可相邻，不可重叠。应用到草稿后仍须预演并确认保存。",
            12.,
            DIM,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decisions_cover_only_their_own_half_open_spans() {
        let cue = Cue {
            id: "a".into(),
            from: 2,
            to: 10,
            brand: None,
            asset: None,
            reference: "frame:1".into(),
        };
        let other = Cue {
            id: "b".into(),
            ..cue.clone()
        };
        let cues = [cue, other];
        let mut edits = vec![Edit::new("a", 7, 10), Edit::new("a", 2, 5)];
        edits[0].exclude = true;
        assert_eq!(
            pending_spans(&cues, &edits),
            vec![Some((5, 7)), Some((2, 10))]
        );
        edits.push(Edit::new("a", 5, 7));
        assert_eq!(pending_spans(&cues, &edits), vec![None, Some((2, 10))]);
        edits.remove(1);
        assert_eq!(pending_spans(&cues, &edits)[0], Some((2, 5)));
    }
    #[test]
    fn locate_skips_gaps_and_never_falls_back_to_a_nearby_candidate() {
        let make = |from, to| Cue {
            id: format!("at-{from}-{to}"),
            from,
            to,
            brand: None,
            asset: None,
            reference: "frame:0".into(),
        };
        let rows = [make(2, 5), make(2, 5), make(7, 9), make(9, 12)];
        assert_eq!(at_cursor(&[], 0), None);
        for (ms, wanted) in [
            (0, None),
            (2, Some(0)),
            (4, Some(0)),
            (5, None),
            (6, None),
            (7, Some(2)),
            (9, Some(3)),
            (12, None),
            (u64::MAX, None),
        ] {
            assert_eq!(at_cursor(&rows, ms), wanted);
        }
    }
    #[test]
    fn an_active_edit_keeps_its_candidate_and_filters() {
        let mut s = Selection {
            pos: 2,
            only_unknown: true,
            only_supplemental: true,
            filter: "A".into(),
            editor: Some(Zone::from(None, Edit::new("A", 0, 10))),
            ..Default::default()
        };
        s.target(42);
        assert_eq!(s.pos, 2);
        assert!(s.only_unknown);
        assert!(s.only_supplemental);
        assert_eq!(s.filter, "A");
        s.editor = None;
        s.target(42);
        assert_eq!(s.pos, 42);
        assert!(!s.only_unknown);
        assert!(!s.only_supplemental);
        assert!(s.filter.is_empty());
    }
    #[test]
    fn locator_rejects_missing_na_or_invalid_corners() {
        let q = [0., 0., 12., 0., 12., 12., 0., 12.];
        let (_, uv) = padded_quad(&q, 80., 40.).unwrap();
        assert_eq!(uv.min, Pos2::ZERO);
        assert!(uv.width() > 0.15 && uv.height() > 0.3);
        for bad in [&q[1..], &[0.; 8], &[f64::NAN; 8]] {
            assert!(padded_quad(bad, 80., 40.).is_none());
        }
        assert!(padded_quad(&q, 10., 40.).is_none());
    }
    #[test]
    fn markings_never_leak_brand_or_asset_into_rejections() {
        let mut e = Edit::new("one", 10, 17);
        e.brand_id = Some("A".into());
        e.asset_id = Some("B".into());
        let mut z = Zone::from(Some(0), e.clone());
        assert_eq!(z.build(), e);
        for mode in [Action::Unknown, Action::Exclude] {
            z.mode = mode;
            let v = z.build();
            assert!(v.brand_id.is_none() && v.asset_id.is_none());
            assert_eq!(v.action(), mode);
        }
    }
}
