use super::*;

/// Keep only open disputes explicitly tied to a candidate on this recording.
pub(super) fn dispute_spans(t: &Timeline, rows: &[serde_json::Value]) -> Vec<(u64, u64, u64)> {
    let mut by_id = std::collections::BTreeMap::<&str, Vec<u64>>::new();
    for row in rows {
        if row.get("resolution").is_some_and(|v| v.is_null())
            && let (Some(id), Some(n)) = (row["candidate_id"].as_str(), row["dispute_id"].as_u64())
        {
            by_id.entry(id).or_default().push(n);
        }
    }
    let mut spans = Vec::new();
    if !by_id.is_empty() {
        for f in t.frames() {
            for logo in &f.logos {
                if let Some(ids) = by_id.get(logo.id.as_str()) {
                    spans.extend(ids.iter().map(|id| (f.start_ms, f.end_ms, *id)));
                }
            }
        }
    }
    spans
}

#[derive(Clone, Copy, Default)]
struct Column {
    area: f32,
    seen: bool,
    archived: bool,
    missing: bool,
    estimated: bool,
    suspect: bool,
    graphic: bool,
    confirmed: bool,
    split: bool,
}
fn lanes(t: &Timeline, n: usize) -> Vec<Column> {
    let mut lanes = vec![Column::default(); n];
    let mut last_cut = None;
    for f in &t.frames()[t.visible_indices()] {
        let a = (t.fraction(f.start_ms).clamp(0., 1.) * (n as f32)) as usize;
        let b = (t.fraction(f.end_ms).clamp(0., 1.) * (n as f32)).ceil() as usize;
        let cut = last_cut.is_some_and(|c| c != &f.cut_id);
        last_cut = Some(&f.cut_id);
        let available = f.has_evidence();
        let review = f.needs_review();
        let graphic = f.logos.iter().any(|item| item.graphic().is_some());
        let identified = f
            .logos
            .iter()
            .any(|l| l.brand_id.is_some() && l.reasons.is_empty());
        for (i, col) in lanes[a.min(n - 1)..b.max(a + 1).min(n)]
            .iter_mut()
            .enumerate()
        {
            col.area = col.area.max(f.area_ratio as f32);
            col.seen = true;
            col.missing |= !available;
            col.archived |= available;
            col.estimated |= f.end_estimated;
            col.suspect |= review;
            col.graphic |= graphic;
            col.confirmed |= identified;
            col.split |= i == 0 && cut;
        }
    }
    lanes
}
fn interval(width: f32, length: u64) -> u64 {
    let desired = (length as f64 / (width as f64 / 106.).max(1.)).ceil() as u64;
    let mut base = 1u64;
    loop {
        for factor in [1, 2, 5] {
            let step = base.saturating_mul(factor);
            if step >= desired {
                return step;
            }
        }
        base = base.saturating_mul(10);
    }
}
fn seek_input(t: &mut Timeline, value: &str) -> bool {
    let Some(ms) = parse_timecode(value).filter(|ms| t.full().contains(ms)) else {
        return false;
    };
    t.seek(ms);
    true
}
fn play(ui: &mut Ui, t: &mut Timeline) -> bool {
    let (rect, r) = ui.allocate_exact_size(vec2(32., 26.), Sense::click());
    let o = rect.center();
    let p = ui.painter_at(rect);
    p.circle_filled(o, 12., if r.hovered() { TYPE } else { LIME });
    if t.playing {
        for i in [-1., 1.] {
            p.rect_filled(
                Rect::from_center_size(o + vec2(i * 2.5, 0.), vec2(3., 10.)),
                0.,
                BASE,
            );
        }
    } else {
        p.add(egui::Shape::convex_polygon(
            vec![o + vec2(-3., -6.), o + vec2(6., 0.), o + vec2(-3., 6.)],
            BASE,
            Stroke::NONE,
        ));
    }
    let clicked = r
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text("播放或暂停归档采样    Space")
        .clicked();
    if clicked {
        t.toggle();
    }
    clicked
}
fn transport_controls(
    ui: &mut Ui,
    t: &mut Timeline,
    input: &mut String,
    error: &mut bool,
    disputes: &[(u64, u64, u64)],
) {
    let width = ui.available_width();
    ui.horizontal(|ui| {
        ui.spacing_mut().button_padding = vec2(6., 3.);
        ui.spacing_mut().item_spacing.x = 5.;
        ui.label(text(timecode(t.cursor()), 16., LIME).strong().monospace());
        if width > 1070. {
            ui.label(text(format!("/  {}", timecode(t.full().end)), 11., DIM).monospace());
        }
        ui.separator();
        if ui.button("◀").on_hover_text("上一个采样点    ←").clicked() {
            t.step(false)
        }
        play(ui, t);
        if ui.button("▶").on_hover_text("下一个采样点    →").clicked() {
            t.step(true)
        }
        egui::ComboBox::from_id_salt("rate")
            .width(62.)
            .selected_text(format!("{}×", t.rate))
            .show_ui(ui, |ui| {
                for v in [0.25, 0.5, 1., 1.5, 2., 4., 8.] {
                    ui.selectable_value(&mut t.rate, v, format!("{v}×"));
                }
            });
        ui.toggle_value(&mut t.looping, "循环")
            .on_hover_text("在入点和出点之间循环浏览采样画面");
        ui.separator();
        if ui.button("I").on_hover_text("设入点    I").clicked() {
            t.set_in()
        }
        if ui
            .button("O")
            .on_hover_text("设出点，包含当前采样    O")
            .clicked()
        {
            t.set_out()
        }
        if ui
            .button("标记")
            .on_hover_text("切换本地复核标记    M")
            .clicked()
        {
            t.mark()
        }
        ui.menu_button("区间", |ui| {
            let span = t.range();
            ui.label(text(
                format!("{} — {}", timecode(span.start), timecode(span.end)),
                12.,
                AQUA,
            ));
            ui.label(text("仅改变查看范围，不修改统计与交付。", 11., DIM));
            for (label, target) in [
                ("上一原始待核帧    J", t.adjacent_review(false)),
                ("下一原始待核帧    K", t.adjacent_review(true)),
                ("前一断档起点", t.adjacent_gap(false)),
                ("后一断档起点", t.adjacent_gap(true)),
            ] {
                if ui
                    .add_enabled(target.is_some(), egui::Button::new(label))
                    .clicked()
                    && let Some(ms) = target
                {
                    t.seek(ms);
                    ui.close_menu();
                }
            }
            ui.separator();
            if !disputes.is_empty() {
                ui.menu_button("未结争议", |ui| {
                    egui::ScrollArea::vertical()
                        .max_height(210.)
                        .show(ui, |ui| {
                            for &(start, _, id) in disputes {
                                if ui.button(format!("#{id}   {}", timecode(start))).clicked() {
                                    t.seek(start);
                                    ui.close_menu();
                                }
                            }
                        });
                });
            }
            if ui.button("适配所选区间").clicked() {
                t.fit_range();
                ui.close_menu();
            }
            if ui.button("清除入点和出点").clicked() {
                t.clear_range();
                ui.close_menu();
            }
            ui.separator();
            if ui.button("前一标记").clicked() {
                t.jump_mark(false);
                ui.close_menu();
            }
            if ui.button("后一标记").clicked() {
                t.jump_mark(true);
                ui.close_menu();
            }
            let mut target = None;
            egui::ScrollArea::vertical()
                .max_height(130.)
                .show(ui, |ui| {
                    for &ms in &t.marks {
                        if ui.button(timecode(ms)).clicked() {
                            target = Some(ms);
                            ui.close_menu();
                        }
                    }
                });
            if let Some(ms) = target {
                t.seek(ms);
            }
        });
        let entry = ui.add(
            egui::TextEdit::singleline(input)
                .desired_width(96.)
                .hint_text("跳转到时间")
                .text_color(if *error { GOLD } else { TYPE }),
        );
        let enter = entry.lost_focus() && ui.input(|i| i.key_pressed(Hotkey::Enter));
        entry.on_hover_text("输入时:分:秒.毫秒或秒数，按回车定位");
        if ui.button("定位").clicked() || enter {
            *error = !seek_input(t, input);
            if !*error {
                input.clear();
            }
        }
        if *error && width > 1000. {
            ui.label(text("时间无效", 12., GOLD));
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui.button("全片").on_hover_text("还原时间轴    F").clicked() {
                t.fit_all();
            }
            if ui.button("+").clicked() {
                t.zoom_cursor(1.65);
            }
            if ui.button("−").clicked() {
                t.zoom_cursor(1. / 1.65);
            }
            if width > 1200. {
                ui.label(text(
                    format!("{} 个采样   ·   {} 个标记", t.frames().len(), t.marks.len()),
                    12.,
                    DIM,
                ));
            }
        });
    });
}
fn draw_track(p: &egui::Painter, r: Rect, t: &Timeline) {
    let ruler = r.top() + 20.;
    let base = r.bottom();
    let x = |ms| r.left() + r.width() * t.fraction(ms);
    let gap = Color32::from_rgb(86, 53, 41);
    let muted = Color32::from_rgb(53, 69, 70);
    let lime = Color32::from_rgb(178, 215, 48);
    let n = (r.width().ceil() as usize).clamp(1, 4096);
    let data = lanes(t, n);
    let peak = data.iter().map(|c| c.area).fold(0.0001_f32, f32::max);
    let step = r.width() / n as f32;
    p.rect_filled(Rect::from_min_max(pos2(r.left(), ruler), r.max), 0., BASE);
    for (i, c) in data.iter().enumerate() {
        let left = r.left() + step * i as f32;
        let col = |a, b, fill| {
            p.rect_filled(
                Rect::from_min_max(pos2(left, a), pos2(left + step, b)),
                0.,
                fill,
            );
        };
        if !c.seen {
            col(ruler, base, gap);
            continue;
        }
        col(
            ruler,
            ruler + 6.,
            if c.missing || c.estimated {
                GOLD
            } else if c.archived {
                AQUA
            } else {
                EDGE
            },
        );
        let h = (base - ruler - 19.).max(1.) * c.area / peak;
        if h > 0. {
            col(
                base - 10. - h.max(1.),
                base - 10.,
                if i % 8 == 0 {
                    Color32::from_rgb(143, 177, 41)
                } else {
                    lime
                },
            );
        }
        col(
            base - 7.,
            base,
            if c.suspect {
                GOLD
            } else if c.confirmed {
                AQUA
            } else {
                muted
            },
        );
        if c.split {
            col(ruler, base, TYPE);
        }
        if c.graphic {
            col(base - 11., base - 8., Color32::from_rgb(195, 151, 255));
        }
    }
    let view = t.view();
    let tick = interval(r.width(), view.end - view.start);
    let mut k = view.start.div_ceil(tick).saturating_mul(tick);
    while k < view.end {
        let a = x(k);
        let label = timecode(k);
        let label = if k < 3_600_000 {
            &label[3..]
        } else {
            label.as_str()
        };
        p.text(
            pos2(a + 3., r.top() + 1.),
            Align2::LEFT_TOP,
            label,
            FontId::monospace(11.),
            DIM,
        );
        for j in 0..5 {
            let pos =
                a + r.width() * tick as f32 * j as f32 / ((view.end - view.start) as f32 * 5.);
            p.line_segment(
                [
                    pos2(pos, ruler - if j == 0 { 17. } else { 4. }),
                    pos2(pos, ruler),
                ],
                Stroke::new(1_f32, EDGE),
            );
        }
        k = k.saturating_add(tick);
    }
    for ms in [t.points().0, t.points().1].into_iter().flatten() {
        let a = x(ms);
        p.line_segment([pos2(a, r.top()), pos2(a, base)], Stroke::new(2_f32, AQUA));
    }
    let span = t.range();
    for (a, b) in [(r.left(), x(span.start)), (x(span.end), r.right())] {
        if a < b {
            p.rect_filled(
                Rect::from_min_max(pos2(a, ruler), pos2(b, base)),
                0.,
                Color32::from_black_alpha(145),
            );
        }
    }
    for &mark in t.marks.range(view.clone()) {
        let a = pos2(x(mark), ruler - 3.);
        p.add(egui::Shape::convex_polygon(
            vec![
                a - vec2(5., 8.),
                a + vec2(5., -8.),
                a + vec2(5., -2.),
                a + vec2(0., 2.),
                a - vec2(5., 2.),
            ],
            GOLD,
            Stroke::NONE,
        ));
    }
}
fn playhead(p: &egui::Painter, area: Rect, t: &Timeline) {
    if !t.view().contains(&t.cursor()) {
        return;
    }
    let x = area.left() + t.fraction(t.cursor()) * area.width();
    let anchor = pos2(x, area.top());
    p.line_segment(
        [anchor, pos2(x, area.bottom())],
        Stroke::new(3_f32, Color32::from_black_alpha(140)),
    );
    p.line_segment([anchor, pos2(x, area.bottom())], Stroke::new(1.5_f32, LIME));
    p.add(egui::Shape::convex_polygon(
        vec![
            anchor + vec2(-6., 0.),
            anchor + vec2(6., 0.),
            anchor + vec2(6., 7.),
            anchor + vec2(0., 13.),
            anchor + vec2(-6., 7.),
        ],
        LIME,
        Stroke::NONE,
    ));
}
fn thumbs(p: &egui::Painter, r: Rect, monitor: &mut Monitor, client: &Client, ctx: &Context) {
    let n = ((r.width() / (r.height() * 16. / 9.)).round() as usize).clamp(2, 12);
    let w = r.width() / n as f32;
    let area = Rect::from_min_max(Pos2::ZERO, pos2(1., 1.));
    let mut prev = None;
    for i in 0..n {
        let x = r.left() + i as f32 * w;
        let slot = Rect::from_min_size(pos2(x, r.top()), vec2(w - 2., r.height()));
        p.rect_filled(slot, 2., BASE);
        let Some(t) = monitor.timeline.as_ref() else {
            return;
        };
        let ms = t.position((i as f32 + 0.5) / n as f32);
        let Some(ix) = t.index_at(ms) else { continue };
        if prev == Some(ix) {
            continue;
        }
        prev = Some(ix);
        if t.frames()[ix].original_sha256.is_none() {
            continue;
        }
        let key = Key::Thumbnail(ix);
        let Some(Ok(pic)) = monitor.picture(key, client, ctx) else {
            continue;
        };
        let dims = pic.texture.size_vec2();
        let size = dims * (slot.width() / dims.x).min(slot.height() / dims.y);
        p.image(
            pic.texture.id(),
            Rect::from_center_size(slot.center(), size),
            area,
            Color32::WHITE,
        );
    }
}
fn mini(ui: &mut Ui, t: &mut Timeline, area: Rect, start: &mut Option<u64>) {
    let p = ui.painter_at(area);
    p.rect_filled(area, 4., BASE);
    let full = t.full();
    let view = t.view();
    let scale = area.width() / (full.end - full.start) as f32;
    let x = |ms: u64| area.left() + (ms - full.start) as f32 * scale;
    let rect = Rect::from_min_max(
        pos2(x(view.start), area.top()),
        pos2((x(view.end)).max(x(view.start) + 4.), area.bottom()),
    );
    p.rect_filled(rect, 3., Color32::from_rgb(86, 97, 104));
    p.rect_filled(
        Rect::from_center_size(
            pos2(x(t.cursor()), area.center().y),
            vec2(3., area.height()),
        ),
        0.,
        LIME,
    );
    let r = ui
        .interact(
            area,
            ui.make_persistent_id("minitrack"),
            Sense::click_and_drag(),
        )
        .on_hover_cursor(egui::CursorIcon::Grab);
    if r.drag_started() {
        *start = Some(view.start);
    }
    if r.dragged()
        && let Some(origin) = start
    {
        let delta = ui.input(|i| {
            i.pointer
                .interact_pos()
                .zip(i.pointer.press_origin())
                .map_or(0., |(a, b)| a.x - b.x)
        });
        t.pan((*origin as i64 - view.start as i64).saturating_add((delta / scale).round() as i64));
    }
    if r.clicked()
        && let Some(pos) = r.interact_pointer_pos()
    {
        let left = (pos.x - area.left() - rect.width() * 0.5) / scale;
        t.pan((left as i64).saturating_sub((view.start - full.start) as i64));
    }
    if r.drag_stopped() {
        *start = None;
    }
}
impl Review {
    pub(super) fn transport(&mut self, ui: &mut Ui, client: &Client) {
        let t = self.monitor.timeline.as_mut().unwrap();
        let start = t.cursor();
        transport_controls(
            ui,
            t,
            &mut self.time_input,
            &mut self.time_error,
            &self.disputes,
        );
        if t.playing && self.mode == Mode::Source {
            self.mode = Mode::Overlay;
        }
        let (r, _) =
            ui.allocate_exact_size(ui.available_size().max(vec2(100., 66.)), Sense::hover());
        let label_width = if r.width() > 940. { 98. } else { 72. };
        let tracks = Rect::from_min_max(r.min + vec2(label_width, 0.), r.max - vec2(0., 15.));
        let seek = ui
            .interact(
                tracks,
                ui.make_persistent_id("scrub"),
                Sense::click_and_drag(),
            )
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        if let Some(cursor) = seek.hover_pos().or_else(|| seek.interact_pointer_pos()) {
            let ratio = ((cursor.x - tracks.left()) / tracks.width()).clamp(0., 1.);
            let ms = t.position(ratio);
            if seek.clicked() || seek.dragged() || seek.is_pointer_button_down_on() {
                t.seek(ms);
            } else if seek.hovered() {
                let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                if scroll.abs() > 0.1 {
                    t.zoom((scroll as f64 * 0.005).exp(), ratio);
                }
                let status = match t.index_at(ms) {
                    Some(i) => {
                        let f = &t.frames()[i];
                        format!(
                            "F {:06}   ·   栏面 {:.2}%   ·   {}{}",
                            f.frame_index,
                            f.area_ratio * 100.,
                            if f.has_evidence() {
                                "已留存"
                            } else {
                                "缺少证据"
                            },
                            if f.end_estimated {
                                "   ·   终点估算"
                            } else {
                                ""
                            }
                        )
                    }
                    None => "采样缺口".into(),
                };
                let mut extra = String::new();
                for &(a, b, id) in &self.disputes {
                    if (a..b).contains(&ms) {
                        extra.push_str(&format!("   未结争议 #{id}"));
                    }
                }
                seek.on_hover_text(format!(
                    "{}\n{status}{extra}\n拖动定位，滚轮缩放",
                    timecode(ms)
                ));
            }
        }
        if t.cursor() != start {
            self.requested_frame = None;
        }
        let nav = Rect::from_min_max(pos2(tracks.left(), tracks.bottom() + 5.), r.max);
        mini(ui, t, nav, &mut self.drag_window);
        let lane = if !self.disputes.is_empty() && tracks.height() >= 78. {
            15.
        } else {
            0.
        };
        let film = if tracks.height() - lane >= 103. {
            ((tracks.height() - lane - 68.) * 0.85).clamp(30., 69.)
        } else {
            0.
        };
        let chart = Rect::from_min_max(tracks.min, tracks.max - vec2(0., film + lane));
        let p = ui.painter_at(r);
        for (y, label, c) in [
            (chart.top() + 6., "时间码", DIM),
            (chart.top() + 23., "V1   证据", AQUA),
            (chart.center().y + 6., "V2   栏面", LIME),
            (chart.bottom() - 4., "V3   标志", DIM),
        ] {
            p.text(
                pos2(r.left() + 2., y),
                Align2::LEFT_CENTER,
                label,
                FontId::proportional(11.),
                c,
            );
        }
        let q = ui.painter_at(tracks);
        draw_track(&q, chart, t);
        if lane > 0. {
            let tint = Color32::from_rgb(255, 134, 126);
            let y = chart.bottom() + lane / 2.;
            p.text(
                pos2(r.left() + 2., y),
                Align2::LEFT_CENTER,
                "V4   争议",
                FontId::proportional(11.),
                tint,
            );
            q.rect_filled(
                Rect::from_min_max(pos2(chart.left(), y - 4.), pos2(chart.right(), y + 4.)),
                0.,
                BASE,
            );
            let view = t.view();
            for &(a, b, _) in &self.disputes {
                if b <= view.start || a >= view.end {
                    continue;
                }
                let x = |ms| chart.left() + t.fraction(ms).clamp(0., 1.) * chart.width();
                q.rect_filled(
                    Rect::from_min_max(pos2(x(a), y - 4.), pos2((x(a) + 2.).max(x(b)), y + 4.)),
                    0.,
                    tint,
                );
            }
        }
        if film > 0. {
            p.text(
                pos2(r.left() + 2., chart.bottom() + lane + film / 2.),
                Align2::LEFT_CENTER,
                "抽样预览",
                FontId::proportional(11.),
                DIM,
            );
        }
        // Give the current view priority over thumbnails. Decode the next sample during playback.
        if self.ready(client, ui.ctx()) {
            let t = self.monitor.timeline.as_ref().unwrap();
            if t.playing
                && let Some(i) = t.index_at(t.cursor())
                && i + 1 < t.frames().len()
            {
                let layer = match self.mode {
                    Mode::Mask => Layer::Mask,
                    Mode::Original | Mode::Wipe => Layer::Original,
                    _ => Layer::Overlay,
                };
                let _ = self
                    .monitor
                    .picture(Key::Evidence(i + 1, layer), client, ui.ctx());
            }
            if film > 0. {
                thumbs(
                    &q,
                    Rect::from_min_max(chart.left_bottom() + vec2(0., 4. + lane), tracks.max),
                    &mut self.monitor,
                    client,
                    ui.ctx(),
                );
            }
        }
        playhead(&q, tracks, self.monitor.timeline.as_ref().unwrap());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(a: u64, b: u64, ratio: f64) -> Sample {
        serde_json::from_value(serde_json::json!({
            "frame_index":a,"start_ms":a,"end_ms":b,"gap_before_ms":0,"end_estimated":false,
            "cut_id":1,"width":10,"height":10,"board_visible":true,"area_ratio":ratio,"board_pixels":1,
            "brand_status":"no_logo_model","logo_status":"no_model","logos":[]
        })).unwrap()
    }
    #[test]
    fn disputes_use_exact_candidate_intervals_and_ignore_closed_or_unbound_records() {
        let mut row = sample(150, 220, 0.4);
        row.logos.push(serde_json::from_value(serde_json::json!({"id":"c","score":0.8,"coverage":0.9,"reasons":[],"quad":[0,0,5,0,5,3,0,3]})).unwrap());
        let t = Timeline::new(vec![sample(0, 100, 0.3), row], false).unwrap();
        let rows = serde_json::json!([
            {"dispute_id":1,"candidate_id":"unknown","resolution":null},
            {"dispute_id":2,"candidate_id":"c","resolution":"corrected"},
            {"dispute_id":3,"candidate_id":"c","resolution":null},
            {"dispute_id":4,"resolution":null}]);
        assert_eq!(
            dispute_spans(&t, rows.as_array().unwrap()),
            vec![(150, 220, 3)]
        );
    }
    #[test]
    fn chart_distinguishes_absent_frames_missing_evidence_and_peaks() {
        let t = Timeline::new(
            vec![sample(0, 20, 0.8), sample(40, 50, 0.2), sample(50, 60, 0.3)],
            false,
        )
        .unwrap();
        let v = lanes(&t, 3);
        assert!(v[0].seen && v[0].missing && !v[0].archived);
        assert!(!v[1].seen);
        assert_eq!(v[2].area, 0.3);
        assert_eq!(lanes(&t, 1)[0].area, 0.8);
    }
    #[test]
    fn no_implicit_clamp_or_old_frame_when_time_is_invalid_or_in_a_gap() {
        let mut t =
            Timeline::new(vec![sample(100, 300, 0.2), sample(500, 800, 0.1)], false).unwrap();
        assert!(!seek_input(&mut t, "0"));
        assert!(!seek_input(&mut t, "0.8"));
        assert!(seek_input(&mut t, "0.4"));
        assert!(t.current().is_none());
        assert_eq!(Mode::Wipe.keys(&t), (None, None));
        assert_eq!(
            Mode::Source.keys(&t).0,
            Some(Key::Replay(Target::Time(400)))
        );
        assert!(seek_input(&mut t, "0.5"));
        assert_eq!(
            Mode::Wipe.keys(&t),
            (
                Some(Key::Evidence(1, Layer::Original)),
                Some(Key::Evidence(1, Layer::Overlay))
            )
        );
        assert_eq!(interval(1200., 76_734), 10_000);
    }
}
