//! Archived observations and temporary source replay have separate labels and selection keys.
use super::{overview::pair, *};
use egui::{Align2, Color32, FontId, Key as Hotkey, Pos2, Rect, Sense, Stroke, Vec2, pos2};
use pitchside_desktop::{
    evidence::{Layer, Target},
    monitor::{Key, Monitor, Picture, Source as Clip},
    timeline::{Sample, Timeline, parse_timecode, timecode},
};

mod canvas;
mod transport;

#[derive(Clone, Copy, Default, Eq, PartialEq, Debug)]
pub(super) enum Mode {
    Original,
    #[default]
    Overlay,
    Mask,
    Wipe,
    Source,
}
impl Mode {
    fn keys(self, t: &Timeline) -> (Option<Key>, Option<Key>) {
        let index = t.index_at(t.cursor());
        let layer = |l| index.map(|i| Key::Evidence(i, l));
        match self {
            Self::Original => (layer(Layer::Original), None),
            Self::Overlay => (layer(Layer::Overlay), None),
            Self::Mask => (layer(Layer::Mask), None),
            Self::Wipe => (layer(Layer::Original), layer(Layer::Overlay)),
            Self::Source => (Some(Key::Replay(Target::Time(t.cursor()))), None),
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Original => "原图",
            Self::Overlay => "叠加",
            Self::Mask => "掩膜",
            Self::Wipe => "对比",
            Self::Source => "原片定位",
        }
    }
}
pub(super) struct Review {
    pub(super) monitor: Monitor,
    pub(super) mode: Mode,
    last_tick: Option<Instant>,
    time_input: String,
    time_error: bool,
    inspect: bool,
    zoom: f32,
    offset: Vec2,
    split: f32,
    by_frame: bool,
    requested_frame: Option<u64>,
    show_info: bool,
    drag_window: Option<u64>,
    graphic_return: Option<u64>,
    dispute_key: Option<(u64, u64)>,
    disputes: Vec<(u64, u64, u64)>,
}
impl Default for Review {
    fn default() -> Self {
        Self {
            monitor: Monitor::default(),
            mode: Mode::Overlay,
            last_tick: None,
            time_input: String::new(),
            time_error: false,
            inspect: true,
            zoom: 1.,
            offset: Vec2::ZERO,
            split: 0.48,
            by_frame: false,
            requested_frame: None,
            show_info: true,
            drag_window: None,
            graphic_return: None,
            dispute_key: None,
            disputes: Vec::new(),
        }
    }
}
impl Review {
    pub(super) fn reset(&mut self) {
        self.monitor.reset();
        // Retain the two read lanes until outstanding transfers have completed.
        let monitor = std::mem::take(&mut self.monitor);
        *self = Self {
            monitor,
            ..Self::default()
        };
    }
    pub(super) fn pause(&mut self) {
        self.last_tick = None;
        if let Some(t) = self.monitor.timeline.as_mut() {
            t.playing = false
        }
    }
    pub(super) fn jump(&mut self, ms: u64) -> bool {
        self.pause();
        let Some(t) = self.monitor.timeline.as_mut() else {
            return false;
        };
        if !t.full().contains(&ms) {
            return false;
        }
        t.seek(ms);
        self.set_mode(Mode::Overlay);
        self.time_input.clear();
        self.time_error = false;
        true
    }
    fn keys(&self) -> (Option<Key>, Option<Key>) {
        let Some(t) = self.monitor.timeline.as_ref() else {
            return (None, None);
        };
        if self.mode == Mode::Source && self.by_frame {
            let pos = self
                .requested_frame
                .or_else(|| t.current().map(|f| f.frame_index));
            return (pos.map(|i| Key::Replay(Target::Frame(i))), None);
        }
        self.mode.keys(t)
    }
    fn set_mode(&mut self, mode: Mode) {
        if mode == Mode::Source {
            self.pause();
        }
        self.mode = mode;
        self.requested_frame = None;
    }
    fn read(
        &mut self,
        client: &Client,
        ctx: &Context,
    ) -> (Option<Result<Picture>>, Option<Result<Picture>>) {
        let (a, b) = self.keys();
        let mut request = |k: Option<Key>| k.and_then(|key| self.monitor.picture(key, client, ctx));
        (request(a), request(b))
    }
    pub(super) fn ready(&mut self, client: &Client, ctx: &Context) -> bool {
        let (a, b) = self.read(client, ctx);
        a.is_some_and(|r| r.is_ok()) && (self.mode != Mode::Wipe || b.is_some_and(|r| r.is_ok()))
    }
    fn controls(&mut self, ctx: &Context, shortcuts: bool) {
        let Some(t) = self.monitor.timeline.as_mut() else {
            return;
        };
        let before = t.cursor();
        let now = Instant::now();
        if t.playing
            && let Some(prev) = self.last_tick
        {
            t.advance(now.duration_since(prev).as_secs_f64());
        }
        self.last_tick = Some(now);
        if shortcuts && !ctx.wants_keyboard_input() {
            let key = |k| ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, k));
            if key(Hotkey::ArrowLeft) {
                t.step(false)
            }
            if key(Hotkey::ArrowRight) {
                t.step(true)
            }
            for (shortcut, forward) in [(Hotkey::J, false), (Hotkey::K, true)] {
                if key(shortcut)
                    && let Some(target) = t.adjacent_review(forward)
                {
                    t.seek(target);
                    self.mode = Mode::Overlay;
                }
            }
            if key(Hotkey::Home) {
                t.seek(t.full().start)
            }
            if key(Hotkey::End) {
                t.seek(t.full().end - 1)
            }
            if key(Hotkey::M) {
                t.mark()
            }
            if key(Hotkey::I) {
                t.set_in()
            }
            if key(Hotkey::O) {
                t.set_out()
            }
            if key(Hotkey::Num1) {
                self.mode = Mode::Original
            }
            if key(Hotkey::Num2) {
                self.mode = Mode::Overlay
            }
            if key(Hotkey::Num3) {
                self.mode = Mode::Mask
            }
            if key(Hotkey::Num4) {
                self.mode = Mode::Wipe
            }
            if key(Hotkey::F) {
                t.fit_all()
            }
            if key(Hotkey::Space) {
                if self.mode == Mode::Source {
                    self.mode = Mode::Overlay;
                }
                t.toggle()
            }
        }
        if t.cursor() != before {
            self.requested_frame = None;
        }
        if t.playing {
            ctx.request_repaint_after(Duration::from_millis(16));
        }
    }
    fn frame_info(&mut self, ui: &mut Ui, detail: &Detail, open: &mut Option<String>, allow: bool) {
        let Some(t) = self.monitor.timeline.as_ref() else {
            return;
        };
        if !t.is_still() {
            studio::inspector(ui, detail, t.cursor());
            if let Some(sample) = t.current() {
                for logo in sample.logos.iter().filter(|v| {
                    v.reasons.is_empty()
                        && (v.brand_id.is_none()
                            || detail.config["board_logos"]["match_marks"] == true)
                }) {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            text(
                                logo.brand_id
                                    .as_deref()
                                    .or_else(|| logo.suggested_brand())
                                    .unwrap_or("待确认标志"),
                                13.,
                                GOLD,
                            )
                            .strong(),
                        );
                        if let Some(score) =
                            logo.recognition.as_ref().and_then(|m| m["score"].as_f64())
                            && logo.brand_id.is_some()
                        {
                            ui.label(text(format!("模板相关 {score:.3} · 试算"), 12., AQUA));
                        }
                        if let Some(q) = logo.quality.as_ref().and_then(|q| q["quality"].as_f64()) {
                            ui.label(text(format!("原始质量 {q:.3}"), 12., DIM));
                        }
                        if ui
                            .add_enabled(allow, egui::Button::new("复核").small())
                            .clicked()
                        {
                            *open = Some(logo.id.clone());
                        }
                    });
                }
            }
        }
        if t.graphic_count() > 0 && !t.is_still() {
            let mut target = None;
            frame(ALT, 8, 7).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(
                    text(format!("图形提示  ·  {} 帧", t.graphic_count()), 13., AQUA).strong(),
                );
                ui.horizontal_wrapped(|ui| {
                    for (label, forward) in [("上一图形帧", false), ("下一图形帧", true)]
                    {
                        let ms = t.adjacent_graphic(forward);
                        if ui
                            .add_enabled(ms.is_some(), egui::Button::new(label).small())
                            .clicked()
                        {
                            target = ms;
                        }
                    }
                });
                if let Some(ms) = self.graphic_return
                    && ui
                        .small_button(format!("返回图形帧  ·  {}", timecode(ms)))
                        .clicked()
                {
                    target = self.graphic_return.take();
                }
                if let Some(sample) = t.current() {
                    for (name, id, _) in sample.logos.iter().filter_map(|logo| logo.graphic()) {
                        if let Some(ms) = t.graphic_source(id)
                            && ui
                                .small_button(format!("核对 {name} 文字  ·  {}", timecode(ms)))
                                .on_hover_text(id)
                                .clicked()
                        {
                            self.graphic_return = Some(t.cursor());
                            target = Some(ms);
                        }
                    }
                }
                ui.label(text("紫色标记为原始图形提示，复核前不计时。", 11., DIM));
            });
            if let Some(ms) = target {
                self.jump(ms);
                ui.ctx().request_repaint();
                return;
            }
            ui.add_space(5.);
        }
        let count = t.supplemental_count();
        if count > 0 && !t.is_still() {
            let prev = t.adjacent_supplement(false);
            let next = t.adjacent_supplement(true);
            let mut target = None;
            frame(ALT, 8, 7).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(text(format!("三模型补检  ·  {count} 帧"), 13., GOLD).strong());
                ui.horizontal_wrapped(|ui| {
                    for (label, ms) in [("上一补检帧", prev), ("下一补检帧", next)] {
                        if ui
                            .add_enabled(ms.is_some(), egui::Button::new(label).small())
                            .clicked()
                        {
                            target = ms;
                        }
                    }
                });
                ui.label(text("仅定位原始补检记录，确认结果见核算修订。", 11., DIM));
            });
            if let Some(ms) = target {
                self.jump(ms);
                ui.ctx().request_repaint();
                return;
            }
            ui.add_space(5.);
        } else if count == 0 && detail.job.summary["vote_review"].is_object() {
            ui.label(text("已执行补检，无新增候选", 12., DIM));
        }
        let Some(f) = t.current() else {
            ui.label(text(
                "此处为采样缺口。没有证据帧，不能沿用上一帧结果。",
                13.,
                GOLD,
            ));
            return;
        };
        caption(ui, "采样检视器", &format!("F {:06}", f.frame_index));
        ui.label(text(
            if self.mode == Mode::Source {
                "以下为归档采样，非临时画面"
            } else {
                "画面中可见栏面占比"
            },
            12.,
            DIM,
        ));
        let ratio = 100. * f.area_ratio;
        ui.horizontal(|ui| {
            ui.label(text(format!("{ratio:.2}"), 33., LIME).strong().monospace());
            ui.label(text("%", 15., LIME));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(text(format!("{} px", f.board_pixels), 11., DIM).monospace());
            });
        });
        ui.add(
            egui::ProgressBar::new(f.area_ratio as f32)
                .desired_height(4.)
                .fill(LIME),
        );
        pair(ui, "分辨率", format!("{} × {}", f.width, f.height));
        if !t.is_still() {
            pair(ui, "区间起点", timecode(f.start_ms));
            pair(ui, "区间终点", timecode(f.end_ms));
            if f.end_estimated {
                ui.label(text("尾帧终点为估算", 12., GOLD));
            }
            if f.gap_before_ms > 0 {
                ui.label(text(format!("前方缺口  {} ms", f.gap_before_ms), 12., GOLD));
            }
            if let Some(src) = f.source_ms {
                pair(ui, "源时间戳", timecode(src));
            }
            pair(ui, "镜头", f.cut_id.to_string());
        }
        if let Some(threshold) = detail.config["models"]["board"]["threshold"].as_f64() {
            pair(ui, "栏面阈值", format!("{threshold:.3}"));
        }
        ui.add_space(5.);
        caption(ui, "标志与品牌", "LOGO");
        logo_info(ui, f, open, allow && !t.is_still());
        ui.add_space(5.);
        caption(ui, "留存摘要", "SHA-256");
        for (name, sha) in [
            ("原图", &f.original_sha256),
            ("叠加", &f.overlay_sha256),
            ("掩膜", &f.mask_sha256),
        ] {
            ui.horizontal(|ui| {
                ui.label(text(name, 12., DIM));
                if let Some(hash) = sha {
                    let short = hash.chars().take(12).collect::<String>();
                    ui.label(text(short, 11., AQUA).monospace())
                        .on_hover_text(hash);
                    if ui
                        .small_button("复制")
                        .on_hover_text("复制完整摘要")
                        .clicked()
                    {
                        ui.ctx().copy_text(hash.clone());
                    }
                } else {
                    ui.label(text("未留存", 12., GOLD));
                }
            });
        }
        ui.label(text("加载时复算摘要，缩略图和原片定位仅供查看。", 11., DIM));
    }
}
fn logo_info(ui: &mut Ui, row: &Sample, open: &mut Option<String>, allow: bool) {
    if row.logos.is_empty() {
        let msg = match row.logo_status.as_str() {
            "no_model" => "未配置标志模型，品牌未评估",
            "no_board" => "未检出栏面，本帧未检索",
            _ => "本帧没有标志候选",
        };
        ui.label(text(
            msg,
            12.,
            if row.logo_status == "no_model" {
                GOLD
            } else {
                DIM
            },
        ));
    }
    for logo in &row.logos {
        frame(ALT, 8, 7).show(ui, |ui| {
            ui.set_width(ui.available_width());
            if logo.supplemental() {
                ui.label(text("三模型补检  ·  原始记录", 12., GOLD).strong());
            }
            ui.label(text(logo.brand_id.as_deref().unwrap_or("品牌未确认"), 14., AQUA).strong());
            pair(ui, "检出置信度", format!("{:.1}%", logo.score * 100.));
            pair(ui, "原掩膜覆盖", format!("{:.1}%", logo.coverage * 100.));
            if let Some(ratio) = logo.vote_coverage {
                pair(ui, "补检掩膜覆盖", format!("{:.1}%", ratio * 100.));
            }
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
            } else if let Some(hint) = logo
                .recognition
                .as_ref()
                .and_then(|m| m["best_id"].as_str())
            {
                pair(ui, "近邻候选", hint);
            }
            if let Some(m) = &logo.recognition {
                match m["reason"].as_str() {
                    Some("vote_review") => {
                        ui.label(text(
                            "补检框不自动计时。请对照原图确认品牌和区间。",
                            12.,
                            GOLD,
                        ));
                    }
                    Some("edge_review") => {
                        ui.label(text("切片边缘候选，仅供复核。请对照完整原帧。", 12., GOLD));
                    }
                    Some("uncalibrated") => {
                        ui.label(text("图库尚未校准，近邻结果不自动计时。", 12., GOLD));
                    }
                    _ => {}
                }
            }
            if logo.reasons.iter().any(|reason| reason == "scoreboard") {
                ui.label(text("比分条已排除，不计入品牌曝光。", 12., GOLD));
            } else if !logo.reasons.is_empty() {
                ui.label(text(logo.reasons.join(" · "), 12., GOLD));
            }
            ui.label(text(&logo.id, 10., DIM).monospace());
            if allow && logo.reasons.is_empty() && ui.small_button("复核此项  →").clicked() {
                *open = Some(logo.id.clone());
            }
        });
    }
}
impl Desktop {
    pub(super) fn prepare_review(&mut self, ctx: &Context) {
        let (Some(d), Some(client)) = (&self.work.detail, &self.connection.client) else {
            return;
        };
        if !d.job.done() {
            return;
        }
        let src = Clip {
            job: d.job.id.clone(),
            still: d.job.source_kind == "image",
            frames_sha256: d.job.summary["frames_sha256"].as_str().map(str::to_owned),
            file_sha256: (d.job.source_kind == "file" && self.connection.write())
                .then(|| d.config["source"]["sha256"].as_str().map(str::to_owned))
                .flatten(),
        };
        if self.review.monitor.source().is_some_and(|cur| cur != &src) {
            self.review.reset();
            self.dashboard = overview::Dashboard::default();
        }
        let r = &mut self.review;
        r.monitor.attach(src, client, ctx);
        if self.space != Space::Review {
            r.pause();
            return;
        }
        r.controls(ctx, !self.show_service && self.confirm_abort.is_none());
        let Some(t) = r.monitor.timeline.as_ref() else {
            return;
        };
        if t.is_still() {
            return;
        }
        let acceptance = self
            .work
            .acceptance
            .as_ref()
            .filter(|a| a.job_id == d.job.id && a.revision == d.job.revision);
        let key = acceptance.map(|a| (a.revision, a.seq));
        if r.dispute_key != key {
            r.disputes = acceptance
                .map(|a| transport::dispute_spans(t, &a.disputes))
                .unwrap_or_default();
            r.dispute_key = key;
        }
        let h = ctx.available_rect().height();
        let height = (h * 0.29).clamp(136., 248.);
        egui::TopBottomPanel::bottom("tracks")
            .resizable(true)
            .height_range(123.0..=(h * 0.48).max(123.))
            .default_height(height)
            .frame(frame(PANEL, 12, 7))
            .show(ctx, |ui| r.transport(ui, client));
    }
    pub(super) fn review_ui(&mut self, ctx: &Context) {
        let (Some(d), Some(c)) = (&self.work.detail, &self.connection.client) else {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.label("请先选择已完成的分析。");
            });
            return;
        };
        egui::TopBottomPanel::top("edit-mode")
            .exact_height(46.)
            .frame(frame(PANEL, 14, 0))
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(text("时间轴复核", 15., TYPE).strong());
                    ui.separator();
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let valid = !self.work.stale
                            && !self.working
                            && !self.work.loading
                            && !self.revisions.pending();
                        if ui
                            .add_enabled(valid, action("确认复核  →  品牌总结"))
                            .on_hover_text(
                                "进入当前版本的汇总，未确认候选不会自动计入，不替代合同签认",
                            )
                            .clicked()
                        {
                            self.review.pause();
                            self.dashboard.inspect_brands();
                            self.space = Space::Results;
                        }
                        if self.revisions.pending() {
                            ui.label(text("请先保存修订", 12., GOLD));
                        } else {
                            ui.add(egui::Label::new(text(&d.job.title, 13., DIM)).truncate());
                        }
                    });
                });
            });
        let r = &mut self.review;
        let w = ctx.available_rect().width();
        let inline = w >= 665.;
        let allow = !self.working
            && !self.work.loading
            && !self.work.stale
            && self.work.acceptance.is_some()
            && self.revisions.leave.is_none();
        let mut open = None;
        if r.inspect && inline && r.monitor.timeline.is_some() {
            egui::SidePanel::right("inspect")
                .resizable(true)
                .default_width(320.)
                .width_range(218.0..=(w * 0.42).min(420.))
                .frame(frame(PANEL, 13, 11))
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("inspect_scroll")
                        .show(ui, |ui| r.frame_info(ui, d, &mut open, allow));
                });
        }
        if r.inspect && !inline && r.monitor.timeline.is_some() {
            egui::Window::new("检视器")
                .default_width(245.)
                .vscroll(true)
                .default_open(false)
                .show(ctx, |ui| r.frame_info(ui, d, &mut open, allow));
        }
        egui::CentralPanel::default()
            .frame(frame(Color32::from_rgb(9, 11, 13), 10, 8))
            .show(ctx, |ui| {
                if let Some(err) = r.monitor.error.clone() {
                    ui.label(text(err, 13., GOLD));
                    if ui.button("重新读取帧清单").clicked() {
                        r.monitor.error = None;
                        ctx.request_repaint();
                    }
                } else if r.monitor.timeline.is_none() {
                    ui.spinner();
                    ui.label("正在读取时间轴和留存摘要…");
                } else {
                    r.canvas(ui, c, d);
                }
            });
        if let (Some(id), Some(t), Some(a)) = (open, &r.monitor.timeline, &self.work.acceptance) {
            match self.revisions.locate(&id, t, d, a) {
                Ok(()) => {
                    r.pause();
                    self.space = Space::Revision;
                    self.message = None;
                }
                Err(reason) => self.error(reason),
            }
        }
    }
}
