use super::*;
use egui::{Color32, ScrollArea};
use pitchside_desktop::timeline::timecode;

impl Desktop {
    pub(super) fn library_ui(&mut self, ui: &mut Ui) {
        let m = &self.library;
        let mut request = None;
        let mut select = None;
        ui.horizontal(|ui| {
            ui.label(text("项目素材", 15., TYPE).strong());
            ui.label(text(format!("{:02}", m.total), 13., LIME).monospace());
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add_enabled(!m.busy, egui::Button::new("刷新").small())
                    .on_hover_text("F5")
                    .clicked()
                {
                    request = Some(m.offset)
                }
            });
        });
        ui.add(
            egui::TextEdit::singleline(&mut self.library.filter)
                .hint_text("筛选本页比赛或任务")
                .desired_width(f32::INFINITY),
        );
        let m = &self.library;
        let query = m.filter.trim().to_lowercase();
        let active = m.jobs.iter().filter(|j| j.status.active()).count();
        if active > 0 {
            ui.label(text(
                format!("本页   {active}   项正在分析或排队"),
                11.,
                AQUA,
            ));
        }
        ui.separator();
        let h = (ui.available_height() - 40.).max(80.);
        ScrollArea::vertical()
            .id_salt("jobs")
            .max_height(h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if m.jobs.is_empty() {
                    if self.connection.connecting || m.busy {
                        ui.spinner();
                    } else {
                        ui.label(text(
                            if self.connection.write() {
                                "暂无分析任务。在「素材导入」中选择录像或授权直播，开始首次分析。"
                            } else if self.connection.catalog.is_some() {
                                "暂无分析任务。当前只能查看，请在有任务后刷新列表。"
                            } else {
                                "请启动本机服务，在连接窗口核对地址和令牌。"
                            },
                            12.,
                            DIM,
                        ));
                    }
                }
                let mut seen = false;
                for job in &m.jobs {
                    if !query.is_empty()
                        && !format!(
                            "{} {} {} {}",
                            job.title, job.match_name, job.match_id, job.id
                        )
                        .to_lowercase()
                        .contains(&query)
                    {
                        continue;
                    }
                    seen = true;
                    let selected = job.id == self.work.selected;
                    let fill = if selected {
                        Color32::from_rgb(46, 53, 37)
                    } else {
                        ALT
                    };
                    let tint = match job.status {
                        Status::Finished => AQUA,
                        Status::Queued | Status::Running => LIME,
                        Status::Cancelled => DIM,
                        Status::Failed => GOLD,
                    };
                    let card = frame(fill, 10, 9)
                        .corner_radius(3)
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.spacing_mut().item_spacing.y = 4.;
                            ui.horizontal(|ui| {
                                ui.label(text(job.source_label(), 11., DIM));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(text(job.status.label(), 11., tint));
                                });
                            });
                            ui.add(
                                egui::Label::new(text(&job.match_name, 14., TYPE).strong())
                                    .truncate(),
                            )
                            .on_hover_text(&job.match_name);
                            ui.add(egui::Label::new(text(&job.title, 11., DIM)).truncate())
                                .on_hover_text(&job.title);
                            if job.status.active() {
                                if let Some(p) = job.progress_ratio {
                                    ui.add(egui::ProgressBar::new(p).desired_height(4.).fill(LIME));
                                } else {
                                    ui.label(text(
                                        format!("已采样 {} 帧", job.processed_frames),
                                        11.,
                                        AQUA,
                                    ));
                                }
                            } else {
                                let duration = if job.source_kind == "image" {
                                    "STILL".into()
                                } else {
                                    timecode(
                                        job.summary["observed_ms"]
                                            .as_u64()
                                            .unwrap_or(job.processed_ms),
                                    )
                                };
                                ui.label(
                                    text(
                                        format!("{duration}     R{:02}", job.revision),
                                        11.,
                                        if selected { LIME } else { DIM },
                                    )
                                    .monospace(),
                                );
                            }
                        })
                        .response;
                    if selected {
                        ui.painter().rect_filled(
                            egui::Rect::from_min_size(card.rect.min, vec2(3., card.rect.height())),
                            0.,
                            LIME,
                        );
                    }
                    let r = ui.interact(
                        card.rect,
                        ui.make_persistent_id(("job", &job.id)),
                        egui::Sense::click(),
                    );
                    if r.hovered() {
                        ui.painter().rect_stroke(
                            card.rect,
                            3.,
                            egui::Stroke::new(1_f32, AQUA),
                            egui::StrokeKind::Inside,
                        );
                    }
                    if r.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                        select = Some(job.id.clone());
                    }
                }
                if !seen && !m.jobs.is_empty() {
                    ui.label(text("本页没有匹配项。", 12., DIM));
                }
            });
        if m.total > PAGE {
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(m.offset > 0 && !m.busy, egui::Button::new("上页"))
                    .clicked()
                {
                    request = Some(m.offset.saturating_sub(PAGE));
                }
                ui.label(text(
                    format!("{} / {}", m.offset / PAGE + 1, m.total.div_ceil(PAGE)),
                    12.,
                    DIM,
                ));
                if ui
                    .add_enabled(
                        m.offset + PAGE < m.total && !m.busy,
                        egui::Button::new("下页"),
                    )
                    .clicked()
                {
                    request = Some(m.offset + PAGE);
                }
            });
        }
        if let Some(offset) = request {
            self.refresh(ui.ctx(), offset);
        }
        if let Some(id) = select {
            self.select(ui.ctx(), id);
        }
    }
}
