use super::*;
use egui::{Color32, ScrollArea};
use pitchside_desktop::{
    profile::{Attribution, Profile, attribution, valuation},
    timeline::{Timeline, timecode},
};
use serde_json::Value;
mod delivery;
mod draft;
mod graph;
#[cfg(test)]
pub(super) mod interaction;
mod ranking;
mod sections;

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    #[default]
    Summary,
    Brands,
    Checks,
    Source,
    Analysis,
    Output,
}
#[derive(Default)]
pub(super) struct Dashboard {
    page: Page,
    profile: Option<(usize, Profile)>,
    filter: String,
    issue: usize,
    pending: Option<delivery::Authorization>,
    draft: draft::Panel,
}
#[derive(Default)]
struct Response {
    at: Option<u64>,
    save: Option<Archive>,
    goto: Option<Space>,
    retry: bool,
    refresh: bool,
    release: Option<delivery::Authorization>,
    analysis: Option<draft::Action>,
}
fn recovery(ui: &mut Ui, d: &Detail, write: bool, out: &mut Response) {
    let hint = match d.job.status {
        Status::Cancelled => "任务已取消。如需重新分析，请重新选择素材和参数。",
        Status::Failed if d.job.source_kind == "stream" => {
            "请核对直播授权、网络和工作区可用空间。恢复后新建任务，断流期间的曝光不会补算。"
        }
        Status::Failed => {
            "请确认素材可以读取，检查工作区写入权限和剩余空间。空间不足时可缩短分析时长。"
        }
        _ => return,
    };
    ui.add_space(8.);
    ui.label(text(hint, 13., TYPE));
    if write {
        if ui
            .button("返回素材导入")
            .on_hover_text("核对参数后再提交，不会自动重试。")
            .clicked()
        {
            out.goto = Some(Space::Import);
        }
    } else {
        ui.label(text(
            "当前只能查看。新建任务需要使用有写入权限的令牌重新连接。",
            13.,
            GOLD,
        ));
    }
}

fn ms(row: &Value, key: &str) -> String {
    row[key]
        .as_f64()
        .filter(|x| x.is_finite() && *x >= 0.)
        .map(|x| format!("{:.3} s", x / 1000.))
        .unwrap_or_else(|| "未记录".into())
}
fn count(v: &Value) -> String {
    v.as_u64()
        .map(|v| v.to_string())
        .unwrap_or_else(|| "—".into())
}
fn rows(v: &Value) -> &[Value] {
    v.as_array().map(|v| v.as_slice()).unwrap_or(&[])
}
pub(super) fn pair(ui: &mut Ui, label: &str, value: impl Into<String>) {
    ui.horizontal_wrapped(|ui| {
        ui.label(text(label, 12., DIM));
        ui.label(text(value, 13., TYPE));
    });
}
fn keyval(ui: &mut Ui, key: &str, label: &str, tint: Color32) {
    ui.horizontal(|ui| {
        ui.label(text(key, 12., DIM));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(text(label, 13., tint).strong());
        });
    });
}
fn band(ui: &mut Ui, title: &str, number: &str, note: &str, color: Color32) {
    frame(PANEL, 12, 10).corner_radius(2).show(ui, |ui| {
        ui.set_min_width(ui.available_width().max(50.));
        ui.spacing_mut().item_spacing.y = 5.;
        ui.label(text(title, 12., DIM));
        let size = if ui.available_width() > 174. {
            24.
        } else {
            19.
        };
        ui.add(egui::Label::new(text(number, size, color).strong()).truncate())
            .on_hover_text(number);
        ui.add(egui::Label::new(text(note, 11., DIM)).truncate())
            .on_hover_text(note);
    });
}
fn totals(ui: &mut Ui, d: &Detail) {
    let s = &d.job.summary;
    if d.job.source_kind == "image" {
        ui.label(text("单帧定位  /  不计时，不计价。", 14., GOLD));
        return;
    }
    let report = d.report.as_ref().unwrap_or(&Value::Null);
    let (duration, desc, c) = match attribution(s, report) {
        Attribution::Search => (ms(report, "known_ms"), "同屏重叠只计一次", AQUA),
        Attribution::Manual => (ms(report, "known_ms"), "含人工归属，未查图库", GOLD),
        Attribution::NoLogo => ("未评估".into(), "标志定位未启用", GOLD),
        Attribution::NoGallery => ("未检索".into(), "品牌图库未启用", GOLD),
        Attribution::Unspecified => ("待核查".into(), "检索方式未记录", GOLD),
    };
    let media = &s["media"];
    let portion = match (s["board_visible_ms"].as_u64(), s["observed_ms"].as_u64()) {
        (Some(b), Some(o)) if b <= o && o > 0 => {
            format!("占观察时长 {:.2} %", 100. * b as f64 / o as f64)
        }
        _ => "观察时长未核实".into(),
    };
    let images = count(&media["sampled_frames"]);
    let note = if let Some(fps) = media["sample_fps"].as_f64() {
        format!("{images} 个采样点   /   {fps:.2} fps")
    } else {
        format!("{images} 个采样点")
    };
    let frames = match (
        media["decoded_frames"].as_u64(),
        media["declared_frames"].as_u64(),
    ) {
        (Some(n), Some(m)) => format!("{n} / {m}"),
        (Some(n), None) => format!("{n}"),
        _ => "未记录".into(),
    };
    let metrics = [
        ("栏面可见估计", ms(s, "board_visible_ms"), portion, LIME),
        ("已观察时长", ms(s, "observed_ms"), note, TYPE),
        ("品牌有效覆盖", duration, desc.to_owned(), c),
        (
            "解码帧数",
            frames,
            if media["declared_frames"].is_number() {
                "已解码 / 文件声明"
            } else {
                "来源未提供总帧数"
            }
            .into(),
            if media["declared_mismatch"] == true {
                GOLD
            } else {
                TYPE
            },
        ),
    ];
    let n = if ui.available_width() >= 671. { 4 } else { 2 };
    for row in metrics.chunks(n) {
        ui.columns(n, |cols| {
            for (col, (k, v, n, c)) in cols.iter_mut().zip(row) {
                band(col, k, v, n, *c);
            }
        });
    }
}
fn findings(ui: &mut Ui, d: &Detail, a: &Acceptance, out: &mut Response) {
    let s = &d.job.summary;
    frame(PANEL, 14, 12).corner_radius(2).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        caption(ui, "核验状态", &format!("E{:02}", a.seq));
        let (state, color) = contracts::status(&a.state);
        keyval(ui, "双方签认", state, color);
        let (met, k) = contracts::outcome(a);
        keyval(ui, "合同门槛", met, k);
        for (item, name, pass, fail) in [
            ("evidence_complete", "采样证据", "全部留存", "存在缺图"),
            ("coverage_complete", "播出覆盖", "完整", "不完整"),
            ("calibrated", "全流程校准", "已校准", "尚未校准"),
        ] {
            let (v, color) = match s[item].as_bool() {
                Some(true) => (pass, AQUA),
                Some(false) => (fail, GOLD),
                None => ("未记录", DIM),
            };
            keyval(ui, name, v, color);
        }
        ui.separator();
        keyval(ui, "观察缺口", &ms(s, "gap_ms"), TYPE);
        keyval(
            ui,
            "尾端估时",
            &format!("{} 帧", count(&s["estimated_end_frames"])),
            TYPE,
        );
        if ui
            .add_sized(
                vec2(ui.available_width(), 30.),
                egui::Button::new("查看合同与双方意见"),
            )
            .clicked()
        {
            out.goto = Some(Space::Contract);
        }
    });
}
fn limitations(ui: &mut Ui, d: &Detail) {
    let notes = rows(&d.job.summary["limitations"]);
    if notes.is_empty() {
        return;
    }
    frame(PANEL, 14, 11).corner_radius(2).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        caption(ui, "结论适用范围", &format!("{:02}  LIMITS", notes.len()));
        for (i, v) in notes.iter().enumerate() {
            if let Some(line) = v.as_str() {
                ui.horizontal_top(|ui| {
                    ui.label(text(format!("{:02}", i + 1), 12., GOLD).monospace());
                    ui.label(text(line, 13., TYPE));
                });
            }
        }
    });
}

impl Dashboard {
    fn chart(&mut self, ui: &mut Ui, d: &Detail, review: &review::Review, out: &mut Response) {
        frame(PANEL, 14, 12).corner_radius(2).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            if let Some(err) = &review.monitor.error {
                ui.label(text(err, 13., GOLD));
                out.retry = ui.button("重新读取采样").clicked();
                return;
            }
            let Some(t) = &review.monitor.timeline else {
                ui.spinner();
                ui.label("读取原始采样和证据索引…");
                return;
            };
            if t.is_still() {
                let f = &t.frames()[0];
                pair(ui, "栏面面积", format!("{:.3} %", f.area_ratio * 100.));
                pair(ui, "原始像素", format!("{} × {}", f.width, f.height));
                pair(ui, "标志候选", f.logos.len().to_string());
                return;
            }
            let n = (ui.available_width() / 5.).round().clamp(40., 300.) as usize;
            if self.profile.as_ref().is_none_or(|(width, _)| *width != n) {
                self.profile = Profile::new(t, n).map(|p| (n, p));
            }
            let Some((_, p)) = &self.profile else {
                return;
            };
            if !p.agrees(&d.job.summary) {
                ui.label(text("采样区间与报告时长不一致，须重新核对。", 13., GOLD));
            }
            out.at = graph::plot(ui, t, p);
            out.at = graph::locations(ui, t, p).or(out.at);
        });
    }
    #[cfg(debug_assertions)]
    pub(super) fn inspect(&mut self, delivery: bool) {
        self.page = if delivery { Page::Output } else { Page::Checks };
    }
    pub(super) fn inspect_brands(&mut self) {
        self.page = Page::Brands;
    }
    fn nav(&mut self, ui: &mut Ui, d: &Detail, out: &mut Response) {
        ui.horizontal_wrapped(|ui| {
            ui.label(text(&d.job.match_name, 22., TYPE).strong());
            ui.label(
                text(
                    format!("{}   /   R{:02}", d.job.source_label(), d.job.revision),
                    13.,
                    AQUA,
                )
                .monospace(),
            );
            if ui.small_button("刷新").clicked() {
                out.refresh = true;
            }
            if ui.available_width() > 224. {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.add(action("  核验包  ")).clicked() {
                        self.page = Page::Output;
                    }
                    if ui.button("复核画面").clicked() {
                        out.goto = Some(Space::Review);
                    }
                });
            }
        });
        ui.add(egui::Label::new(text(&d.job.title, 13., DIM)).truncate())
            .on_hover_text(&d.job.id);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = if ui.available_width() >= 590. {
                19.
            } else {
                11.
            };
            for (item, label) in [
                (Page::Summary, "播出总览"),
                (Page::Brands, "品牌价值"),
                (Page::Checks, "检查点"),
                (Page::Source, "来源与审计"),
                (Page::Analysis, "AI 总结与改写"),
                (Page::Output, "报告交付"),
            ] {
                if nav(ui, label, self.page == item) {
                    self.page = item;
                }
            }
        });
        ui.add_space(4.);
        ui.separator();
    }
}

impl Desktop {
    pub(super) fn overview_ui(&mut self, ctx: &Context) {
        egui::CentralPanel::default()
            .frame(frame(Color32::from_rgb(16, 18, 20), 16, 13))
            .show(ctx, |ui| {
                let mut answer = Response::default();
                if self.work.stale {
                    ui.label(text("未能刷新，所示内容为先前读取的版本。", 13., GOLD));
                }
                let Some(d) = &self.work.detail else {
                    if self.work.loading {
                        ui.spinner();
                        ui.label("正在读取任务…");
                    } else if ui.button("重新读取任务").clicked() {
                        self.open(ctx, &self.work.selected.clone());
                    }
                    return;
                };
                let job = &d.job;
                let id = job.id.clone();
                let mut keep = false;
                if job.done() {
                    self.dashboard.nav(ui, d, &mut answer);
                    let Some(a) = &self.work.acceptance else {
                        ui.label(text("缺少签认状态，请刷新。", 13., GOLD));
                        return;
                    };
                    let page = self.dashboard.page;
                    let allowed = !self.work.stale && !self.work.loading && !self.working;
                    ScrollArea::vertical()
                        .id_salt(("results", &id, page as u8))
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            match page {
                                Page::Summary => {
                                    totals(ui, d);
                                    ui.add_space(4.);
                                    let w = ui.available_width();
                                    if w >= 876. {
                                        ui.horizontal_top(|ui| {
                                            let side = (w * 0.25).clamp(236., 312.);
                                            let main = w - side - ui.spacing().item_spacing.x;
                                            ui.allocate_ui_with_layout(
                                                vec2(main, 0.),
                                                Layout::top_down(Align::Min),
                                                |ui| {
                                                    ui.set_max_width(main);
                                                    self.dashboard.chart(
                                                        ui,
                                                        d,
                                                        &self.review,
                                                        &mut answer,
                                                    );
                                                },
                                            );
                                            ui.vertical(|ui| {
                                                ui.set_width(side);
                                                findings(ui, d, a, &mut answer);
                                            });
                                        });
                                    } else {
                                        self.dashboard.chart(ui, d, &self.review, &mut answer);
                                        findings(ui, d, a, &mut answer);
                                    }
                                    ui.add_space(3.);
                                    if job.source_kind != "image" {
                                        ranking::show(
                                            ui,
                                            d,
                                            self.review.monitor.timeline.as_ref(),
                                            &mut answer,
                                        );
                                    }
                                    limitations(ui, d);
                                }
                                Page::Brands => {
                                    let available=d.report.as_ref().and_then(|r|r["brands"].as_array()).is_some_and(|b|!b.is_empty());
                                    if !available {
                                        frame(PANEL,18,16).corner_radius(9).show(ui,|ui|{
                                            ui.set_min_width(ui.available_width());
                                            ui.label(text("还没有可导出的品牌价值",19.,TYPE).strong());
                                            ui.label(text("先在时间轴核对品牌归属并保存修订。低于时长或质量门槛的片段不会计入。",13.,DIM));
                                            if ui.add(action("返回画面复核")).clicked(){answer.goto=Some(Space::Review);}
                                        });
                                    }
                                    ui.horizontal_wrapped(|ui| {
                                        if ui.add_enabled(available && allowed && !self.download.busy,action("导出品牌估值表")).clicked() {
                                            answer.analysis =
                                                Some(draft::Action::Table(studio::table(d)));
                                        }
                                        if ui.button("撰写 AI 总结").clicked() {
                                            self.dashboard.page = Page::Analysis;
                                        }
                                        if ui.button("导出完整核验包").clicked() {
                                            self.dashboard.page = Page::Output;
                                        }
                                    });
                                    sections::brands(ui, d, &mut self.dashboard.filter, &mut answer)
                                }
                                Page::Checks => sections::checks(
                                    ui,
                                    &self.review,
                                    &mut self.dashboard.issue,
                                    &mut answer,
                                ),
                                Page::Source => sections::provenance(ui, d),
                                Page::Analysis => {
                                    answer.analysis = self.dashboard.draft.show(
                                        ui,
                                        d,
                                        a,
                                        self.connection
                                            .catalog
                                            .as_ref()
                                            .is_some_and(|c| c.role == Role::Admin),
                                        allowed && !self.show_service && !self.download.busy,
                                    );
                                }
                                Page::Output => sections::output(
                                    ui,
                                    d,
                                    a,
                                    &mut self.download,
                                    allowed,
                                    &mut answer,
                                ),
                            }
                            answer.release = self.dashboard.approval(
                                ui,
                                d,
                                a,
                                self.connection.catalog.as_ref(),
                                allowed && !self.download.busy && !self.show_service,
                            );
                        });
                } else {
                    if job.status.active() {
                        self.preview.show(ui, job,self.connection.client.as_ref());
                    }
                    ui.label(text(&job.match_name, 23., TYPE).strong());
                    ui.label(text(&job.title, 14., DIM));

                    answer.refresh = ui.button("刷新状态").clicked();

                    ui.add_space(2.);
                    ui.label(text(
                        job.status.label(),
                        20.,
                        if job.status.active() { LIME } else { GOLD },
                    ));
                    if let Some(err) = &job.error {
                        ui.label(text(err, 14., GOLD));
                    }
                    recovery(ui, d, self.connection.write(), &mut answer);
                    if job.status.active() {
                        if let Some(p) = job.progress_ratio {
                            ui.add(
                                egui::ProgressBar::new(p.clamp(0., 1.))
                                    .fill(LIME)
                                    .show_percentage(),
                            );
                        } else {
                            ui.spinner();
                        }
                        pair(
                            ui,
                            "已处理",
                            format!(
                                "{} 采样    /    {}",
                                job.processed_frames,
                                timecode(job.processed_ms)
                            ),
                        );
                        ui.add_enabled_ui(
                            !self.working && self.connection.write() && !self.work.stale,
                            |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    if job.source_kind == "stream"
                                        && job.status == Status::Running
                                        && ui
                                            .add_enabled(
                                                job.processed_frames > 0,
                                                action("结束并保留"),
                                            )
                                            .clicked()
                                    {
                                        keep = true;
                                    }
                                    if ui.button("取消任务").clicked() {
                                        self.confirm_abort = Some(id.clone())
                                    }
                                });
                            },
                        );
                    }
                }
                if answer.retry {
                    self.review.monitor.error = None;
                    ctx.request_repaint();
                }
                if let Some(page) = answer.goto {
                    self.space = page;
                }
                if let Some(ms) = answer.at {
                    if self.review.jump(ms) {
                        self.space = Space::Review;
                    } else {
                        self.error("未能匹配当前采样时间，请核对来源或等待帧清单载入。");
                    }
                }
                if let Some(request) = answer.release {
                    self.export(ctx, request);
                }
                if let Some(request) = answer.analysis {
                    self.request_analysis(ctx, request);
                }
                if answer.refresh {
                    self.open(ctx, &id);
                }
                if keep {
                    self.interrupt(ctx, id.clone(), true);
                }
                if let Some(archive) = answer.save {
                    self.save(ctx, id, archive);
                }
            });
    }
}
