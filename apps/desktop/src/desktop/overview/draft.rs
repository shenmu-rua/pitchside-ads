//! One preview per loaded snapshot. Refreshing the workspace discards the preview.
use super::*;
use pitchside_desktop::analysis::{Mode, Report};

pub(super) enum Action {
    Settings,
    Preview,
    Generate(String),
    Save(String),
    Table(String),
    Revise,
}

#[derive(Default)]
pub(super) struct Panel {
    report: Option<Box<Report>>,
    loading: bool,
    error: Option<String>,
    editor: String,
    edit: String,
    context: Option<(String, String)>,
    history: Vec<String>,
}

impl Dashboard {
    pub(in crate::desktop) fn reset_analysis(&mut self) {
        self.draft = Panel::default();
    }
    pub(in crate::desktop) fn receive_analysis(&mut self, result: Result<Box<Report>>) {
        self.draft.loading = false;
        match result {
            Ok(report) => {
                self.draft.error = None;
                if self.draft.context.is_none() || report.mode == Mode::Llm {
                    if !self.draft.editor.is_empty() && self.draft.editor != report.text {
                        self.draft.history.push(self.draft.editor.clone());
                    }
                    self.draft.editor = report.text.clone();
                    self.draft.context = None;
                    self.draft.edit.clear();
                }
                self.draft.report = Some(report);
            }
            Err(message) => {
                self.draft.error = Some(message);
            }
        }
    }
}

impl Panel {
    pub(super) fn show(
        &mut self,
        ui: &mut Ui,
        d: &Detail,
        a: &Acceptance,
        admin: bool,
        active: bool,
    ) -> Option<Action> {
        let mut next = None;
        ui.add_space(6.);
        ui.label(text("场边广告分析报告", 19., TYPE).strong());
        if d.job.source_kind == "image" {
            ui.label(text(
                "单图仅用于定位。请选择已完成的录像或直播任务。",
                13.,
                GOLD,
            ));
            return None;
        }
        if !admin {
            ui.label(text("请使用本机管理员身份预览和生成报告。", 13., GOLD));
            return None;
        }
        if a.job_id != d.job.id
            || a.revision != d.job.revision
            || self
                .report
                .as_ref()
                .is_some_and(|r| r.revision != a.revision || r.seq != a.seq)
        {
            ui.label(text("报告版本已变化，请刷新任务。", 13., GOLD));
            return None;
        }
        ui.label(text(format!("修订 R{:02}   /   签认事件 E{:02}    ·    草稿仅供复核，刷新或切换任务前请先另存。",a.revision,a.seq),12.,DIM));
        if let Some(message) = &self.error {
            ui.label(text(message, 13., GOLD));
        }
        if self.loading {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(if self.report.is_some() {
                    "正在等待模型返回分析…"
                } else {
                    "正在读取本机报告…"
                });
            });
        }
        let enabled = active && !self.loading;
        if ui
            .add_enabled(enabled, egui::Button::new("报告模型设置"))
            .clicked()
        {
            next = Some(Action::Settings);
        }
        let Some(r) = &self.report else {
            ui.add_space(10.);
            frame(PANEL, 16, 16).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(text("先核对本机数据", 16., TYPE).strong());
                ui.label(text(
                    "预览观察时长、栏面可见时长和品牌识别情况。预览不会访问外部服务。",
                    13.,
                    DIM,
                ));
                if ui.add_enabled(enabled, action("预览本机摘要")).clicked() {
                    next = Some(Action::Preview);
                }
            });
            return next;
        };
        ui.add_space(6.);
        let mut doc = r.document(&d.job.id);
        if r.text != self.editor {
            doc = format!(
                "用户编辑草稿 · 仅供复核   R{:02}\n\n{}",
                d.job.revision, self.editor
            );
        }
        frame(PANEL, 14, 12).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                let (label, tint) = if r.mode == Mode::Llm {
                    ("AI 分析草稿 · 未核验", GOLD)
                } else {
                    ("本机摘要", AQUA)
                };
                ui.label(text(label, 16., tint).strong());
                if ui
                    .add_enabled(enabled, egui::Button::new("复制全文"))
                    .clicked()
                {
                    ui.ctx().copy_text(doc.clone());
                }
                if cfg!(windows)
                    && ui
                        .add_enabled(enabled, egui::Button::new("另存为 TXT"))
                        .clicked()
                {
                    next = Some(Action::Save(doc.clone()));
                }
            });
            ui.separator();
            ui.add_enabled(
                enabled,
                egui::TextEdit::multiline(&mut self.editor)
                    .desired_width(f32::INFINITY)
                    .desired_rows(7)
                    .char_limit(4096),
            );
            if !self.history.is_empty()
                && ui
                    .add_enabled(enabled, egui::Button::new("恢复上一版"))
                    .clicked()
            {
                self.editor = self.history.pop().unwrap_or_default();
            }
            ui.label(text("修改要求", 13., TYPE).strong());
            ui.horizontal(|ui| {
                ui.add_enabled(
                    enabled,
                    egui::TextEdit::singleline(&mut self.edit)
                        .hint_text("例如，精简成两段，突出待复核内容")
                        .char_limit(600)
                        .desired_width((ui.available_width() - 148.).max(80.)),
                );
                if ui
                    .add_enabled(
                        enabled
                            && r.ready
                            && !self.edit.trim().is_empty()
                            && !self.editor.is_empty(),
                        egui::Button::new("预览改写请求"),
                    )
                    .clicked()
                {
                    next = Some(Action::Revise);
                }
            });
            if self.editor != r.text {
                ui.label(text("正在编辑本地草稿，修改不会改变核算结果。", 12., AQUA));
            }
            if attribution(&d.job.summary, d.report.as_ref().unwrap_or(&Value::Null))
                != Attribution::Search
            {
                ui.label(text(
                    "未完成品牌自动检索。零记录不能证明没有广告露出。",
                    12.,
                    GOLD,
                ));
            }
        });
        match r.reason.as_str() {
            "disabled" => {
                ui.label(text("模型服务未启用，仍可使用本机摘要。", 13., DIM));
            }
            "unavailable" => {
                ui.label(text("模型配置不可用，请核对本机 API 服务配置。", 13., GOLD));
            }
            "invalid" | "error" => {
                ui.label(text(
                    "模型未返回可用的分析，本次保留本机摘要。重新发送需要再次确认。",
                    13.,
                    GOLD,
                ));
            }
            _ => {}
        }
        let matched = self
            .context
            .as_ref()
            .map_or(self.edit.trim().is_empty(), |(edit, previous)| {
                edit == &self.edit && previous == &self.editor
            });
        if let Some(token) = r.approval()
            && matched
        {
            ui.add_space(6.);
            frame(ALT, 14, 12).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(
                    text(
                        if self.context.is_some() {
                            "发送五项汇总、上方草稿全文和修改要求"
                        } else {
                            "仅发送以下五项汇总数据"
                        },
                        14.,
                        TYPE,
                    )
                    .strong(),
                );
                pair(
                    ui,
                    "接收服务",
                    r.provider_host.as_deref().unwrap_or_default(),
                );
                pair(ui, "模型", r.model.as_deref().unwrap_or_default());
                let f = &r.facts;
                ui.horizontal_wrapped(|ui| {
                    for (name, value) in [
                        ("观察", f.observed_ms),
                        ("栏面可见", f.board_visible_ms),
                        ("已识别", f.known_ms),
                        ("未识别", f.unknown_ms),
                    ] {
                        pair(ui, name, format!("{value} ms"));
                    }
                    pair(ui, "品牌数", f.brand_count.to_string());
                });
                ui.label(text(
                    "不会附加录像或图片。编辑时请先移除隐私和密钥，服务商可能收费。",
                    12.,
                    DIM,
                ));
                if ui
                    .add_enabled(
                        enabled,
                        action(if self.context.is_some() {
                            "确认发送并改写"
                        } else {
                            "同意本次发送并生成分析"
                        }),
                    )
                    .clicked()
                {
                    next = Some(Action::Generate(token.to_owned()));
                }
            });
        }
        if ui
            .add_enabled(enabled, egui::Button::new("重新预览本机摘要"))
            .clicked()
        {
            next = Some(Action::Preview);
        }
        next
    }
}

impl Desktop {
    pub(super) fn request_analysis(&mut self, ctx: &Context, action: Action) {
        let (Some(client), Some(a)) = (
            self.connection.client.clone(),
            self.work.acceptance.as_ref(),
        ) else {
            return;
        };
        let ticket = self.work.ticket;
        let token = match action {
            Action::Settings => {
                self.open_settings(ctx);
                return;
            }
            Action::Table(doc) => {
                self.download.busy = true;
                self.download.draft = true;
                self.worker(ctx, move || {
                    Event::DraftSaved(ticket, source::save_table(&doc))
                });
                return;
            }
            Action::Save(doc) => {
                self.download.busy = true;
                self.download.draft = true;
                self.worker(ctx, move || {
                    Event::DraftSaved(ticket, source::save_draft(&doc))
                });
                return;
            }
            Action::Generate(value) => Some(value),
            Action::Preview => {
                self.dashboard.draft.context = None;
                None
            }
            Action::Revise => {
                self.dashboard.draft.context = Some((
                    self.dashboard.draft.edit.clone(),
                    self.dashboard.draft.editor.clone(),
                ));
                None
            }
        };
        let (id, revision, seq) = (a.job_id.clone(), a.revision, a.seq);
        let (edit, previous) = self.dashboard.draft.context.clone().unwrap_or_default();
        self.dashboard.draft.loading = true;
        self.dashboard.draft.error = None;
        self.worker(ctx, move || {
            Event::Analysis(
                ticket,
                client
                    .analysis_edit(&id, revision, seq, token.as_deref(), &edit, &previous)
                    .map(Box::new),
            )
        });
    }
}
