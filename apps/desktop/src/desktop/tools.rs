use super::*;
use crate::desktop::contracts::badge;
use crate::desktop::overview::pair;
use egui::{ScrollArea, TextEdit};
use pitchside_desktop::lookup::{Answer, Lookup, Matches, Query};

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum Tab {
    #[default]
    Inquiry,
    Trace,
}

pub(super) enum Action {
    Settings,
    Inquire(String),
    Trace(Query),
}

#[derive(Default)]
pub(super) struct Tools {
    tab: Tab,
    question: String,
    query: Query,
    answer: Option<Answer>,
    matches: Option<Matches>,
    busy: bool,
    error: Option<String>,
}

impl Tools {
    pub(super) fn clear(&mut self) {
        self.answer = None;
        self.matches = None;
        self.error = None;
        self.busy = false;
    }

    pub(super) fn set_busy(&mut self, value: bool) {
        self.busy = value;
    }

    pub(super) fn received_inquiry(&mut self, result: Result<Answer>) {
        self.busy = false;
        match result {
            Ok(answer) => {
                self.error = None;
                self.answer = Some(answer);
            }
            Err(error) => self.error = Some(error),
        }
    }

    pub(super) fn received_trace(&mut self, result: Result<Matches>) {
        self.busy = false;
        match result {
            Ok(matches) => {
                self.error = None;
                self.matches = Some(matches);
            }
            Err(error) => self.error = Some(error),
        }
    }

    pub(super) fn ui(
        &mut self,
        ctx: &egui::Context,
        acceptance: Option<&Acceptance>,
        detail: Option<&Detail>,
    ) -> Option<Action> {
        let mut response = None;
        egui::CentralPanel::default()
            .frame(frame(BASE, 20, 16))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(text("工作台工具", 24., TYPE).strong());
                    ui.label(text("本机服务", 12., AQUA));
                    if self.busy {
                        ui.spinner();
                    }
                });
                ui.add_space(4.);
                ui.label(text(
                    "核对当前报告、追溯验收材料，或为分析报告设置模型服务。",
                    12.,
                    DIM,
                ));
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(&mut self.tab, Tab::Inquiry, "报告问答");
                    ui.selectable_value(&mut self.tab, Tab::Trace, "验收追溯");
                    if ui.button("报告模型设置").clicked() {
                        response = Some(Action::Settings);
                    }
                });
                ui.add_space(10.);
                match self.tab {
                    Tab::Inquiry => self.inquiry_ui(ui, acceptance, detail, &mut response),
                    Tab::Trace => self.trace_ui(ui, &mut response),
                }
            });
        response
    }

    fn inquiry_ui(
        &mut self,
        ui: &mut Ui,
        acceptance: Option<&Acceptance>,
        detail: Option<&Detail>,
        response: &mut Option<Action>,
    ) {
        let Some(a) = acceptance else {
            ui.label(text(
                "完成一份录像分析后，这里会显示绑定当前报告的问答入口。",
                14.,
                DIM,
            ));
            return;
        };
        let Some(d) = detail else {
            ui.label(text("当前报告尚未加载。", 14., GOLD));
            return;
        };
        ui.horizontal_wrapped(|ui| {
            badge(ui, "任务", &a.job_id[..8.min(a.job_id.len())], AQUA);
            badge(ui, "修订", &format!("R{:02}", a.revision), TYPE);
            badge(ui, "证据序号", &format!("E{:02}", a.seq), TYPE);
            badge(
                ui,
                "来源",
                if d.job.source_kind == "image" {
                    "单帧"
                } else {
                    "视频 / 流"
                },
                LIME,
            );
        });
        ui.add_space(12.);
        ui.label(text("问题", 12., DIM));
        ui.add(
            TextEdit::singleline(&mut self.question)
                .hint_text("例如：本版报告的有效品牌覆盖如何计算？")
                .desired_width(f32::INFINITY)
                .char_limit(120),
        );
        ui.horizontal(|ui| {
            let enabled = !self.busy && !self.question.trim().is_empty();
            if ui.add_enabled(enabled, action("提交问题")).clicked() {
                *response = Some(Action::Inquire(self.question.trim().to_owned()));
            }
            ui.label(text("回答只引用当前修订的可追溯字段。", 11., DIM));
        });
        if let Some(error) = &self.error {
            ui.label(text(error, 12., GOLD));
        }
        if let Some(answer) = &self.answer {
            ui.add_space(10.);
            frame(PANEL, 12, 12).show(ui, |ui| {
                caption(ui, "回答", &answer.intent.to_uppercase());
                ui.label(text(&answer.answer, 14., TYPE));
                if !answer.sources.is_empty() {
                    ui.add_space(8.);
                    caption(ui, "出处", "EVIDENCE");
                    for source in &answer.sources {
                        ui.label(text(
                            format!("{}  ·  {}", source.field, source.excerpt),
                            12.,
                            AQUA,
                        ));
                    }
                }
                for limit in &answer.limitations {
                    ui.label(text(format!("限制  ·  {limit}"), 11., GOLD));
                }
            });
        }
    }

    fn trace_ui(&mut self, ui: &mut Ui, response: &mut Option<Action>) {
        ui.label(text(
            "按公共标识查询发布、签认和当前有效性。查询只读，不会改变任何报告。",
            13.,
            DIM,
        ));
        ui.horizontal(|ui| {
            ui.label(text("标识类型", 12., DIM));
            for kind in Lookup::ALL {
                ui.selectable_value(&mut self.query.by, kind, kind.label());
            }
        });
        ui.add(
            TextEdit::singleline(&mut self.query.value)
                .hint_text("合同编号、播出编号、任务编号、SHA-256 或 fba1- 引用")
                .desired_width(f32::INFINITY)
                .char_limit(256),
        );
        ui.horizontal(|ui| {
            ui.label("修订号");
            let mut revision = self
                .query
                .revision
                .map(|v| v.to_string())
                .unwrap_or_default();
            if ui
                .add(TextEdit::singleline(&mut revision).desired_width(100.))
                .changed()
            {
                self.query.revision = revision.trim().parse().ok();
            }
            ui.label("发布版次");
            let mut version = self
                .query
                .version
                .map(|v| v.to_string())
                .unwrap_or_default();
            if ui
                .add(TextEdit::singleline(&mut version).desired_width(100.))
                .changed()
            {
                self.query.version = version.trim().parse().ok();
            }
        });
        if ui
            .add_enabled(
                !self.busy && !self.query.value.trim().is_empty(),
                action("查询追溯"),
            )
            .clicked()
        {
            *response = Some(Action::Trace(self.query.clone()));
        }
        if let Some(error) = &self.error {
            ui.label(text(error, 12., GOLD));
        }
        if let Some(result) = &self.matches {
            ui.add_space(10.);
            caption(
                ui,
                "发布记录",
                if result.truncated {
                    "前 10 条"
                } else {
                    "完整结果"
                },
            );
            ScrollArea::vertical().max_height(420.).show(ui, |ui| {
                for row in &result.items {
                    frame(PANEL, 10, 10).show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                text(
                                    format!(
                                        "{}  ·  V{} / R{}",
                                        row.reference, row.version, row.revision
                                    ),
                                    13.,
                                    AQUA,
                                )
                                .monospace(),
                            );
                            ui.label(text(
                                if row.current {
                                    "当前有效"
                                } else {
                                    "历史版本"
                                },
                                12.,
                                if row.current { LIME } else { DIM },
                            ));
                        });
                        pair(
                            ui,
                            "合同 / 播出",
                            format!("{}  /  {}", row.contract_id, row.video_id),
                        );
                        pair(
                            ui,
                            "签认",
                            format!(
                                "甲方 {}  ·  乙方 {}  ·  {}",
                                row.party_a.label(),
                                row.party_b.label(),
                                row.decision_state
                            ),
                        );
                        pair(ui, "摘要", &row.sha256);
                        if let Some(package) = &row.package {
                            pair(
                                ui,
                                "核验包",
                                format!(
                                    "{}  ·  {}",
                                    package.acceptance_status,
                                    if package.current { "当前" } else { "历史" }
                                ),
                            );
                        }
                    });
                    ui.add_space(6.);
                }
            });
        }
    }
}
