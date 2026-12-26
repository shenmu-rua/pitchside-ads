use super::*;

fn numeric(ui: &mut Ui, v: &mut u64) -> bool {
    ui.add(
        egui::DragValue::new(v)
            .range(0..=(1_u64 << 53))
            .speed(1.0)
            .max_decimals(0),
    )
    .changed()
}
fn span(ui: &mut Ui, r: &mut Rate) -> bool {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        ui.label(text("起点", 12., DIM));
        changed |= numeric(ui, &mut r.start_ms);
        ui.label(text("终点", 12., DIM));
        changed |= numeric(ui, &mut r.end_ms);
        ui.label(
            text(
                format!("[{}   →   {})", timecode(r.start_ms), timecode(r.end_ms)),
                12.,
                AQUA,
            )
            .monospace(),
        );
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(text("单价", 12., DIM));
        changed |= ui
            .add(
                TextEdit::singleline(&mut r.price)
                    .char_limit(512)
                    .desired_width(125.)
                    .hint_text("十进制金额"),
            )
            .changed();
        ui.label(text("币种", 12., DIM));
        changed |= ui
            .add(
                TextEdit::singleline(&mut r.currency)
                    .char_limit(512)
                    .desired_width(77.),
            )
            .changed();
        ui.label(text("每", 12., DIM));
        changed |= numeric(ui, &mut r.reference_ms);
        ui.label(text("毫秒", 12., DIM));
        changed |= ui.checkbox(&mut r.scenario, "假设单价").changed();
    });
    ui.horizontal(|ui| {
        ui.label(text("依据", 12., DIM));
        let hint = if r.scenario {
            "情景假设，可填假设依据"
        } else {
            "参考费率须填写条款号或报价来源"
        };
        changed |= ui
            .add(
                TextEdit::singleline(&mut r.source)
                    .char_limit(512)
                    .desired_width(ui.available_width())
                    .hint_text(hint),
            )
            .changed();
    });
    changed
}
const NOTES: [&str; 7] = [
    "0–1   仅筛选自动识别的品牌",
    "0–1   画面占比，0.01 相当于 1%",
    "0–1   人工确认后仍检查",
    "非负整数   依据同品牌连续区间",
    "大于 0 且至多 1   达到后面积得满分",
    "0–1   越高，位置对权重影响越小",
    "非负数   只计算其他有效候选品牌",
];
impl Session {
    pub(super) fn rule_ui(&mut self, ui: &mut Ui, write: bool) {
        ui.add_space(3.);
        caption(ui, "曝光核算规则", "POLICY    /    01");
        let before = &self.draft.old().rules;
        let mut state = self.draft.edits.rules.clone();
        let w = ui.available_width();
        let allowed = write && !self.picks.editing();
        let mut reset = false;
        ui.horizontal_wrapped(|ui| {
            ui.label(text("规则版本", 13., TYPE));
            ui.add_enabled(
                allowed,
                TextEdit::singleline(&mut state.version)
                    .desired_width(163.)
                    .char_limit(200),
            );
            if before.version != state.version {
                ui.label(text(format!("原版本   {}", before.version), 12., AQUA));
            }
            if ui
                .add_enabled(
                    allowed && before != &state,
                    egui::Button::new("恢复本版规则"),
                )
                .clicked()
            {
                state = before.clone();
                reset = true;
            }
        });
        if w > 800. {
            ui.label(text("先按每次观察筛选，再对同品牌连续时间取并集。规则只改变核算结果，留存的原始模型输出不变。",12.,DIM));
        }
        let x = (w * 0.204).clamp(117., 180.);
        let y = (w * 0.15).clamp(90., 160.);
        let z = (w * 0.17).clamp(107., 162.);
        let note_width = (w - x - y - z - 52.).max(108.);
        frame(ALT, 8, 3).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                for (k, a) in [
                    ("参数", x),
                    ("原值", y),
                    ("拟用值", z),
                    ("核算影响", note_width),
                ] {
                    ui.add_sized(
                        [a, 20.],
                        egui::Label::new(text(k, 12., DIM)).halign(Align::Min),
                    );
                }
            });
        });
        ui.spacing_mut().item_spacing.y = 3.;
        for (i, (_, label)) in RULE_FIELDS.iter().enumerate() {
            let dirty = before.values[i] != state.values[i];
            frame(if i % 2 == 0 { PANEL } else { BASE }, 8, 5).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.add_sized(
                        [x, 26.],
                        egui::Label::new(text(*label, 13., if dirty { LIME } else { TYPE }))
                            .halign(Align::Min),
                    );
                    ui.add_sized(
                        [y, 26.],
                        egui::Label::new(text(&before.values[i], 13., AQUA).monospace())
                            .truncate()
                            .halign(Align::Min),
                    )
                    .on_hover_text(&before.values[i]);
                    ui.allocate_ui_with_layout(
                        vec2(z, 26.),
                        Layout::left_to_right(Align::Center),
                        |ui| {
                            ui.add_enabled(
                                allowed,
                                TextEdit::singleline(&mut state.values[i])
                                    .desired_width(z - 11.)
                                    .char_limit(64)
                                    .font(egui::TextStyle::Monospace),
                            );
                        },
                    );
                    ui.add_sized(
                        [note_width, 26.],
                        egui::Label::new(text(NOTES[i], 12., DIM))
                            .wrap()
                            .halign(Align::Min),
                    );
                });
            });
        }
        ui.add_space(4.);
        if state.version == "example-v1" {
            ui.label(text(
                "当前为未校准的示例规则。用于合同前应由各方核对参数和版本。",
                12.,
                GOLD,
            ));
        } else if state.version == before.version && state != *before {
            ui.label(text(
                "同名规则的参数已修改，预演会显示新摘要。建议更新规则版本以便追溯。",
                12.,
                GOLD,
            ));
        }
        if state != self.draft.edits.rules {
            let prev = self.draft.edits.clone();
            self.draft.edits.rules = state;
            if reset {
                self.remember(prev)
            } else {
                self.field_changed()
            }
        }
    }
    pub(super) fn rate_ui(&mut self, ui: &mut Ui, write: bool, end: u64) {
        caption(ui, "分段计价", "RATES    /    ms");
        let edit = write && !self.picks.editing();
        let mut add = false;
        let mut restore = false;
        ui.horizontal_wrapped(|ui| {
            add = ui
                .add_enabled(
                    edit && self.draft.edits.rates.len() < 256,
                    egui::Button::new("+  新增费率段"),
                )
                .clicked();
            restore = ui
                .add_enabled(
                    edit && self.draft.edits.rates != self.draft.old().rates,
                    egui::Button::new("恢复本版费率"),
                )
                .clicked();
            ui.label(text(
                format!(
                    "{} 段    /    原版 {} 段",
                    self.draft.edits.rates.len(),
                    self.draft.old().rates.len()
                ),
                12.,
                DIM,
            ));
        });
        ui.label(text("起点计入，终点不计入。各段时间不可重叠。按等效时长试算，缺价、部分覆盖或混合币种会限制金额结论。",12.,DIM));
        if self.draft.edits.rates.is_empty() {
            ui.add_space(11.);
            ui.label(text(
                if self.draft.old().rates.is_empty() {
                    "暂无费率，本版只报告时长和次数。"
                } else {
                    "全部费率已移除，保存前请核对估值变化。"
                },
                14.,
                GOLD,
            ));
        }
        let mut changed = false;
        let mut remove = None;
        for (i, r) in self.draft.edits.rates.iter_mut().enumerate() {
            ui.push_id(("rate", i), |ui| {
                frame(PANEL, 12, 8).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(
                            text(
                                format!(
                                    "段 {:02}    /    {}",
                                    i + 1,
                                    if r.scenario {
                                        "情景估值"
                                    } else {
                                        "参考估值"
                                    }
                                ),
                                13.,
                                if r.scenario { GOLD } else { AQUA },
                            )
                            .strong(),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .add_enabled(edit, egui::Button::new("移除此段").small())
                                .clicked()
                            {
                                remove = Some(i);
                            }
                        });
                    });
                    ui.add_enabled_ui(edit, |ui| {
                        changed |= span(ui, r);
                    });
                });
            });
        }
        if changed {
            self.field_changed()
        }
        if restore || add || remove.is_some() {
            let prev = self.draft.edits.clone();
            if restore {
                self.draft.edits.rates = self.draft.old().rates.clone();
            } else if let Some(i) = remove {
                self.draft.edits.rates.remove(i);
            } else if add {
                let start = self
                    .draft
                    .edits
                    .rates
                    .iter()
                    .map(|r| r.end_ms)
                    .max()
                    .unwrap_or(0);
                self.draft
                    .edits
                    .rates
                    .push(Rate::new(start, end.max(start)));
            }
            self.remember(prev);
        }
    }
    fn field_changed(&mut self) {
        self.undo.clear();
        self.invalidate();
        self.problem = None;
    }
}
