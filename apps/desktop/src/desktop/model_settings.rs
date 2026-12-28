//! Local admin settings. Editing, testing, saving and approving a report are separate actions.
use super::*;
use pitchside_desktop::llm::{Input, Origin, Probe, Settings};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Op {
    Load,
    Save,
    Probe,
    Delete,
}
pub(super) enum Reply {
    Config(Settings),
    Test(Probe),
}

#[derive(Default)]
pub(super) struct Panel {
    visible: bool,
    generation: u64,
    pending: Option<Op>,
    stored: Option<Settings>,
    url: String,
    model: String,
    key: String,
    confirm_delete: bool,
    feedback: Option<(bool, String)>,
}

impl Panel {
    pub(super) fn is_open(&self) -> bool {
        self.visible
    }
    fn reusable(&self) -> bool {
        self.stored
            .as_ref()
            .is_some_and(|s| s.has_key && s.url == self.url.trim())
    }
    fn input(&self) -> Result<Input> {
        let url = self.url.trim();
        let model = self.model.trim();
        if !url.starts_with("https://")
            || url.contains(['?', '#', '@'])
            || !url[8..]
                .split_once('/')
                .is_some_and(|(host, path)| host.contains('.') && !path.is_empty())
        {
            return Err("请输入完整的公网 HTTPS 接口地址，不含密钥或查询参数。".into());
        }
        if model.is_empty() || model.len() > 128 || model.chars().any(char::is_whitespace) {
            return Err("请填写供应商提供的模型 ID，不含空格。".into());
        }
        let key = if self.key.is_empty() {
            if !self.reusable() {
                return Err("首次配置或更换地址时，需要输入该服务的 API 密钥。".into());
            }
            None
        } else {
            if !(16..=512).contains(&self.key.len())
                || !self.key.bytes().all(|c| c.is_ascii_graphic() && c != b',')
            {
                return Err("密钥需为 16 至 512 位可见 ASCII 字符，不能含空格或逗号。".into());
            }
            Some(self.key.clone())
        };
        Ok(Input {
            url: url.into(),
            model: model.into(),
            key,
        })
    }
    fn populate(&mut self, cfg: Settings) {
        self.url = cfg.url.clone();
        self.model = cfg.model.clone();
        self.key = String::new();
        self.stored = Some(cfg);
        self.confirm_delete = false;
    }
    fn close(&mut self) {
        *self = Self {
            generation: self.generation.wrapping_add(1),
            ..Default::default()
        };
    }
    fn fields(&mut self, ui: &mut Ui) -> Option<Op> {
        let mut next = None;
        let source = self.stored.as_ref().map(|s| s.source);
        let label = match source {
            Some(Origin::Saved) => "已加密保存 · 当前工作区",
            Some(Origin::Environment) => "使用服务端环境配置",
            Some(Origin::None) => "尚未配置 · 本机摘要可用",
            None => "未读取配置",
        };
        ui.horizontal_wrapped(|ui| {
            ui.label(text("报告模型设置", 20., TYPE).strong());
            ui.label(text(label, 12., AQUA));
        });
        ui.label(text(
            "兼容 Chat Completions。保存后下次预览立即使用新设置。",
            12.,
            DIM,
        ));
        ui.separator();
        ui.add_enabled_ui(self.pending.is_none(), |ui| {
            ui.set_width(ui.available_width());
            ui.label("API 地址");
            let changed = ui
                .add(
                    egui::TextEdit::singleline(&mut self.url)
                        .hint_text("https://api.example.com/v1/chat/completions")
                        .desired_width(f32::INFINITY),
                )
                .changed();
            if changed {
                self.key = String::new();
            }
            ui.label("模型名称");
            let model_changed = ui
                .add(
                    egui::TextEdit::singleline(&mut self.model)
                        .hint_text("供应商提供的模型 ID")
                        .desired_width(f32::INFINITY),
                )
                .changed();
            ui.label("API 密钥");
            let hint = if self.reusable() {
                "密钥已配置，留空沿用，输入新值可替换"
            } else {
                "输入该地址专用的密钥"
            };
            let key_changed = contracts::password(ui, &mut self.key, "report-model-key", hint);
            if changed || model_changed || key_changed {
                self.confirm_delete = false;
                self.feedback = None;
            }
            ui.label(text(
                "密钥由 Windows 当前用户加密保存，不回显。修改地址后需重新输入。",
                12.,
                DIM,
            ));
            ui.add_space(4.);
            ui.label(text(
                "测试会向上方地址发送一条固定短消息，可能计费。不发送比赛数据，也不保存修改。",
                12.,
                GOLD,
            ));
            ui.horizontal_wrapped(|ui| {
                if ui.add(action("保存配置")).clicked() {
                    next = Some(Op::Save);
                }
                if ui.button("测试连接").clicked() {
                    next = Some(Op::Probe);
                }
                if ui
                    .button("重新读取")
                    .on_hover_text("放弃未保存的输入")
                    .clicked()
                {
                    next = Some(Op::Load);
                }
                if matches!(source, None | Some(Origin::Saved))
                    && ui.button("清除已保存配置…").clicked()
                {
                    self.confirm_delete = true;
                }
            });
            if self.confirm_delete {
                ui.label(text(
                    "清除后将恢复服务端环境配置。如未配置，仅使用本机摘要。",
                    12.,
                    GOLD,
                ));
                ui.horizontal(|ui| {
                    if ui.button("取消").clicked() {
                        self.confirm_delete = false;
                    }
                    if ui.button("确认清除").clicked() {
                        next = Some(Op::Delete);
                    }
                });
            }
        });
        if let Some(op) = self.pending {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(match op {
                    Op::Load => "正在读取配置…",
                    Op::Probe => "正在测试模型响应…",
                    Op::Delete => "正在清除…",
                    Op::Save => "正在加密保存…",
                });
            });
        } else if let Some((ok, message)) = &self.feedback {
            ui.label(text(message, 13., if *ok { AQUA } else { GOLD }));
        }
        next
    }
}

impl Desktop {
    pub(super) fn is_admin(&self) -> bool {
        self.connection
            .catalog
            .as_ref()
            .is_some_and(|c| c.role == Role::Admin)
    }
    pub(super) fn open_settings(&mut self, ctx: &Context) {
        if !self.is_admin() {
            self.show_service = true;
            self.error("请先连接本机服务，使用管理员身份设置报告模型。");
            return;
        }
        self.show_service = false;
        self.llm.visible = true;
        self.settings_request(ctx, Op::Load);
    }
    fn settings_request(&mut self, ctx: &Context, op: Op) {
        if self.llm.pending.is_some() || !self.is_admin() {
            return;
        }
        let Some(client) = self.connection.client.clone() else {
            return;
        };
        let input = if matches!(op, Op::Save | Op::Probe) {
            match self.llm.input() {
                Ok(v) => Some(v),
                Err(msg) => {
                    self.llm.feedback = Some((false, msg));
                    return;
                }
            }
        } else {
            None
        };
        self.llm.feedback = None;
        self.llm.pending = Some(op);
        self.llm.confirm_delete = false;
        let generation = self.llm.generation;
        self.worker(ctx, move || {
            let reply = match (op, input) {
                (Op::Load, _) => client.llm_settings().map(Reply::Config),
                (Op::Delete, _) => client.clear_llm().map(Reply::Config),
                (Op::Probe, Some(v)) => client.probe_llm(&v).map(Reply::Test),
                (Op::Save, Some(v)) => client.save_llm(&v).map(Reply::Config),
                _ => Err("配置不完整。".into()),
            };
            Event::Settings(generation, reply)
        });
    }
    pub(super) fn finish_settings(&mut self, generation: u64, reply: Result<Reply>) {
        if generation != self.llm.generation || !self.llm.visible {
            return;
        }
        let op = self.llm.pending.take();
        self.llm.feedback = match reply {
            Ok(Reply::Config(cfg)) => {
                self.llm.populate(cfg);
                if matches!(op, Some(Op::Save | Op::Delete)) {
                    // Discard a late preview from the former provider. An in-flight
                    // workspace refresh has already advanced its own ticket.
                    if !self.work.loading {
                        self.work.ticket += 1;
                    }
                    self.dashboard.reset_analysis();
                    Some((
                        true,
                        if op == Some(Op::Save) {
                            "配置已加密保存，请重新预览本机摘要。"
                        } else {
                            "已清除工作区配置，请重新预览本机摘要。"
                        }
                        .into(),
                    ))
                } else {
                    None
                }
            }
            Ok(Reply::Test(probe)) => Some((probe.ok, probe.message)),
            Err(e) => Some((false, e)),
        };
    }
    pub(super) fn settings_dialog(&mut self, ctx: &Context) {
        if !self.llm.visible {
            return;
        }
        let mut next = None;
        let mut close = false;
        let modal = egui::Modal::new(egui::Id::new("report_model_settings")).show(ctx, |ui| {
            ui.set_width((ctx.screen_rect().width() - 60.).clamp(280., 505.));
            egui::ScrollArea::vertical()
                .max_height((ctx.screen_rect().height() - 116.).max(200.))
                .show(ui, |ui| {
                    next = self.llm.fields(ui);
                });
            ui.separator();
            close = ui
                .add_enabled(
                    !matches!(self.llm.pending, Some(Op::Save | Op::Delete)),
                    egui::Button::new("关闭"),
                )
                .clicked();
        });
        if (close || modal.should_close())
            && !matches!(self.llm.pending, Some(Op::Save | Op::Delete))
        {
            self.llm.close();
        } else if let Some(op) = next {
            self.settings_request(ctx, op);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::desktop::overview::interaction::click;

    fn sample() -> Settings {
        Settings {
            url: "https://reports.example.invalid/v1/chat/completions".into(),
            model: "demo".into(),
            has_key: true,
            source: Origin::Saved,
        }
    }

    #[test]
    fn key_reuse_requires_same_endpoint_and_reset_drops_input() {
        let mut panel = Panel::default();
        assert!(panel.input().is_err());
        panel.populate(sample());
        panel.model = "other-model".into();
        assert!(panel.input().unwrap().key.is_none());
        panel.url.push_str("/changed");
        assert!(panel.input().is_err());
        panel.key = "credential-for-new-target".into();
        assert!(panel.input().unwrap().key.is_some());
        panel.url = "http://example.invalid".into();
        assert!(panel.input().is_err());
        panel.close();
        assert!(panel.stored.is_none() && panel.key.is_empty() && !panel.visible);
    }

    #[test]
    fn test_and_save_are_distinct_and_clear_requires_confirmation() {
        let mut panel = Panel::default();
        panel.populate(sample());
        assert!(matches!(
            click("测试连接", |ui| panel.fields(ui)),
            Op::Probe
        ));
        assert!(matches!(click("保存配置", |ui| panel.fields(ui)), Op::Save));
        click("清除已保存配置…", |ui| {
            assert!(panel.fields(ui).is_none());
            panel.confirm_delete.then_some(())
        });
        assert!(matches!(
            click("确认清除", |ui| panel.fields(ui)),
            Op::Delete
        ));
    }

    #[test]
    fn editing_address_drops_unsaved_key_and_connection_message() {
        let mut panel = Panel::default();
        panel.populate(sample());
        panel.key = "fictional-test-credential".into();
        panel.feedback = Some((true, "已连接".into()));
        let ctx = Context::default();
        let mut frame = |events| {
            ctx.run(
                egui::RawInput {
                    events,
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        panel.fields(ui);
                    });
                },
            )
        };
        let out = frame(vec![]);
        let mut p = None;
        for s in &out.shapes {
            if let egui::Shape::Text(t) = &s.shape {
                assert!(!t.galley.text().contains("fictional-test-credential"));
                if t.galley.text() == sample().url {
                    p = Some(t.pos + vec2(5., 6.));
                }
            }
        }
        let pos = p.unwrap();
        for pressed in [true, false] {
            frame(vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::default(),
                },
            ]);
        }
        frame(vec![egui::Event::Text("x".into())]);
        assert!(panel.key.is_empty() && panel.feedback.is_none());
    }
}
