use crate::api::{self, Health};
use eframe::egui::{self, Color32, RichText};
use std::sync::mpsc::{self, Receiver, TryRecvError};

pub fn configure(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    for path in [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ] {
        if let Ok(data) = std::fs::read(path) {
            fonts
                .font_data
                .insert("cjk".into(), egui::FontData::from_owned(data).into());
            for family in fonts.families.values_mut() {
                family.insert(0, "cjk".into());
            }
            ctx.set_fonts(fonts);
            break;
        }
    }
    ctx.set_visuals(egui::Visuals::light());
}

enum State {
    Loading(Receiver<Result<Health, String>>),
    Online(Health),
    Offline(String),
}

pub struct Desktop {
    port: u16,
    state: State,
}

impl Desktop {
    pub fn new(port: u16, ctx: &egui::Context) -> Self {
        Self {
            port,
            state: Self::refresh(port, ctx),
        }
    }

    fn refresh(port: u16, ctx: &egui::Context) -> State {
        let (tx, rx) = mpsc::channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(api::probe(port));
            ctx.request_repaint();
        });
        State::Loading(rx)
    }

    fn poll(&mut self) {
        if let State::Loading(rx) = &self.state {
            self.state = match rx.try_recv() {
                Ok(Ok(health)) => State::Online(health),
                Ok(Err(message)) => State::Offline(message),
                Err(TryRecvError::Disconnected) => State::Offline("连接任务已退出".into()),
                Err(TryRecvError::Empty) => return,
            };
        }
    }
}

impl eframe::App for Desktop {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll();
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .inner_margin(28)
                    .fill(Color32::from_rgb(245, 248, 246)),
            )
            .show(ctx, |ui| {
                let green = Color32::from_rgb(15, 100, 75);
                ui.spacing_mut().item_spacing.y = 12.;
                ui.label(
                    RichText::new("ODPLATFORM   /   DESKTOP")
                        .strong()
                        .color(green),
                );
                ui.label(RichText::new("足球广告栏检测").size(28.).strong());
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    ui.heading("本地服务");
                    if ui
                        .add_enabled(
                            !matches!(self.state, State::Loading(_)),
                            egui::Button::new("刷新状态"),
                        )
                        .clicked()
                    {
                        self.state = Self::refresh(self.port, ctx);
                    }
                });
                ui.monospace(api::endpoint(self.port));
                ui.add_space(4.);
                egui::Frame::new()
                    .inner_margin(20)
                    .corner_radius(10)
                    .fill(Color32::WHITE)
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        match &self.state {
                            State::Loading(_) => {
                                ui.spinner();
                                ui.label("正在连接…");
                            }
                            State::Offline(reason) => {
                                ui.colored_label(Color32::from_rgb(166, 73, 18), "未连接");
                                ui.label(reason);
                                ui.label("在项目根目录启动服务后刷新状态");
                                ui.monospace(format!(
                                    "uv run --no-sync odp-api --port {} --alarm-class board",
                                    self.port
                                ));
                            }
                            State::Online(health) => {
                                ui.colored_label(
                                    green,
                                    format!(
                                        "已连接    API {}    核心库 {}",
                                        health.version, health.core_version
                                    ),
                                );
                                ui.separator();
                                if let Some(model) = &health.current_model {
                                    ui.heading(&model.display_name);
                                    ui.label(format!("推理后端    {}", model.backend));
                                    ui.label(format!("模型类别    {}", model.classes.join("、")));
                                    if !model.classes.iter().any(|c| c == "board") {
                                        ui.label("当前模型未包含场边广告栏类别 board。");
                                    }
                                } else {
                                    ui.label("还没有启用模型。");
                                }
                            }
                        }
                    });
            });
    }
}
