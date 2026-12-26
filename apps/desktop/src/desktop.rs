use crate::{
    api::{self, Health},
    source::{self, Source},
    style::*,
};
use eframe::egui::{self, Align, Context, Layout, Ui, vec2};
use std::{
    path::PathBuf,
    sync::mpsc::{self, Receiver, Sender},
};

enum Event {
    Connected(Result<Health, String>),
    Picked(Result<Option<PathBuf>, String>),
}

pub struct Desktop {
    port: u16,
    tx: Sender<Event>,
    rx: Receiver<Event>,
    state: Option<Result<Health, String>>,
    picking: bool,
    source: Source,
    show_service: bool,
}
impl Desktop {
    pub fn new(port: u16, ctx: &Context) -> Self {
        let (tx, rx) = mpsc::channel();
        let mut d = Self {
            port,
            tx,
            rx,
            state: None,
            picking: false,
            source: Source::default(),
            show_service: true,
        };
        d.connect(ctx);
        d
    }
    fn worker(&self, ctx: &Context, f: impl FnOnce() -> Event + Send + 'static) {
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(f());
            ctx.request_repaint();
        });
    }
    fn connect(&mut self, ctx: &Context) {
        self.state = None;
        let port = self.port;
        self.worker(ctx, move || Event::Connected(api::probe(port)));
    }
    fn pick(&mut self, ctx: &Context) {
        if !self.picking {
            self.picking = true;
            self.worker(ctx, || Event::Picked(source::browse()));
        }
    }
    fn update_sources(&mut self, ctx: &Context) {
        while let Ok(event) = self.rx.try_recv() {
            match event {
                Event::Connected(r) => self.state = Some(r),
                Event::Picked(r) => {
                    self.picking = false;
                    match r {
                        Ok(Some(path)) => self.source.choose(path),
                        Ok(None) => {}
                        Err(e) => self.source.warning = Some(e),
                    }
                }
            }
        }
        ctx.input(|i| {
            if !i.raw.dropped_files.is_empty() {
                if let [item] = &i.raw.dropped_files[..]
                    && let Some(path) = &item.path
                {
                    self.source.choose(path.clone())
                } else {
                    self.source.warning = Some("一次拖入一份本地录像。".into());
                }
            }
        });
    }
    fn status(&self) -> (&str, egui::Color32) {
        match self.state {
            Some(Ok(_)) => ("服务在线", AQUA),
            None => ("连接中", DIM),
            Some(Err(_)) => ("服务离线", GOLD),
        }
    }
    fn service(&mut self, ui: &mut Ui) {
        caption(ui, "本机服务", "LOCAL");
        ui.label(text(api::endpoint(self.port), 11., DIM).monospace());
        ui.add_space(5.);
        match &self.state {
            Some(Ok(h)) => {
                ui.label(text(
                    format!("API {}    核心库 {}", h.version, h.core_version),
                    12.,
                    AQUA,
                ));
                ui.add_space(10.);
                caption(ui, "通用推理服务", "MODEL");
                if let Some(m) = &h.current_model {
                    ui.label(text(&m.display_name, 15., TYPE).strong());
                    ui.label(text(
                        format!("{}    {}", m.backend, m.classes.join("、")),
                        12.,
                        DIM,
                    ));
                    if !m.classes.iter().any(|c| c == "board") {
                        ui.label(text("该模型没有广告栏类别。", 12., GOLD));
                    }
                } else {
                    ui.label(text("通用服务尚未启用模型。", 12., DIM));
                }
            }
            Some(Err(e)) => {
                ui.label(text(e, 12., GOLD));
                ui.label(text("在项目根目录启动本机服务后重新连接。", 12., DIM));
                ui.monospace(format!(
                    "uv run --no-sync odp-api --port {} --alarm-class board",
                    self.port
                ));
            }
            None => {
                ui.spinner();
            }
        }
        if ui
            .add_enabled(self.state.is_some(), egui::Button::new("重新连接"))
            .clicked()
        {
            self.connect(ui.ctx())
        }
    }
    fn welcome(&mut self, ui: &mut Ui) {
        let w = (ui.available_width() - 36.).clamp(200., 500.);
        let y = ((ui.available_height() - 385.) / 2.).max(12.);
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.add_space(y);
            ui.vertical_centered(|ui| {
                dotted_pitch(ui, w.min(216.));
                ui.add_space(8.);
                ui.label(text("足球广告核验", 27., TYPE).strong());
                ui.label(text("拖入比赛录像，建立独立的播出记录", 14., DIM));
                ui.add_space(13.);
                if ui
                    .add_enabled(
                        !self.picking,
                        action("  选择录像    Ctrl + O  ").min_size(vec2(182., 36.)),
                    )
                    .clicked()
                {
                    self.pick(ui.ctx());
                }
                ui.add_space(3.);
                ui.label(text("MP4  /  MOV  /  WEBM  /  AVI  /  MKV", 11., DIM).monospace());
                ui.add_space(13.);
                ui.add(
                    egui::TextEdit::singleline(&mut self.source.input)
                        .hint_text("或粘贴本机文件路径")
                        .desired_width(w),
                );
                if !self.source.input.is_empty() {
                    if source::accepted(&self.source.input) {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.source.title)
                                .hint_text("播出名称")
                                .desired_width(w),
                        );
                        ui.label(text("已选择本机素材，尚未提交分析。", 12., AQUA));
                    } else {
                        ui.label(text("仅接受支持的本机文件。", 12., GOLD));
                    }
                }
                if let Some(warn) = &self.source.warning {
                    ui.label(text(warn, 12., GOLD));
                }
            });
        });
    }
}

impl eframe::App for Desktop {
    fn update(&mut self, ctx: &Context, _: &mut eframe::Frame) {
        self.update_sources(ctx);
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::O)) {
            self.pick(ctx)
        }
        egui::TopBottomPanel::top("top")
            .exact_height(50.)
            .frame(frame(BASE, 16, 0))
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    brand(ui);
                    ui.add_space(18.);
                    if nav(ui, "导入素材", true) {
                        self.pick(ctx)
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let (msg, c) = self.status();
                        if ui
                            .add(egui::Button::new(text(msg, 12., c)).frame(false))
                            .clicked()
                        {
                            self.show_service = !self.show_service;
                        }
                        ui.label(text("本地工作区", 12., DIM));
                    });
                });
            });
        egui::TopBottomPanel::bottom("bottom")
            .exact_height(28.)
            .frame(frame(BASE, 16, 0))
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(text("工作区    /    素材准备", 11., DIM));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(text("图片仅用于单帧诊断", 11., DIM));
                    });
                });
            });
        if self.show_service {
            egui::SidePanel::right("service")
                .default_width(284.)
                .width_range(220.0..=420.0)
                .resizable(true)
                .frame(frame(PANEL, 15, 14))
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| self.service(ui));
                });
        }
        egui::CentralPanel::default()
            .frame(frame(egui::Color32::from_rgb(17, 19, 21), 14, 9))
            .show(ctx, |ui| self.welcome(ui));
    }
}
