use crate::api::{self, Health};
use eframe::egui::{
    self, Align, Color32, FontId, Key, Layout, RichText, CornerRadius, Stroke, StrokeKind,
};
use std::sync::mpsc::{self, Receiver, TryRecvError};

const BG: Color32 = Color32::from_rgb(10, 13, 16);
const PANEL: Color32 = Color32::from_rgb(18, 23, 28);
const PANEL_2: Color32 = Color32::from_rgb(23, 29, 35);
const LINE: Color32 = Color32::from_rgb(46, 56, 64);
const MUTED: Color32 = Color32::from_rgb(145, 158, 168);
const TEXT: Color32 = Color32::from_rgb(232, 237, 240);
const LIME: Color32 = Color32::from_rgb(208, 255, 24);
const CYAN: Color32 = Color32::from_rgb(55, 214, 225);
const ORANGE: Color32 = Color32::from_rgb(255, 171, 64);
const RED: Color32 = Color32::from_rgb(255, 102, 112);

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
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = PANEL;
    visuals.panel_fill = BG;
    visuals.extreme_bg_color = Color32::from_rgb(7, 9, 11);
    visuals.faint_bg_color = PANEL_2;
    visuals.widgets.noninteractive.bg_fill = PANEL_2;
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, MUTED);
    visuals.widgets.inactive.bg_fill = PANEL_2;
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(43, 52, 56);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, LIME);
    visuals.widgets.active.bg_fill = LIME;
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, BG);
    visuals.selection.bg_fill = Color32::from_rgb(74, 91, 24);
    visuals.selection.stroke = Stroke::new(1.0_f32, LIME);
    ctx.set_visuals(visuals);
}

#[allow(dead_code)]\nenum ConnectionState {
    Loading(Receiver<Result<Health, String>>),
    Online(Health),
    Offline(String),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WorkspaceTab {
    Review,
    Timeline,
    Report,
}

#[allow(dead_code)]\npub struct Desktop {
    port: u16,
    state: ConnectionState,
    tab: WorkspaceTab,
    selected_evidence: usize,
    selected_track: usize,
    playing: bool,
    zoom: f32,
    time_ms: u64,
    issue_note: String,
    toast: Option<String>,
}

impl Desktop {
    pub fn new(port: u16, ctx: &egui::Context) -> Self {
        Self {
            port,
            state: Self::refresh(port, ctx),
            tab: WorkspaceTab::Review,
            selected_evidence: 8,
            selected_track: 1,
            playing: false,
            zoom: 1.0,
            time_ms: 64_330,
            issue_note: String::new(),
            toast: None,
        }
    }

    fn refresh(port: u16, ctx: &egui::Context) -> ConnectionState {
        let (tx, rx) = mpsc::channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(api::probe(port));
            ctx.request_repaint();
        });
        ConnectionState::Loading(rx)
    }

    fn poll(&mut self) {
        if let ConnectionState::Loading(rx) = &self.state {
            self.state = match rx.try_recv() {
                Ok(Ok(health)) => ConnectionState::Online(health),
                Ok(Err(message)) => ConnectionState::Offline(message),
                Err(TryRecvError::Disconnected) => {
                    ConnectionState::Offline("连接任务已退出".into())
                }
                Err(TryRecvError::Empty) => return,
            };
        }
    }

    fn badge(ui: &mut egui::Ui, text: &str, color: Color32) {
        egui::Frame::new()
            .fill(color.linear_multiply(0.16))
            .stroke(Stroke::new(1.0_f32, color.linear_multiply(0.6)))
            .corner_radius(4.0)
            .inner_margin(egui::Margin::symmetric(7, 3))
            .show(ui, |ui| {
                ui.label(RichText::new(text).size(11.0).color(color).strong());
            });
    }

    fn section_title(ui: &mut egui::Ui, kicker: &str, title: &str) {
        ui.horizontal(|ui| {
            ui.label(RichText::new(kicker).size(10.0).color(LIME).strong());
            ui.label(RichText::new(title).size(14.0).color(TEXT).strong());
        });
    }

    fn draw_header(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("header")
            .exact_height(54.0)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(12, 16, 19))
                    .inner_margin(egui::Margin::symmetric(18, 0)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.add_space(4.0);
                    ui.label(RichText::new("▰").size(25.0).color(LIME).strong());
                    ui.label(RichText::new("SIDELINE").size(18.0).color(TEXT).strong());
                    ui.label(
                        RichText::new("  /  COMMERCIAL REVIEW DESK")
                            .size(10.0)
                            .color(MUTED),
                    );
                    ui.add_space(18.0);
                    for (name, tab) in [
                        ("证据核验", WorkspaceTab::Review),
                        ("时间轴", WorkspaceTab::Timeline),
                        ("交付报告", WorkspaceTab::Report),
                    ] {
                        let active = self.tab == tab;
                        let button =
                            egui::Button::new(RichText::new(name).size(12.0).color(if active {
                                LIME
                            } else {
                                MUTED
                            }))
                            .fill(if active {
                                Color32::from_rgb(41, 51, 23)
                            } else {
                                Color32::TRANSPARENT
                            })
                            .stroke(Stroke::NONE);
                        if ui.add(button).clicked() {
                            self.tab = tab;
                        }
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .button(RichText::new("＋ 导入录像").color(BG).strong())
                            .clicked()
                        {
                            self.toast = Some("录像入口已预留，下一步接入受控任务队列".into());
                        }
                        Self::badge(ui, "LOCAL", CYAN);
                        let status = match self.state {
                            ConnectionState::Online(_) => "API ONLINE",
                            ConnectionState::Loading(_) => "CONNECTING",
                            ConnectionState::Offline(_) => "OFFLINE",
                        };
                        Self::badge(
                            ui,
                            status,
                            if status == "API ONLINE" { LIME } else { ORANGE },
                        );
                    });
                });
            });
    }

    fn left_rail(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("left_rail")
            .resizable(true)
            .default_width(220.0)
            .min_width(190.0)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(13, 17, 20))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                Self::section_title(ui, "PROJECT", "项目导航");
                ui.add_space(10.0);
                for (icon, label, count, active) in [
                    ("◈", "赛事项目", "03", true),
                    ("▣", "录像素材", "02", false),
                    ("◇", "品牌资产", "12", false),
                    ("⊙", "合同条款", "04", false),
                    ("≡", "报告版本", "07", false),
                ] {
                    let fill = if active {
                        Color32::from_rgb(39, 49, 27)
                    } else {
                        Color32::TRANSPARENT
                    };
                    egui::Frame::new()
                        .fill(fill)
                        .corner_radius(5.0)
                        .inner_margin(egui::Margin::symmetric(8, 8))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(icon).color(if active {
                                    LIME
                                } else {
                                    MUTED
                                }));
                                ui.label(
                                    RichText::new(label)
                                        .color(if active { TEXT } else { MUTED })
                                        .size(12.0),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(count).color(MUTED).size(10.0).monospace(),
                                    );
                                });
                            });
                        });
                    ui.add_space(2.0);
                }
                ui.add_space(14.0);
                Self::section_title(ui, "BROADCAST", "当前播出版本");
                ui.add_space(8.0);
                egui::Frame::new()
                    .fill(PANEL)
                    .stroke(Stroke::new(1.0_f32, LINE))
                    .corner_radius(6.0)
                    .inner_margin(10.0)
                    .show(ui, |ui| {
                        ui.label(RichText::new("GER · JPN").size(15.0).strong().color(TEXT));
                        ui.label(RichText::new("FIFA WORLD CUP 2022").size(10.0).color(MUTED));
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            Self::badge(ui, "WEBM", CYAN);
                            Self::badge(ui, "76.6 s", MUTED);
                        });
                        ui.add_space(8.0);
                        ui.label(RichText::new("来源摘要").size(10.0).color(MUTED));
                        ui.label(
                            RichText::new("sha256  8f2a…c1d9")
                                .size(10.0)
                                .color(TEXT)
                                .monospace(),
                        );
                    });
                ui.add_space(12.0);
                Self::section_title(ui, "MODELS", "分析配置");
                ui.add_space(8.0);
                for (label, value, color) in [
                    ("栏面分割", "native / 0.15", LIME),
                    ("标志定位", "未选择", ORANGE),
                    ("品牌图库", "未执行", ORANGE),
                    ("计价规则", "合同 v1.2", CYAN),
                ] {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(label).size(10.0).color(MUTED));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(RichText::new(value).size(10.0).color(color));
                        });
                    });
                    ui.add_space(5.0);
                }
                ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
                    ui.separator();
                    ui.label(RichText::new("第三方核验工作台").size(10.0).color(MUTED));
                    ui.label(RichText::new("v0.1  ·  离线优先").size(10.0).color(MUTED));
                });
            });
    }

    fn right_inspector(&mut self, ctx: &egui::Context) {
        egui::SidePanel::right("inspector")
            .resizable(true)
            .default_width(280.0)
            .min_width(250.0)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(14, 18, 21))
                    .inner_margin(14.0),
            )
            .show(ctx, |ui| {
                Self::section_title(ui, "EVIDENCE", "证据属性");
                ui.add_space(8.0);
                egui::Frame::new()
                    .fill(PANEL)
                    .stroke(Stroke::new(1.0_f32, LINE))
                    .corner_radius(6.0)
                    .inner_margin(11.0)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("帧 000000009")
                                    .size(13.0)
                                    .color(TEXT)
                                    .strong(),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                Self::badge(ui, "待复核", ORANGE);
                            });
                        });
                        ui.add_space(8.0);
                        for (k, v) in [
                            ("源时间", "01:04.330"),
                            ("画面", "1920 × 1080"),
                            ("栏面面积", "28,998 px"),
                            ("可见比例", "1.40 %"),
                            ("切镜", "cut-07"),
                            ("完整性", "evidence ✓"),
                        ] {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(k).size(10.0).color(MUTED));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(RichText::new(v).size(10.0).color(TEXT).monospace());
                                });
                            });
                            ui.add_space(4.0);
                        }
                    });
                ui.add_space(12.0);
                Self::section_title(ui, "BRAND", "品牌与计价");
                ui.add_space(8.0);
                egui::Frame::new()
                    .fill(PANEL)
                    .stroke(Stroke::new(1.0_f32, LINE))
                    .corner_radius(6.0)
                    .inner_margin(11.0)
                    .show(ui, |ui| {
                        ui.label(RichText::new("当前结论").size(10.0).color(MUTED));
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("未知品牌").size(18.0).color(ORANGE).strong());
                            Self::badge(ui, "图库未执行", ORANGE);
                        });
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new(
                                "系统不把未执行的品牌阶段当作零检出。确认品牌后才能进入合同计时。",
                            )
                            .size(10.0)
                            .color(MUTED),
                        );
                        ui.add_space(10.0);
                        ui.horizontal(|ui| {
                            if ui.button("确认候选").clicked() {
                                self.toast = Some("候选确认动作已记录为待接入 API".into());
                            }
                            if ui.button("标记争议").clicked() {
                                self.toast = Some("已打开争议登记面板".into());
                            }
                        });
                    });
                ui.add_space(12.0);
                Self::section_title(ui, "CONTRACT", "合同快照");
                ui.add_space(8.0);
                egui::Frame::new()
                    .fill(PANEL)
                    .stroke(Stroke::new(1.0_f32, LINE))
                    .corner_radius(6.0)
                    .inner_margin(11.0)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("当前版本").size(10.0).color(MUTED));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                Self::badge(ui, "v1 · 草稿", ORANGE);
                            });
                        });
                        ui.add_space(7.0);
                        ui.label(RichText::new("双方确认状态").size(10.0).color(MUTED));
                        ui.horizontal(|ui| {
                            Self::badge(ui, "出具人 ✓", LIME);
                            Self::badge(ui, "甲方 —", MUTED);
                            Self::badge(ui, "乙方 —", MUTED);
                        });
                        ui.add_space(8.0);
                        ui.label(RichText::new("限制").size(10.0).color(MUTED));
                        ui.label(
                            RichText::new("• 品牌阶段未执行\n• 仅覆盖当前片段\n• 未证明履约达标")
                                .size(10.0)
                                .color(ORANGE),
                        );
                    });
            });
    }

    fn draw_viewer(&mut self, ui: &mut egui::Ui) {
        let available = ui.available_size();
        let h = (available.y * 0.62).max(300.0);
        let (rect, response) =
            ui.allocate_exact_size(egui::vec2(available.x, h), egui::Sense::click());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::same(6), Color32::from_rgb(7, 10, 13));
        let mid = rect.center();
        painter.rect_filled(
            egui::Rect::from_min_max(
                rect.min + egui::vec2(0.0, h * 0.1),
                rect.max - egui::vec2(0.0, h * 0.16),
            ),
            0.0,
            Color32::from_rgb(18, 27, 32),
        );
        for i in 0..8 {
            let y = rect.top() + h * (0.25 + i as f32 * 0.045);
            painter.line_segment(
                [
                    egui::pos2(rect.left(), y),
                    egui::pos2(rect.right(), y - i as f32 * 2.0),
                ],
                Stroke::new(1.0_f32, Color32::from_rgb(25, 50, 48)),
            );
        }
        painter.rect_filled(
            egui::Rect::from_min_max(egui::pos2(rect.left(), rect.bottom() - 100.0), rect.max),
            0.0,
            Color32::from_rgb(12, 18, 22),
        );
        painter.line_segment(
            [
                egui::pos2(rect.left(), rect.bottom() - 101.0),
                egui::pos2(rect.right(), rect.bottom() - 101.0),
            ],
            Stroke::new(1.0_f32, LIME),
        );
        painter.text(
            rect.left_top() + egui::vec2(15.0, 15.0),
            egui::Align2::LEFT_TOP,
            "SOURCE / FRAME 000000009",
            FontId::monospace(10.0),
            MUTED,
        );
        painter.text(
            rect.right_top() + egui::vec2(-15.0, 15.0),
            egui::Align2::RIGHT_TOP,
            "01:04.330",
            FontId::monospace(12.0),
            TEXT,
        );
        let board = egui::Rect::from_min_max(
            egui::pos2(
                rect.left() + rect.width() * 0.25,
                rect.top() + rect.height() * 0.62,
            ),
            egui::pos2(
                rect.left() + rect.width() * 0.72,
                rect.top() + rect.height() * 0.72,
            ),
        );
        painter.rect_filled(board, 2.0, Color32::from_rgb(117, 150, 34));
        painter.rect_stroke(board, 2.0, Stroke::new(2.0_f32, LIME), StrokeKind::Inside);
        painter.text(
            board.center(),
            egui::Align2::CENTER_CENTER,
            "BOARD MASK  ·  0.87 IoU",
            FontId::monospace(10.0),
            BG,
        );
        let split = rect.left() + rect.width() * 0.5;
        painter.line_segment(
            [
                egui::pos2(split, rect.top() + 35.0),
                egui::pos2(split, rect.bottom() - 112.0),
            ],
            Stroke::new(1.0_f32, CYAN),
        );
        painter.text(
            egui::pos2(split + 10.0, rect.top() + 42.0),
            egui::Align2::LEFT_TOP,
            "ANALYSIS / OVERLAY",
            FontId::monospace(10.0),
            CYAN,
        );
        painter.text(
            mid + egui::vec2(0.0, 38.0),
            egui::Align2::CENTER_CENTER,
            "原画与分析叠图同源定位",
            FontId::proportional(15.0),
            Color32::from_rgb(190, 202, 208),
        );
        if response.clicked() {
            self.toast = Some("已定位到当前证据帧".into());
        }
    }

    fn draw_timeline(&mut self, ui: &mut egui::Ui) {
        ui.add_space(7.0);
        ui.horizontal(|ui| {
            if ui
                .small_button(if self.playing { "❚❚" } else { "▶" })
                .clicked()
            {
                self.playing = !self.playing;
            }
            if ui.small_button("◀").clicked() {
                self.time_ms = self.time_ms.saturating_sub(200);
            }
            if ui.small_button("▶").clicked() {
                self.time_ms = self.time_ms.saturating_add(200);
            }
            ui.label(
                RichText::new(format!(
                    "{:02}:{:02}.{:03}",
                    self.time_ms / 60_000,
                    (self.time_ms / 1_000) % 60,
                    self.time_ms % 1_000
                ))
                .size(17.0)
                .monospace()
                .color(TEXT),
            );
            ui.add(egui::Slider::new(&mut self.zoom, 0.5..=3.0).text("缩放"));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new("FPS 5.0  ·  PTS  ·  gap 0 ms")
                        .size(10.0)
                        .color(MUTED),
                );
            });
        });
        let (timeline, timeline_response) = ui.allocate_exact_size(
            egui::vec2(ui.available_width(), 148.0),
            egui::Sense::click(),
        );
        let p = ui.painter_at(timeline);
        p.rect_filled(timeline, 5.0, Color32::from_rgb(11, 15, 18));
        for (label, color, y) in [
            ("VIDEO / SOURCE", CYAN, 26.0),
            ("BOARD / MASK", LIME, 58.0),
            ("BRAND / REVIEW", ORANGE, 90.0),
            ("GAPS / DISPUTES", RED, 122.0),
        ] {
            p.text(
                egui::pos2(timeline.left() + 10.0, timeline.top() + y),
                egui::Align2::LEFT_CENTER,
                label,
                FontId::monospace(10.0),
                color,
            );
            let start = timeline.left() + 145.0;
            let width = (timeline.width() - 160.0) * self.zoom.min(1.0);
            for n in 0..10 {
                let x = start + width * n as f32 / 10.0;
                let rect = egui::Rect::from_min_size(
                    egui::pos2(x, timeline.top() + y - 9.0),
                    egui::vec2(width / 13.0, 18.0),
                );
                p.rect_filled(
                    rect,
                    2.0,
                    color.linear_multiply(if n == self.selected_evidence {
                        0.8
                    } else {
                        0.35
                    }),
                );
                if n == self.selected_evidence {
                    p.rect_stroke(rect, 2.0, Stroke::new(1.0_f32, color), StrokeKind::Inside);
                }
            }
        }
        if timeline_response.clicked() {
            self.selected_evidence = (self.selected_evidence + 1) % 10;
        }
    }

    fn center(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG).inner_margin(14.0))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("GER · JPN").size(19.0).color(TEXT).strong());
                    ui.label(
                        RichText::new("  /  FIFA WORLD CUP 2022  /  REVIEW 07")
                            .size(10.0)
                            .color(MUTED),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.button("导出核验报告").clicked() {
                            self.toast = Some("报告导出入口已预留".into());
                        }
                        if ui.button("保存标记").clicked() {
                            self.toast = Some("当前标记已写入本地草稿".into());
                        }
                    });
                });
                ui.add_space(10.0);
                match self.tab {
                    WorkspaceTab::Review => self.draw_viewer(ui),
                    WorkspaceTab::Timeline => {
                        ui.label(RichText::new("时间轴审查").size(18.0).color(TEXT).strong());
                        ui.add_space(8.0);
                        self.draw_timeline(ui);
                        ui.add_space(10.0);
                        ui.label(
                            RichText::new(
                                "间断、切镜和争议标记按源时间保存，系统不会跨缺口补记曝光。",
                            )
                            .size(11.0)
                            .color(MUTED),
                        );
                    }
                    WorkspaceTab::Report => {
                        ui.label(RichText::new("交付报告").size(18.0).color(TEXT).strong());
                        ui.add_space(8.0);
                        egui::Grid::new("report_grid")
                            .num_columns(2)
                            .spacing([24.0, 12.0])
                            .show(ui, |ui| {
                                for (k, v) in [
                                    ("可见栏面", "16.42 s"),
                                    ("有效品牌", "未执行"),
                                    ("等效秒数", "—"),
                                    ("覆盖完整性", "当前片段"),
                                    ("报告版本", "v1 · 草稿"),
                                    ("证据包", "未导出"),
                                ] {
                                    ui.label(RichText::new(k).color(MUTED));
                                    ui.label(RichText::new(v).color(TEXT).strong());
                                    ui.end_row();
                                }
                            });
                        ui.add_space(20.0);
                        ui.label(
                            RichText::new("报告生成前必须先核对限制、证据摘要和双方独立确认。")
                                .size(11.0)
                                .color(ORANGE),
                        );
                    }
                }
                self.draw_timeline(ui);
            });
    }

    fn bottom_status(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("status")
            .exact_height(26.0)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(9, 12, 14))
                    .inner_margin(egui::Margin::symmetric(14, 0)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("●").color(LIME).size(10.0));
                    ui.label(RichText::new("工作区已就绪").size(10.0).color(MUTED));
                    ui.separator();
                    ui.label(RichText::new("证据 09/10").size(10.0).color(MUTED));
                    ui.separator();
                    ui.label(
                        RichText::new("原始画面 · 叠图 · 掩膜")
                            .size(10.0)
                            .color(MUTED),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new("F1 帮助   Space 播放   ← → 逐帧   M 标记")
                                .size(10.0)
                                .color(MUTED),
                        );
                    });
                });
            });
    }

    fn handle_keys(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| i.key_pressed(Key::Space)) {
            self.playing = !self.playing;
        }
        if ctx.input(|i| i.key_pressed(Key::ArrowLeft)) {
            self.time_ms = self.time_ms.saturating_sub(200);
        }
        if ctx.input(|i| i.key_pressed(Key::ArrowRight)) {
            self.time_ms = self.time_ms.saturating_add(200);
        }
        if ctx.input(|i| i.key_pressed(Key::M)) {
            self.toast = Some("已创建当前时间标记".into());
        }
        if self.playing {
            self.time_ms = self.time_ms.saturating_add(33);
            ctx.request_repaint();
        }
    }
}

impl eframe::App for Desktop {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll();
        self.handle_keys(ctx);
        self.draw_header(ctx);
        self.left_rail(ctx);
        self.right_inspector(ctx);
        self.center(ctx);
        self.bottom_status(ctx);
        if let Some(message) = self.toast.clone() {
            egui::Area::new("toast".into())
                .anchor(egui::Align2::CENTER_TOP, [0.0, 66.0])
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(Color32::from_rgb(42, 52, 25))
                        .stroke(Stroke::new(1.0_f32, LIME))
                        .corner_radius(5.0)
                        .inner_margin(10.0)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("✓").color(LIME).strong());
                                ui.label(RichText::new(message).color(TEXT).size(12.0));
                                if ui.small_button("关闭").clicked() {
                                    self.toast = None;
                                }
                            });
                        });
                });
        }
    }
}
