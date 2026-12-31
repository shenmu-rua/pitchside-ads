use super::*;
use egui::{ComboBox, ScrollArea, TextEdit};
use std::path::Path;

impl Input {
    pub(super) fn is_image(&self) -> bool {
        !self.stream
            && Path::new(self.file.input.trim())
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "jpg" | "jpeg" | "png"))
    }
    pub(super) fn options(&self, catalog: &Catalog) -> Result<Selection> {
        if self.stream {
            if !self.preset {
                if catalog.role != Role::Admin {
                    return Err("直链接入需要本机管理员权限。".into());
                }
                pitchside_desktop::client::validate_live(self.address.trim())?;
            } else if !catalog.streams.contains(&self.alias) {
                return Err("请从本机登记的直播源中选择一路。".into());
            }
        } else if !source::accepted(&self.file.input) {
            return Err("请选择支持的视频文件，或一张用于诊断的图片。".into());
        }
        let mut options = self.settings.clone();
        options.board = "bundle:board-main".into();
        options.logo = Some("bundle:logo-main".into());
        options.brand = catalog
            .brand
            .iter()
            .find(|b| b.id == "gallery:sponsors")
            .map(|b| b.id.clone());
        if self.gallery.is_some() && !self.stream && !self.is_image() {
            options.brand = None;
        }
        options.device = std::env::var("PITCHSIDE_GPU_INDEX").unwrap_or_else(|_| "0".into());
        options.title = self.file.title.trim().to_owned();
        options.match_id = options.match_id.trim().to_owned();
        options.match_name = options.match_name.trim().to_owned();
        if self.limit && !self.is_image() {
            options.max_duration_ms = Some((self.minutes * 60_000.).round() as u64);
        }
        if !self.is_image() && !self.price.trim().is_empty() {
            let price = self.price.trim();
            if !price.parse::<f64>().is_ok_and(|v| v.is_finite() && v > 0.)
                || !price.chars().all(|c| c.is_ascii_digit() || c == '.')
                || price
                    .split_once('.')
                    .is_some_and(|(_, d)| d.len() > 2 || d.is_empty())
            {
                return Err("请填写正数，最多保留两位小数。".into());
            }
            options.rates = Some(
                serde_json::json!([{"start_ms":0,"end_ms":options.max_duration_ms.unwrap_or(catalog.limits.max_duration_ms),"price":price,"reference_ms":30000,"currency":"CNY","source":"桌面端用户输入，全片单费率试算","scenario":true}]),
            );
        }
        options.validate()?;
        for (selected, choices) in [
            (Some(&options.board), &catalog.board),
            (options.logo.as_ref(), &catalog.logo),
            (options.brand.as_ref(), &catalog.brand),
        ] {
            if let Some(m) = selected
                && !choices.iter().any(|v| &v.id == m)
            {
                return Err("缺少出厂检测组件，请检查服务工作区。".into());
            }
        }
        if options.sample_fps > catalog.limits.max_sample_fps
            || options
                .max_duration_ms
                .is_some_and(|v| v > catalog.limits.max_duration_ms)
        {
            return Err("采样参数超出本机限制。".into());
        }
        Ok(options)
    }
}
impl Desktop {
    pub(super) fn intake_ui(&mut self, ctx: &Context) {
        let max = (ctx.screen_rect().width() * 0.30).clamp(230., 490.);
        egui::SidePanel::right("source-setup")
            .default_width(350.)
            .width_range(228.0..=max)
            .frame(frame(PANEL, 20, 24))
            .show(ctx, |ui| {
                ScrollArea::vertical()
                    .id_salt("setup")
                    .show(ui, |ui| self.configure_input(ui));
            });
        egui::CentralPanel::default()
            .frame(frame(BASE, 24, 18))
            .show(ctx, |ui| {
                ScrollArea::vertical()
                    .id_salt("source-panel")
                    .show(ui, |ui| self.source_panel(ui));
            });
    }
    fn configure_input(&mut self, ui: &mut Ui) {
        caption(ui, "本场设置", "PROJECT");
        ui.add_space(6.);
        ui.label(text("项目名称", 12., DIM));
        ui.add(
            TextEdit::singleline(&mut self.input.file.title)
                .desired_width(f32::INFINITY)
                .hint_text(if self.input.stream {
                    "留空自动生成直播片段名称"
                } else {
                    "例如 葡萄牙 vs 西班牙 · 上半场"
                })
                .char_limit(200),
        );
        ui.add_space(10.);
        ui.label(text("品牌图库", 12., DIM));
        if self.input.stream && self.input.preset {
            ui.label("预设源使用服务默认图库");
        } else {
            let name = self
                .input
                .gallery
                .as_ref()
                .and_then(|p| p.file_name())
                .map(|v| v.to_string_lossy().into_owned());
            frame(ALT, 10, 9).corner_radius(7).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.add(
                    egui::Label::new(
                        text(name.as_deref().unwrap_or("服务默认图库"), 14., TYPE).strong(),
                    )
                    .truncate(),
                );
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(
                            !self.working && !self.input.picking,
                            egui::Button::new(if name.is_some() {
                                "更换图库"
                            } else {
                                "＋  导入 ZIP"
                            }),
                        )
                        .clicked()
                    {
                        self.input.picking = true;
                        self.worker(ui.ctx(), || Event::Gallery(source::browse_kind(true)));
                    }
                    if name.is_some() && ui.small_button("移除").clicked() {
                        self.input.gallery = None;
                    }
                });
            });
            ui.label(text(
                if self.input.stream || self.input.is_image() {
                    "拖入含 gallery.json 和 PNG 的 ZIP，用于标志定位。"
                } else {
                    "导入 ZIP 后用本场模板与标志框联合识别，跳过三模型补检。结果仅供复核试算。"
                },
                12.,
                DIM,
            ));
        }
        ui.add_space(8.);
        if !self.input.is_image() {
            ui.label(text("情景单价    /    元每 30 秒", 12., DIM));
            ui.add(
                TextEdit::singleline(&mut self.input.price)
                    .hint_text("可选，留空只计等效秒数")
                    .char_limit(13)
                    .desired_width(f32::INFINITY),
            );
            ui.add_space(6.);
        }
        caption(ui, "分析引擎", "CUDA");
        ui.horizontal(|ui| {
            ui.label(text("●   GPU 加速", 14., LIME).strong());
            ui.label(text("双模型  /  出厂预设", 12., DIM));
        });
        let Some(catalog) = self.connection.catalog.as_ref() else {
            ui.label(text("尚未连接本机分析服务", 13., GOLD));
            if ui.button("检查连接").clicked() {
                self.show_service = true;
            }
            return;
        };
        if self.input.gallery.is_none() && !catalog.brand.iter().any(|b| b.id == "gallery:sponsors")
        {
            ui.label(text("未配置品牌检索库，检出需人工归属后计时。", 12., GOLD));
        }
        ui.collapsing("采样与比赛信息", |ui| {
            ui.add(
                TextEdit::singleline(&mut self.input.settings.match_name)
                    .hint_text("比赛名称")
                    .char_limit(200),
            );
            ui.add(
                TextEdit::singleline(&mut self.input.settings.match_id)
                    .hint_text("比赛编号")
                    .char_limit(100),
            );
            if !self.input.is_image() {
                let limits = &catalog.limits;
                ui.label(text("目标采样率    /    帧每秒", 12., DIM));
                ui.add(
                    egui::Slider::new(
                        &mut self.input.settings.sample_fps,
                        0.1..=limits.max_sample_fps.max(0.1),
                    )
                    .logarithmic(true)
                    .max_decimals(2),
                );
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut self.input.limit, "限制分析时长");
                    if self.input.limit {
                        ui.add(
                            egui::DragValue::new(&mut self.input.minutes)
                                .speed(0.2)
                                .range(0.1..=(limits.max_duration_ms as f64 / 60000.).max(0.1))
                                .suffix(" 分钟"),
                        );
                    }
                });
                ui.label(text(
                    format!(
                        "切镜与断档会追加采样。最多保留 {} 个样本，证据上限 {} MiB。",
                        limits.max_frames,
                        limits.max_evidence_bytes / 1048576
                    ),
                    11.,
                    DIM,
                ));
            } else {
                ui.label(text("单张图片仅作诊断，没有时长与计价结果。", 12., GOLD));
            }
        });
        ui.add_space(10.);
        let r = self.input.options(catalog);
        let ready = catalog.role.can_write() && r.is_ok() && !self.working && !self.work.loading;
        let label = if self.working {
            "正在提交…"
        } else if self.input.stream {
            "启动直播分析"
        } else if self.input.is_image() {
            "提交单帧诊断"
        } else {
            "开始分析     →"
        };
        if ui
            .add_enabled(
                ready,
                action(label).min_size(vec2(ui.available_width(), 44.)),
            )
            .clicked()
        {
            self.submit(ui.ctx());
        }
        if !self.connection.write() {
            ui.label(text(
                "当前连接只能查看。请使用具有写入权限的令牌重新连接。",
                12.,
                GOLD,
            ));
            if ui.button("更换连接令牌").clicked() {
                self.show_service = true;
            }
        } else if let Err(e) = r {
            ui.label(text(e, 12., DIM));
        }
    }

    fn source_panel(&mut self, ui: &mut Ui) {
        let mut focus_url = false;
        ui.horizontal_wrapped(|ui| {
            if ui
                .selectable_label(!self.input.stream, "本机录像")
                .clicked()
            {
                self.input.stream = false;
            }
            if ui.selectable_label(self.input.stream, "直播 URL").clicked() {
                self.input.stream = true;
                self.input.preset = false;
                focus_url = true;
            }
        });
        let w = ui.available_width().min(790.);
        ui.add_space(((ui.available_height() - 430.) * 0.36).max(12.));
        ui.vertical_centered(|ui| {
            ui.label(text("P I T C H S I D E     /     0 1", 11., AQUA).monospace());
            ui.add_space(6.);
            let size = if w > 400. { 30. } else { 22. };
            if !self.input.stream {
                ui.label(
                    text(
                        if self.input.file.input.is_empty() {
                            "导入比赛录像"
                        } else {
                            "准备分析"
                        },
                        size,
                        TYPE,
                    )
                    .strong(),
                );
                ui.label(text("分析品牌曝光，逐帧复核，导出媒体价值报告", 14., DIM));
                ui.add_space(16.);
                if studio::pitch(ui, w, self.input.file.input.is_empty()) && !self.input.picking {
                    self.pick(ui.ctx());
                }
                ui.add_space(12.);
            }
            if self.input.stream {
                ui.label(text("接入比赛直播", size, TYPE).strong());
                ui.label(text(
                    "仅接入你有权分析的媒体流，比赛网页链接无法直接播放。",
                    13.,
                    DIM,
                ));
                ui.add_space(24.);
                let aliases = self
                    .connection
                    .catalog
                    .as_ref()
                    .map(|c| c.streams.as_slice())
                    .unwrap_or_default();
                if !aliases.is_empty() {
                    ui.horizontal(|ui| {
                        focus_url |= ui
                            .selectable_value(&mut self.input.preset, false, "输入 URL")
                            .clicked();
                        ui.selectable_value(&mut self.input.preset, true, "已登记的信号");
                    });
                } else {
                    self.input.preset = false;
                }
                if self.input.preset {
                    ComboBox::from_id_salt("source-alias")
                        .selected_text(if self.input.alias.is_empty() {
                            "选择来源"
                        } else {
                            &self.input.alias
                        })
                        .width(w.min(360.))
                        .show_ui(ui, |ui| {
                            for id in aliases {
                                ui.selectable_value(&mut self.input.alias, id.clone(), id);
                            }
                        });
                } else {
                    let width = (w - 12.).clamp(160., 660.);
                    frame(PANEL, 16, 18).corner_radius(12).show(ui, |ui| {
                        ui.set_width(width - 32.);
                        ui.with_layout(Layout::top_down(Align::Min), |ui| {
                            ui.label(text("直播 URL", 14., AQUA).strong());
                            let address = ui.add(
                                TextEdit::singleline(&mut self.input.address)
                                    .desired_width(f32::INFINITY)
                                    .margin(egui::Margin::symmetric(12, 12))
                                    .char_limit(2048)
                                    .hint_text("https://example.com/live/index.m3u8"),
                            );
                            if focus_url {
                                address.request_focus();
                            }
                            ui.label(text("HTTP   /   HTTPS   /   RTSP", 12., TYPE).monospace());
                            ui.label(text(
                                "请使用可信直链，不含账号、密码或查询参数。地址仅本次使用。",
                                12.,
                                DIM,
                            ));
                        });
                    });
                }
                ui.add_space(15.);
                ui.label(text(
                    "开始后可预览最新采样。结束并保留后进入时间轴复核。",
                    13.,
                    DIM,
                ));
            } else {
                ui.add_space(12.);
                if ui
                    .add_enabled(
                        !self.input.picking && !self.working,
                        action(if self.input.file.input.is_empty() {
                            "选择录像     Ctrl + O"
                        } else {
                            "更换录像     Ctrl + O"
                        })
                        .min_size(vec2(202., 42.)),
                    )
                    .clicked()
                {
                    self.pick(ui.ctx());
                }
                ui.label(text("MP4   MOV   M4V   WEBM   MKV   AVI", 11., DIM).monospace());
                ui.add_space(8.);
                let field = ui.add(
                    TextEdit::singleline(&mut self.input.file.input)
                        .desired_width(w - 14.)
                        .hint_text("粘贴本机文件的完整路径"),
                );
                if field.changed() {
                    self.input.file.warning = None;
                }
                if let Some(ref warning) = self.input.file.warning {
                    ui.label(text(warning, 12., GOLD));
                }
                if self.demo.available() {
                    ui.add_space(12.);
                    if ui
                        .add_enabled(
                            !self.working && !self.input.picking,
                            egui::Button::new(text(
                                "离线演示    /    葡萄牙 vs 西班牙    →",
                                14.,
                                AQUA,
                            ))
                            .min_size(vec2(260., 36.)),
                        )
                        .clicked()
                    {
                        self.demo.open(ui.ctx());
                    }
                }
            }
            ui.add_space(12.);
        });
    }
}
