use super::*;
use egui::{ComboBox, RichText, ScrollArea, TextEdit};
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
            if !catalog.streams.contains(&self.alias) {
                return Err("请从本机登记的直播源中选择一路。".into());
            }
        } else if !source::accepted(&self.file.input) {
            return Err("请选择支持的视频文件，或一张用于诊断的图片。".into());
        }
        let mut options = self.settings.clone();
        options.title = self.file.title.trim().to_owned();
        options.match_id = options.match_id.trim().to_owned();
        options.match_name = options.match_name.trim().to_owned();
        if self.limit && !self.is_image() {
            options.max_duration_ms = Some((self.minutes * 60_000.).round() as u64);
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
                return Err("选定的模型已不在本机目录，需重新选择。".into());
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
fn choice(
    ui: &mut Ui,
    label: &str,
    items: &[Choice],
    current: &mut String,
    search: &str,
    required: bool,
) {
    ui.label(text(format!("{label}    /    {}", items.len()), 12., DIM));
    let selected = items.iter().find(|o| &o.id == current);
    let placeholder = if items.is_empty() {
        "没有可用来源"
    } else if required {
        "选择验证记录"
    } else {
        "不启用"
    };
    ComboBox::from_id_salt(label)
        .selected_text(selected.map_or(placeholder, Choice::title))
        .width(ui.available_width())
        .truncate()
        .show_ui(ui, |ui| {
            ui.set_max_width(420.);
            if !required {
                ui.selectable_value(current, String::new(), "不启用");
            }
            let mut found = false;
            for o in items {
                if !search.is_empty()
                    && !format!(
                        "{} {} {}",
                        o.id,
                        o.title(),
                        o.model.as_deref().unwrap_or_default()
                    )
                    .to_lowercase()
                    .contains(search)
                {
                    continue;
                }
                found = true;
                let title = o.title();
                ui.selectable_value(current, o.id.clone(), title)
                    .on_hover_text(format!(
                        "{}\n{}",
                        o.id,
                        o.model.as_deref().unwrap_or_default()
                    ));
            }
            if !found {
                ui.label(text("没有匹配记录", 12., DIM));
            }
        });
    if let Some(m) = items.iter().find(|o| &o.id == current) {
        ui.add(egui::Label::new(text(&m.id, 11., AQUA).monospace()).truncate())
            .on_hover_text(&m.id);
        if let (Some(n), Some(t)) = (m.imgsz, m.threshold) {
            ui.label(text(format!("输入 {n}    /    验证阈值 {t:.3}"), 12., DIM));
        }
    }
}
fn optional(ui: &mut Ui, label: &str, items: &[Choice], active: &mut Option<String>) {
    let mut id = active.clone().unwrap_or_default();
    choice(ui, label, items, &mut id, "", false);
    *active = (!id.is_empty()).then_some(id);
}

impl Desktop {
    pub(super) fn intake_ui(&mut self, ctx: &Context) {
        let max = (ctx.screen_rect().width() * 0.30).clamp(230., 490.);
        egui::SidePanel::right("source-setup")
            .default_width(322.)
            .width_range(228.0..=max)
            .frame(frame(PANEL, 15, 14))
            .show(ctx, |ui| {
                ScrollArea::vertical()
                    .id_salt("setup")
                    .show(ui, |ui| self.configure_input(ui));
            });
        egui::CentralPanel::default()
            .frame(frame(egui::Color32::from_rgb(16, 18, 20), 20, 14))
            .show(ctx, |ui| {
                ScrollArea::vertical()
                    .id_salt("source-panel")
                    .show(ui, |ui| self.source_panel(ui));
            });
    }
    fn configure_input(&mut self, ui: &mut Ui) {
        caption(ui, "分析设置", "SOURCE");
        let Some(catalog) = self.connection.catalog.as_ref() else {
            ui.label(text("连接本机服务后，选择经过验证的模型。", 13., DIM));
            if ui.button("查看连接").clicked() {
                self.show_service = true
            }
            return;
        };
        if catalog.board.is_empty() {
            ui.label(text("没有可用的栏面模型。请核对本机服务的工作区，确认已有通过掩膜验证的模型后重新连接。", 13., GOLD));
            if ui.button("检查服务连接").clicked() {
                self.show_service = true;
            }
            return;
        }
        let settings = &mut self.input.settings;
        ui.add(
            TextEdit::singleline(&mut self.input.search)
                .hint_text("搜索栏面结构、训练或验证编号")
                .desired_width(f32::INFINITY),
        );
        let search = self.input.search.trim().to_lowercase();
        choice(
            ui,
            "栏面分割",
            &catalog.board,
            &mut settings.board,
            &search,
            true,
        );
        optional(ui, "标志定位", &catalog.logo, &mut settings.logo);
        if settings.logo.is_none() {
            settings.brand = None;
        }
        ui.add_enabled_ui(settings.logo.is_some(), |ui| {
            optional(ui, "品牌图库", &catalog.brand, &mut settings.brand)
        });
        if settings.logo.is_none() {
            ui.label(text("当前仅分析栏面，品牌计时与估值未启用。", 12., GOLD));
        } else if settings.brand.is_none() {
            ui.label(text("保留候选以供复核，未启用自动品牌归属。", 12., GOLD));
        } else if catalog.services.get("vote_review") == Some(&true) {
            ui.label(text("三模型补检已配置", 13., AQUA).strong());
            ui.label(text(
                "保留原检出，新增框需复核后才能计时。补检会增加推理时间和显存占用。",
                12.,
                DIM,
            ));
        }
        ui.add_space(7.);
        caption(ui, "运行参数", "ENGINE");
        ui.horizontal(|ui| {
            ui.label(text("设备", 12., DIM));
            ui.selectable_value(&mut settings.device, "cpu".into(), "CPU");
            if ui
                .selectable_label(settings.device != "cpu", "GPU")
                .clicked()
                && settings.device == "cpu"
            {
                settings.device = "0".into();
            }
            if settings.device != "cpu" {
                ui.add(
                    TextEdit::singleline(&mut settings.device)
                        .desired_width(34.)
                        .char_limit(4),
                )
                .on_hover_text("本机显卡编号");
            }
        });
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
            "开始分析并生成报告"
        };
        if ui
            .add_enabled(
                ready,
                action(label).min_size(vec2(ui.available_width(), 38.)),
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
        ui.horizontal_wrapped(|ui| {
            if ui
                .selectable_label(!self.input.stream, "本机录像")
                .clicked()
            {
                self.input.stream = false;
            }
            if ui.selectable_label(self.input.stream, "授权直播").clicked() {
                self.input.stream = true;
            }
        });
        let w = ui.available_width().min(650.);
        let y = ((ui.available_height() - 530.) * 0.38).max(18.);
        ui.add_space(y);
        ui.vertical_centered(|ui| {
            dotted_pitch(ui, w.clamp(96., 232.));
            ui.add_space(10.);
            let size = if w > 350. { 27. } else { 21. };
            if self.input.stream {
                ui.label(text("接入直播信号", size, TYPE).strong());
                ui.label(text(
                    "仅显示服务端登记的来源，地址不会进入本机历史。",
                    13.,
                    DIM,
                ));
                let aliases = self
                    .connection
                    .catalog
                    .as_ref()
                    .map(|v| v.streams.as_slice())
                    .unwrap_or_default();
                if aliases.is_empty() {
                    ui.label(text(
                        "尚无可用直播源。可切换到本机录像继续工作。",
                        13.,
                        GOLD,
                    ));
                } else {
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
                    ui.label(text("结束直播时，可保留已分析片段并出具核验包。", 12., DIM));
                }
            } else {
                ui.label(text("导入播出素材", size, TYPE).strong());
                ui.label(text("把比赛录像拖到工作区，或从本机选择文件", 13., DIM));
                ui.add_space(12.);
                if ui
                    .add_enabled(
                        !self.input.picking && !self.working,
                        action("选择录像     Ctrl + O").min_size(vec2(174., 36.)),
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
            }
            ui.add_space(12.);
            ui.allocate_ui_with_layout(vec2(w, 0.), Layout::top_down(Align::Min), |ui| {
                ui.set_max_width(w);
                ui.label(RichText::new("播出登记").size(13.).strong());
                ui.add(
                    TextEdit::singleline(&mut self.input.file.title)
                        .desired_width(f32::INFINITY)
                        .hint_text("播出名称，留空按来源命名")
                        .char_limit(200),
                );
                ui.add(
                    TextEdit::singleline(&mut self.input.settings.match_name)
                        .desired_width(f32::INFINITY)
                        .hint_text("比赛名称，可选")
                        .char_limit(200),
                );
                ui.add(
                    TextEdit::singleline(&mut self.input.settings.match_id)
                        .desired_width(f32::INFINITY)
                        .hint_text("比赛编号，可选")
                        .char_limit(200),
                );
                ui.label(text(
                    "同一比赛的不同播出版本可共用比赛编号。每份素材保留独立任务、证据和修订。",
                    12.,
                    DIM,
                ));
            });
        });
    }
}
