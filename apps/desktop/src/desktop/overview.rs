use super::*;
use egui::{Color32, ScrollArea};
use odp_desktop::timeline::timecode;
use serde_json::Value;

fn ms(row: &Value, k: &str) -> String {
    row[k]
        .as_u64()
        .map(|v| format!("{:.3} 秒", v as f64 / 1000.))
        .unwrap_or_else(|| "未评估".into())
}
fn metric(ui: &mut Ui, k: &str, v: impl Into<String>, tint: Color32) {
    frame(ALT, 13, 11).corner_radius(3).show(ui, |ui| {
        ui.set_min_width(120.);
        ui.label(text(k, 12., DIM));
        ui.label(text(v, 20., tint).strong());
    });
}
pub(super) fn pair(ui: &mut Ui, label: &str, value: impl Into<String>) {
    ui.horizontal_wrapped(|ui| {
        ui.label(text(label, 12., DIM));
        ui.label(text(value, 13., TYPE));
    });
}
fn status(s: &Value, key: &str, yes: &str, no: &str) -> String {
    match s[key].as_bool() {
        Some(true) => yes,
        Some(false) => no,
        None => "未记录",
    }
    .into()
}
pub(super) fn facts(ui: &mut Ui, d: &Detail) {
    let summary = &d.job.summary;
    if d.job.source_kind == "image" {
        ui.label(text("单张图片用于空间诊断，未计时、未计价。", 14., GOLD));
    } else {
        ui.horizontal_wrapped(|ui| {
            metric(ui, "栏面可见", ms(summary, "board_visible_ms"), LIME);
            metric(ui, "观察时长", ms(summary, "observed_ms"), TYPE);
            let unassessed = summary["stages"]["logo"] == "no_model"
                || summary["stages"]["brand"] == "no_logo_model";
            let brand = if unassessed {
                "未评估".into()
            } else if d
                .report
                .as_ref()
                .is_some_and(|v| v["brands"].as_array().is_some_and(|l| !l.is_empty()))
            {
                ms(summary, "known_ms")
            } else {
                "无确认记录".into()
            };
            metric(
                ui,
                "确认品牌覆盖",
                brand,
                if unassessed { GOLD } else { AQUA },
            );
        });
    }
    ui.add_space(10.);
    caption(ui, "核查范围", "SCOPE");
    pair(
        ui,
        "采样证据",
        status(summary, "evidence_complete", "全部留存", "存在缺图"),
    );
    pair(
        ui,
        "播出覆盖",
        status(summary, "coverage_complete", "完整", "不完整"),
    );
    pair(
        ui,
        "全流程校准",
        status(summary, "calibrated", "已校准", "尚未校准"),
    );
    let media = &summary["media"];
    if let (Some(decoded), Some(declared)) = (
        media["decoded_frames"].as_u64(),
        media["declared_frames"].as_u64(),
    ) {
        pair(ui, "实际解码 / 声明帧", format!("{decoded}  /  {declared}"));
    }
    if let Some(v) = media["sampled_frames"].as_u64() {
        pair(ui, "采样点", format!("{v}"));
    }
    if let Some(limits) = summary["limitations"].as_array() {
        for note in limits.iter().filter_map(Value::as_str) {
            ui.label(text(format!("•   {note}"), 13., GOLD));
        }
    }
    ui.add_space(10.);
    caption(ui, "分析来源", "PROVENANCE");
    for (role, title) in [
        ("board", "栏面分割"),
        ("logo", "标志定位"),
        ("brand", "品牌图库"),
    ] {
        let m = &d.config["models"][role];
        let Some(id) = m["id"].as_str() else {
            pair(ui, title, "未启用");
            continue;
        };
        pair(ui, title, id);
        if let Some(v) = m["model"].as_str() {
            pair(ui, "模型", v);
        }
        if let Some(v) = m["calibration"].as_str() {
            pair(ui, "验证", v);
        }
        if let Some(n) = m["threshold"].as_f64() {
            pair(ui, "阈值", format!("{n:.4}"));
        }
        if let Some(device) = summary["runtime_devices"][role].as_str() {
            pair(ui, "实际设备", device);
        }
        if let Some(digest) = m["weights_sha256"].as_str() {
            ui.collapsing(format!("{title}权重摘要"), |ui| {
                ui.monospace(digest);
            });
        }
    }
    if let Some(digest) = summary["source_sha256"].as_str() {
        ui.collapsing("原始文件 SHA-256", |ui| {
            ui.monospace(digest);
        });
    }
}

impl Desktop {
    pub(super) fn overview_ui(&mut self, ctx: &Context) {
        egui::CentralPanel::default()
            .frame(frame(egui::Color32::from_rgb(16, 18, 20), 20, 18))
            .show(ctx, |ui| {
                ScrollArea::vertical()
                    .id_salt("results")
                    .show(ui, |ui| self.overview(ui));
            });
    }
    fn overview(&mut self, ui: &mut Ui) {
        let mut refresh = false;
        let mut save = None;
        let mut keep = false;
        let Some(d) = &self.work.detail else {
            if self.work.loading {
                ui.spinner();
                ui.label("正在读取任务…");
            } else if ui.button("重新读取任务").clicked() {
                self.open(ui.ctx(), &self.work.selected.clone())
            }
            return;
        };
        let job = &d.job;
        let id = job.id.clone();
        ui.horizontal_wrapped(|ui| {
            ui.label(text(&job.match_name, 23., TYPE).strong());
            ui.label(
                text(
                    format!("{}    /    R{:02}", job.source_label(), job.revision),
                    13.,
                    AQUA,
                )
                .monospace(),
            );
            if ui.button("刷新状态").clicked() {
                refresh = true
            }
        });
        ui.label(text(&job.title, 14., DIM));
        ui.label(text(&id, 11., DIM).monospace());
        ui.separator();
        if self.work.stale {
            ui.label(text("未能刷新，所示内容为先前读取的版本。", 13., GOLD));
        }
        if !job.done() {
            ui.add_space(15.);
            ui.label(text(job.status.label(), 20., LIME));
            if let Some(err) = &job.error {
                ui.label(text(err, 14., GOLD));
            }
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
                                    .add_enabled(job.processed_frames > 0, action("结束并出包"))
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
        } else {
            if ui
                .add(action("打开证据时间轴").min_size(vec2(144., 32.)))
                .clicked()
            {
                self.space = Space::Review;
            }
            facts(ui, d);
            ui.add_space(12.);
            caption(ui, "交付文件", "DELIVERY");
            if let Some(a) = &self.work.acceptance {
                pair(
                    ui,
                    "签认事件",
                    format!(
                        "{}   /   {}",
                        a.seq,
                        if a.state == "accepted" {
                            "双方已确认"
                        } else {
                            "尚未取得双方确认"
                        }
                    ),
                );
                if let Some(archive) = d.latest_archive(a.seq) {
                    ui.label(text(&archive.archive, 12., AQUA).monospace());
                    ui.collapsing("ZIP 文件摘要", |ui| {
                        ui.monospace(&archive.archive_sha256);
                    });
                    ui.add(
                        egui::TextEdit::singleline(&mut self.download.path)
                            .desired_width(f32::INFINITY)
                            .hint_text("留空使用系统另存为，或填写新 ZIP 文件的绝对路径"),
                    );
                    if ui
                        .add_enabled(
                            !self.download.busy && !self.work.stale,
                            action("另存核验包").min_size(vec2(152., 35.)),
                        )
                        .clicked()
                    {
                        save = Some(archive.clone())
                    }
                } else {
                    let msg = match d.export_status.as_str() {
                        "preparing" => "正在核对图片并生成归档…",
                        "failed" => "出包未完成，请检查磁盘、来源和审计记录。",
                        _ => "暂无与当前修订和签认状态一致的核验包。",
                    };
                    ui.label(text(msg, 13., GOLD));
                }
            }
        }
        if refresh {
            self.open(ui.ctx(), &id);
        }
        if keep {
            self.interrupt(ui.ctx(), id.clone(), true);
        }
        if let Some(archive) = save {
            self.save(ui.ctx(), id, archive);
        }
    }
}
