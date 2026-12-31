//! Detail pages operate on the selected report revision. No score is invented for an inactive stage.
use super::*;
use pitchside_desktop::timeline::Sample;

fn label(v: &Value) -> &str {
    v.as_str().unwrap_or("—")
}
pub(super) fn provenance(ui: &mut Ui, d: &Detail) {
    let summary = &d.job.summary;
    caption(ui, "素材标识", "SOURCE");
    pair(ui, "任务", &d.job.id);
    pair(ui, "比赛", &d.job.match_id);
    pair(ui, "播出", &d.job.video_id);
    pair(ui, "时间基准", label(&summary["media"]["time_base"]));
    pair(ui, "结束原因", label(&summary["media"]["stop_reason"]));
    pair(
        ui,
        "直播断流 / 重连",
        format!(
            "{} / {}",
            count(&summary["media"]["disconnects"]),
            count(&summary["media"]["reconnects"])
        ),
    );
    let report = d.report.as_ref().unwrap_or(&Value::Null);
    for (key, value) in [
        ("源文件 SHA-256", &summary["source_sha256"]),
        ("采样清单 SHA-256", &summary["frames_sha256"]),
        ("规则指纹", &report["rules_fp"]),
        ("费率指纹", &report["rates_fp"]),
    ] {
        if let Some(s) = value.as_str() {
            digest(ui, key, s);
        } else {
            pair(ui, key, "未记录");
        }
    }
    caption(ui, "模型与阈值", "MODELS");
    for (role, title) in [
        ("board", "栏面分割"),
        ("logo", "标志定位"),
        ("brand", "品牌图库"),
    ] {
        let model = &d.config["models"][role];
        if role == "brand" && d.config["board_logos"]["match_marks"] == true {
            pair(ui, title, "本场商业模板 · 仅供试算");
            pair(
                ui,
                "图库 SHA-256",
                label(&d.config["board_logos"]["marks_sha256"]),
            );
            continue;
        }
        let Some(id) = model["id"].as_str() else {
            pair(ui, title, "未启用");
            continue;
        };
        frame(PANEL, 12, 10).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            pair(ui, title, id);
            for (key, name) in [
                ("model", "训练"),
                ("arch", "结构"),
                ("dataset", "数据集"),
                ("calibration", "验证"),
                ("thresholds_from", "阈值来源"),
                ("part", "划分"),
            ] {
                if let Some(value) = model[key].as_str() {
                    pair(ui, name, value);
                }
            }
            if let Some(v) = model["threshold"].as_f64() {
                pair(ui, "阈值", format!("{v:.5}"));
            }
            if let Some(device) = summary["runtime_devices"][role].as_str() {
                pair(ui, "实际设备", device);
            }
            ui.push_id(role, |ui| {
                ui.collapsing("文件与划分摘要", |ui| {
                    for (key, name) in [
                        ("weights_sha256", "权重"),
                        ("manifest_sha256", "清单"),
                        ("card_sha256", "模型卡"),
                        ("calibration_sha256", "验证"),
                        ("dataset_fp", "数据集"),
                        ("split_fp", "划分"),
                    ] {
                        if let Some(value) = model[key].as_str() {
                            digest(ui, name, value);
                        }
                    }
                });
            });
        });
    }
    caption(ui, "操作记录", &format!("{}  EVENTS", d.audit.len()));
    for item in d.audit.iter().rev() {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                text(
                    format!("#{}   {}", count(&item["seq"]), label(&item["at"])),
                    12.,
                    DIM,
                )
                .monospace(),
            );
            ui.label(text(label(&item["action"]), 13., AQUA));
            ui.label(text(label(&item["operator"]), 13., TYPE));
            if let Some(r) = item["revision"].as_u64() {
                ui.label(text(format!("R{r:02}"), 11., DIM));
            }
        });
        if item["action"] != "exported"
            && let Some(why) = item["reason"].as_str().filter(|s| !s.is_empty())
        {
            ui.label(text(why, 12., DIM));
        }
    }
}
fn digest(ui: &mut Ui, key: &str, value: &str) {
    ui.horizontal_wrapped(|ui| {
        ui.label(text(key, 12., DIM));
        if ui.small_button("复制").clicked() {
            ui.ctx().copy_text(value.to_owned());
        }
        ui.add(egui::Label::new(text(value, 11., TYPE).monospace()).wrap());
    });
}
fn test(index: usize, f: &Sample, prev: Option<&Sample>) -> bool {
    match index {
        1 => !f.has_evidence(),
        2 => f.gap_before_ms > 0 || prev.is_some_and(|p| p.end_ms < f.start_ms),
        3 => f.end_estimated,
        4 => f.needs_review(),
        5 => !f.board_visible,
        6 => prev.is_some_and(|p| p.cut_id != f.cut_id),
        7 => !f.logos.is_empty(),
        _ => true,
    }
}
pub(super) fn checks(ui: &mut Ui, review: &review::Review, issue: &mut usize, out: &mut Response) {
    let Some(t) = &review.monitor.timeline else {
        if let Some(msg) = &review.monitor.error {
            ui.label(text(msg, 13., GOLD));
            out.retry = ui.button("重读采样").clicked();
        } else {
            ui.spinner();
        }
        return;
    };
    let frames = t.frames();
    ui.horizontal_wrapped(|ui| {
        for (index, title) in [
            "全部采样",
            "缺图",
            "间断后",
            "尾端估时",
            "原始待识别",
            "未检出栏面",
            "切镜",
            "含标志候选",
        ]
        .iter()
        .enumerate()
        {
            ui.selectable_value(issue, index, *title);
        }
    });
    let show: Vec<&Sample> = frames
        .iter()
        .enumerate()
        .filter_map(|(i, f)| test(*issue, f, i.checked_sub(1).map(|j| &frames[j])).then_some(f))
        .collect();
    caption(
        ui,
        "原始采样 · 单击时间定位",
        &format!("{} / {}", show.len(), frames.len()),
    );
    ui.label(text(
        "本表保留模型原始观察。人工复核后的品牌归属请查当前修订。",
        12.,
        DIM,
    ));
    let wide = ui.available_width() > 690.;
    let narrow = ui.available_width() < 510.;
    ui.push_id(*issue, |ui| {
        ScrollArea::vertical()
            .id_salt("checklist")
            .max_height(515.)
            .auto_shrink([false, true])
            .show_rows(ui, 25., show.len(), |ui, range| {
                for index in range {
                    let f = show[index];
                    ui.horizontal(|ui| {
                        let time = if t.is_still() {
                            "原始图".into()
                        } else {
                            timecode(f.start_ms)
                        };
                        if ui
                            .add_sized(
                                vec2(123., 24.),
                                egui::Button::new(text(time, 12., AQUA).monospace()),
                            )
                            .clicked()
                        {
                            out.at = Some(f.start_ms);
                        }
                        ui.label(text(format!("F{:06}", f.frame_index), 12., TYPE).monospace());
                        ui.label(
                            text(
                                format!("{:>7.3} %", 100. * f.area_ratio),
                                12.,
                                if f.board_visible { LIME } else { DIM },
                            )
                            .monospace(),
                        );
                        if !narrow {
                            ui.label(text(format!("候选 {:02}", f.logos.len()), 12., DIM));
                        }
                        if wide {
                            ui.label(
                                text(format!("+{:05} ms", f.end_ms - f.start_ms), 12., DIM)
                                    .monospace(),
                            );
                        }
                        ui.label(text(
                            if f.has_evidence() { "齐全" } else { "缺图" },
                            12.,
                            if f.has_evidence() { AQUA } else { GOLD },
                        ));
                        if f.end_estimated {
                            ui.label(text("估时", 12., GOLD));
                        }
                        if f.gap_before_ms > 0 && !narrow {
                            ui.label(text("间断", 12., GOLD));
                        }
                    });
                }
            });
    });
}
pub(super) fn brands(ui: &mut Ui, d: &Detail, filter: &mut String, out: &mut Response) {
    let Some(r) = &d.report else {
        ui.label("暂无报告。");
        return;
    };
    if d.job.source_kind == "image" {
        ui.label("单图只查看原始候选，不核算曝光。");
        return;
    }
    let s = &d.job.summary;
    let state = attribution(s, r);
    let explain = match state {
        Attribution::NoLogo => "尚未执行标志定位。栏面可见不能推断具体品牌露出。",
        Attribution::NoGallery => {
            "没有启用品牌图库。原始定位候选可供人工复核，未检索时长独立记录。"
        }
        Attribution::Manual => "未启用自动检索，品牌归属来自人工复核。",
        Attribution::Search => {
            "品牌有效时长按本版规则筛选。同屏多个品牌可重叠，合计不能代替去重覆盖。"
        }
        Attribution::Unspecified => "未取得完整识别方式，请核查生产配置。",
    };
    ui.label(text(explain, 13., GOLD));
    let listed = rows(&r["brands"]);
    if state == Attribution::Search || state == Attribution::Manual {
        pair(ui, "有效去重覆盖", ms(r, "known_ms"));
        pair(ui, "未知候选覆盖", ms(r, "unknown_ms"));
    }
    pair(ui, "原始未检索时长", ms(s, "unsearched_ms"));
    pair(ui, "规则版本", label(&r["rules"]["version"]));
    if !listed.is_empty() {
        ui.add(
            egui::TextEdit::singleline(filter)
                .hint_text("按品牌 ID 搜索")
                .desired_width(320.)
                .char_limit(200),
        );
        let query = filter.trim().to_lowercase();
        for brand in listed
            .iter()
            .filter(|b| label(&b["brand_id"]).to_lowercase().contains(&query))
        {
            let name = label(&brand["brand_id"]);
            frame(PANEL, 14, 12).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.label(text(name, 16., LIME).strong());
                    ui.label(text(format!("{} 个区间", count(&brand["count"])), 12., DIM));
                    ui.label(text(valuation(&brand["valuation"]), 13., AQUA));
                });
                pair(
                    ui,
                    "有效 / 等效",
                    format!(
                        "{}   /   {}",
                        ms(brand, "duration_ms"),
                        ms(brand, "equivalent_ms")
                    ),
                );
                pair(ui, "费率覆盖", ms(&brand["valuation"], "priced_ms"));
                ui.push_id(name, |ui| {
                    ui.collapsing("展开区间与取证记录", |ui| {
                        for (i, row) in rows(&brand["intervals"]).iter().enumerate() {
                            let (Some(a), Some(b)) =
                                (row["start_ms"].as_u64(), row["end_ms"].as_u64())
                            else {
                                continue;
                            };
                            ui.horizontal_wrapped(|ui| {
                                if ui
                                    .button(
                                        text(
                                            format!("{}  –  {}", timecode(a), timecode(b)),
                                            12.,
                                            AQUA,
                                        )
                                        .monospace(),
                                    )
                                    .clicked()
                                {
                                    out.at = Some(a);
                                }
                                ui.label(text(
                                    format!(
                                        "等效 {}    /    {} 条证据",
                                        ms(row, "equivalent_ms"),
                                        rows(&row["evidence_refs"]).len()
                                    ),
                                    12.,
                                    DIM,
                                ));
                            });
                            ui.push_id(i, |ui| {
                                ui.collapsing("分段权重与入选候选", |ui| {
                                    for seg in rows(&row["segments"]) {
                                        if let Some(ms) = seg["start_ms"].as_u64()
                                            && ui.small_button(timecode(ms)).clicked()
                                        {
                                            out.at = Some(ms);
                                        }
                                        pair(ui, "候选", label(&seg["candidate_id"]));
                                        if let Some(q) = seg["quality"].as_f64() {
                                            pair(ui, "综合权重", format!("{q:.4}"));
                                        }
                                        let w = &seg["weights"];
                                        pair(
                                            ui,
                                            "面积 / 位置 / 清晰 / 干扰",
                                            ["area", "position", "clarity", "clutter"]
                                                .map(|k| {
                                                    w[k].as_f64().map_or_else(
                                                        || "—".into(),
                                                        |x| format!("{x:.3}"),
                                                    )
                                                })
                                                .join("  /  "),
                                        );
                                        ui.separator();
                                    }
                                });
                            });
                        }
                    });
                });
            });
        }
    } else if state == Attribution::Search || state == Attribution::Manual {
        ui.label(text("此修订没有符合当前规则的有效品牌区间。", 14., TYPE));
    }
    if state != Attribution::NoLogo && state != Attribution::Unspecified {
        for (key, title) in [
            ("unknown", "未知候选分段"),
            ("filtered", "已过滤分段"),
            ("short", "过短区间"),
            ("reviews", "人工复核记录"),
        ] {
            let items = rows(&r[key]);
            ui.collapsing(format!("{title}   {}", items.len()), |ui| {
                for item in items {
                    ui.horizontal_wrapped(|ui| {
                        if let Some(at) = item["start_ms"].as_u64()
                            && ui.small_button(timecode(at)).clicked()
                        {
                            out.at = Some(at);
                        }
                        ui.label(text(
                            item["candidate_id"]
                                .as_str()
                                .or_else(|| item["brand_id"].as_str())
                                .unwrap_or("—"),
                            12.,
                            TYPE,
                        ));
                        for reason in rows(&item["reasons"]).iter().filter_map(Value::as_str) {
                            ui.label(text(reason, 12., GOLD));
                        }
                        if let Some(reason) = item["reason"].as_str() {
                            ui.label(text(reason, 12., DIM));
                        }
                    });
                }
            });
        }
    }
}
pub(super) fn output(
    ui: &mut Ui,
    d: &Detail,
    a: &Acceptance,
    download: &mut Download,
    enabled: bool,
    out: &mut Response,
) {
    caption(
        ui,
        "交付版本",
        &format!("R{:02}    /    E{:02}", d.job.revision, a.seq),
    );
    contracts::trio(ui, d, a);
    ui.label(text(
        "只提供匹配当前报告和签认事件的核验包。另存时复核 ZIP 摘要，不覆盖已有文件。",
        12.,
        DIM,
    ));
    if let Some(archive) = d.latest_archive(a.seq) {
        pair(ui, "文件", &archive.archive);
        digest(ui, "ZIP SHA-256", &archive.archive_sha256);
        ui.add(
            egui::TextEdit::singleline(&mut download.path)
                .desired_width(f32::INFINITY)
                .hint_text("留空使用系统另存为，或填写新 ZIP 文件的绝对路径"),
        );
        if ui
            .add_enabled(
                !download.busy && enabled,
                action("  另存核验包  ").min_size(vec2(152., 35.)),
            )
            .clicked()
        {
            out.save = Some(archive.clone());
        }
    } else {
        let msg = match d.export_status.as_str() {
            "preparing" => "正在核对图片并生成归档…",
            "failed" => "出包未完成，请检查磁盘、来源和审计记录。",
            _ => "当前签认状态下暂无匹配的核验包。",
        };
        ui.label(text(msg, 13., GOLD));
    }
    ui.add_space(7.);
    caption(ui, "历次归档", &format!("{}  EXPORTS", d.exports.len()));
    for old in d.exports.iter().rev() {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                text(
                    format!("R{:02}   E{:02}", old.revision, old.acceptance_seq),
                    12.,
                    AQUA,
                )
                .monospace(),
            );
            ui.label(text(&old.archive, 12., TYPE).monospace());
            if old.revision != d.job.revision || old.acceptance_seq != a.seq {
                ui.label(text("历史存档", 12., DIM));
            }
        });
    }
}
