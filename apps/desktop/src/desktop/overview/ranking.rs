//! Navigate the current server revision, keeping raw findings and corrected intervals distinct.
use super::*;

struct Entry<'a> {
    name: &'a str,
    duration: u64,
    start: Option<u64>,
}

fn first_interval(items: &Value) -> Option<u64> {
    rows(items)
        .iter()
        .filter_map(|row| {
            let start = row["start_ms"].as_u64()?;
            (row["end_ms"].as_u64()? > start).then_some(start)
        })
        .min()
}

fn leaders(report: &Value) -> Vec<Entry<'_>> {
    let mut list: Vec<_> = rows(&report["brands"])
        .iter()
        .filter_map(|brand| {
            let duration = brand["duration_ms"].as_u64()?;
            let name = brand["brand_id"].as_str()?.trim();
            (duration > 0 && !name.is_empty()).then(|| Entry {
                name,
                duration,
                start: first_interval(&brand["intervals"]),
            })
        })
        .collect();
    list.sort_unstable_by_key(|row| (std::cmp::Reverse(row.duration), row.name));
    list.truncate(5);
    list
}

fn jump(ui: &mut Ui, t: Option<&Timeline>, at: Option<u64>, out: &mut Response) {
    let Some(at) = at.filter(|&at| t.is_some_and(|t| t.index_at(at).is_some())) else {
        ui.label(text(
            if t.is_none() {
                "等待读取采样"
            } else {
                "无对应采样"
            },
            12.,
            DIM,
        ));
        return;
    };
    if ui
        .button(text(timecode(at), 12., AQUA).monospace())
        .on_hover_text("查看原始采样与叠图")
        .clicked()
    {
        out.at = Some(at);
    }
}

pub(super) fn show(ui: &mut Ui, d: &Detail, t: Option<&Timeline>, out: &mut Response) {
    let Some(report) = &d.report else { return };
    let summary = &d.job.summary;
    let ranked = leaders(report);
    let gap = summary["gap_ms"].as_u64().is_some_and(|v| v > 0);
    let unknown = report["unknown_ms"].as_u64().is_some_and(|v| v > 0);
    if ranked.is_empty() && !gap && !unknown {
        return;
    }
    frame(PANEL, 14, 12).corner_radius(2).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        caption(ui, "曝光与复核定位", &format!("R{:02}", d.job.revision));
        if let Some(first) = ranked.first() {
            ui.label(text(
                "按本版有效时长展示前五个品牌。点击时间码查看首个有效区间，同屏时长可能重叠。",
                12.,
                DIM,
            ));
            let width = ui.available_width();
            for (i, r) in ranked.iter().enumerate() {
                ui.horizontal_wrapped(|ui| {
                    ui.label(text(format!("{:02}", i + 1), 12., DIM).monospace());
                    ui.add_sized(
                        vec2((width * 0.23).clamp(80., 220.), 22.),
                        egui::Label::new(text(r.name, 13., TYPE)).truncate(),
                    )
                    .on_hover_text(r.name);
                    if width > 540. {
                        let (track, _) = ui.allocate_exact_size(
                            vec2((width - 490.).clamp(50., 520.), 6.),
                            egui::Sense::hover(),
                        );
                        ui.painter().rect_filled(track, 2., EDGE);
                        let mut bar = track;
                        bar.set_width(
                            track.width() * (r.duration as f64 / first.duration as f64) as f32,
                        );
                        ui.painter().rect_filled(bar, 2., LIME);
                    }
                    ui.label(
                        text(format!("{:.3} s", r.duration as f64 / 1000.), 13., TYPE).monospace(),
                    );
                    jump(ui, t, r.start, out);
                });
            }
        }
        if unknown {
            ui.horizontal_wrapped(|ui| {
                pair(ui, "本版待识别时长", ms(report, "unknown_ms"));
                ui.label(text("首个待识别区间", 12., DIM));
                jump(ui, t, first_interval(&report["unknown"]), out);
            });
        }
        if gap {
            ui.horizontal_wrapped(|ui| {
                pair(ui, "观察缺口", ms(summary, "gap_ms"));
                ui.label(text("首处断档后恢复采样", 12., DIM));
                let at = t.and_then(|t| {
                    let f = t.frames();
                    f.iter()
                        .enumerate()
                        .find(|(i, row)| {
                            row.gap_before_ms > 0 || (*i > 0 && row.start_ms > f[*i - 1].end_ms)
                        })
                        .map(|(_, row)| row.start_ms)
                });
                jump(ui, t, at, out);
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn uses_report_durations_and_first_valid_evidence_without_inventing_time_zero() {
        let report = json!({"brands":[
            {"brand_id":"b","duration_ms":10,"intervals":[]},
            {"brand_id":"a","duration_ms":10,"intervals":[{"start_ms":20,"end_ms":25},{"start_ms":0,"end_ms":0},{"start_ms":5,"end_ms":10}]},
            {"brand_id":"c","duration_ms":40,"intervals":[{"start_ms":0,"end_ms":40}]},
            {"brand_id":"d","duration_ms":-1},{"brand_id":"e"}
        ]});
        let r = leaders(&report);
        assert_eq!(
            r.iter().map(|e| (e.name, e.start)).collect::<Vec<_>>(),
            [("c", Some(0)), ("a", Some(5)), ("b", None)]
        );
        assert!(leaders(&Value::Null).is_empty());
    }
}
