//! Full-run evidence plot. The hover card and clicks refer to media time, not bin centers.
use super::*;
use egui::{Align2, FontId, Rect, Sense, Stroke, pos2};
use pitchside_desktop::profile::{Finding, Profile};

fn tick(ms: u64) -> String {
    if ms >= 3_600_000 {
        format!(
            "{}:{:02}:{:02}",
            ms / 3_600_000,
            ms / 60_000 % 60,
            ms / 1000 % 60
        )
    } else {
        format!(
            "{:02}:{:02}.{:01}",
            ms / 60_000,
            ms / 1000 % 60,
            ms / 100 % 10
        )
    }
}

fn position(full: std::ops::Range<u64>, fraction: f64) -> u64 {
    let len = full.end - full.start;
    full.start + ((len as f64 * fraction.clamp(0., 1.)) as u64).min(len - 1)
}

pub(super) fn plot(ui: &mut Ui, t: &Timeline, p: &Profile) -> Option<u64> {
    let max = p.bins.iter().map(|b| b.peak).fold(0f64, f64::max);
    let scale = ((max * 100.).ceil().max(1.)) / 100.;
    ui.horizontal_wrapped(|ui| {
        ui.label(text("栏面占画面比例", 14., TYPE).strong());
        for (label, col, height) in [
            ("时长加权均值", LIME, 8.),
            ("峰值", AQUA, 2.),
            ("间断或缺图", GOLD, 5.),
        ] {
            let (r, _) = ui.allocate_exact_size(vec2(9., height), Sense::hover());
            ui.painter().rect_filled(r, 0., col);
            ui.label(text(label, 11., DIM));
        }
        if ui.available_width() > 160. {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(text("单击定位原始采样", 11., DIM));
            });
        }
    });
    let w = ui.available_width().max(120.);
    let h = if w > 620. { 188. } else { 156. };
    let (area, response) = ui.allocate_exact_size(vec2(w, h), Sense::click());
    let paint = ui.painter_at(area);
    let graph = Rect::from_min_max(area.min + vec2(41., 10.), area.max - vec2(10., 32.));
    let y = |v: f64| graph.bottom() - (v / scale) as f32 * graph.height();
    let full = t.full();
    let x = |ms: u64| {
        graph.left()
            + ((ms - full.start) as f64 / (full.end - full.start) as f64) as f32 * graph.width()
    };
    let font = FontId::monospace(11.);
    paint.rect_filled(area, 2., BASE);
    for step in 0..=4 {
        let level = scale * step as f64 / 4.;
        let row = y(level);
        paint.hline(graph.x_range(), row, Stroke::new(1_f32, ALT));
        if step % 2 == 0 {
            let pct = if step == 2 && (scale * 100.).round() as i64 % 2 != 0 {
                format!("{:.1}%", level * 100.)
            } else {
                format!("{:.0}%", level * 100.)
            };
            paint.text(
                pos2(graph.left() - 7., row),
                Align2::RIGHT_CENTER,
                pct,
                font.clone(),
                DIM,
            );
        }
    }
    for b in &p.bins {
        let (a, z) = (x(b.start), x(b.end));
        let x0 = a + ((z - a) * 0.085).min(0.7);
        let x1 = (z - ((z - a) * 0.085).min(0.7)).max(x0 + 0.1);
        if let Some(v) = b.mean() {
            if v > 0. {
                paint.rect_filled(
                    Rect::from_min_max(
                        pos2(x0, y(v).min(graph.bottom() - 1.)),
                        pos2(x1, graph.bottom()),
                    ),
                    0.,
                    LIME.gamma_multiply(0.85),
                );
            }
            if b.peak > 0. {
                paint.hline(x0..=x1, y(b.peak), Stroke::new(1.35_f32, AQUA));
            }
        }
        let tone = if b.gap() > 0 || b.missing {
            GOLD
        } else if b.estimated {
            AQUA
        } else {
            EDGE
        };
        paint.hline(a..=z, graph.bottom() + 6., Stroke::new(3_f32, tone));
    }
    let steps = (graph.width() / 110.).floor().clamp(2., 8.) as usize;
    for i in 0..=steps {
        let frac = i as f64 / steps as f64;
        let at = if i == steps {
            full.end
        } else {
            position(full.clone(), frac)
        };
        let align = if i == 0 {
            Align2::LEFT_BOTTOM
        } else if i == steps {
            Align2::RIGHT_BOTTOM
        } else {
            Align2::CENTER_BOTTOM
        };
        paint.text(
            pos2(x(at), area.bottom() - 3.),
            align,
            tick(at),
            font.clone(),
            DIM,
        );
    }
    let pointer = response
        .hover_pos()
        .or_else(|| response.interact_pointer_pos());
    if let Some(pt) = pointer.filter(|pt| graph.contains(*pt)) {
        let at = position(full, f64::from((pt.x - graph.left()) / graph.width()));
        let mut desc = timecode(at);
        if let Some(i) = t.index_at(at) {
            let f = &t.frames()[i];
            desc += &format!(
                "    F {:06}\n单点面积  {:.3} %    {} px\n{}",
                f.frame_index,
                f.area_ratio * 100.,
                f.board_pixels,
                if f.has_evidence() {
                    "三张采样图已登记"
                } else {
                    "采样图有缺失"
                }
            );
            if f.end_estimated {
                desc += "  ·  尾端估时";
            }
        } else {
            desc += "\n采样间断，无对应画面";
        }
        paint.vline(pt.x, graph.y_range(), Stroke::new(1_f32, TYPE));
        let clicked = response.clicked();
        response
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text(desc);
        return clicked.then_some(at);
    }
    None
}

pub(super) fn locations(ui: &mut Ui, t: &Timeline, p: &Profile) -> Option<u64> {
    let mut jump = None;
    let peak = p
        .peak_index
        .map(|i| format!("{:.3} %", 100. * t.frames()[i].area_ratio))
        .unwrap_or_else(|| "未检出".into());
    ui.horizontal_wrapped(|ui| {
        ui.label(text("平均", 12., DIM));
        ui.label(text(format!("{:.3} %", p.average * 100.), 13., TYPE).monospace());
        ui.label(text("峰值", 12., DIM));
        ui.label(text(peak, 13., AQUA).monospace());
        ui.label(text("仅按已观察时间加权，间断不计入", 11., DIM));
    });
    ui.horizontal_wrapped(|ui| {
        for item in &p.locations {
            let f = &t.frames()[item.sample];
            let c = match item.finding {
                Finding::Missing | Finding::Interrupted | Finding::Estimated => GOLD,
                Finding::Largest => AQUA,
                _ => TYPE,
            };
            let count = if item.count > 1 {
                format!(" × {}", item.count)
            } else {
                String::new()
            };
            if ui
                .button(text(
                    format!("{}{}   {}", item.finding.label(), count, tick(f.start_ms)),
                    12.,
                    c,
                ))
                .on_hover_text(format!(
                    "定位第一处 · 采样帧 {} · {}",
                    f.frame_index,
                    timecode(f.start_ms)
                ))
                .clicked()
            {
                jump = Some(f.start_ms)
            }
        }
    });
    jump
}
#[cfg(test)]
mod tests {
    #[test]
    fn pointer_covers_only_the_half_open_timeline() {
        assert_eq!(super::position(41..99, -1.), 41);
        assert_eq!(super::position(41..99, 1.), 98);
        assert_eq!(super::position(400..401, 0.5), 400);
        assert_eq!(super::position(100..200, 0.5), 150);
    }
}
