use super::*;

fn fit(area: Rect, size: Vec2, zoom: f32, offset: &mut Vec2) -> Rect {
    let scaled = size * (area.width() / size.x).min(area.height() / size.y) * zoom;
    let margin = ((scaled - area.size()) * 0.5).max(Vec2::ZERO);
    *offset = offset.clamp(-margin, margin);
    Rect::from_center_size(area.center() + *offset, scaled)
}
fn label_at(p: &egui::Painter, pos: Pos2, align: Align2, label: &str, tint: Color32) {
    let text = p.layout_no_wrap(label.into(), FontId::monospace(12.), tint);
    let r = align.anchor_size(pos, text.size() + vec2(12., 6.));
    p.rect_filled(r, 2., Color32::from_black_alpha(205));
    p.galley(r.min + vec2(6., 3.), text, tint);
}
fn image(p: &egui::Painter, tex: &Picture, frame: Rect) {
    p.image(
        tex.texture.id(),
        frame,
        Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
        Color32::WHITE,
    );
}
impl Review {
    fn toolbar(&mut self, ui: &mut Ui, detail: &Detail) {
        let source = self
            .monitor
            .source()
            .is_some_and(|src| src.file_sha256.is_some());
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.;
            let compact = ui.available_width() < 570.;
            if !compact {
                ui.label(text("节目监看", 14., TYPE).strong());
                ui.separator();
            }
            ui.add(egui::Label::new(text(&detail.job.match_name, 13., DIM)).truncate())
                .on_hover_text(&detail.job.title);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.toggle_value(&mut self.inspect, "检视器");
                if ui
                    .small_button("适配")
                    .on_hover_text("还原缩放与位置，或双击画面")
                    .clicked()
                {
                    self.zoom = 1.;
                    self.offset = Vec2::ZERO;
                }
                if ui.small_button("+").clicked() {
                    self.zoom = (self.zoom * 1.25).min(8.);
                }
                ui.label(text(format!("{:.0}%", self.zoom * 100.), 11., DIM).monospace());
                if ui.small_button("−").clicked() {
                    self.zoom = (self.zoom / 1.25).max(1.);
                }
            });
        });
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 4.;
            ui.spacing_mut().button_padding = vec2(7., 3.);
            for mode in [
                Mode::Original,
                Mode::Overlay,
                Mode::Mask,
                Mode::Wipe,
                Mode::Source,
            ] {
                if mode == Mode::Source && !source {
                    continue;
                }
                let active = mode == self.mode;
                let btn =
                    egui::Button::new(text(mode.label(), 12., if active { BASE } else { TYPE }))
                        .fill(if active { LIME } else { ALT })
                        .corner_radius(2);
                if ui.add(btn).clicked() {
                    self.set_mode(mode);
                }
            }
            if self.mode == Mode::Source {
                if ui
                    .selectable_value(&mut self.by_frame, false, "时间")
                    .clicked()
                {
                    self.requested_frame = None;
                }
                if ui
                    .selectable_value(&mut self.by_frame, true, "帧号")
                    .clicked()
                {
                    self.requested_frame = None;
                }
                if self.by_frame {
                    let mut index = self
                        .requested_frame
                        .or_else(|| {
                            self.monitor
                                .timeline
                                .as_ref()?
                                .current()
                                .map(|f| f.frame_index)
                        })
                        .unwrap_or(0);
                    if ui
                        .add(
                            egui::DragValue::new(&mut index)
                                .range(0..=999_999_999)
                                .prefix("# "),
                        )
                        .changed()
                    {
                        self.requested_frame = Some(index);
                    }
                }
                ui.label(text("辅助定位 · 非归档", 12., GOLD));
            } else {
                ui.toggle_value(&mut self.show_info, "信息层")
                    .on_hover_text("切换画面上的时码与验证标记");
                if self.mode == Mode::Wipe {
                    ui.label(text("拖动分界线", 11., DIM));
                }
            }
        });
    }
    pub(super) fn canvas(&mut self, ui: &mut Ui, client: &Client, detail: &Detail) {
        self.toolbar(ui, detail);
        let (a, b) = self.read(client, ui.ctx());
        let (ka, kb) = self.keys();
        let error = a
            .as_ref()
            .and_then(|v| v.as_ref().err())
            .or_else(|| b.as_ref().and_then(|v| v.as_ref().err()));
        if let Some(reason) = error {
            ui.label(text(reason, 13., GOLD));
            if ui.button("重试当前画面").clicked() {
                for k in [ka, kb].into_iter().flatten() {
                    self.monitor.retry(k);
                }
            }
            return;
        }
        let Some(Ok(pic)) = a else {
            if ka.is_none() {
                ui.centered_and_justified(|ui| {
                    ui.label(text("此位置无采样画面", 14., GOLD));
                });
            } else {
                ui.centered_and_justified(|ui| {
                    ui.spinner();
                });
            }
            return;
        };
        let second = b.and_then(Result::ok);
        if self.mode == Mode::Wipe && second.is_none() {
            ui.centered_and_justified(|ui| {
                ui.spinner();
            });
            return;
        }
        if let Some(meta) = &pic.replay {
            let frame = meta
                .frame_index
                .map_or_else(|| "未知".into(), |n| n.to_string());
            let stamp = meta.source_ms.map_or_else(|| "时间未知".into(), timecode);
            let note = format!(
                "{}    /    解码帧 {frame}    /    {stamp}    /    {}",
                if meta.exact {
                    "命中请求位置"
                } else {
                    "近似定位"
                },
                meta.method
            );
            ui.add(egui::Label::new(text(&note, 12., GOLD)).truncate())
                .on_hover_text(format!(
                    "{}\n{}\n临时 JPEG · {}",
                    note,
                    meta.limitations.join("\n"),
                    meta.jpeg_sha256
                ));
        }
        let size = ui.available_size().max(vec2(32., 32.));
        let (area, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
        if response.double_clicked() {
            self.zoom = 1.;
            self.offset = Vec2::ZERO;
            self.split = 0.5;
        }
        if response.hovered() {
            let scroll = ui.ctx().input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.1 {
                let old = self.zoom;
                self.zoom = (old * (scroll * 0.004).exp()).clamp(1., 8.);
                if let Some(pos) = response.hover_pos() {
                    let anchor = pos - area.center();
                    self.offset = anchor - (anchor - self.offset) * (self.zoom / old);
                }
            }
        }
        let mut view = fit(area, pic.texture.size_vec2(), self.zoom, &mut self.offset);
        let bound = view.intersect(area);
        let wipe = second.is_some();
        let dividing = wipe && !ui.input(|i| i.modifiers.shift);
        if response.dragged() {
            if dividing {
                if let Some(pos) = response.interact_pointer_pos() {
                    self.split = ((pos.x - bound.left()) / bound.width()).clamp(0.02, 0.98);
                }
            } else {
                self.offset += response.drag_delta();
                view = fit(area, pic.texture.size_vec2(), self.zoom, &mut self.offset);
            }
        }
        if dividing {
            response.on_hover_cursor(egui::CursorIcon::ResizeHorizontal);
        } else if self.zoom > 1. {
            response.on_hover_cursor(egui::CursorIcon::Grab);
        }
        let p = ui.painter_at(area);
        let bound = view.intersect(area);
        image(&p, &pic, view);
        if let Some(other) = second {
            let x = bound.left() + bound.width() * self.split;
            let right = Rect::from_min_max(pos2(x, bound.top()), bound.right_bottom());
            image(&p.with_clip_rect(right), &other, view);
            p.line_segment(
                [pos2(x, bound.top()), pos2(x, bound.bottom())],
                Stroke::new(1.5_f32, LIME),
            );
            let center = pos2(x, bound.center().y);
            p.circle_filled(center, 11., LIME);
            for i in [-1., 1.] {
                let at = center + vec2(i * 5.5, 0.);
                p.add(egui::Shape::convex_polygon(
                    vec![at, at + vec2(-i * 4., -4.), at + vec2(-i * 4., 4.)],
                    BASE,
                    Stroke::NONE,
                ));
            }
            label_at(
                &p,
                bound.left_top() + vec2(8., 8.),
                Align2::LEFT_TOP,
                "A  原图",
                TYPE,
            );
            label_at(
                &p,
                bound.right_top() + vec2(-8., 8.),
                Align2::RIGHT_TOP,
                "B  叠加",
                LIME,
            );
        }
        if let Some(meta) = pic.replay {
            label_at(
                &p,
                bound.left_top() + vec2(8., 8.),
                Align2::LEFT_TOP,
                if meta.exact {
                    "仅供定位  /  非归档"
                } else {
                    "近似位置  /  非归档"
                },
                GOLD,
            );
        } else if self.show_info
            && let Some(t) = &self.monitor.timeline
            && let Some(f) = t.current()
        {
            let stamp = if t.is_still() {
                "STILL".into()
            } else {
                timecode(f.start_ms)
            };
            if !wipe {
                label_at(
                    &p,
                    bound.left_top() + vec2(8., 8.),
                    Align2::LEFT_TOP,
                    &format!("{}   /   摘要已核对", self.mode.label()),
                    AQUA,
                );
            }
            label_at(
                &p,
                bound.left_bottom() + vec2(8., -8.),
                Align2::LEFT_BOTTOM,
                &format!("{stamp}    F {:06}", f.frame_index),
                TYPE,
            );
            if bound.width() > 330. {
                label_at(
                    &p,
                    bound.right_bottom() + vec2(-8., -8.),
                    Align2::RIGHT_BOTTOM,
                    &format!("栏面   {:.2} %", 100. * f.area_ratio),
                    LIME,
                );
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zoom_keeps_picture_in_bounds_and_preserves_aspect() {
        let area = Rect::from_min_size(pos2(50., 90.), vec2(640., 480.));
        let mut pan = vec2(1e6, -1e6);
        let first = fit(area, vec2(1920., 1080.), 1., &mut pan);
        assert_eq!(first.size(), vec2(640., 360.));
        assert_eq!(first.center(), area.center());
        pan = vec2(-10000., 10000.);
        let second = fit(area, vec2(1440., 1080.), 2., &mut pan);
        assert_eq!(second.right_top(), area.right_top());
        assert!(second.contains(area.left_bottom()));
    }
}
