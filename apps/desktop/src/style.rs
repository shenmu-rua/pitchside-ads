use eframe::egui::{self, Color32 as C, FontFamily, FontId, RichText, Stroke, Ui, vec2};

pub const BASE: C = C::from_rgb(12, 15, 21);
pub const PANEL: C = C::from_rgb(21, 26, 34);
pub const ALT: C = C::from_rgb(31, 39, 49);
pub const EDGE: C = C::from_rgb(49, 54, 58);
pub const TYPE: C = C::from_rgb(236, 239, 241);
pub const DIM: C = C::from_rgb(164, 173, 182);
pub const LIME: C = C::from_rgb(184, 248, 91);
pub const AQUA: C = C::from_rgb(98, 216, 196);
pub const GOLD: C = C::from_rgb(246, 183, 85);

pub fn configure(ctx: &egui::Context) {
    let mut f = egui::FontDefinitions::default();
    for path in [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ] {
        if let Ok(data) = std::fs::read(path) {
            f.font_data
                .insert("cjk".into(), egui::FontData::from_owned(data).into());
            f.families
                .entry(FontFamily::Proportional)
                .or_default()
                .insert(0, "cjk".into());
            f.families
                .entry(FontFamily::Monospace)
                .or_default()
                .push("cjk".into());
            break;
        }
    }
    ctx.set_fonts(f);
    let mut v = egui::Visuals::dark();
    v.window_fill = PANEL;
    v.panel_fill = PANEL;
    v.faint_bg_color = ALT;
    v.extreme_bg_color = BASE;
    v.widgets.noninteractive.fg_stroke = Stroke::new(1_f32, TYPE);
    v.widgets.noninteractive.bg_stroke = Stroke::new(1_f32, EDGE);
    v.widgets.inactive.weak_bg_fill = ALT;
    v.widgets.inactive.fg_stroke = Stroke::new(1_f32, TYPE);
    v.widgets.hovered.weak_bg_fill = C::from_rgb(58, 64, 67);
    v.widgets.hovered.fg_stroke = Stroke::new(1_f32, LIME);
    v.widgets.active.fg_stroke = Stroke::new(1_f32, LIME);
    v.selection.bg_fill = C::from_rgb(79, 94, 29);
    v.selection.stroke = Stroke::new(1_f32, LIME);
    v.hyperlink_color = LIME;
    v.button_frame = true;
    v.window_shadow = egui::Shadow::NONE;
    // A light OS style can arrive after app creation. Keep all control palettes legible
    // against the fixed broadcast canvas during that first frame and later theme changes.
    ctx.set_theme(egui::ThemePreference::Dark);
    v.widgets.inactive.bg_fill = ALT;
    v.widgets.inactive.bg_stroke = Stroke::new(1_f32, EDGE);
    v.widgets.inactive.corner_radius = egui::CornerRadius::same(6);
    v.widgets.hovered.bg_fill = C::from_rgb(62, 70, 76);
    v.widgets.hovered.bg_stroke = Stroke::new(1_f32, AQUA);
    v.widgets.active.bg_fill = C::from_rgb(55, 64, 38);
    v.widgets.active.bg_stroke = Stroke::new(1_f32, LIME);
    v.widgets.open.bg_fill = ALT;
    v.widgets.open.weak_bg_fill = EDGE;
    v.widgets.open.fg_stroke = Stroke::new(1_f32, LIME);
    v.text_cursor.stroke = Stroke::new(1.5_f32, LIME);
    ctx.all_styles_mut(|s| {
        s.visuals = v.clone();
        s.spacing.item_spacing = vec2(8., 7.);
        s.spacing.button_padding = vec2(10., 5.);
        s.spacing.interact_size.y = 26.;
        s.text_styles
            .insert(egui::TextStyle::Body, FontId::proportional(13.));
        s.text_styles
            .insert(egui::TextStyle::Button, FontId::proportional(13.));
    });
}
pub fn frame(color: C, x: i8, y: i8) -> egui::Frame {
    egui::Frame::new()
        .fill(color)
        .inner_margin(egui::Margin::symmetric(x, y))
}
pub fn text(t: impl Into<String>, size: f32, c: C) -> RichText {
    RichText::new(t).size(size).color(c)
}
pub fn action(label: &str) -> egui::Button<'_> {
    egui::Button::new(text(label, 13., BASE).strong())
        .corner_radius(7)
        .stroke(Stroke::NONE)
        .fill(LIME)
}
pub fn nav(ui: &mut Ui, label: &str, active: bool) -> bool {
    let b = ui.add(
        egui::Button::new(text(label, 13., if active { LIME } else { DIM }).strong()).frame(false),
    );
    if active {
        ui.painter().line_segment(
            [
                b.rect.left_bottom() + vec2(0., 4.),
                b.rect.right_bottom() + vec2(0., 4.),
            ],
            Stroke::new(2_f32, LIME),
        );
    }
    b.clicked()
}
pub fn brand(ui: &mut Ui) {
    let (r, _) = ui.allocate_exact_size(vec2(33., 25.), egui::Sense::hover());
    for (x, y, w) in [
        (11., 2., 21.),
        (7., 10., 12.),
        (17., 10., 10.),
        (2., 18., 20.),
    ] {
        let a = r.min + vec2(x, y);
        ui.painter().add(egui::Shape::convex_polygon(
            vec![a, a + vec2(w, 0.), a + vec2(w - 4., 6.), a + vec2(-4., 6.)],
            LIME,
            Stroke::NONE,
        ));
    }
    ui.label(text("SIDELINE", 19., TYPE).strong().italics());
}
pub fn caption(ui: &mut Ui, title: &str, code: &str) {
    ui.horizontal(|ui| {
        let (accent, _) = ui.allocate_exact_size(vec2(3., 12.), egui::Sense::hover());
        ui.painter().rect_filled(accent, 0., LIME);
        ui.label(text(title, 14., TYPE).strong());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(text(code, 11., DIM).monospace());
        });
    });
    ui.separator();
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn light_system_setting_keeps_desktop_palette_readable() {
        let ctx = egui::Context::default();
        configure(&ctx);
        let raw = egui::RawInput {
            system_theme: Some(egui::Theme::Light),
            ..Default::default()
        };
        let _ = ctx.run(raw, |ctx| {
            let s = ctx.style();
            assert!(s.visuals.dark_mode);
            assert_eq!(s.visuals.extreme_bg_color, BASE);
            assert_eq!(s.visuals.widgets.noninteractive.fg_stroke.color, TYPE);
            assert_eq!(s.spacing.button_padding, vec2(10., 5.));
        });
    }
}
