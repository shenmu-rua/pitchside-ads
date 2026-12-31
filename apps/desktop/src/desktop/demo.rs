//! Read-only replay of a bundled API presentation. No service or model access.
use super::*;
use base64::{Engine, engine::general_purpose::STANDARD};
use pitchside_desktop::{profile::valuation, timeline::timecode};
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
struct Sample {
    detail: Detail,
    frames: Vec<(u64, String)>,
}
struct Replay {
    detail: Detail,
    frames: Vec<(u64, egui::ColorImage)>,
}

pub(crate) fn verify_sample() -> Result<()> {
    let path = std::env::current_exe()
        .map_err(|e| e.to_string())?
        .with_file_name("match-demo.json");
    let sample = read(&path)?;
    let csv = studio::table(&sample.detail);
    if !["Yadea", "Dipai", "LUCI", "CNY"]
        .iter()
        .all(|s| csv.contains(s))
    {
        return Err("演示估值表不完整".into());
    }
    Ok(())
}

fn read(path: &Path) -> Result<Replay> {
    let bad = "离线演示包缺失或不完整，请重新安装。";
    if std::fs::metadata(path).map_err(|_| bad)?.len() > 64 * 1024 * 1024 {
        return Err(bad.into());
    }
    let data: Sample =
        serde_json::from_slice(&std::fs::read(path).map_err(|_| bad)?).map_err(|_| bad)?;
    if data.frames.len() != 28
        || data.frames[0].0 != 0
        || data.detail.job.processed_ms != 7000
        || data
            .frames
            .windows(2)
            .any(|a| a[1].0 <= a[0].0 || a[1].0 >= 7000)
        || data.detail.report.is_none()
    {
        return Err(bad.into());
    }
    let mut frames = Vec::new();
    for (t, b64) in data.frames {
        let bytes = STANDARD.decode(b64).map_err(|_| bad)?;
        let mut reader =
            image::ImageReader::with_format(std::io::Cursor::new(bytes), image::ImageFormat::Png);
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(960);
        limits.max_image_height = Some(540);
        reader.limits(limits);
        let rgb = reader.decode().map_err(|_| bad)?.into_rgb8();
        if rgb.dimensions() != (960, 540) {
            return Err(bad.into());
        }
        frames.push((t, egui::ColorImage::from_rgb([960, 540], rgb.as_raw())));
    }
    Ok(Replay {
        detail: data.detail,
        frames,
    })
}

#[derive(Default)]
pub(super) struct Player {
    pub visible: bool,
    load: Option<Receiver<Result<Replay>>>,
    data: Option<Replay>,
    exporting: Option<Receiver<Result<Option<PathBuf>>>>,
    status: String,
    ms: u64,
    play: Option<(Instant, u64)>,
    texture: Option<(usize, egui::TextureHandle)>,
    path: Option<PathBuf>,
}

impl Player {
    #[cfg(debug_assertions)]
    pub(super) fn seek_for_capture(&mut self, ms: u64) -> bool {
        self.ms = ms.min(6999);
        self.texture.is_some()
    }
    pub(super) fn available(&mut self) -> bool {
        self.path
            .get_or_insert_with(|| {
                std::env::current_exe()
                    .ok()
                    .map(|p| p.with_file_name("match-demo.json"))
                    .filter(|p| p.is_file())
                    .unwrap_or_default()
            })
            .file_name()
            .is_some()
    }
    pub(super) fn open(&mut self, ctx: &Context) {
        self.visible = true;
        if self.data.is_some() || self.load.is_some() {
            return;
        }
        if !self.available() {
            self.status = "未找到本机演示包。".into();
            return;
        }
        let file = self.path.clone().unwrap();
        let (tx, rx) = mpsc::channel();
        self.load = Some(rx);
        self.status = "正在加载离线证据…".into();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(read(&file));
            ctx.request_repaint();
        });
    }

    pub(super) fn ui(&mut self, ctx: &Context) {
        if let Some(Ok(r)) = self.load.as_ref().map(Receiver::try_recv) {
            self.load = None;
            match r {
                Ok(d) => {
                    self.data = Some(d);
                    self.status.clear()
                }
                Err(e) => self.status = e,
            }
        }
        if let Some(Ok(r)) = self.exporting.as_ref().map(Receiver::try_recv) {
            self.exporting = None;
            self.status = match r {
                Ok(Some(p)) => format!("已保存  {}", p.display()),
                Ok(None) => String::new(),
                Err(e) => e,
            };
        }
        egui::TopBottomPanel::top("demo-heading")
            .exact_height(56.)
            .frame(frame(BASE, 18, 0))
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    brand(ui);
                    ui.separator();
                    ui.label(text("离线演示    /    葡萄牙  vs  西班牙", 15., AQUA).strong());
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.button("进入工作台   →").clicked() {
                            self.visible = false;
                            self.play = None
                        }
                        if ui
                            .add_enabled(
                                self.data.is_some() && self.exporting.is_none(),
                                action("导出品牌估值表"),
                            )
                            .clicked()
                            && let Some(data) = &self.data
                        {
                            let doc = studio::table(&data.detail);
                            let (tx, rx) = mpsc::channel();
                            self.exporting = Some(rx);
                            let ctx = ctx.clone();
                            std::thread::spawn(move || {
                                let _ = tx.send(source::save_table(&doc));
                                ctx.request_repaint();
                            });
                        }
                    });
                });
            });
        egui::TopBottomPanel::bottom("demo-note").frame(frame(BASE,16,8)).show(ctx,|ui|{
            ui.label(text(if self.status.is_empty(){"已分析的 1080p 样片  /  每秒 4 次采样    ·    同屏同品牌按时间并集计时    ·    示例费率 3,000 元 / 30 秒，非市场报价"}else{&self.status},13.,GOLD));
        });
        let Some(data) = &self.data else { return };
        let end = data.detail.job.processed_ms;
        if let Some((clock, from)) = self.play {
            self.ms = (from + clock.elapsed().as_millis() as u64).min(end - 1);
            if self.ms == end - 1 {
                self.play = None
            }
            ctx.request_repaint_after(Duration::from_millis(33));
        }
        let i = data
            .frames
            .partition_point(|f| f.0 <= self.ms)
            .saturating_sub(1);
        if self.texture.as_ref().is_none_or(|v| v.0 != i) {
            self.texture = Some((
                i,
                ctx.load_texture(
                    "sample",
                    data.frames[i].1.clone(),
                    egui::TextureOptions::LINEAR,
                ),
            ));
        }
        egui::SidePanel::right("demo-detail")
            .default_width(332.)
            .width_range(262.0..=410.0)
            .frame(frame(PANEL, 16, 16))
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .show(ui, |ui| studio::inspector(ui, &data.detail, self.ms));
            });
        egui::CentralPanel::default()
            .frame(frame(BASE, 20, 14))
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    caption(ui, "标志定位  /  上半场", "01    REPLAY");
                    let w = ui
                        .available_width()
                        .min((ui.available_height() - 300.).max(156.) * 16. / 9.);
                    ui.vertical_centered(|ui| {
                        ui.image((self.texture.as_ref().unwrap().1.id(), vec2(w, w * 9. / 16.)));
                    });
                    ui.add_space(8.);
                    ui.horizontal(|ui| {
                        if ui
                            .add(action(if self.play.is_some() {
                                "暂停"
                            } else {
                                "播放"
                            }))
                            .clicked()
                        {
                            if self.play.is_some() {
                                self.play = None
                            } else {
                                if self.ms == end - 1 {
                                    self.ms = 0
                                }
                                self.play = Some((Instant::now(), self.ms));
                            }
                        }
                        ui.label(text(timecode(self.ms), 14., LIME).monospace());
                        ui.spacing_mut().slider_width = (ui.available_width() - 88.).max(60.);
                        if ui
                            .add(egui::Slider::new(&mut self.ms, 0..=end - 1).show_value(false))
                            .changed()
                        {
                            self.play = None
                        }
                        ui.label(text(timecode(end), 13., DIM).monospace());
                    });
                    ui.add_space(18.);
                    caption(ui, "品牌汇总  /  情景试算", "02    VALUE");
                    let r = data.detail.report.as_ref().unwrap();
                    for b in r["brands"].as_array().into_iter().flatten() {
                        frame(ALT, 12, 8).corner_radius(5).show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                if ui
                                    .button(b["brand_id"].as_str().unwrap_or_default())
                                    .on_hover_text("定位首次有效曝光")
                                    .clicked()
                                    && let Some(at) = b["intervals"][0]["start_ms"].as_u64()
                                {
                                    self.ms = at.min(end - 1);
                                    self.play = None
                                }
                                for (key, title) in
                                    [("duration_ms", "有效"), ("equivalent_ms", "等效")]
                                {
                                    ui.label(text(
                                        format!(
                                            "{title} {:.3} 秒",
                                            b[key].as_f64().unwrap_or_default() / 1000.
                                        ),
                                        14.,
                                        TYPE,
                                    ));
                                }
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(text(valuation(&b["valuation"]), 14., AQUA).strong());
                                });
                            });
                        });
                        ui.add_space(4.);
                    }
                });
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_sample_is_recoverable() {
        assert!(read(Path::new("no-such-sample.json")).is_err())
    }
    #[test]
    #[ignore = "Requires the packaged replay"]
    fn packaged_replay() {
        let data = read(Path::new(&std::env::var_os("PITCHSIDE_TEST_DEMO").unwrap())).unwrap();
        assert_eq!(data.frames.len(), 28);
        assert!(studio::table(&data.detail).contains("Yadea"));
        assert_eq!(
            data.detail.report.as_ref().unwrap()["brands"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        let ctx = Context::default();
        let mut viewer = Player {
            data: Some(data),
            visible: true,
            ..Player::default()
        };
        let mut render = |events| {
            ctx.run(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        vec2(1366., 820.),
                    )),
                    events,
                    ..Default::default()
                },
                |ctx| viewer.ui(ctx),
            )
        };
        render(vec![]);
        let output = render(vec![]);
        let center = output
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                egui::Shape::Text(t) if t.galley.text() == "LUCI" => {
                    Some(t.pos + t.galley.size() * 0.5)
                }
                _ => None,
            })
            .unwrap();
        for pressed in [true, false] {
            render(vec![
                egui::Event::PointerMoved(center),
                egui::Event::PointerButton {
                    pos: center,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::default(),
                },
            ]);
        }
        assert!(viewer.ms > 0 && viewer.ms < 7000);
    }
}
