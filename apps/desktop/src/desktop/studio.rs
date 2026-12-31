//! Import illustration and bounded silent preview of the local upload.
use super::*;
use egui::{Color32 as C, Rect, Stroke, pos2};
use std::process::Command;

pub(super) fn pitch(ui: &mut Ui, w: f32, empty: bool) -> bool {
    let (r, response) = ui.allocate_exact_size(vec2(w, (w * 0.37).min(265.)), egui::Sense::click());
    let p = ui.painter_at(r);
    p.rect_filled(r, 16., C::from_rgb(17, 33, 39));
    let v = |x: f32, y: f32| {
        pos2(
            r.center().x + x * r.width() * (0.58 + y * 0.34),
            r.top() + y * r.height(),
        )
    };
    let line = Stroke::new(1.2_f32, C::from_rgb(73, 148, 131));
    for n in 0..12 {
        let x = n as f32 / 12. - 0.5;
        let y = x + 1. / 12.;
        p.add(egui::Shape::convex_polygon(
            vec![v(x, 0.18), v(y, 0.18), v(y, 0.86), v(x, 0.86)],
            if n % 2 == 0 {
                C::from_rgb(20, 60, 61)
            } else {
                C::from_rgb(19, 53, 55)
            },
            Stroke::NONE,
        ));
        p.line_segment(
            [v(x + 0.004, 0.155), v(y - 0.004, 0.155)],
            Stroke::new(3_f32, if n % 4 == 1 { LIME } else { AQUA }),
        );
    }
    for (l, t, b, h) in [
        (-0.5, 0.18, 0.5, 0.86),
        (-0.5, 0.32, -0.35, 0.72),
        (0.35, 0.32, 0.5, 0.72),
        (-0.5, 0.43, -0.45, 0.61),
        (0.45, 0.43, 0.5, 0.61),
    ] {
        p.add(egui::Shape::closed_line(
            vec![v(l, t), v(b, t), v(b, h), v(l, h)],
            line,
        ));
    }
    p.line_segment([v(0., 0.18), v(0., 0.86)], line);
    for (x, y) in [
        (-0.39, 0.49),
        (-0.23, 0.36),
        (-0.22, 0.64),
        (0.18, 0.33),
        (0.31, 0.68),
        (0.25, 0.49),
    ] {
        let c = if x < 0. { AQUA } else { LIME };
        p.circle_filled(v(x, y), 9., c.gamma_multiply(0.18));
        p.circle_filled(v(x, y), 3., c);
    }
    let m = r.center();
    p.circle_filled(m, 32., BASE);
    p.circle_stroke(m, 32., Stroke::new(1.5_f32, LIME));
    p.line_segment(
        [m - vec2(12., 0.), m + vec2(12., 0.)],
        Stroke::new(2.5_f32, LIME),
    );
    p.line_segment(
        [m - vec2(0., 12.), m + vec2(0., 12.)],
        Stroke::new(2.5_f32, LIME),
    );
    p.text(
        r.center_bottom() - vec2(0., 14.),
        egui::Align2::CENTER_CENTER,
        if empty {
            "拖放录像到此处"
        } else {
            "录像已选择 · 点击更换"
        },
        egui::FontId::proportional(12.),
        TYPE,
    );
    if response.hovered() {
        p.rect_stroke(r, 16., Stroke::new(1_f32, AQUA), egui::StrokeKind::Inside);
    }
    response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .clicked()
}

const W: usize = 768;
const H: usize = 432;
const BYTES: usize = W * H * 3;
#[derive(Default)]
pub(super) struct Preview {
    pub source: Option<PathBuf>,
    pub follow: Option<String>,
    rx: Option<Receiver<Result<Vec<u8>>>>,
    sent: Option<u64>,
    frames: std::collections::VecDeque<egui::ColorImage>,
    texture: Option<egui::TextureHandle>,
    next: Option<Instant>,
    error: Option<String>,
}

fn decode(path: PathBuf, start: u64, end: u64) -> Result<Vec<u8>> {
    let span = end.saturating_sub(start).max(1);
    let rate = (12000. / span as f64).min(25.);
    let mut cmd = Command::new("ffmpeg");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let output=cmd.args(["-nostdin","-v","error","-protocol_whitelist","file","-ss",&format!("{:.3}",start as f64/1000.),"-i"]).arg(path)
        .args(["-t",&format!("{:.3}",span as f64/1000.),"-vf",&format!("setpts=PTS-STARTPTS,fps={rate}:round=up,scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2"),"-an","-frames:v","12","-pix_fmt","rgb24","-f","rawvideo","pipe:1"])
        .output().map_err(|_|"找不到 FFmpeg，仍可继续分析")?;
    if !output.status.success() || output.stdout.is_empty() || output.stdout.len() % BYTES != 0 {
        return Err("当前片段无法预览，分析仍在继续".into());
    }
    Ok(output.stdout)
}

impl Preview {
    pub(super) fn show(&mut self, ui: &mut Ui, job: &Job, client: Option<&Client>) {
        let live = job.source_kind == "stream";
        if self.follow.as_ref() != Some(&job.id) || (!live && self.source.is_none()) {
            return;
        }
        let ctx = ui.ctx().clone();
        if let Some(data) = self.rx.as_ref().and_then(|r| r.try_recv().ok()) {
            self.rx = None;
            match data {
                Ok(raw) => {
                    self.error = None;
                    self.frames = raw
                        .as_chunks::<BYTES>()
                        .0
                        .iter()
                        .map(|b| egui::ColorImage::from_rgb([W, H], b))
                        .collect();
                }
                Err(e) => self.error = Some(e),
            }
        }
        let end = job.processed_ms;
        if self.rx.is_none() && self.sent != Some(end) && end > 0 {
            let path = self.source.clone();
            let id = job.id.clone();
            let client = client.cloned();
            let start = self.sent.unwrap_or(0).max(end.saturating_sub(2500));
            let (tx, rx) = mpsc::channel();
            self.rx = Some(rx);
            self.sent = Some(end);
            let repaint = ctx.clone();
            std::thread::spawn(move || {
                let result = match (live, client, path) {
                    (true, Some(c), _) => c.live_preview(&id),
                    (false, _, Some(p)) => decode(p, start, end),
                    _ => Err("预览源不可用".into()),
                };
                let _ = tx.send(result);
                repaint.request_repaint();
            });
        }
        if self.next.is_none_or(|t| Instant::now() >= t)
            && let Some(frame) = self.frames.pop_front()
        {
            self.texture =
                Some(ctx.load_texture("live-progress", frame, egui::TextureOptions::LINEAR));
            self.next = Some(Instant::now() + Duration::from_millis(145));
        }
        if !self.frames.is_empty() {
            ctx.request_repaint_after(Duration::from_millis(35));
        }
        let h = (ui.available_height() - 222.).clamp(95., ui.available_width().max(200.) * 0.5625);
        let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), h), egui::Sense::hover());
        let p = ui.painter_at(r);
        p.rect_filled(r, 9., C::BLACK);
        if let Some(t) = &self.texture {
            p.image(
                t.id(),
                Rect::from_center_size(r.center(), vec2(h * 16. / 9., h)),
                Rect::from_min_max(pos2(0., 0.), pos2(1., 1.)),
                C::WHITE,
            );
        } else {
            p.text(
                r.center(),
                egui::Align2::CENTER_CENTER,
                "正在准备首个分析画面…",
                egui::FontId::proportional(16.),
                DIM,
            );
        }
        p.text(
            r.min + vec2(12., 12.),
            egui::Align2::LEFT_TOP,
            if live {
                "●   直播采样"
            } else {
                "●   进度预览"
            },
            egui::FontId::proportional(13.),
            LIME,
        );
        if let Some(msg) = &self.error {
            ui.label(text(msg, 12., GOLD));
        }
    }
}

use pitchside_desktop::{profile::valuation, timeline::timecode};
use serde_json::Value;

fn rows(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or_default()
}
fn active(items: &Value, ms: u64) -> Option<&Value> {
    let list = rows(items);
    let i = list.partition_point(|v| v["start_ms"].as_u64().is_some_and(|t| t <= ms));
    let row = list.get(i.checked_sub(1)?)?;
    (ms < row["end_ms"].as_u64()?).then_some(row)
}

pub(super) fn inspector(ui: &mut Ui, d: &Detail, ms: u64) {
    caption(ui, "当前画面 · 媒体价值", &timecode(ms));
    let Some(report) = &d.report else {
        ui.label("未生成报告");
        return;
    };
    let mut count = 0;
    for brand in rows(&report["brands"]) {
        let Some(seg) = active(&brand["intervals"], ms).and_then(|i| active(&i["segments"], ms))
        else {
            continue;
        };
        count += 1;
        let id = seg["candidate_id"].as_str().unwrap_or_default();
        let part = &d.segment_values[id];
        frame(ALT, 10, 10).corner_radius(8).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(text(brand["brand_id"].as_str().unwrap_or("未知"), 17., TYPE).strong());
            let span = seg["end_ms"]
                .as_u64()
                .unwrap_or(0)
                .saturating_sub(seg["start_ms"].as_u64().unwrap_or(0));
            if let (Some(q), Some(eq)) = (seg["quality"].as_f64(), part["equivalent_ms"].as_f64()) {
                ui.label(text(format!("{span} ms × {q:.4} = {eq:.2} ms"), 14., LIME).monospace());
                ui.label(text(
                    format!("本段  {}", valuation(&part["valuation"])),
                    13.,
                    AQUA,
                ));
            } else {
                ui.label(text("当前服务未返回分段估值", 12., GOLD));
            }
            for (key, label) in [
                ("area", "面积"),
                ("position", "位置"),
                ("clarity", "清晰度"),
                ("clutter", "同屏干扰"),
            ] {
                if let Some(v) = seg["weights"][key].as_f64() {
                    ui.horizontal(|ui| {
                        ui.add_sized([62., 17.], egui::Label::new(text(label, 12., DIM)));
                        ui.add(
                            egui::ProgressBar::new(v as f32)
                                .desired_width((ui.available_width() - 57.).max(36.))
                                .desired_height(5.)
                                .fill(AQUA),
                        );
                        ui.label(text(format!("{v:.3}"), 12., TYPE).monospace());
                    });
                }
            }
            ui.label(text(
                format!(
                    "同品牌 {} 处，按最佳一处计时",
                    rows(&seg["candidate_ids"]).len()
                ),
                12.,
                DIM,
            ));
            ui.separator();
            ui.label(text(
                format!(
                    "全片累计  {:.3} 等效秒",
                    brand["equivalent_ms"].as_f64().unwrap_or_default() / 1000.
                ),
                13.,
                TYPE,
            ));
            ui.label(text(valuation(&brand["valuation"]), 14., AQUA));
        });
    }
    if count == 0 {
        ui.label(text("当前时刻暂无有效品牌曝光", 14., TYPE));
        ui.label(text("待复核、过短或未归属的标识暂不计价。", 12., DIM));
    }
    ui.label(text("本段按采样区间计算，试算权重未商业校准。", 11., DIM));
    ui.add_space(8.);
    ui.separator();
}

fn field(raw: &str) -> String {
    let prefix = if raw.trim_start().starts_with(['=', '+', '-', '@'])
        || raw.starts_with(['\t', '\r', '\n'])
    {
        "'"
    } else {
        ""
    };
    format!("\"{prefix}{}\"", raw.replace('"', "\"\""))
}
pub(super) fn table(d: &Detail) -> String {
    let mut s =
        String::from("\u{feff}项目,版本,品牌,有效秒,等效秒,计价口径,币种,金额,质量规则,说明\r\n");
    if let Some(r) = &d.report {
        for b in rows(&r["brands"]) {
            let v = &b["valuation"];
            let fields = [
                d.job.title.clone(),
                d.job.revision.to_string(),
                b["brand_id"].as_str().unwrap_or_default().into(),
                format!(
                    "{:.3}",
                    b["duration_ms"].as_f64().unwrap_or_default() / 1000.
                ),
                format!(
                    "{:.6}",
                    b["equivalent_ms"].as_f64().unwrap_or_default() / 1000.
                ),
                valuation(v),
                v["currency"].as_str().unwrap_or_default().into(),
                v["amount"].as_str().unwrap_or_default().into(),
                r["rules"]["version"].as_str().unwrap_or_default().into(),
                "复核试算，非签认金额".into(),
            ];
            s.push_str(
                &fields
                    .iter()
                    .map(|v| field(v))
                    .collect::<Vec<_>>()
                    .join(","),
            );
            s.push_str("\r\n");
        }
    }
    s
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "Requires a local completed job with reviewed brands"]
    fn inspected_brand_csv() {
        use std::{env, fs::File, io::Write};
        let port = env::var("PITCHSIDE_API_PORT").unwrap().parse().unwrap();
        let client = Client::new(port, "").unwrap();
        let detail = client
            .detail(&env::var("PITCHSIDE_TEST_JOB").unwrap())
            .unwrap();
        let csv = table(&detail);
        assert!(csv.lines().count() > 1);
        File::create_new(env::var("PITCHSIDE_TEST_CSV").unwrap())
            .unwrap()
            .write_all(csv.as_bytes())
            .unwrap();
    }
    #[test]
    fn direct_url_is_not_a_filename_or_credential_store() {
        use pitchside_desktop::client::validate_live;
        for url in [
            "http://localhost:8001/stream.ts",
            "https://example.invalid/live.m3u8",
            "rtsp://example.invalid:554/a",
        ] {
            assert!(validate_live(url).is_ok());
        }
        for url in [
            "",
            "file:///a",
            "rtsp://user@example.invalid/a",
            "https:///",
            "https://x/live?secret",
            "http://x/a\nb",
        ] {
            assert!(validate_live(url).is_err());
        }
    }

    #[test]
    #[ignore = "Requires a local analysis server, authorized fixture and local test stream"]
    fn desktop_round_trip() {
        let port = std::env::var("PITCHSIDE_API_PORT")
            .unwrap()
            .parse()
            .unwrap();
        let live = std::env::var("PITCHSIDE_FIXTURE_LIVE").is_ok();
        let ctx = Context::default();
        let mut d = Desktop::new(port, &ctx);
        let started = Instant::now();
        let mut frame = |d: &mut Desktop, events| {
            assert!(
                started.elapsed() < Duration::from_secs(300),
                "timeout {:?} {:?}",
                d.space,
                d.message
            );
            ctx.run(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, vec2(1366., 800.))),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    d.pump(ctx);
                    if matches!(d.space, Space::Review | Space::Results) {
                        d.prepare_review(ctx);
                    }
                    match d.space {
                        Space::Import => d.intake_ui(ctx),
                        Space::Results => d.overview_ui(ctx),
                        Space::Review => d.review_ui(ctx),
                        _ => panic!("unexpected screen"),
                    }
                },
            )
        };
        let press=|d:&mut Desktop,label:&str,render:&mut dyn FnMut(&mut Desktop,Vec<egui::Event>)->egui::FullOutput|{
            render(d,vec![]);
            let output=render(d,vec![]);
            let pos=output.shapes.iter().find_map(|s|match &s.shape{
                egui::Shape::Text(t) if t.galley.text()==label=>Some(t.pos+t.galley.size()*0.5),_=>None
            }).unwrap_or_else(||panic!("missing {label}"));
            assert!(pos.y<800. && pos.x<1366.);
            for pressed in [true,false]{
                render(d,vec![egui::Event::PointerMoved(pos),egui::Event::PointerButton{pos,button:egui::PointerButton::Primary,pressed,modifiers:egui::Modifiers::default()}]);
            }
        };
        while d.connection.connecting {
            frame(&mut d, vec![]);
            std::thread::sleep(Duration::from_millis(80));
        }
        assert!(d.connection.write(), "{:?}", d.connection.error);
        if live {
            press(&mut d, "直播 URL", &mut frame);
            assert!(d.input.stream);
            let url = std::env::var("PITCHSIDE_FIXTURE_LIVE").unwrap();
            frame(&mut d, vec![egui::Event::Paste(url.clone())]);
            assert_eq!(d.input.address, url);
            d.input.file.title = "本机直播回归".into();
        } else {
            d.input.file.choose(PathBuf::from(
                std::env::var_os("PITCHSIDE_PREVIEW_TEST").unwrap(),
            ));
            d.input.file.title = "本机录像回归".into();
        }
        d.input.gallery = Some(PathBuf::from(
            std::env::var_os("PITCHSIDE_TEST_GALLERY").unwrap(),
        ));
        press(
            &mut d,
            if live {
                "启动直播分析"
            } else {
                "开始分析     →"
            },
            &mut frame,
        );
        assert!(d.working || !d.work.selected.is_empty(), "{:?}", d.message);
        let mut saw_preview = false;
        let mut stopped = false;
        while d.space != Space::Review || d.review.monitor.timeline.is_none() {
            frame(&mut d, vec![]);
            assert!(!d.message.as_ref().is_some_and(|m| m.1), "{:?}", d.message);
            saw_preview |= d.preview.texture.is_some();
            if let Some(v) = d.work.detail.as_ref() {
                assert_ne!(v.job.status, Status::Failed, "{:?}", v.job.error);
                if live && !stopped && saw_preview && v.job.processed_frames >= 6 && !d.work.loading
                {
                    press(&mut d, "结束并保留", &mut frame);
                    assert!(d.working);
                    stopped = true;
                }
            }
            std::thread::sleep(Duration::from_millis(150));
        }
        assert!(saw_preview);
        assert!(!live || stopped);
        let detail = d.work.detail.as_ref().unwrap();
        assert!(detail.config["board_logos"]["marks_sha256"].is_string());
        assert!(
            detail.job.summary["runtime_devices"]["logo"]
                .as_str()
                .unwrap()
                .starts_with("cuda")
        );
        println!(
            "{} {} samples {} ms",
            detail.job.id, detail.job.processed_frames, detail.job.processed_ms
        );
        press(&mut d, "确认复核  →  品牌总结", &mut frame);
        assert_eq!(d.space, Space::Results);
        press(&mut d, "撰写 AI 总结", &mut frame);
        press(&mut d, "预览本机摘要", &mut frame);
        loop {
            std::thread::sleep(Duration::from_millis(120));
            let output = frame(&mut d, vec![]);
            if output
                .shapes
                .iter()
                .any(|s| matches!(&s.shape,egui::Shape::Text(t) if t.galley.text()=="复制全文"))
            {
                break;
            }
        }
    }
    #[test]
    fn short_video_preview_if_provided() {
        if let Some(path) = std::env::var_os("PITCHSIDE_PREVIEW_TEST") {
            let data = decode(path.into(), 500, 2000).unwrap();
            assert_eq!(data.len(), 12 * BYTES);
            assert_ne!(&data[..BYTES], &data[BYTES..BYTES * 2]);
        }
    }
    #[test]
    fn cursor_excludes_gaps_and_right_end() {
        let list = serde_json::json!([{"start_ms":5,"end_ms":12},{"start_ms":15,"end_ms":20}]);
        for t in [0, 4, 12, 14, 20] {
            assert!(active(&list, t).is_none());
        }
        assert_eq!(active(&list, 15).unwrap()["end_ms"], 20);
        assert_eq!(field(" +cmd"), "\"' +cmd\"");
        assert_eq!(field("a\"b"), "\"a\"\"b\"");
    }
}
