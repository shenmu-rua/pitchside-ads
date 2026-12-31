//! Opt-in, read-only rendering test. Captures the application framebuffer only.
//! Completed recordings must already exist on a local test service.
use super::*;
use egui::{ColorImage, ViewportCommand};
use image::{ImageEncoder, codecs::png::PngEncoder};
use std::{
    fs::{self, File},
    path::Path,
};

const FILES: [&str; 14] = [
    "import",
    "results",
    "overlay",
    "compare",
    "mask",
    "source",
    "contract",
    "policy",
    "rates",
    "checks",
    "delivery",
    "candidates",
    "brands",
    "live",
];

struct Capture {
    ui: Desktop,
    job: String,
    dest: PathBuf,
    cursor: u64,
    size: egui::Vec2,
    current: usize,
    waiting: bool,
    stable: Option<Instant>,
    started: Instant,
    resized: bool,
}
fn write_new(path: &Path, image: &ColorImage) -> Result<()> {
    let file = File::create_new(path).map_err(|e| e.to_string())?;
    let bytes: Vec<u8> = image
        .pixels
        .iter()
        .flat_map(|v| [v.r(), v.g(), v.b()])
        .collect();
    PngEncoder::new(file)
        .write_image(
            &bytes,
            image.width() as u32,
            image.height() as u32,
            image::ExtendedColorType::Rgb8,
        )
        .map_err(|e| e.to_string())
}
impl Capture {
    fn target(&mut self, ctx: &Context) -> bool {
        let d = &mut self.ui;
        if self.job == "demo" {
            return d.demo.seek_for_capture(self.cursor);
        }
        if d.connection.catalog.is_none() || d.library.busy {
            return false;
        }
        if self.current == 0 {
            return !d.library.jobs.is_empty();
        }
        if FILES[self.current] == "live" {
            d.input.stream = true;
            d.space = Space::Import;
            return true;
        }
        if d.work.selected.is_empty() {
            d.select(ctx, self.job.clone());
            return false;
        }
        if !d.work.detail.as_ref().is_some_and(|v| v.job.done()) {
            return false;
        }
        if self.current == 1 {
            return d.space == Space::Results && d.review.monitor.timeline.is_some();
        }
        if FILES[self.current] == "brands" {
            d.space = Space::Results;
            d.dashboard.inspect_brands();
            return d.work.acceptance.is_some();
        }
        if self.current == 11 {
            d.space = Space::Revision;
            d.revisions.tab = revisions::Tab::Evidence;
            // Use the same identity and revision checks as the inspector link.
            if let (Some(t), Some(detail), Some(acceptance)) = (
                &d.review.monitor.timeline,
                &d.work.detail,
                &d.work.acceptance,
            ) && let Some(logo) = t
                .current()
                .and_then(|f| f.logos.iter().find(|l| l.supplemental()))
                && d.revisions.locate(&logo.id, t, detail, acceptance).is_err()
            {
                return false;
            }
            return d.work.acceptance.is_some() && d.review.monitor.idle();
        }
        if self.current == 7 || self.current == 8 {
            d.space = Space::Revision;
            d.revisions.tab = if self.current == 7 {
                revisions::Tab::Rules
            } else {
                revisions::Tab::Rates
            };
            return d.work.acceptance.is_some();
        }
        if self.current == 9 || self.current == 10 {
            d.space = Space::Results;
            d.dashboard.inspect(self.current == 10);
            return d.work.acceptance.is_some();
        }
        if self.current == 6 {
            d.space = Space::Contract;
            return d.work.acceptance.is_some();
        }
        d.space = Space::Review;
        let Some(t) = d.review.monitor.timeline.as_mut() else {
            return false;
        };
        let Some(client) = d.connection.client.as_ref() else {
            return false;
        };
        if !t.full().contains(&self.cursor) {
            return false;
        }
        if t.cursor() != self.cursor {
            t.seek(self.cursor);
        }
        d.review.mode = match self.current {
            2 => review::Mode::Overlay,
            3 => review::Mode::Wipe,
            4 => review::Mode::Mask,
            _ => review::Mode::Source,
        };
        d.review.ready(client, ctx) && d.review.monitor.idle()
    }
    fn tick(&mut self, ctx: &Context) -> Result<bool> {
        if self.current == FILES.len() {
            return Ok(true);
        }
        if self.started.elapsed() > Duration::from_secs(75) {
            return Err(format!(
                "读取阶段 {} 超时，检查服务、权限、帧清单和位置。",
                self.current
            ));
        }
        if !self.resized {
            ctx.send_viewport_cmd(ViewportCommand::InnerSize(self.size));
            self.resized = true;
        }
        if self.waiting {
            let shot = ctx.input(|i| {
                i.events.iter().find_map(|event| match event {
                    egui::Event::Screenshot { image, .. } => Some(image.clone()),
                    _ => None,
                })
            });
            if let Some(image) = shot {
                let file = if self.job == "demo" {
                    "demo"
                } else {
                    FILES[self.current]
                };
                write_new(&self.dest.join(format!("{file}.png")), &image)?;
                let actual = ctx.screen_rect().size();
                println!(
                    "{file}  {} × {}   logical {:.1} × {:.1}",
                    image.width(),
                    image.height(),
                    actual.x,
                    actual.y
                );
                if (self.size - actual).abs().max_elem() > 1. {
                    return Err("窗口实际尺寸与预期不符".into());
                }
                self.waiting = false;
                self.stable = None;
                self.current += 1;
                if self.job == "demo" || self.current == FILES.len() {
                    return Ok(true);
                }
            }
        }
        if !self.waiting {
            if self.target(ctx) {
                if self.stable.get_or_insert_with(Instant::now).elapsed()
                    > Duration::from_millis(300)
                {
                    self.waiting = true;
                    ctx.send_viewport_cmd(ViewportCommand::Screenshot(egui::UserData::default()));
                }
            } else {
                self.stable = None;
            }
        }
        Ok(false)
    }
}
impl eframe::App for Capture {
    fn raw_input_hook(&mut self, _: &Context, raw: &mut egui::RawInput) {
        raw.events
            .retain(|v| matches!(v, egui::Event::Screenshot { .. }));
        raw.hovered_files.clear();
        raw.dropped_files.clear();
        raw.modifiers = egui::Modifiers::NONE;
    }
    fn update(&mut self, ctx: &Context, frame: &mut eframe::Frame) {
        self.ui.update(ctx, frame);
        match self.tick(ctx) {
            Ok(false) => ctx.request_repaint_after(Duration::from_millis(32)),
            Ok(true) => ctx.send_viewport_cmd(ViewportCommand::Close),
            Err(e) => {
                eprintln!("{e}");
                ctx.send_viewport_cmd(ViewportCommand::Close);
            }
        }
    }
}
pub(crate) fn run(port: u16) -> eframe::Result {
    let argv = std::env::args().skip(2).collect::<Vec<_>>();
    let [job, ms, w, h, output] = argv.as_slice() else {
        eprintln!("--inspect-ui JOB MS WIDTH HEIGHT NEW_DIRECTORY");
        std::process::exit(2);
    };
    let job = job.clone();
    let cursor = ms.parse::<u64>().unwrap_or(u64::MAX);
    let width = w.parse::<u32>().unwrap_or(0);
    let height = h.parse::<u32>().unwrap_or(0);
    let dest = PathBuf::from(output);
    let demo = job == "demo";
    if (!demo && (job.len() != 32 || !job.bytes().all(|b| b.is_ascii_hexdigit())))
        || cursor > 10_800_000
        || !(860..=3840).contains(&width)
        || !(570..=2160).contains(&height)
        || !dest.is_absolute()
        || output.starts_with(r"\\")
        || output.starts_with("//")
        || fs::create_dir(&dest).is_err()
    {
        eprintln!("需要已完成的录像、有效时间和尺寸，以及一个全新的本机输出目录。");
        std::process::exit(2);
    }
    let check = dest.clone();
    let size = vec2(width as f32, height as f32);
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size(size)
            .with_active(false)
            .with_decorations(false),
        ..Default::default()
    };
    eframe::run_native(
        "SIDELINE · 本机只读验收",
        options,
        Box::new(move |cc| {
            crate::style::configure(&cc.egui_ctx);
            Ok(Box::new(Capture {
                ui: Desktop::new(port, &cc.egui_ctx),
                job,
                dest,
                cursor,
                size,
                current: 0,
                stable: None,
                waiting: false,
                resized: false,
                started: Instant::now(),
            }))
        }),
    )?;
    if demo {
        if !check.join("demo.png").is_file() {
            std::process::exit(1);
        }
    } else if !FILES
        .iter()
        .all(|name| check.join(format!("{name}.png")).is_file())
    {
        std::process::exit(1);
    }
    Ok(())
}
