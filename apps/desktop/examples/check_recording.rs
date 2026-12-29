//! Exercise the same loopback upload, polling, evidence and ZIP paths as the GUI.
use pitchside_desktop::{client::Client, evidence::Layer, wire::Selection};
use std::{
    path::Path,
    thread::sleep,
    time::{Duration, Instant},
};

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [port, dest, action, rest @ ..] = args.as_slice() else {
        return Err(
            "PORT OUTPUT_DIR (upload VIDEO TITLE BOARD LOGO_OR_DASH DEVICE [GALLERY] | inspect JOB)".into(),
        );
    };
    let dir = Path::new(dest);
    if !dir.is_absolute() || !dir.is_dir() {
        return Err("需要已有本地输出目录的绝对路径".into());
    }
    let client = Client::new(port.parse().map_err(|_| "端口无效")?, "")?;
    let id = match (action.as_str(), rest) {
        ("inspect", [id]) => id.clone(),
        ("upload", [file, title, board, logo, device, gallery @ ..]) if gallery.len() <= 1 => {
            let catalog = client.catalog()?;
            let settings = Selection {
                title: title.clone(),
                match_name: title.clone(),
                board: board.clone(),
                logo: (logo != "-").then(|| logo.clone()),
                brand: gallery.first().cloned(),
                device: device.clone(),
                ..Default::default()
            };
            settings.validate()?;
            if !catalog.board.iter().any(|c| c.id == *board)
                || settings
                    .logo
                    .as_ref()
                    .is_some_and(|id| !catalog.logo.iter().any(|c| &c.id == id))
                || settings
                    .brand
                    .as_ref()
                    .is_some_and(|id| !catalog.brand.iter().any(|c| &c.id == id))
            {
                return Err("目录中未找到指定模型".into());
            }
            client
                .upload(Path::new(file), &settings, catalog.limits.max_upload_bytes)?
                .id
        }
        _ => return Err("需要明确指定 upload 或 inspect 及对应参数".into()),
    };
    println!("job={id}");
    let start = Instant::now();
    let detail = loop {
        if start.elapsed() > Duration::from_secs(1200) {
            return Err("等待任务或导出超时，请使用 inspect 检查原任务".into());
        }
        let job = client.progress(&id)?;
        if job.done() {
            let d = client.detail(&id)?;
            if d.export_status == "ready" {
                break d;
            }
            if d.export_status == "failed" {
                return Err("自动导出失败".into());
            }
        } else if !job.status.active() {
            return Err(job.error.unwrap_or_else(|| job.status.label().into()));
        }
        sleep(Duration::from_secs(1));
    };
    let revision = detail.job.revision;
    let acceptance = client.acceptance(&id)?;
    let report = client.report(&id, revision)?;
    if !report.is_object() || acceptance.revision != revision {
        return Err("报告或签认版本不一致".into());
    }
    let timeline = client.timeline(&id, false, || true)?;
    let frames = timeline.frames();
    if detail.job.summary["vote_review"].is_object() {
        let cues = pitchside_desktop::reconciliation::cues(&report)?;
        let mut total = 0;
        for sample in frames {
            for logo in sample.logos.iter().filter(|l| l.supplemental()) {
                let cue = cues
                    .iter()
                    .find(|c| c.id == logo.id)
                    .ok_or("报告缺少补检候选")?;
                if cue.brand.is_some() || cue.source(&timeline).is_none() {
                    return Err("补检候选已自动归属或与帧证据不一致".into());
                }
                total += 1;
            }
        }
        println!(
            "supplemental_frames={} supplemental_candidates={total}",
            timeline.supplemental_count()
        );
    }
    let frame = frames
        .iter()
        .find(|f| f.board_visible && f.has_evidence())
        .or_else(|| frames.iter().find(|f| f.has_evidence()))
        .ok_or("缺少可回放证据")?;
    for layer in [Layer::Original, Layer::Overlay, Layer::Mask] {
        client.evidence(&id, frame, layer)?;
    }
    let archive = detail
        .latest_archive(acceptance.seq)
        .ok_or("缺少当前版本的核验包")?;
    let bytes = client.download(&id, archive, &dir.join(format!("{id}.zip")), |_, _| {})?;
    println!(
        "revision={revision} frames={} cursor={} bytes={bytes} sha256={}",
        frames.len(),
        frame.start_ms,
        archive.archive_sha256
    );
    Ok(())
}
