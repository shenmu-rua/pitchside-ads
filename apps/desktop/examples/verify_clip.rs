//! Explicit local smoke test for a short, authorized recording.
//! No service credentials, external requests, alias switches or acceptance writes.
use pitchside_desktop::{
    client::Client,
    evidence::{Layer, Target},
    wire::{Job, Selection, Status},
};
use std::{
    env,
    path::Path,
    thread::sleep,
    time::{Duration, Instant},
};

fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    let port = env::var("PITCHSIDE_API_PORT")
        .map_err(|_| "须显式指定测试端口 PITCHSIDE_API_PORT")?
        .parse()
        .map_err(|_| "端口无效")?;
    let c = Client::new(port, "")?;
    let catalog = c.catalog()?;
    let (job, destination): (Job, &String) = match &args[..] {
        [op, id, dest] if op == "read" => (c.progress(id)?, dest),
        [op, file, choice, match_id, title, dest] if op == "submit" => {
            if !catalog.board.iter().any(|m| m.id == *choice) {
                return Err("指定栏面验证引用不存在".into());
            }
            if !catalog.role.can_write() || Path::new(dest).exists() {
                return Err("需要本机操作权限及新的交付文件名".into());
            }
            let selection = Selection {
                board: choice.clone(),
                match_id: match_id.clone(),
                match_name: title.clone(),
                title: "公开短片 · 流程验证".into(),
                ..Selection::default()
            };
            let task = c.upload(Path::new(file), &selection, catalog.limits.max_upload_bytes)?;
            (task, dest)
        }
        _ => {
            return Err(
                "使用 read 任务编号 新ZIP路径，或 submit 录像 栏面模型 比赛编号 比赛名 新ZIP路径"
                    .into(),
            );
        }
    };
    let id = &job.id;
    println!("job={id}");
    let deadline = Instant::now() + Duration::from_secs(1200);
    let d = loop {
        let row = c.detail(id)?;
        match row.job.status {
            Status::Failed | Status::Cancelled => {
                return Err(row.job.error.unwrap_or_else(|| "任务未完成".into()));
            }
            Status::Finished if row.export_status != "preparing" => break row,
            _ => {}
        }
        if Instant::now() >= deadline {
            return Err("已到本次测试时限，请查阅队列".into());
        }
        sleep(Duration::from_millis(900));
    };
    if d.job.source_kind != "file" || d.export_status != "ready" {
        return Err("需要已完成并成功归档的录像".into());
    }
    let a = c.acceptance(id)?;
    if d.job.revision != a.revision {
        return Err("签认和报告修订不一致".into());
    }
    let archive = d.latest_archive(a.seq).ok_or("当前版本没有归档")?;
    let tl = c.timeline(id, false, || true)?;
    let frames = tl.frames();
    let summary = &d.job.summary;
    if summary["media"]["sampled_frames"].as_u64() != Some(frames.len() as u64) {
        return Err("实际样本数和汇总不符".into());
    }
    let source = summary["source_sha256"].as_str().ok_or("缺少源摘要")?;
    let mut checked = 0;
    for sample in [
        &frames[0],
        &frames[frames.len() / 2],
        frames.last().unwrap(),
    ] {
        for layer in [Layer::Original, Layer::Mask, Layer::Overlay] {
            let pixels = c.evidence(id, sample, layer)?;
            if pixels.size.contains(&0) {
                return Err("空画面".into());
            }
            checked += 1;
        }
    }
    let (_, m) = c.playback(id, Target::Frame(1), source)?;
    if !m.exact || m.archival {
        return Err("回放首段未确认原帧或用途标志错误".into());
    }
    let report = c.report(id, d.job.revision)?;
    if d.report.as_ref() != Some(&report) || c.revisions(id)?.is_empty() {
        return Err("报告修订读回不一致".into());
    }
    let n = c.download(id, archive, Path::new(destination), |_, _| {})?;
    println!(
        "samples={} checked={checked} observed_ms={} board_ms={} archive_bytes={n} sha256={} state={}",
        frames.len(),
        summary["observed_ms"],
        summary["board_visible_ms"],
        archive.archive_sha256,
        a.state
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
