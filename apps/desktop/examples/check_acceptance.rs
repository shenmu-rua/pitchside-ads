//! Invoked via apps/api/tests/desktop_live_check.py with a freshly seeded test service.
//! It has no caller-specified job. All writes target the generated fixture it uploads.
use pitchside_desktop::{
    agreement::{Form, Intent, Party, Stamp, Terms},
    client::{Client, Result},
    lookup::{Lookup, Query, Vote},
    reconciliation::{Totals, cues, history},
    revision::{Draft, Edit, Preview, Rate},
    wire::{Acceptance, Role, Selection},
};
use serde::Deserialize;
use serde_json::json;
use std::{
    io::{self, Read},
    time::{Duration, Instant},
};

#[derive(Deserialize)]
struct Fixture {
    port: u16,
    test_id: String,
    issuer: String,
    buyer: String,
    seller: String,
    access: String,
    readonly: String,
}
fn send(
    c: &Client,
    view: &Acceptance,
    video: &str,
    credentials: &Fixture,
    op: Intent,
    user: &str,
) -> Result<Acceptance> {
    let mut form = Form::load(view, video)?;
    form.intent = op;
    form.actor = user.into();
    let key = match user {
        "issuer" => &credentials.issuer,
        "buyer" => &credentials.buyer,
        "seller" => &credentials.seller,
        _ => return Err("测试角色无效".into()),
    };
    match op {
        Intent::Terms => {
            form.terms = Terms {
                contract_id: "SYNTHETIC".into(),
                video_id: video.into(),
                brand_id: "fixture".into(),
                party_a: Party {
                    id: "buyer".into(),
                    name: "测试甲方".into(),
                },
                party_b: Party {
                    id: "seller".into(),
                    name: "测试乙方".into(),
                },
                metric: "effective_seconds".into(),
                condition: "gte".into(),
                minimum_seconds: "1.250".into(),
            };
        }
        Intent::Correct => {
            form.dispute = view.disputes[0]["dispute_id"].as_u64();
            form.reason = "依据测试修订结案".into();
        }
        Intent::Dispute | Intent::Return => form.reason = "仅验证工作流，非真实业务".into(),
        _ => {}
    }
    let request = form.prepare(view, video)?;
    assert!(request.signed);
    c.contract(&view.job_id, request.action, &request.body, key)
}
fn run() -> Result<()> {
    let f: Fixture = serde_json::from_reader(io::stdin().lock().take(8192))
        .map_err(|_| "仅供隔离验收脚本调用")?;
    if !f.test_id.starts_with("fixture-")
        || f.test_id.len() != 40
        || f.access.is_empty()
        || f.readonly.is_empty()
    {
        return Err("缺少临时工作区身份".into());
    }
    let c = Client::new(f.port, &f.access)?;
    let read = Client::new(f.port, &f.readonly)?;
    let cat = c.catalog()?;
    if cat.board.len() != 1
        || cat.board[0].id != f.test_id
        || !cat.acceptance_ready
        || cat.role != Role::Admin
        || c.jobs(0, 1)?.total != 0
    {
        return Err("未检测到空白的专用合成服务".into());
    }
    assert_eq!(read.catalog()?.role, Role::Read);
    let opts = Selection {
        board: f.test_id.clone(),
        logo: Some(format!("{}-obb", f.test_id)),
        title: "合成验收".into(),
        match_id: f.test_id.clone(),
        ..Default::default()
    };
    let folder = std::env::current_dir().map_err(|_| "临时工作区不可读")?;
    let job = c.upload(&folder.join("fixture.avi"), &opts, 2_000_000)?;
    let id = &job.id;
    let started = Instant::now();
    let finished = loop {
        let d = c.detail(id)?;
        if d.job.done() && d.export_status == "ready" {
            break d;
        }
        if (!d.job.status.active() && !d.job.done())
            || d.export_status == "failed"
            || started.elapsed() > Duration::from_secs(40)
        {
            return Err("合成任务未按时完成".into());
        }
        std::thread::sleep(Duration::from_millis(120));
    };
    assert_eq!(finished.job.match_id, f.test_id);
    let video = &finished.job.video_id;
    let zero = read.acceptance(id)?;
    assert!(zero.seq == 0 && zero.revision == 1 && zero.state == "draft");
    assert!(
        send(&read, &zero, video, &f, Intent::Terms, "issuer")
            .unwrap_err()
            .starts_with("HTTP 403")
    );
    let one = send(&c, &zero, video, &f, Intent::Terms, "issuer")?;
    assert!(
        send(&c, &zero, video, &f, Intent::Terms, "issuer")
            .unwrap_err()
            .starts_with("HTTP 409")
    );
    let pending = send(&c, &one, video, &f, Intent::Publish, "issuer")?;
    let prior = read.check_publication(id, 1)?;
    assert!(prior.for_current(&pending));
    let half = send(&c, &pending, video, &f, Intent::Confirm, "buyer")?;
    assert!(!prior.for_current(&half));
    assert!(
        send(&c, &pending, video, &f, Intent::Confirm, "seller")
            .unwrap_err()
            .starts_with("HTTP 409")
    );
    let accepted = send(&c, &half, video, &f, Intent::Confirm, "seller")?;
    assert_eq!(accepted.state, "accepted");
    assert!(accepted.result.as_ref().unwrap()["met"].is_null());
    assert!(read.check_publication(id, 1)?.for_current(&accepted));
    assert!(
        read.release(id, 1, accepted.seq, false)
            .unwrap_err()
            .starts_with("HTTP 403")
    );
    let archive = c.release(id, 1, accepted.seq, false)?;
    assert_eq!(archive.acceptance_status.as_deref(), Some("accepted"));
    let current = Stamp::of(&accepted);
    let reply = read.inquire(&current, "合同要求曝光多少秒？")?;
    assert!(reply.answered && !reply.sources.is_empty());
    assert!(!read.inquire(&current, "帮我提交签认")?.answered);
    let mut q = Query {
        by: Lookup::JobId,
        value: id.clone(),
        ..Default::default()
    };
    let found = read.trace_publications(&q)?;
    let hit = &found.items[0];
    assert_eq!(hit.party_a, Vote::Confirm);
    assert_eq!(hit.party_b, Vote::Confirm);
    assert!(hit.current);
    assert_eq!(
        hit.package.as_ref().unwrap().archive_sha256,
        archive.archive_sha256
    );
    q.by = Lookup::Reference;
    q.value = hit.reference.clone();
    assert!(
        read.trace_publications(&q)?.items[0]
            .package
            .as_ref()
            .unwrap()
            .current
    );

    c.download(id, &archive, &folder.join("signed.zip"), |_, _| {})?;
    let disputed = send(&c, &accepted, video, &f, Intent::Dispute, "buyer")?;
    assert_eq!(disputed.state, "disputed");
    assert!(!read.check_publication(id, 1)?.current);
    let base = read.report(id, 1)?;
    let basis = Totals::read(&base)?;
    let options = cues(&base)?;
    let samples = read.timeline(id, false, || true)?;
    assert_eq!(options.len(), 5);
    for cue in &options {
        let (_, _, logo) = cue.source(&samples).ok_or("合成候选与原帧不符")?;
        assert!(logo.brand_id.is_none());
    }
    let mut draft = Draft::load(&disputed, &base)?;
    draft.operator = "fixture".into();
    draft.reason = "synthetic correction".into();
    draft.edits.rules.version = "test-2".into();
    draft.edits.rules.values[3] = "250".into();
    draft.edits.rules.values[0] = "0.7611539909598637".into();
    draft.edits.rules.values[2] = "0".into();
    let first = "frame:0:logo:0";
    assert_eq!(base["evidence"][first]["end_ms"], 500);
    assert!(base["evidence"][first]["brand_id"].is_null());
    assert_eq!(base["known_ms"], 0);
    let mut mark = Edit::new(first, 0, 375);
    mark.brand_id = Some("fixture".into());
    mark.asset_id = Some("fixture-1".into());
    draft.set_edit(None, mark, &base)?;
    let mut reject = Edit::new(first, 375, 500);
    reject.exclude = true;
    draft.set_edit(None, reject, &base)?;
    let mut rate = Rate::new(0, 2100);
    rate.price = "1.0000400".into();
    draft.edits.rates.push(rate);
    let req = draft.prepare(&disputed, &base)?;
    assert!(
        Preview::inspect(&read, req.clone())
            .unwrap_err()
            .starts_with("HTTP 403")
    );
    let preview = Preview::inspect(&c, req.clone())?;
    assert_eq!(preview.report["rates"][0]["price"], "1.0000400");
    assert_eq!(
        preview.report["rules"]["min_score"].as_f64(),
        Some(0.7611539909598637)
    );
    assert_eq!(preview.report["known_ms"], 375);
    assert_eq!(preview.report["brands"][0]["brand_id"], "fixture");
    assert_eq!(preview.report["brands"][0]["valuation"]["kind"], "scenario");
    assert_eq!(
        preview.report["reviews"][1]["after"]["reasons"],
        json!(["excluded"])
    );
    let proposed = Totals::compare(&preview.report, &basis.basis)?;
    assert_eq!(proposed.brands["fixture"].duration, 375);
    assert_eq!(history(&read, id, 1)?.len(), 1);
    let written = preview.commit(&c, req.clone())?;
    assert_eq!(written.job.revision, 2);
    assert_eq!(read.report(id, 1)?, base);
    let chain = history(&read, id, 2)?;
    assert_eq!(chain[1].operator.as_deref(), Some("fixture"));
    assert_eq!(
        Totals::compare(&read.report(id, 2)?, &basis.basis)?,
        proposed
    );
    assert!(c.revise(id, &req.body).unwrap_err().starts_with("HTTP 409"));
    let updated = read.acceptance(id)?;
    let next = Draft::load(&updated, written.report.as_ref().unwrap())?;
    assert_eq!(next.old().reviews.len(), 2);
    assert_eq!(next.old().rules.values[0], "0.7611539909598637");
    assert_eq!(next.old().reviews[0].operator, "fixture");
    assert!(next.old().reviews[1].exclude);
    let resolved = send(&c, &updated, video, &f, Intent::Correct, "issuer")?;
    assert_eq!(resolved.state, "stale");
    let second = send(&c, &resolved, video, &f, Intent::Publish, "issuer")?;
    assert_eq!(second.current.as_ref().unwrap()["decisions"], json!([]));
    assert!(read.check_publication(id, 2)?.for_current(&second));
    assert!(!read.check_publication(id, 1)?.current);
    let returned = send(&c, &second, video, &f, Intent::Return, "seller")?;
    assert_eq!(returned.state, "returned");
    assert_eq!(returned.history[0]["state"], "accepted");
    assert_eq!(returned.seq, 8);
    assert!(read.inquire(&current, "签认状态如何？").is_err());
    let previous = read.trace_publications(&q)?;
    assert!(!previous.items[0].current);
    assert!(!previous.items[0].package.as_ref().unwrap().current);
    q.by = Lookup::ContractId;
    q.value = "SYNTHETIC".into();
    let versions = read.trace_publications(&q)?;
    assert_eq!(versions.items.len(), 2);
    assert_eq!(versions.items[0].party_b, Vote::Return);
    let basis = read.inquire(&Stamp::of(&returned), "第1条复核依据是什么？")?;
    assert!(basis.answered && !basis.sources.is_empty());
    println!("fixture: R2 / E8 / V2 · accepted -> disputed -> stale -> pending -> returned");
    Ok(())
}
fn main() {
    if let Err(err) = run() {
        eprintln!("{err}");
        std::process::exit(1)
    }
}
