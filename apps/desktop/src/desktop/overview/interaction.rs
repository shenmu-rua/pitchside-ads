//! Headless pointer input over actual egui controls. No OS clipboard or network.
use super::*;
use serde_json::json;

fn task() -> Detail {
    serde_json::from_value(json!({
        "id":"sample","video_id":"clip","title":"review","source_kind":"file",
        "match_id":"match","match_name":"test","status":"finished","revision":1,
        "processed_frames":2,"processed_ms":300,"created_at":"","updated_at":"",
        "summary":{"gap_ms":100,"stages":{"brand":"brand-dino"}},
        "config":{},"exports":[],"export_status":"ready","audit":[],
        "report":{"unknown_ms":40,"unknown":[{"start_ms":40,"end_ms":80}],
          "brands":[{"brand_id":"Test","duration_ms":90,"intervals":[{"start_ms":210,"end_ms":300}]}]}
    })).unwrap()
}

pub(in crate::desktop) fn click<T>(label: &str, mut render: impl FnMut(&mut Ui) -> Option<T>) -> T {
    let ctx = Context::default();
    let mut answer = None;
    let mut frame = |events| {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                vec2(720., 700.),
            )),
            events,
            ..Default::default()
        };
        ctx.run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                if let Some(value) = render(ui) {
                    answer = Some(value);
                }
            });
        })
    };
    let output = frame(vec![]);
    let pos = output
        .shapes
        .iter()
        .find_map(|s| match &s.shape {
            egui::Shape::Text(t) if t.galley.text() == label => Some(t.pos + t.galley.size() * 0.5),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing control {label}"));
    assert!((0.0..720.).contains(&pos.x) && (0.0..700.).contains(&pos.y));
    for pressed in [true, false] {
        frame(vec![
            egui::Event::PointerMoved(pos),
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::default(),
            },
        ]);
    }
    answer.expect("no response to click")
}

#[test]
fn stopped_jobs_offer_manual_import_without_submitting() {
    let mut d = task();
    for (status, source) in [
        (Status::Failed, "stream"),
        (Status::Failed, "file"),
        (Status::Cancelled, "file"),
    ] {
        d.job.status = status;
        d.job.source_kind = source.to_string();
        let page = click("返回素材导入", |ui| {
            let mut out = Response::default();
            recovery(ui, &d, true, &mut out);
            assert!(!out.retry && !out.refresh);
            out.goto
        });
        assert_eq!(page, Space::Import);
    }
}

#[test]
fn ranking_and_review_links_point_to_observed_samples() {
    let d = task();
    let samples = [0, 200]
        .into_iter()
        .enumerate()
        .map(|(index, start)| {
            serde_json::from_value(json!({
                "frame_index":index,"start_ms":start,"end_ms":start+100,"source_ms":start,
                "gap_before_ms":index*100,"end_estimated":false,"cut_id":0,"width":10,"height":10,
                "board_visible":true,"area_ratio":0.2,"board_pixels":20,
                "brand_status":"unknown","logo_status":"ok","logos":[],
                "original_sha256":"a","overlay_sha256":"b","mask_sha256":"c"
            }))
            .unwrap()
        })
        .collect();
    let t = Timeline::new(samples, false).unwrap();
    for at in [210, 40, 200] {
        let result = click(&timecode(at), |ui| {
            let mut out = Response::default();
            ranking::show(ui, &d, Some(&t), &mut out);
            out.at
        });
        assert_eq!(result, at);
        assert!(t.index_at(result).is_some());
    }
}

#[test]
fn approval_button_uses_only_the_current_previews_token() {
    let d = task();
    let a: Acceptance = serde_json::from_value(json!({
        "job_id":"sample","revision":1,"seq":0,"state":"pending","ready":true,
        "events":[],"history":[],"limitations":[],"disputes":[]
    }))
    .unwrap();
    let mut desk = Dashboard::default();
    let action = click("预览本机摘要", |ui| {
        desk.draft.show(ui, &d, &a, true, true)
    });
    assert!(matches!(action, draft::Action::Preview));
    let token = "a".repeat(64);
    let preview = json!({"revision":1,"seq":0,"mode":"local","ready":true,"reason":"not_approved",
        "provider_host":"reports.example.invalid","model":"demo","approval_token":token,
        "facts":{"observed_ms":200,"board_visible_ms":200,"known_ms":90,"unknown_ms":40,"brand_count":1},"text":"local"});
    desk.receive_analysis(Ok(serde_json::from_value(preview).unwrap()));
    let action = click("同意本次发送并生成分析", |ui| {
        desk.draft.show(ui, &d, &a, true, true)
    });
    assert!(matches!(action,draft::Action::Generate(t) if t==token));
    desk.reset_analysis();
    assert!(matches!(
        click("预览本机摘要", |ui| desk
            .draft
            .show(ui, &d, &a, true, true)),
        draft::Action::Preview
    ));
}
