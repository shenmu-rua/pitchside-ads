//! Version-bound local correction desk. Only the confirmation modal can
//! construct a write command. The existing report remains in view throughout.
use super::{overview::pair, *};
use egui::{ScrollArea, TextEdit};
use pitchside_desktop::{
    agreement::Stamp,
    reconciliation::{Cue, Entry, Totals, cues, history},
    revision::{Action, Draft, Edit, Inputs, Prepared, Preview, RULE_FIELDS, Rate},
    timeline::timecode,
};
use serde_json::Value;
mod candidates;
mod compare;
mod policy;

pub(super) type Loaded = Option<Result<Box<Session>>>;
#[derive(Clone, Copy, Default, Eq, PartialEq, Debug)]
pub(super) enum Tab {
    #[default]
    Evidence,
    Rules,
    Rates,
    Changes,
    History,
}
#[derive(Default)]
pub(super) struct Desk {
    session: Loaded,
    saved_from: Option<(Stamp, String, Totals, Inputs)>,
    pub(super) tab: Tab,
    pub(super) leave: Option<Leave>,
    accepted_close: bool,
}
#[derive(Clone)]
pub(super) enum Leave {
    Open(String),
    Connect,
    Submit,
    Reset,
    Close,
}
pub(super) struct Session {
    draft: Draft,
    totals: Totals,
    cues: Vec<Cue>,
    picks: candidates::Selection,
    seen: Option<Box<(Preview, Totals)>>,
    past: Option<Vec<Entry>>,
    compared: Option<(u64, Totals, Inputs)>,
    confirm: bool,
    acknowledge: bool,
    undo: Vec<Inputs>,
    problem: Option<String>,
}
pub(super) enum Readback {
    Recalculated(Preview, Totals),
    History(Vec<Entry>),
    Compared(u64, Totals, Inputs),
}
enum Next {
    Jump(u64),
    Reload,
    History,
    Compare(u64),
    Discard,
    Inspect,
    Save,
}

pub(super) fn load(d: &Detail, a: Option<&Acceptance>) -> Loaded {
    let a = a?;
    if d.job.source_kind == "image" {
        return None;
    }
    Some((|| {
        let r = d.report.as_ref().ok_or("服务没有提供当前报告")?;
        let draft = Draft::load(a, r)?;
        if draft.video != d.job.video_id || d.job.id != a.job_id || d.job.revision != a.revision {
            return Err("报告与当前播出不一致".into());
        }
        let cues = cues(r)?;
        let totals = Totals::read(r)?;
        Ok(Box::new(Session {
            draft,
            cues,
            totals,
            picks: Default::default(),
            seen: None,
            past: None,
            compared: None,
            confirm: false,
            acknowledge: false,
            undo: vec![],
            problem: None,
        }))
    })())
}
impl Session {
    fn invalidate(&mut self) {
        self.seen = None;
        self.confirm = false;
        self.acknowledge = false;
    }
    fn remember(&mut self, previous: Inputs) {
        if self.draft.edits != previous {
            if self.undo.len() >= 12 {
                self.undo.remove(0);
            }
            self.undo.push(previous);
            self.invalidate();
            self.problem = None;
        }
    }
    fn pending(&self) -> bool {
        self.draft.dirty()
            || !self.draft.operator.is_empty()
            || !self.draft.reason.is_empty()
            || self.picks.editing()
    }
    fn current(&self, a: &Acceptance, d: &Detail) -> bool {
        self.draft.stamp == Stamp::of(a)
            && self.draft.video == d.job.video_id
            && self.draft.stamp.job == d.job.id
            && d.job.revision == a.revision
    }
    fn prepare(&self, d: &Detail, a: &Acceptance) -> Result<Prepared> {
        if !self.current(a, d) {
            return Err("报告或签认已变化，请先重新读取并核对".into());
        }
        if self.picks.editing() {
            return Err("请先应用或取消正在编辑的候选区间".into());
        }
        self.draft
            .prepare(a, d.report.as_ref().ok_or("未收到报告")?)
    }
    fn attribution(&mut self, ui: &mut Ui, write: bool, reply: &mut Option<Next>) {
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.label(text("操作人", 12., DIM));
            changed |= ui
                .add_enabled(
                    write,
                    TextEdit::singleline(&mut self.draft.operator)
                        .desired_width(113.)
                        .char_limit(96)
                        .hint_text("填报姓名"),
                )
                .changed();
            ui.label(text("修改理由", 12., DIM));
            changed |= ui
                .add_enabled(
                    write,
                    TextEdit::singleline(&mut self.draft.reason)
                        .desired_width((ui.available_width() - 135.).max(80.))
                        .char_limit(512)
                        .hint_text("说明修订依据，记录随版本留存"),
                )
                .changed();
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add_enabled(self.pending(), egui::Button::new("清空草稿"))
                    .clicked()
                {
                    *reply = Some(Next::Discard);
                }
            });
        });
        if changed {
            self.invalidate();
            self.problem = None
        }
        ui.horizontal_wrapped(|ui| {
            let e = &self.draft.edits;
            let b = self.draft.old();
            for (n, edit) in [
                ("复核", e.reviews != b.reviews),
                ("规则", e.rules != b.rules),
                ("费率", e.rates != b.rates),
            ] {
                ui.label(text(
                    format!("{}  {n}", if edit { "●" } else { "○" }),
                    12.,
                    if edit { LIME } else { DIM },
                ));
            }
            if !self.undo.is_empty()
                && ui
                    .add_enabled(
                        write && !self.picks.editing(),
                        egui::Button::new("撤销操作").small(),
                    )
                    .on_hover_text("撤销上次应用的区间、增删费率或恢复操作")
                    .clicked()
                && let Some(prev) = self.undo.pop()
            {
                self.draft.edits = prev;
                self.invalidate();
                self.problem = None;
            }
            if self.picks.editing() {
                ui.label(text("候选未应用", 12., GOLD));
            } else if self.seen.is_some() {
                ui.label(text("已预演", 12., AQUA));
            } else if self.pending() {
                ui.label(text("仅本窗口保留", 12., GOLD));
            }
            if ui.available_width() > 245. {
                ui.label(text("操作人按填报记录，签认须另行办理", 11., DIM));
            }
        });
    }
    fn approval(
        &mut self,
        ctx: &Context,
        d: &Detail,
        a: &Acceptance,
        write: bool,
        reply: &mut Option<Next>,
    ) {
        if !self.confirm {
            return;
        }
        let valid = write
            && self
                .prepare(d, a)
                .is_ok_and(|req| self.seen.as_ref().is_some_and(|p| p.0.matches(&req)));
        if !valid {
            self.invalidate();
            return;
        }
        let Some(seen) = &self.seen else { return };
        let mut close = false;
        let modal=egui::Modal::new(egui::Id::new("save-revision")).show(ctx,|ui|{
            ui.set_width(514.);
            ScrollArea::vertical().max_height(ctx.screen_rect().height()-80.).show(ui,|ui|{
                ui.set_max_width(500.);
                ui.label(text(format!("保存报告修订   R{:02}   →   R{:02}",a.revision,a.revision.saturating_add(1)),19.,LIME).strong());
                pair(ui,"比赛",&d.job.match_name);
                pair(ui,"播出",&self.draft.video);
                pair(ui,"操作人",&self.draft.operator);
                pair(ui,"修订理由",&self.draft.reason);
                compare::summary(ui,&self.totals,&seen.1);
                ui.label(text("预演摘要   SHA-256",11.,DIM));
                ui.add(egui::Label::new(text(&seen.0.digest,11.,AQUA).monospace()).wrap());
                ui.label(text("保存会写入新版本并尝试生成新核验包。原版留档，原有发布和签认不适用于新版本。",13.,GOLD));
                ui.checkbox(&mut self.acknowledge,"我已核对改动和预演结果，确认写入该播出版本");
                ui.horizontal(|ui|{
                    if ui.button("返回核对").clicked(){close=true}
                    if ui.add_enabled(self.acknowledge,action("确认新建修订")).clicked(){
                        *reply=Some(Next::Save);close=true
                    }
                });
            });
        });
        if close || modal.should_close() {
            self.confirm = false;
            self.acknowledge = false;
        }
    }
}
impl Desk {
    fn active(&mut self) -> Option<&mut Session> {
        self.session.as_mut()?.as_mut().ok().map(Box::as_mut)
    }
    pub(super) fn pending(&self) -> bool {
        self.session
            .as_ref()
            .is_some_and(|r| r.as_ref().is_ok_and(|v| v.pending()))
    }
    pub(super) fn locate(
        &mut self,
        id: &str,
        timeline: &pitchside_desktop::timeline::Timeline,
        d: &Detail,
        a: &Acceptance,
    ) -> Result<()> {
        let s = self.active().ok_or("当前任务没有可用的核算报告")?;
        if !s.current(a, d) {
            return Err("报告或签认版本发生变化，请先刷新并核对".into());
        }
        if s.picks.editing() {
            return Err("请先在核算修订中应用或取消正在编辑的区间".into());
        }
        let frame = timeline.current().ok_or("此位置没有归档采样")?;
        let n = s
            .cues
            .iter()
            .position(|c| c.id == id && c.from == frame.start_ms && c.source(timeline).is_some())
            .ok_or("此项与本版核算报告的原始证据不匹配")?;
        s.picks.target(n);
        self.tab = Tab::Evidence;
        Ok(())
    }
    pub(super) fn guard(&mut self, op: Leave) -> bool {
        if !self.pending() {
            return false;
        }
        self.dismiss();
        self.leave = Some(op);
        true
    }
    pub(super) fn dismiss(&mut self) {
        if let Some(s) = self.active() {
            s.confirm = false;
            s.acknowledge = false;
        }
    }
    pub(super) fn after_save(&mut self) {
        let saved_from = self.session.take().and_then(Result::ok).map(|s| {
            let original = s.draft.old().clone();
            (s.draft.stamp, s.draft.video, s.totals, original)
        });
        *self = Self {
            saved_from,
            ..Default::default()
        };
    }
    pub(super) fn replace(&mut self, mut new: Loaded) {
        if self.pending() {
            if let Some(s) = self.active() {
                s.invalidate();
            }
            return;
        }
        if let Some(Ok(s)) = &mut new
            && let Some((stamp, video, totals, inputs)) = self.saved_from.take()
            && stamp.job == s.draft.stamp.job
            && video == s.draft.video
            && stamp.revision.checked_add(1) == Some(s.draft.stamp.revision)
            && totals.basis == s.totals.basis
        {
            s.compared = Some((stamp.revision, totals, inputs));
            self.tab = Tab::History;
        }
        let empty = new
            .as_ref()
            .is_some_and(|r| r.as_ref().is_ok_and(|s| s.cues.is_empty()));
        if self.session.is_none() && empty && self.tab != Tab::History {
            self.tab = Tab::Rules
        }
        self.session = new;
    }
    pub(super) fn received(&mut self, result: Result<Box<Readback>>) {
        let Some(s) = self.active() else { return };
        s.problem = None;
        match result {
            Ok(change) => match *change {
                Readback::Recalculated(p, t) => {
                    s.seen = Some(Box::new((p, t)));
                    self.tab = Tab::Changes;
                }
                Readback::History(v) => {
                    s.past = Some(v);
                    self.tab = Tab::History;
                }
                Readback::Compared(n, t, input) => {
                    s.compared = Some((n, t, input));
                    self.tab = Tab::History;
                }
            },
            Err(err) => {
                s.invalidate();
                s.problem = Some(err);
            }
        }
    }
}

impl Desktop {
    pub(super) fn guard_leave(&mut self, ctx: &Context) {
        if ctx.input(|i| i.viewport().close_requested())
            && !self.revisions.accepted_close
            && (self.revisions.pending() || self.working)
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            if !self.working {
                self.revisions.guard(Leave::Close);
            } else {
                self.notice("本机请求处理中，请等候结果后退出。")
            }
        }
        let Some(op) = self.revisions.leave.clone() else {
            return;
        };
        let mut discard = false;
        let mut keep = false;
        let modal = egui::Modal::new(egui::Id::new("leave_revision")).show(ctx, |ui| {
            ui.set_width(428.);
            ui.label(text("保留未提交的修订", 18., TYPE).strong());
            ui.label("当前播出还有本机草稿。继续会丢弃未提交的编辑和预演结果，留存报告不受影响。");
            ui.horizontal_wrapped(|ui| {
                keep = ui.button("返回修订").clicked();
                let label = match op {
                    Leave::Connect => "丢弃并重连",
                    Leave::Open(_) => "丢弃并切换",
                    Leave::Reset => "确认清空",
                    Leave::Close => "丢弃并退出",
                    Leave::Submit => "丢弃并返回导入",
                };
                discard = ui
                    .add_enabled(
                        !self.working && !self.work.loading,
                        egui::Button::new(text(label, 13., GOLD)),
                    )
                    .clicked()
            });
        });
        if keep || modal.should_close() {
            self.space = Space::Revision;
            self.revisions.leave = None;
            self.show_service = false;
        } else if discard {
            self.revisions = Desk::default();
            match op {
                Leave::Connect => self.connect(ctx),
                Leave::Open(id) => self.select(ctx, id),
                Leave::Close => {
                    self.revisions.accepted_close = true;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
                Leave::Submit | Leave::Reset => {
                    self.open(ctx, &self.work.selected.clone());
                    if matches!(op, Leave::Submit) {
                        self.space = Space::Import;
                        self.notice("已清空修订。请核对素材与参数后开始分析。")
                    }
                }
            }
        }
    }
    pub(super) fn revision_ui(&mut self, ctx: &Context) {
        let (Some(d), Some(a), Some(client)) = (
            &self.work.detail,
            &self.work.acceptance,
            &self.connection.client,
        ) else {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.label("请打开一份已完成的录像或直播。");
            });
            return;
        };
        let write = self.connection.write();
        let busy = self.working
            || self.work.loading
            || self.show_service
            || self.revisions.leave.is_some();
        let mut answer = None;
        let desk = &mut self.revisions;
        egui::CentralPanel::default()
            .frame(frame(egui::Color32::from_rgb(16, 18, 20), 16, 13))
            .show(ctx, |ui| {
                let Some(row) = &mut desk.session else {
                    ui.label(text(
                        if self.work.loading {
                            "正在读取最新报告…"
                        } else {
                            "单图不提供计时复核或计价。"
                        },
                        14.,
                        DIM,
                    ));
                    if ui.button("重新读取").clicked() {
                        answer = Some(Next::Reload)
                    }
                    return;
                };
                let s = match row {
                    Ok(s) => s,
                    Err(e) => {
                        ui.label(text(e.as_str(), 14., GOLD));
                        if ui.button("重新读取").clicked() {
                            answer = Some(Next::Reload)
                        }
                        return;
                    }
                };
                let compatible = s.current(a, d);
                let allow = !busy && !self.work.stale && compatible;
                let edit = allow && write && !self.download.busy && !s.confirm;
                let Some(r) = d.report.as_ref() else {
                    ui.label("未收到报告，按 F5 刷新。");
                    return;
                };
                ui.horizontal(|ui| {
                    ui.label(text("核算修订", 21., TYPE).strong());
                    ui.label(
                        text(
                            format!(
                                "R{:02}  /  E{:02}",
                                s.draft.stamp.revision, s.draft.stamp.seq
                            ),
                            12.,
                            AQUA,
                        )
                        .monospace(),
                    );
                    if ui
                        .add_enabled(!busy, egui::Button::new("刷新").small())
                        .clicked()
                    {
                        answer = Some(Next::Reload);
                    }
                    if ui.available_width() > 435. {
                        ui.add_sized(
                            [ui.available_width() - 196., 26.],
                            egui::Label::new(text(&d.job.match_name, 13., DIM)).truncate(),
                        )
                        .on_hover_text(&d.job.match_name);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if !write {
                            ui.label(text("只读账户", 12., GOLD));
                        } else if s.seen.is_some() && desk.tab == Tab::Changes {
                            if ui.add_enabled(edit, action("核对并保存…")).clicked() {
                                s.confirm = true;
                                s.acknowledge = false;
                            }
                        } else if ui
                            .add_enabled(
                                edit && s.draft.dirty() && !s.picks.editing(),
                                action("预演重算"),
                            )
                            .on_hover_text("读取相同观察数据进行重算，不写入新修订")
                            .clicked()
                        {
                            answer = Some(Next::Inspect)
                        }
                    });
                });
                ui.horizontal_wrapped(|ui| {
                    for (which, label) in [
                        (Tab::Evidence, "逐项复核"),
                        (Tab::Rules, "核算规则"),
                        (Tab::Rates, "分段费率"),
                        (Tab::Changes, "版本差异"),
                        (Tab::History, "修订历史"),
                    ] {
                        if nav(ui, label, desk.tab == which) {
                            desk.tab = which;
                        }
                    }
                });
                ui.add_space(4.);
                frame(PANEL, 10, 8).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    s.attribution(ui, edit, &mut answer);
                });
                if !compatible {
                    ui.label(text(
                        "当前报告或签认已更新。保留旧草稿供核对，请记录变更后清空，再从新版复核。",
                        13.,
                        GOLD,
                    ));
                } else if self.work.stale {
                    ui.label(text(
                        "当前版本需要重新读取。请刷新核对，避免重复写入。",
                        13.,
                        GOLD,
                    ));
                }
                if let Some(err) = &s.problem {
                    ui.label(text(err, 13., GOLD));
                }
                let tab = desk.tab;
                ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .id_salt(("revision_section", s.draft.stamp.job.as_str(), tab as u8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        match tab {
                            Tab::Evidence => {
                                s.candidate_ui(ui, r, &mut self.review, client, edit, &mut answer)
                            }
                            Tab::Rules => s.rule_ui(ui, edit),
                            Tab::Rates => s.rate_ui(ui, edit, d.job.processed_ms),
                            Tab::Changes => s.changes(ui, &mut answer),
                            Tab::History => s.history_ui(ui, allow, &mut answer),
                        }
                    });
                if answer.is_none() {
                    s.approval(
                        ctx,
                        d,
                        a,
                        allow && write && !self.download.busy,
                        &mut answer,
                    )
                }
            });
        if let Some(next) = answer
            && let Err(e) = self.revision_request(ctx, next)
        {
            if let Some(s) = self.revisions.active() {
                s.problem = Some(e.clone());
            }
            self.error(e)
        }
    }
    fn revision_request(&mut self, ctx: &Context, cmd: Next) -> Result<()> {
        if self.working || self.work.loading || self.revisions.leave.is_some() {
            return Ok(());
        }
        let id = self.work.selected.clone();
        match cmd {
            Next::Jump(ms) => {
                if self.review.jump(ms) {
                    self.space = Space::Review;
                    return Ok(());
                }
                return Err("缺少可定位的原始采样，请核对帧清单".into());
            }
            Next::Reload => {
                self.open(ctx, &id);
                return Ok(());
            }
            Next::Discard => {
                if !self.revisions.guard(Leave::Reset) {
                    self.revisions = Desk::default();
                    self.open(ctx, &id);
                }
                return Ok(());
            }
            _ => {}
        }
        let Some(c) = self.connection.client.clone() else {
            return Err("本机服务未连接".into());
        };
        let (Some(d), Some(a), Some(s)) = (
            &self.work.detail,
            &self.work.acceptance,
            self.revisions.active(),
        ) else {
            return Err("请选择已完成的录像".into());
        };
        if self.work.stale || self.show_service || !s.current(a, d) || s.draft.stamp.job != id {
            return Err("版本或签认已变化，请刷新后再试".into());
        }
        let current = a.revision;
        let basis = s.totals.basis.clone();
        s.problem = None;
        let work: Box<dyn FnOnce() -> Event + Send> = match cmd {
            Next::History => Box::new(move || {
                Event::Correction(history(&c, &id, current).map(|v| Box::new(Readback::History(v))))
            }),
            Next::Compare(n) => {
                if n == 0 || n >= current {
                    return Err("请选择上一版或更早的版本".into());
                }
                s.compared = None;
                Box::new(move || {
                    Event::Correction((|| {
                        let r = c.report(&id, n)?;
                        let t = Totals::compare(&r, &basis)?;
                        let edits = Inputs::read(&r)?;
                        Ok(Box::new(Readback::Compared(n, t, edits)))
                    })())
                })
            }
            Next::Inspect | Next::Save => {
                if !self.connection.write() || self.download.busy {
                    return Err("没有可用的操作权限或仍在下载".into());
                }
                let request = s.prepare(d, a)?;
                if matches!(cmd, Next::Inspect) {
                    s.invalidate();
                    Box::new(move || {
                        Event::Correction((|| {
                            let p = Preview::inspect(&c, request)?;
                            let t = Totals::compare(&p.report, &basis)?;
                            Ok(Box::new(Readback::Recalculated(p, t)))
                        })())
                    })
                } else {
                    let (p, _) = *s.seen.take().ok_or("尚未完成预演")?;
                    if !p.matches(&request) {
                        return Err("表单已变化，请重新预演".into());
                    }
                    Box::new(move || {
                        Event::Revised(p.commit(&c, request).map(|d| {
                            let extra = if d.export_status == "failed" {
                                "，自动出包失败，请在报告交付页重试"
                            } else {
                                "，请复查新版本与交付状态"
                            };
                            format!("已保存 R{:02}{extra}。", d.job.revision)
                        }))
                    })
                }
            }
            _ => return Ok(()),
        };
        self.working = true;
        self.worker(ctx, work);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn snapshot(job: &str, revision: u64) -> Loaded {
        let a: Acceptance = serde_json::from_value(json!({
            "job_id":job,"revision":revision,"seq":0,"state":"draft","ready":false,
            "events":[],"limitations":[],"disputes":[],"history":[]
        }))
        .unwrap();
        let d: Detail=serde_json::from_value(json!({
            "id":job,"video_id":"video","title":"test","source_kind":"file","match_id":"match",
            "match_name":"match","status":"finished","revision":revision,"processed_frames":1,
            "processed_ms":800,"summary":{},"created_at":"","updated_at":"","config":{},
            "exports":[],"export_status":"finished","audit":[],"report":{
                "schema":"football-exposure-v1","video_id":"video","observed_ms":800,
                "board_visible_ms":600,"known_ms":0,"unknown_ms":600,"empty_board_ms":0,
                "filtered":[],"reviews":[],"rates":[],"short":[],"brands":[],
                "rules":{"version":"v1","min_score":0.8,"min_area_ratio":0.001,"min_clarity":0.4,
                "min_duration_ms":1000,"full_area_ratio":0.01,"position_floor":0.4,"clutter_penalty":0.25},
                "rules_fp":"x","rates_fp":"y","evidence":{}
            }
        })).unwrap();
        load(&d, Some(&a))
    }
    #[test]
    fn save_comparison_is_bound_to_immediate_successor() {
        for (job, revision, expected) in
            [("test", 2, true), ("other", 2, false), ("test", 3, false)]
        {
            let mut desk = Desk::default();
            desk.replace(snapshot("test", 1));
            desk.active().unwrap().draft.operator = "reviewer".into();
            desk.after_save();
            assert!(!desk.pending());
            desk.replace(snapshot(job, revision));
            assert_eq!(desk.tab == Tab::History, expected);
            assert_eq!(desk.active().unwrap().compared.is_some(), expected);
        }
    }
}
