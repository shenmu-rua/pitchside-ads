use super::{overview::pair, *};
use egui::{Color32, ScrollArea, TextEdit};
use pitchside_desktop::{
    agreement::{Form, Intent, Request, Stamp, Terms},
    publication::Proof,
};
use serde_json::Value;
use std::mem;

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum Tab {
    #[default]
    Terms,
    Publication,
    Disputes,
    History,
}
#[derive(Default)]
pub(super) struct ContractDesk {
    form: Option<Form>,
    tab: Tab,
    pub(super) proof: Option<Proof>,
    preview: Option<Request>,
    acknowledged: bool,
    credential: String,
}
enum Next {
    Refresh,
    Verify(u64),
    Write(Request, String),
    Reset,
}
pub(super) fn status(code: &str) -> (&'static str, Color32) {
    match code {
        "accepted" => ("双方已确认", AQUA),
        "returned" => ("已退回", GOLD),
        "pending" => ("待双方确认", LIME),
        "disputed" => ("争议待处理", GOLD),
        "stale" => ("旧版失效", GOLD),
        "draft" => ("尚未出具", DIM),
        _ => ("状态未知", DIM),
    }
}
pub(super) fn outcome(a: &Acceptance) -> (&'static str, Color32) {
    match a.result.as_ref().and_then(|r| r["met"].as_bool()) {
        Some(true) => ("达到门槛", AQUA),
        Some(false) => ("未达门槛", GOLD),
        None if a.terms.is_none() => ("未设条款", DIM),
        None => ("无法判定", GOLD),
    }
}
fn label(v: &Value, key: &str) -> String {
    let item = &v[key];
    if let Some(s) = item.as_str() {
        s.into()
    } else if item.is_number() {
        item.to_string()
    } else {
        "—".into()
    }
}
fn field(ui: &mut Ui, name: &str, input: &mut String, hint: &str, max: usize) {
    ui.horizontal(|ui| {
        ui.add_sized(vec2(87., 24.), egui::Label::new(text(name, 12., DIM)));
        ui.add(
            TextEdit::singleline(input)
                .hint_text(hint)
                .desired_width(f32::INFINITY)
                .char_limit(max),
        );
    });
}
pub(super) fn badge(ui: &mut Ui, title: &str, value: &str, tint: Color32) {
    frame(ALT, 12, 9).corner_radius(3).show(ui, |ui| {
        ui.vertical(|ui| {
            ui.set_min_width(102.);
            ui.spacing_mut().item_spacing.y = 4.;
            ui.label(text(title, 11., DIM));
            ui.label(text(value, 16., tint).strong());
        });
    });
}
pub(super) fn trio(ui: &mut Ui, d: &Detail, a: &Acceptance) {
    let (state, c) = status(&a.state);
    let (outcome, k) = outcome(a);
    let (stored, h) = match d.job.summary["evidence_complete"].as_bool() {
        Some(true) => ("全部留存", AQUA),
        Some(false) => ("部分缺失", GOLD),
        None => ("未记录", DIM),
    };
    ui.horizontal_wrapped(|ui| {
        badge(ui, "发布与签认", state, c);
        badge(ui, "时长达标", outcome, k);
        badge(ui, "采样证据", stored, h);
        if ui.available_width() > 160. {
            let (coverage, z) = match d.job.summary["coverage_complete"].as_bool() {
                Some(true) => ("完整", AQUA),
                Some(false) => ("不完整", GOLD),
                None => ("未记录", DIM),
            };
            badge(ui, "播出覆盖", coverage, z);
        }
    });
}
fn evidence_label(ui: &mut Ui, s: &str) {
    ui.horizontal_wrapped(|ui| {
        ui.label(text(s, 11., AQUA).monospace());
        if ui.small_button("复制摘要").clicked() {
            ui.ctx().copy_text(s.into());
        }
    });
}
fn metric(name: &str) -> &'static str {
    match name {
        "effective_seconds" => "有效秒数",
        "equivalent_seconds" => "等效秒数",
        _ => "未选择",
    }
}
fn condition(c: &str) -> &'static str {
    match c {
        "gte" => "大于或等于",
        "gt" => "严格大于",
        _ => "未选择",
    }
}
fn read_terms(ui: &mut Ui, terms: &Terms) {
    pair(ui, "合同编号", &terms.contract_id);
    pair(ui, "播出编号", &terms.video_id);
    pair(ui, "目标品牌", &terms.brand_id);
    pair(
        ui,
        "时长判据",
        format!(
            "{}  {}  {} 秒",
            metric(&terms.metric),
            condition(&terms.condition),
            terms.minimum_seconds
        ),
    );
    for (name, p) in [("甲方", &terms.party_a), ("乙方", &terms.party_b)] {
        pair(ui, name, format!("{}   /   {}", p.name, p.id));
    }
}
fn terms_editor(ui: &mut Ui, t: &mut Terms) {
    caption(ui, "合同约定", "TERMS");
    pair(ui, "播出编号", &t.video_id);
    field(ui, "合同编号", &mut t.contract_id, "与原合同一致", 200);
    field(ui, "目标品牌", &mut t.brand_id, "品牌登记 ID", 200);
    ui.horizontal_wrapped(|ui| {
        ui.label(text("计时口径", 12., DIM));
        for (name, value) in [
            ("有效秒数", "effective_seconds"),
            ("等效秒数", "equivalent_seconds"),
        ] {
            ui.selectable_value(&mut t.metric, value.into(), name);
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(text("比较条件", 12., DIM));
        for (name, value) in [("大于或等于", "gte"), ("严格大于", "gt")] {
            ui.selectable_value(&mut t.condition, value.into(), name);
        }
    });
    field(
        ui,
        "门槛秒数",
        &mut t.minimum_seconds,
        "保留合同规定的小数位",
        64,
    );
    ui.add_space(7.);
    caption(ui, "签约双方", "PARTIES");
    for (role, p) in [("甲方", &mut t.party_a), ("乙方", &mut t.party_b)] {
        field(ui, &format!("{role}名称"), &mut p.name, "合同主体全称", 200);
        field(
            ui,
            &format!("{role}账号"),
            &mut p.id,
            "与本机配置完全一致",
            200,
        );
    }
    ui.label(text(
        "保存变更会使旧版失效。修改前请核对合同原件，凭据只填在最终确认窗口。",
        12.,
        GOLD,
    ));
}
fn summary(ui: &mut Ui, a: &Acceptance) {
    caption(ui, "当前记录", "CURRENT");
    if let Some(value) = &a.terms {
        if let Ok(t) = serde_json::from_value(value.clone()) {
            read_terms(ui, &t);
        }
    } else {
        ui.label(text("这份播出尚未保存合同条款。", 13., DIM));
    }
    if let Some(s) = &a.result {
        ui.separator();
        pair(ui, "有效秒数", label(s, "effective_seconds"));
        pair(ui, "等效秒数", label(s, "equivalent_seconds"));
        pair(ui, "判定用秒数", label(s, "observed_seconds"));
    }
    if !a.limitations.is_empty() {
        ui.add_space(4.);
        caption(ui, "结论限制", "SCOPE");
        for limit in &a.limitations {
            ui.label(text(format!("•  {limit}"), 12., GOLD));
        }
    }
    ui.add_space(8.);
    ui.label(text(
        "双方确认的是同一份发布快照。签认不会改变计时结果、证据是否完整或履约判定。",
        12.,
        DIM,
    ));
    ui.label(text(
        "本机账号只能区分操作者，不能证明企业授权或提供合规电子签名。",
        12.,
        DIM,
    ));
}
fn publication(ui: &mut Ui, p: &Value, current: bool, action: &mut Option<Next>) {
    let Some(version) = p["version"].as_u64() else {
        return;
    };
    let (title, tint) = status(p["state"].as_str().unwrap_or(""));
    ui.horizontal_wrapped(|ui| {
        ui.label(
            text(
                format!(
                    "V{version:02}   /   R{:02}",
                    p["revision"].as_u64().unwrap_or(0)
                ),
                14.,
                TYPE,
            )
            .monospace(),
        );
        ui.label(text(
            if current {
                title.into()
            } else {
                format!("当时 · {title}")
            },
            12.,
            tint,
        ));
        if ui.button("与本机发布记录核对").clicked() {
            *action = Some(Next::Verify(version));
        }
    });
    let snap = &p["snapshot"];
    pair(ui, "出具人", label(snap, "issuer"));
    pair(ui, "出具时间", label(snap, "published_at"));
    evidence_label(ui, &label(p, "sha256"));
    if !current {
        ui.collapsing("查看当时条款和限制", |ui| {
            if let Ok(terms) = serde_json::from_value(snap["terms"].clone()) {
                read_terms(ui, &terms);
            }
            if let Some(limits) = snap["limitations"].as_array() {
                for limit in limits.iter().filter_map(Value::as_str) {
                    ui.label(text(limit, 12., GOLD));
                }
            }
        });
    }
    let decisions = p["decisions"].as_array().map_or(&[][..], Vec::as_slice);
    for (role, name) in [("A", "甲方"), ("B", "乙方")] {
        if let Some(entry) = decisions.iter().find(|e| e["role"] == role) {
            let (op, c) = match entry["decision"].as_str() {
                Some("confirm") => ("确认", AQUA),
                Some("return") => ("退回", GOLD),
                _ => ("未知", DIM),
            };
            ui.label(text(
                format!(
                    "{name}  {}   /   {op}   /   {}",
                    label(entry, "actor"),
                    label(entry, "at")
                ),
                12.,
                c,
            ));
            if let Some(reason) = entry["reason"].as_str().filter(|v| !v.is_empty()) {
                pair(ui, "意见", reason);
            }
        } else {
            pair(ui, name, "本版无意见");
        }
    }
}
fn publication_tab(ui: &mut Ui, a: &Acceptance, f: &mut Form, action: &mut Option<Next>) {
    caption(ui, "当前发布版", "PUBLICATION");
    if let Some(current) = &a.current {
        publication(ui, current, true, action);
    } else {
        ui.label(text("尚未出具不可变的发布快照。", 13., DIM));
    }
    ui.add_space(10.);
    caption(ui, "出具与签认", "DECISION");
    ui.horizontal_wrapped(|ui| {
        for op in [Intent::Publish, Intent::Confirm, Intent::Return] {
            ui.selectable_value(&mut f.intent, op, op.label());
        }
    });
    ui.label(text(
        match f.intent {
            Intent::Publish => "出具人将冻结本次修订、条款、限制和证据摘要，双方随后独立核对。",
            Intent::Return => "退回必须说明理由。修改后需要重新出具，由双方对新版重新提交意见。",
            _ => "确认和退回前须核对当前快照、本版摘要、限制与原始证据。",
        },
        12.,
        DIM,
    ));
}
fn disputes_tab(ui: &mut Ui, a: &Acceptance, f: &mut Form) {
    caption(ui, "争议与处置", "DISPUTES");
    if a.disputes.is_empty() {
        ui.label(text("此任务暂无争议记录。", 13., DIM));
    }
    for item in a.disputes.iter().rev() {
        let Some(id) = item["dispute_id"].as_u64() else {
            continue;
        };
        let open = item["resolution"].is_null();
        frame(ALT, 12, 8).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    text(
                        format!(
                            "#{id}   /   R{}   ·   {}",
                            label(item, "revision"),
                            label(item, "actor")
                        ),
                        13.,
                        TYPE,
                    )
                    .monospace(),
                );
                if open {
                    if ui
                        .selectable_label(f.dispute == Some(id), "选择处置")
                        .clicked()
                    {
                        f.dispute = Some(id);
                        f.intent = Intent::Correct;
                    }
                } else {
                    ui.label(text(
                        if item["resolution"] == "corrected" {
                            "已更正"
                        } else {
                            "已驳回"
                        },
                        12.,
                        AQUA,
                    ));
                }
            });
            pair(ui, "提出时间", label(item, "at"));
            pair(ui, "理由", label(item, "reason"));
            if let Some(id) = item["candidate_id"].as_str() {
                pair(ui, "候选", id);
            }
            if !open {
                pair(ui, "处置人", label(item, "resolved_by"));
                pair(ui, "处置时间", label(item, "resolved_at"));
                pair(ui, "处理说明", label(item, "resolution_reason"));
            }
        });
    }
    ui.horizontal_wrapped(|ui| {
        for op in [Intent::Dispute, Intent::Correct, Intent::Dismiss] {
            ui.selectable_value(&mut f.intent, op, op.label());
        }
    });
    if f.intent == Intent::Dispute {
        field(
            ui,
            "候选编号",
            &mut f.candidate,
            "可选，须存在于本次播出",
            200,
        );
    } else if let Some(id) = f.dispute {
        ui.label(text(
            format!("本次处理争议 #{id}，更正结案要求先提交较新修订。"),
            12.,
            GOLD,
        ));
    }
}
fn history(ui: &mut Ui, a: &Acceptance, action: &mut Option<Next>) {
    caption(ui, "发布快照", "VERSIONS");
    if a.history.is_empty() {
        ui.label(text("没有历史快照。", 13., DIM));
    }
    for item in a.history.iter().rev() {
        ui.push_id(label(item, "version"), |ui| {
            ui.collapsing(
                format!(
                    "发布版 V{}   /   报告 R{}",
                    label(item, "version"),
                    label(item, "revision")
                ),
                |ui| publication(ui, item, false, action),
            );
        });
    }
    ui.add_space(10.);
    caption(ui, "验收事件", "AUDIT");
    if a.events.is_empty() {
        ui.label(text("没有验收事件。", 13., DIM));
    }
    for entry in a.events.iter().rev() {
        let action = match entry["action"].as_str() {
            Some("terms") => "条款",
            Some("publish") => "出具",
            Some("dispute") => "争议",
            Some("resolve") => "处置",
            Some("decide") => "意见",
            _ => "其他",
        };
        ui.label(text(
            format!(
                "E{}   /   R{}    ·    {action}    ·    {}",
                label(entry, "seq"),
                label(entry, "revision"),
                label(entry, "at")
            ),
            12.,
            DIM,
        ));
        ui.label(text(
            format!("{}   {}", label(entry, "role"), label(entry, "actor")),
            13.,
            TYPE,
        ));
        if let Some(reason) = entry["payload"]["reason"]
            .as_str()
            .filter(|v| !v.is_empty())
        {
            pair(ui, "说明", reason);
        }
        ui.separator();
    }
}

pub(super) fn password(ui: &mut Ui, value: &mut String, id: &'static str, hint: &str) -> bool {
    let edit = TextEdit::singleline(value)
        .id(egui::Id::new(id))
        .password(true)
        .hint_text(hint)
        .char_limit(512)
        .desired_width(f32::INFINITY);
    let field = ui.add(edit);
    if let Some(mut state) = TextEdit::load_state(ui.ctx(), field.id) {
        state.clear_undoer();
        state.store(ui.ctx(), field.id);
    }
    field.changed()
}
impl ContractDesk {
    pub(super) fn dismiss(&mut self) {
        self.acknowledged = false;
        self.credential = String::new();
        self.preview = None;
    }
    fn body(
        &mut self,
        ui: &mut Ui,
        d: &Detail,
        a: &Acceptance,
        can_write: bool,
        next: &mut Option<Next>,
    ) {
        let Some(f) = &mut self.form else { return };
        if f.stamp != Stamp::of(a) {
            ui.label(text(
                "报告或签认记录已更新。已停止提交，请重新读取以核对新版本。",
                14.,
                GOLD,
            ));
            if ui.button("丢弃旧输入，读取当前记录").clicked() {
                *next = Some(Next::Reset);
            }
            return;
        }
        ui.horizontal_wrapped(|ui| {
            for (tab, name) in [
                (Tab::Terms, "条款"),
                (Tab::Publication, "发布与签认"),
                (Tab::Disputes, "争议"),
                (Tab::History, "历史与审计"),
            ] {
                if nav(ui, name, self.tab == tab) && self.tab != tab {
                    self.tab = tab;
                    f.intent = match tab {
                        Tab::Terms | Tab::History => Intent::Terms,
                        Tab::Publication => Intent::Publish,
                        Tab::Disputes => Intent::Dispute,
                    };
                    f.actor.clear();
                    f.reason.clear();
                }
            }
        });
        ui.add_space(5.);
        let old = f.intent;
        match self.tab {
            Tab::Terms => terms_editor(ui, &mut f.terms),
            Tab::Publication => publication_tab(ui, a, f, next),
            Tab::Disputes => disputes_tab(ui, a, f),
            Tab::History => history(ui, a, next),
        }
        if old != f.intent {
            f.actor.clear();
            f.reason.clear();
        }
        if self.tab == Tab::History {
            return;
        }
        ui.add_space(9.);
        if !can_write {
            ui.label(text(
                "当前无法提交，请核对操作权限、任务状态及本机连接。",
                12.,
                GOLD,
            ));
            return;
        }
        if !a.ready && self.tab != Tab::Terms {
            return;
        }
        if f.intent.reason() {
            field(
                ui,
                "处理说明",
                &mut f.reason,
                if f.intent == Intent::Confirm {
                    "选填"
                } else {
                    "请填写依据，不含密钥"
                },
                512,
            );
        }
        if a.ready {
            field(
                ui,
                if f.intent.party() {
                    "签约方账号"
                } else {
                    "出具人账号"
                },
                &mut f.actor,
                "仅输入本次操作的本人账号",
                256,
            );
        }
        let mut prepared = f.prepare(a, &d.job.video_id);
        if matches!(f.intent, Intent::Confirm | Intent::Return)
            && !self.proof.as_ref().is_some_and(|p| p.for_current(a))
        {
            prepared = Err("请先核对当前发布版。报告或意见有变动时须重新核对。".into());
        }
        let op = if a.ready {
            f.intent.label()
        } else {
            "保存无署名草稿"
        };
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(
                    prepared.is_ok(),
                    action(&format!("核对并{op}")).min_size(vec2(154., 33.)),
                )
                .clicked()
            {
                self.preview = prepared.as_ref().ok().cloned();
                self.acknowledged = false;
                self.credential.clear();
            }
            if ui.button("还原表单").clicked() {
                *next = Some(Next::Reset);
            }
        });
        if let Err(err) = prepared {
            ui.label(text(err, 12., DIM));
        }
    }
    fn confirm(&mut self, ctx: &Context, d: &Detail, a: &Acceptance) -> Option<Next> {
        let request = self.preview.clone()?;
        let f = self.form.as_ref()?;
        if f.prepare(a, &d.job.video_id).as_ref() != Ok(&request) {
            self.dismiss();
            return None;
        }
        let mut close = false;
        let mut next = None;
        let title = if request.signed {
            f.intent.label()
        } else {
            "保存无署名条款草稿"
        };
        let modal = egui::Modal::new(egui::Id::new("confirm_contract")).show(ctx, |ui| {
            ui.set_width(488.);
            ScrollArea::vertical()
                .max_height(ctx.screen_rect().height() - 75.)
                .id_salt("confirm_contract_content")
                .show(ui, |ui| {
                    ui.set_max_width(478.);
                    ui.label(text(title, 19., LIME).strong());
                    ui.label(text(
                        format!(
                            "{}    /    R{:02}    /    E{:02}",
                            d.job.match_name, a.revision, a.seq
                        ),
                        13.,
                        TYPE,
                    ));
                    read_terms(ui, &f.terms);
                    if let Some(p) = &a.current {
                        if request.action == ContractAction::Decide {
                            pair(ui, "本次签认版次", format!("V{}", label(p, "version")));
                            evidence_label(ui, &label(p, "sha256"));
                        } else {
                            pair(ui, "已有发布版", format!("V{}", label(p, "version")));
                        }
                    }
                    if let Some(id) = request.body["candidate_id"].as_str() {
                        pair(ui, "关联候选", id);
                    }
                    if let Some(n) = request.body["dispute_id"].as_u64() {
                        pair(ui, "处置争议", format!("#{n}"));
                    }
                    if let Some(s) = request.body["reason"].as_str().filter(|s| !s.is_empty()) {
                        pair(ui, "说明", s);
                    }
                    if request.action != ContractAction::Terms {
                        for limit in &a.limitations {
                            ui.label(text(limit, 12., GOLD));
                        }
                    }
                    ui.separator();
                    if request.signed {
                        pair(ui, "操作账号", &f.actor);
                        password(
                            ui,
                            &mut self.credential,
                            "contract-secret",
                            "此账号的签认凭据，仅本次提交",
                        );
                    } else {
                        ui.label(text(
                            "身份尚未启用。本次不会产生签名或双方意见。",
                            12.,
                            GOLD,
                        ));
                    }
                    ui.checkbox(&mut self.acknowledged, "已核对本次内容、操作身份和结论限制");
                    ui.horizontal(|ui| {
                        if ui.button("返回检查").clicked() {
                            close = true;
                        }
                        let enabled =
                            self.acknowledged && (!request.signed || !self.credential.is_empty());
                        if ui.add_enabled(enabled, action(title)).clicked() {
                            next = Some(Next::Write(request, mem::take(&mut self.credential)));
                            close = true;
                        }
                    });
                });
        });
        if close || modal.should_close() {
            self.dismiss();
        }
        next
    }
}

impl Desktop {
    pub(super) fn contract_ui(&mut self, ctx: &Context) {
        let (Some(d), Some(a)) = (&self.work.detail, &self.work.acceptance) else {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.label("请先选择已完成的分析。");
            });
            return;
        };
        let mut next = None;
        let enabled = !self.working && !self.work.loading && !self.work.stale;
        let write = self.connection.write() && enabled;
        let desk = &mut self.contracts;
        let mut error = None;
        if desk.form.is_none() {
            match Form::load(a, &d.job.video_id) {
                Ok(form) => desk.form = Some(form),
                Err(e) => error = Some(e),
            }
        }
        let separate = ctx.available_rect().width() > 858.;
        if separate {
            egui::SidePanel::right("terms_summary")
                .default_width(300.)
                .width_range(246.0..=350.)
                .frame(frame(PANEL, 15, 16))
                .show(ctx, |ui| {
                    ScrollArea::vertical()
                        .id_salt("active_terms")
                        .show(ui, |ui| summary(ui, a));
                });
        }
        egui::CentralPanel::default()
            .frame(frame(BASE, 20, 15))
            .show(ctx, |ui| {
                ScrollArea::vertical()
                    .id_salt("contract_desk")
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            ui.label(text("合同验收", 21., TYPE).strong());
                            ui.label(text(&d.job.match_name, 14., DIM));
                            ui.label(
                                text(format!("R{:02}   /   E{:02}", a.revision, a.seq), 12., AQUA)
                                    .monospace(),
                            );
                            if ui
                                .add_enabled(
                                    !self.working && !self.work.loading,
                                    egui::Button::new("刷新记录"),
                                )
                                .clicked()
                            {
                                next = Some(Next::Refresh);
                            }
                        });
                        trio(ui, d, a);
                        if self.work.stale {
                            ui.label(text(
                                "当前显示上次读取的版本，需刷新后才可提交。",
                                13.,
                                GOLD,
                            ));
                        }
                        if !a.ready {
                            ui.label(text(
                                "未配置独立签认身份。仅支持无署名条款草稿，出具与签认关闭。",
                                12.,
                                GOLD,
                            ));
                        }
                        if let Some(proof) = &desk.proof {
                            let live = proof.for_current(a);
                            let msg = if live {
                                "与本机记录一致，核对时为有效当前版"
                            } else {
                                "可核对历史内容，当前有效性须重新确认"
                            };
                            ui.label(text(
                                format!(
                                    "V{:02}  /  R{:02}  /  E{:02}    {msg}",
                                    proof.version, proof.revision, proof.seq
                                ),
                                12.,
                                if live { AQUA } else { GOLD },
                            ));
                        }
                        if !separate {
                            ui.collapsing("当前条款、测量结果与限制", |ui| {
                                summary(ui, a)
                            });
                        }
                        if let Some(e) = error {
                            ui.label(text(e, 13., GOLD));
                            return;
                        }
                        let editable = desk.preview.is_none() && !self.working;
                        ui.add_enabled_ui(editable, |ui| desk.body(ui, d, a, write, &mut next));
                    });
            });
        if write && next.is_none() {
            if let Some(cmd) = desk.confirm(ctx, d, a) {
                next = Some(cmd);
            }
        } else {
            desk.dismiss();
        }
        if let Some(command) = next {
            self.contract_task(ctx, command);
        }
    }
    fn contract_task(&mut self, ctx: &Context, command: Next) {
        let id = self.work.selected.clone();
        let Some(c) = self.connection.client.clone() else {
            return;
        };
        match command {
            Next::Refresh => self.open(ctx, &id),
            Next::Reset => self.contracts = ContractDesk::default(),
            Next::Verify(version) => {
                if self.working || self.work.loading {
                    return;
                }
                self.working = true;
                self.contracts.proof = None;
                self.worker(ctx, move || Event::Proof(c.check_publication(&id, version)));
            }
            Next::Write(request, credential) => {
                if self.working || self.work.loading || self.work.stale || !self.connection.write()
                {
                    return;
                }
                self.working = true;
                self.worker(ctx, move || {
                    let expected = request.body["expected_seq"]
                        .as_u64()
                        .and_then(|v| v.checked_add(1));
                    let result = c
                        .contract(&id, request.action, &request.body, &credential)
                        .and_then(|a| {
                            if a.job_id != id
                                || request.body["expected_revision"] != a.revision
                                || Some(a.seq) != expected
                            {
                                return Err("返回状态与预期不一致，请先刷新记录。".into());
                            }
                            Ok(format!("已记录验收事件 E{:02}，请核对当前版本。", a.seq))
                        });
                    Event::Write(result)
                });
            }
        }
    }
}
