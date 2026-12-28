use super::*;
use pitchside_desktop::reconciliation::Brand;
use std::collections::{BTreeMap, BTreeSet};

fn row(ui: &mut Ui, label: &str, a: String, b: String) {
    let changed = a != b;
    let w = ui.available_width();
    let title = (w * 0.245).clamp(110., 205.);
    let value = ((w - title - 47.) / 2.).max(84.);
    ui.horizontal(|ui| {
        for (i, s, len, col) in [
            (0, label, title, DIM),
            (1, &a, value, TYPE),
            (2, "→", 15., if changed { LIME } else { DIM }),
            (3, &b, value, if changed { LIME } else { TYPE }),
        ] {
            let t = text(s, if i == 0 { 12. } else { 13. }, col);
            ui.add_sized([len, 21.], egui::Label::new(t).halign(Align::Min).wrap());
        }
    });
}
fn ms(v: u64) -> String {
    format!("{:.3} s", v as f64 / 1_000.)
}
pub(super) fn summary(ui: &mut Ui, b: &Totals, a: &Totals) {
    frame(PANEL, 10, 6).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.spacing_mut().item_spacing.y = 4.;
        row(ui, "有效画面并集", ms(b.known), ms(a.known));
        row(ui, "未知品牌画面", ms(b.unknown), ms(a.unknown));
        row(ui, "空栏画面", ms(b.empty), ms(a.empty));
        row(
            ui,
            "筛除 / 过短",
            format!("{} / {}", b.filtered, b.short),
            format!("{} / {}", a.filtered, a.short),
        );
        row(
            ui,
            "品牌 / 复核 / 费率",
            format!("{} / {} / {}", b.brands.len(), b.reviews, b.rates),
            format!("{} / {} / {}", a.brands.len(), a.reviews, a.rates),
        );
    });
}
fn amounts(brand: Option<&Brand>) -> String {
    brand
        .map(|b| {
            format!(
                "{} 次  ·  {}  ·  {:.6} s\n{}",
                b.count,
                ms(b.duration),
                b.equivalent / 1_000.,
                b.price
            )
        })
        .unwrap_or_else(|| "无有效区间".into())
}
fn review_key(e: &Edit) -> (&str, u64, u64) {
    (&e.candidate_id, e.start_ms, e.end_ms)
}
fn edit_value(e: Option<&&Edit>) -> String {
    let Some(e) = e else { return "—".into() };
    let outcome = if e.exclude {
        "排除"
    } else {
        e.brand_id.as_deref().unwrap_or("未知")
    };
    let who = if e.operator.is_empty() {
        "本次填报"
    } else {
        &e.operator
    };
    format!(
        "{}    {}\n{}  {}",
        outcome,
        e.asset_id.as_deref().unwrap_or(""),
        who,
        e.reason
    )
}
fn rate_value(e: Option<&&Rate>) -> String {
    let Some(e) = e else { return "—".into() };
    format!(
        "{} {} / {} ms\n{}  {}",
        e.currency,
        e.price,
        e.reference_ms,
        if e.scenario { "情景" } else { "参考" },
        e.source
    )
}
fn rules(ui: &mut Ui, b: &Inputs, a: &Inputs) {
    if b.rules == a.rules {
        return;
    }
    caption(ui, "规则变化", "POLICY");
    row(
        ui,
        "规则版本",
        b.rules.version.clone(),
        a.rules.version.clone(),
    );
    for (i, (_, label)) in RULE_FIELDS.iter().enumerate() {
        if b.rules.values[i] != a.rules.values[i] {
            row(
                ui,
                label,
                b.rules.values[i].clone(),
                a.rules.values[i].clone(),
            );
        }
    }
}
fn rates(ui: &mut Ui, b: &Inputs, a: &Inputs) {
    if b.rates == a.rates {
        return;
    }
    caption(ui, "费率变化", "RATE");
    fn rates(v: &Rate) -> ((u64, u64), &Rate) {
        ((v.start_ms, v.end_ms), v)
    }
    let before: BTreeMap<_, _> = b.rates.iter().map(rates).collect();
    let after: BTreeMap<_, _> = a.rates.iter().map(rates).collect();
    for k in before.keys().chain(after.keys()).collect::<BTreeSet<_>>() {
        if before.get(k) != after.get(k) {
            row(
                ui,
                &format!("{}\n{}", timecode(k.0), timecode(k.1)),
                rate_value(before.get(k)),
                rate_value(after.get(k)),
            );
        }
    }
}
fn reviews(ui: &mut Ui, b: &Inputs, a: &Inputs, reply: &mut Option<Next>) {
    if b.reviews == a.reviews {
        return;
    }
    caption(ui, "复核变化", "REVIEW");
    let before: BTreeMap<_, _> = b.reviews.iter().map(|e| (review_key(e), e)).collect();
    let after: BTreeMap<_, _> = a.reviews.iter().map(|e| (review_key(e), e)).collect();
    for k in before.keys().chain(after.keys()).collect::<BTreeSet<_>>() {
        if before.get(k) != after.get(k) {
            ui.horizontal_wrapped(|ui| {
                if ui
                    .small_button(format!("{}   →   {}", timecode(k.1), timecode(k.2)))
                    .clicked()
                {
                    *reply = Some(Next::Jump(k.1))
                }
                ui.label(text(k.0, 11., DIM).monospace());
            });
            row(
                ui,
                "判定 / 依据",
                edit_value(before.get(k)),
                edit_value(after.get(k)),
            );
        }
    }
}
fn totals(ui: &mut Ui, b: &Totals, a: &Totals) {
    summary(ui, b, a);
    ui.label(text(
        "品牌画面可以同屏，未知与有效时长也可能重叠。并集时间由服务按原始片段重算。",
        12.,
        DIM,
    ));
    caption(ui, "品牌明细", "次数   /   有效   /   等效   /   估值");
    if b.brands.is_empty() && a.brands.is_empty() {
        ui.label(text("两版均无计入时长的品牌。", 13., GOLD));
    }
    for name in b
        .brands
        .keys()
        .chain(a.brands.keys())
        .collect::<BTreeSet<_>>()
    {
        row(
            ui,
            name,
            amounts(b.brands.get(name)),
            amounts(a.brands.get(name)),
        );
    }
    ui.collapsing("检查版本与规则、费率指纹", |ui| {
        for (x, y) in [("前", b), ("后", a)] {
            pair(ui, &format!("{x}   规则版本"), &y.rule_version);
            pair(ui, &format!("{x}   规则指纹"), &y.rules_fp);
            pair(ui, &format!("{x}   费率指纹"), &y.rates_fp);
        }
    });
}
impl Session {
    pub(super) fn changes(&self, ui: &mut Ui, reply: &mut Option<Next>) {
        caption(ui, "当前版本    →    拟保存版本", "BEFORE    /    AFTER");
        if let Some(p) = &self.seen {
            ui.label(text(
                "已按当前草稿预演，尚未保存。原始证据与本版一致。",
                13.,
                AQUA,
            ));
            totals(ui, &self.totals, &p.1);
            pair(ui, "预演摘要", &p.0.digest);
        } else if self.draft.dirty() {
            ui.label(text(
                "下方仅列出表单改动。请填写操作人和修改理由，再预演实际影响。",
                13.,
                GOLD,
            ));
        } else {
            ui.label(text(
                "尚无变更。可从逐项复核、核算规则或分段费率开始。",
                13.,
                DIM,
            ));
            return;
        }
        let (b, a) = (self.draft.old(), &self.draft.edits);
        rules(ui, b, a);
        rates(ui, b, a);
        reviews(ui, b, a, reply);
    }
    pub(super) fn history_ui(&self, ui: &mut Ui, read: bool, reply: &mut Option<Next>) {
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(read, egui::Button::new("读取修订日志"))
                .clicked()
            {
                *reply = Some(Next::History)
            }
            ui.label(text(
                "按报告版本追溯。双方签认和争议在合同验收页查看。",
                12.,
                DIM,
            ));
        });
        let Some(rows) = &self.past else { return };
        let current = self.draft.stamp.revision;
        if let Some((n, t, inputs)) = &self.compared {
            caption(
                ui,
                &format!("历史 R{n:02}    →    已保存 R{current:02}"),
                "不包含草稿",
            );
            totals(ui, t, &self.totals);
            rules(ui, inputs, self.draft.old());
            rates(ui, inputs, self.draft.old());
            reviews(ui, inputs, self.draft.old(), reply);
        }
        caption(ui, "保存记录", &format!("{} 项", rows.len()));
        for row in rows.iter().rev() {
            frame(PANEL, 8, 6).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.label(text(format!("R{:02}", row.revision), 14., LIME).monospace());
                    ui.label(text(
                        if row.revision == 1 {
                            "初次分析"
                        } else {
                            "人工修订"
                        },
                        13.,
                        TYPE,
                    ));
                    ui.label(text(&row.at, 12., DIM).monospace());
                    if row.revision == current {
                        ui.label(text("当前版本", 12., AQUA));
                    } else if ui
                        .add_enabled(read, egui::Button::new("与当前版对比").small())
                        .clicked()
                    {
                        *reply = Some(Next::Compare(row.revision))
                    }
                });
                pair(
                    ui,
                    row.operator.as_deref().unwrap_or("未记录"),
                    row.reason
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .unwrap_or("未填写理由"),
                );
            });
        }
    }
}
