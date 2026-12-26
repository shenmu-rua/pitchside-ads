//! Single-use approval for a particular job, report revision and acceptance event.
use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Authorization {
    job: String,
    revision: u64,
    seq: u64,
    remote: bool,
}
impl Authorization {
    fn for_snapshot(a: &Acceptance, remote: bool) -> Self {
        Self {
            job: a.job_id.clone(),
            revision: a.revision,
            seq: a.seq,
            remote,
        }
    }
    pub(super) fn submit(self, client: &Client) -> Result<String> {
        let archive = client.release(&self.job, self.revision, self.seq, self.remote)?;
        if archive.revision != self.revision || archive.acceptance_seq != self.seq {
            return Err("服务返回的文件版本与授权不同，请刷新后核对。".into());
        }
        let mode = if self.remote {
            if archive.other.get("assist_mode").and_then(Value::as_str) == Some("external") {
                "已用外部服务排序汇总"
            } else {
                "辅助未生效，已使用本地顺序"
            }
        } else {
            "本机生成"
        };
        Ok(format!(
            "{mode}    R{:02} / E{:02}   核验包可另存。",
            self.revision, self.seq
        ))
    }
}

impl Dashboard {
    pub(in crate::desktop) fn clear_release(&mut self) {
        self.pending = None;
    }
    pub(super) fn approval(
        &mut self,
        ui: &mut Ui,
        d: &Detail,
        a: &Acceptance,
        catalog: Option<&Catalog>,
        active: bool,
    ) -> Option<Authorization> {
        let admin = catalog.is_some_and(|c| c.role == Role::Admin);
        let optional = catalog.is_some_and(|c| c.services.get("assist_ready") == Some(&true))
            && d.job.source_kind != "image";
        if self.page != Page::Output || !admin {
            self.clear_release();
            if self.page == Page::Output {
                ui.label(text("请由管理员为此版生成新的交付文件。", 12., DIM));
            }
            return None;
        }
        ui.separator();
        let enabled = active
            && d.export_status != "preparing"
            && a.job_id == d.job.id
            && a.revision == d.job.revision;
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(enabled, egui::Button::new("生成本版核验包"))
                .clicked()
            {
                self.pending = Some(Authorization::for_snapshot(a, false));
            }
            if optional {
                if ui
                    .add_enabled(enabled, egui::Button::new("外部汇总排序…"))
                    .clicked()
                {
                    self.pending = Some(Authorization::for_snapshot(a, true));
                }
            } else {
                ui.label(text("外部排序未启用或不适用", 12., DIM));
            }
            ui.label(text(
                "每次生成均保留旧包。生成文件不会改变签认状态。",
                12.,
                DIM,
            ));
        });
        let auth = self.pending.clone()?;
        if !enabled
            || auth != Authorization::for_snapshot(a, auth.remote)
            || auth.remote && !optional
        {
            self.clear_release();
            return None;
        }
        let mut submit = false;
        let mut back = false;
        let resp=egui::Modal::new(egui::Id::new("release_snapshot")).show(ui.ctx(),|ui|{
            ui.set_width(455.);
            ui.label(text(if auth.remote{"批准本次外部汇总排序"}else{"核对交付版本"},18.,TYPE).strong());
            pair(ui,"比赛",&d.job.match_name);
            pair(ui,"任务",&auth.job);
            pair(ui,"版本",format!("R{:02}    /    E{:02}",auth.revision,auth.seq));
            pair(ui,"签认",contracts::status(&a.state).0);
            if auth.remote {
                ui.label(text("本次将以下五项汇总数字发送给管理员配置的外部服务。仅允许调整展示顺序，失败时本机生成。",13.,GOLD));
                let r=d.report.as_ref().unwrap_or(&Value::Null);
                for (k,v) in [("observed_ms","观察毫秒数"),("board_visible_ms","栏面毫秒数"),("known_ms","已记录品牌毫秒数"),("unknown_ms","未知候选毫秒数")]{
                    keyval(ui,v,&count(&r[k]),TYPE);
                }
                keyval(ui,"报告品牌数",&rows(&r["brands"]).len().to_string(),TYPE);
                if attribution(&d.job.summary,r)!=Attribution::Search {
                    ui.label(text("未完成品牌自动检索，记录值为零也不能判定无露出。",12.,GOLD));
                }
            } else {
                ui.label(text("只在本机核对文件和生成归档，不调用外部服务。",13.,AQUA));
            }
            ui.horizontal_wrapped(|ui|{
                back=ui.button("返回").clicked();
                submit=ui.add(action(if auth.remote{"同意本次发送并生成"}else{"确认本机生成"})).clicked();
            });
        });
        if back || resp.should_close() {
            self.clear_release();
            return None;
        }
        if submit {
            return self.pending.take();
        }
        None
    }
}
impl Desktop {
    pub(super) fn export(&mut self, ctx: &Context, auth: Authorization) {
        let Some(c) = self.connection.client.clone() else {
            return;
        };
        if self.working
            || self.work.loading
            || self.work.stale
            || self.download.busy
            || !self
                .connection
                .catalog
                .as_ref()
                .is_some_and(|cat| cat.role == Role::Admin)
            || !self
                .work
                .acceptance
                .as_ref()
                .is_some_and(|a| auth == Authorization::for_snapshot(a, auth.remote))
        {
            self.error("核验状态已变化，请刷新后重试。");
            return;
        }
        self.working = true;
        self.worker(ctx, move || Event::Rendered(auth.submit(&c)));
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn approval_never_follows_a_new_stamp_or_switches_modes() {
        let mut a: Acceptance = serde_json::from_value(serde_json::json!({
            "job_id":"first", "revision":1,"seq":3,"state":"pending",
            "ready":true,"events":[],"history":[],"limitations":[],"disputes":[]
        }))
        .unwrap();
        let original = Authorization::for_snapshot(&a, true);
        assert_ne!(original, Authorization::for_snapshot(&a, false));
        a.seq += 1;
        assert_ne!(original, Authorization::for_snapshot(&a, true));
        a.seq -= 1;
        a.revision += 1;
        assert_ne!(original, Authorization::for_snapshot(&a, true));
        a.revision -= 1;
        a.job_id = "second".into();
        assert_ne!(original, Authorization::for_snapshot(&a, true));
    }
}
