use crate::{
    api::{self, Health},
    source::{self, Source},
    style::*,
};
use eframe::egui::{self, Align, Context, Layout, Ui, vec2};
use pitchside_desktop::{
    client::{Client, Result},
    wire::*,
};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver, Sender},
    },
    time::{Duration, Instant},
};

#[cfg(debug_assertions)]
pub(crate) mod capture;
mod contracts;
mod demo;
pub(crate) use demo::verify_sample;
mod intake;
mod library;
mod match_view;
mod model_settings;
mod overview;
mod review;
mod revisions;
mod studio;
mod tools;

pub(super) const PAGE: usize = 50;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum Space {
    #[default]
    Import,
    Match,
    Results,
    Review,
    Revision,
    Contract,
    Tools,
}
#[derive(Default)]
struct Workspace {
    selected: String,
    detail: Option<Detail>,
    acceptance: Option<Acceptance>,
    loading: bool,
    stale: bool,
    ticket: u64,
}
#[derive(Default)]
struct Library {
    jobs: Vec<Job>,
    total: usize,
    offset: usize,
    filter: String,
    busy: bool,
}
struct Connection {
    port: u16,
    key: String,
    client: Option<Client>,
    catalog: Option<Catalog>,
    health: Option<Health>,
    connecting: bool,
    error: Option<String>,
}
impl Connection {
    fn new(port: u16) -> Self {
        Self {
            port,
            key: String::new(),
            client: None,
            catalog: None,
            health: None,
            connecting: false,
            error: None,
        }
    }
    fn status(&self) -> (&'static str, egui::Color32) {
        if self.connecting {
            ("连接中", DIM)
        } else if self.catalog.is_some() {
            ("本机在线", AQUA)
        } else if self.health.is_some() {
            ("需授权", GOLD)
        } else {
            ("本机离线", GOLD)
        }
    }
    fn write(&self) -> bool {
        self.catalog.as_ref().is_some_and(|c| c.role.can_write())
    }
}
#[derive(Default)]
struct Input {
    file: Source,
    settings: Selection,
    stream: bool,
    alias: String,
    address: String,
    preset: bool,
    gallery: Option<PathBuf>,
    price: String,
    limit: bool,
    minutes: f64,
    picking: bool,
}

struct Snapshot {
    revisions: revisions::Loaded,
    detail: Detail,
    acceptance: Option<Acceptance>,
}
impl Snapshot {
    fn get(client: &Client, id: &str) -> Result<Self> {
        let detail = client.detail(id)?;
        let acceptance = if detail.job.done() {
            Some(client.acceptance(id)?)
        } else {
            None
        };
        if acceptance
            .as_ref()
            .is_some_and(|a| a.revision != detail.job.revision)
        {
            return Err("读取期间报告已更新，请重新打开".into());
        }
        let revisions = revisions::load(&detail, acceptance.as_ref());
        Ok(Self {
            detail,
            acceptance,
            revisions,
        })
    }
}

enum Event {
    Connected(Result<Health>, Result<Box<(Client, Catalog)>>),
    Index(usize, Result<Jobs>),
    Open(u64, Result<Box<Snapshot>>),
    Gallery(Result<Option<PathBuf>>),
    Picked(Result<Option<PathBuf>>),
    Submitted(Result<Box<Job>>),
    Updated(Result<Box<Job>>),
    Saved(String, Result<Option<(PathBuf, bool)>>),
    Rendered(Result<String>),
    Analysis(u64, Result<Box<pitchside_desktop::analysis::Report>>),
    Settings(u64, Result<model_settings::Reply>),
    DraftSaved(u64, Result<Option<PathBuf>>),
    Proof(Result<pitchside_desktop::publication::Proof>),
    Write(Result<String>),
    Correction(Result<Box<revisions::Readback>>),
    Revised(Result<String>),
    Inquired(Result<pitchside_desktop::lookup::Answer>),
    Traced(Result<pitchside_desktop::lookup::Matches>),
}
struct Envelope {
    epoch: u64,
    event: Event,
}
#[derive(Default)]
struct Download {
    progress: Arc<AtomicU64>,
    busy: bool,
    draft: bool,
    path: String,
}
pub struct Desktop {
    demo: demo::Player,
    tx: Sender<Envelope>,
    rx: Receiver<Envelope>,
    epoch: u64,
    connection: Connection,
    input: Input,
    preview: studio::Preview,
    library: Library,
    work: Workspace,
    review: review::Review,
    dashboard: overview::Dashboard,
    contracts: contracts::ContractDesk,
    revisions: revisions::Desk,
    tools: tools::Tools,
    match_view: Option<match_view::View>,
    space: Space,
    polling: Instant,
    working: bool,
    download: Download,
    message: Option<(String, bool)>,
    show_service: bool,
    llm: model_settings::Panel,
    show_library: bool,
    confirm_abort: Option<String>,
}
impl Desktop {
    pub fn new(port: u16, ctx: &Context) -> Self {
        let (tx, rx) = mpsc::channel();
        let mut this = Self {
            demo: demo::Player::default(),
            tx,
            rx,
            epoch: 0,
            connection: Connection::new(port),
            preview: studio::Preview::default(),
            input: Input {
                minutes: 10.,
                ..Default::default()
            },
            library: Library::default(),
            work: Workspace::default(),
            review: review::Review::default(),
            dashboard: overview::Dashboard::default(),
            contracts: contracts::ContractDesk::default(),
            revisions: revisions::Desk::default(),
            tools: tools::Tools::default(),
            match_view: match_view::View::configured(),
            space: Space::Import,
            polling: Instant::now(),
            working: false,
            download: Download::default(),
            message: None,
            show_service: false,
            llm: model_settings::Panel::default(),
            show_library: false,
            confirm_abort: None,
        };
        let args = std::env::args_os().skip(1).collect::<Vec<_>>();
        if args.first().is_some_and(|s| s == "--demo")
            || (cfg!(debug_assertions)
                && args.first().is_some_and(|s| s == "--inspect-ui")
                && args.get(1).is_some_and(|s| s == "demo"))
        {
            this.demo.open(ctx);
        } else {
            this.connect(ctx);
        }
        if args.first().is_some_and(|s| s == "--live") {
            this.input.stream = true;
        }
        if args.first().is_some_and(|s| s == "--import") {
            let paths = args[1..]
                .iter()
                .map(|v| Some(PathBuf::from(v)))
                .collect::<Vec<_>>();
            if !this.import_files(&paths) {
                this.error("导入参数无效");
            } else if std::env::var("PITCHSIDE_DEFENSE").as_deref() == Ok("1") {
                this.input.file.title = "葡萄牙 vs 西班牙 · 上半场样片".into();
                this.input.price = "3000".into();
            }
        }
        if this.match_view.is_some() {
            this.space = Space::Match;
            this.show_library = false;
        }
        this
    }
    fn worker(&self, ctx: &Context, job: impl FnOnce() -> Event + Send + 'static) {
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        let epoch = self.epoch;
        std::thread::spawn(move || {
            let _ = tx.send(Envelope {
                epoch,
                event: job(),
            });
            ctx.request_repaint();
        });
    }
    fn notice(&mut self, msg: impl Into<String>) {
        self.message = Some((msg.into(), false));
    }
    fn error(&mut self, msg: impl Into<String>) {
        self.message = Some((msg.into(), true));
    }
    fn connect(&mut self, ctx: &Context) {
        if self.connection.connecting || self.working || self.download.busy || self.input.picking {
            return;
        }
        if self.revisions.guard(revisions::Leave::Connect) {
            return;
        }
        self.revisions = revisions::Desk::default();
        self.tools.clear();
        self.epoch += 1;
        self.llm = model_settings::Panel::default();
        self.connection.catalog = None;
        self.connection.client = None;
        self.connection.health = None;
        self.connection.error = None;
        self.library = Library::default();
        self.work = Workspace::default();
        self.preview = studio::Preview::default();
        self.dashboard = overview::Dashboard::default();
        self.download.path.clear();
        self.contracts = contracts::ContractDesk::default();
        self.review.reset();
        self.space = Space::Import;
        self.confirm_abort = None;
        self.message = None;
        self.connection.connecting = true;
        let port = self.connection.port;
        let client = Client::new(port, &self.connection.key);
        self.worker(ctx, move || {
            let h = api::probe(port);
            let connection = client.and_then(|c| {
                let catalog = c.catalog()?;
                Ok(Box::new((c, catalog)))
            });
            Event::Connected(h, connection)
        })
    }
    fn refresh(&mut self, ctx: &Context, offset: usize) {
        let Some(c) = self.connection.client.clone() else {
            return;
        };
        if self.library.busy {
            return;
        }
        self.library.busy = true;
        self.worker(ctx, move || Event::Index(offset, c.jobs(offset, PAGE)))
    }
    fn open(&mut self, ctx: &Context, id: &str) {
        let Some(c) = self.connection.client.clone() else {
            return;
        };
        if self.work.loading || self.working {
            return;
        }
        self.work.loading = true;
        self.work.ticket += 1;
        self.dashboard.reset_analysis();
        if self.work.selected != id {
            self.revisions = revisions::Desk::default();
            self.tools.clear();
            self.review.reset();
            self.contracts = contracts::ContractDesk::default();
            self.dashboard = overview::Dashboard::default();
            self.download.path.clear();
            self.work.selected = id.to_owned();
            self.work.detail = None;
            self.work.acceptance = None;
            self.work.stale = false;
            self.confirm_abort = None;
        }
        let id = id.to_owned();
        let ticket = self.work.ticket;
        self.worker(ctx, move || {
            Event::Open(ticket, Snapshot::get(&c, &id).map(Box::new))
        })
    }
    fn select(&mut self, ctx: &Context, id: String) {
        if self.working || self.work.loading {
            return;
        }
        if self.work.selected != id && self.revisions.guard(revisions::Leave::Open(id.clone())) {
            return;
        }
        self.space = Space::Results;
        self.message = None;
        self.open(ctx, &id);
    }
    fn pick(&mut self, ctx: &Context) {
        if self.input.picking || self.working {
            return;
        }
        self.input.picking = true;
        self.space = Space::Import;
        self.input.stream = false;
        self.worker(ctx, || Event::Picked(source::browse()))
    }
    fn submit(&mut self, ctx: &Context) {
        if self.working || self.work.loading || !self.connection.write() {
            return;
        }
        let (Some(c), Some(catalog)) = (
            self.connection.client.clone(),
            self.connection.catalog.as_ref(),
        ) else {
            return;
        };
        if self.revisions.guard(revisions::Leave::Submit) {
            return;
        }
        let input = &self.input;
        let options = match input.options(catalog) {
            Ok(o) => o,
            Err(err) => {
                self.error(err);
                return;
            }
        };
        self.working = true;
        self.message = None;
        let live = input.stream;
        let alias = input.alias.clone();
        let direct = (live && !input.preset).then(|| input.address.trim().to_owned());
        let path = PathBuf::from(input.file.input.trim());
        let limit = if input.is_image() {
            catalog.limits.max_image_bytes
        } else {
            catalog.limits.max_upload_bytes
        };
        self.preview = studio::Preview::default();
        if !live && !input.is_image() {
            self.preview.source = Some(path.clone());
        }
        let gallery = input.gallery.clone();
        self.worker(ctx, move || {
            let result = if let Some(url) = direct {
                c.direct_stream(&url, &options, gallery.as_deref())
            } else if live {
                c.stream(&alias, &options)
            } else {
                c.upload_with_gallery(&path, &options, limit, gallery.as_deref())
            };
            Event::Submitted(result.map(Box::new))
        })
    }
    fn interrupt(&mut self, ctx: &Context, id: String, keep: bool) {
        if self.working || !self.connection.write() {
            return;
        }
        let Some(c) = self.connection.client.clone() else {
            return;
        };
        self.working = true;
        self.worker(ctx, move || {
            let result = if keep { c.stop(&id) } else { c.cancel(&id) };
            Event::Updated(result.map(Box::new))
        })
    }
    fn inquire(&mut self, ctx: &Context, question: String) {
        if self.working {
            return;
        }
        let (Some(c), Some(a)) = (
            self.connection.client.clone(),
            self.work.acceptance.as_ref(),
        ) else {
            return;
        };
        let stamp = pitchside_desktop::agreement::Stamp::of(a);
        self.working = true;
        self.tools.set_busy(true);
        self.worker(ctx, move || Event::Inquired(c.inquire(&stamp, &question)));
    }
    fn trace(&mut self, ctx: &Context, query: pitchside_desktop::lookup::Query) {
        if self.working {
            return;
        }
        let Some(c) = self.connection.client.clone() else {
            return;
        };
        self.working = true;
        self.tools.set_busy(true);
        self.worker(ctx, move || Event::Traced(c.trace_publications(&query)));
    }
    fn save(&mut self, ctx: &Context, id: String, item: Archive) {
        if self.download.busy {
            return;
        }
        let Some(c) = self.connection.client.clone() else {
            return;
        };
        let progress = Arc::clone(&self.download.progress);
        self.download.busy = true;
        progress.store(0, Ordering::Relaxed);
        let typed = self.download.path.trim().to_owned();
        self.worker(ctx, move || {
            let result = (|| {
                let path = if typed.is_empty() {
                    source::save_as(&item.archive)?
                } else {
                    Some(PathBuf::from(typed))
                };
                let Some(dest) = path else {
                    return Ok(None);
                };
                let current = || {
                    c.acceptance(&id)
                        .map(|a| a.revision == item.revision && a.seq == item.acceptance_seq)
                };
                if !current()? {
                    return Err("报告或签认已更新，请刷新后选择当前核验包。".into());
                }
                c.download(&id, &item, &dest, |n, len| {
                    progress.store(n * 100 / len, Ordering::Relaxed)
                })?;
                Ok(Some((dest, current().unwrap_or(false))))
            })();
            Event::Saved(id, result)
        })
    }
    fn handle(&mut self, ctx: &Context, event: Event) {
        match event {
            Event::Connected(h, r) => {
                self.connection.connecting = false;
                self.connection.health = h.ok();
                match r {
                    Ok(data) => {
                        let (client, catalog) = *data;
                        self.connection.client = Some(client);
                        self.connection.catalog = Some(catalog);
                        self.show_service = false;
                        self.refresh(ctx, 0);
                    }
                    Err(err) => {
                        self.connection.error = Some(err);
                        self.show_service = true;
                    }
                }
            }
            Event::Index(offset, result) => {
                self.library.busy = false;
                self.polling = Instant::now() + Duration::from_secs(2);
                match result {
                    Ok(page) => {
                        self.library.jobs = page.items;
                        self.library.total = page.total;
                        self.library.offset = offset;
                    }
                    Err(e) => self.error(e),
                }
            }
            Event::Open(ticket, result) => {
                if self.work.ticket != ticket {
                    return;
                }
                self.work.loading = false;
                self.work.stale = result.is_err();
                match result {
                    Ok(row) => {
                        let Snapshot {
                            detail,
                            acceptance,
                            revisions,
                        } = *row;
                        self.revisions.replace(revisions);
                        if detail.job.done()
                            && self.preview.follow.as_deref() == Some(&detail.job.id)
                        {
                            self.preview = studio::Preview::default();
                            if self.space == Space::Results {
                                self.space = Space::Review;
                                self.show_library = false;
                            }
                        }
                        self.work.detail = Some(detail);
                        self.work.acceptance = acceptance;
                    }
                    Err(e) => self.error(e),
                }
            }
            Event::Gallery(result) => {
                self.input.picking = false;
                match result {
                    Ok(Some(path)) => {
                        self.input.gallery = Some(path);
                    }
                    Err(e) => self.error(e),
                    _ => {}
                }
            }
            Event::Picked(result) => {
                self.input.picking = false;
                match result {
                    Ok(Some(path)) => self.input.file.choose(path),
                    Err(e) => self.error(e),
                    _ => {}
                }
            }
            Event::Submitted(r) => {
                self.working = false;
                self.refresh(ctx, 0);
                match r {
                    Ok(job) => {
                        if job.source_kind == "stream" {
                            self.input.address.clear();
                        }
                        self.library.filter.clear();
                        self.preview.follow = Some(job.id.clone());
                        self.show_library = false;
                        self.select(ctx, job.id);
                        self.notice("分析完成后将进入时间轴复核。");
                    }
                    Err(e) => self.error(e),
                }
            }
            Event::Updated(r) => {
                self.working = false;
                self.refresh(ctx, self.library.offset);
                match r {
                    Ok(job) => {
                        self.open(ctx, &job.id);
                        self.notice("任务状态已更新。")
                    }
                    Err(e) => self.error(e),
                }
            }
            Event::Proof(res) => {
                self.working = false;
                match res {
                    Ok(proof) if proof.job == self.work.selected => {
                        self.contracts.proof = Some(proof)
                    }
                    Ok(_) => self.error("发布记录不属于当前任务"),
                    Err(err) => self.error(err),
                }
            }
            Event::Correction(result) => {
                self.working = false;
                if let Err(e) = &result {
                    self.error(e.clone());
                } else {
                    self.message = None
                }
                self.revisions.received(result);
            }
            Event::Revised(result) => {
                self.working = false;
                match result {
                    Ok(msg) => {
                        self.revisions.after_save();
                        self.contracts = contracts::ContractDesk::default();
                        self.dashboard = overview::Dashboard::default();
                        self.notice(msg);
                        self.refresh(ctx, self.library.offset);
                        self.open(ctx, &self.work.selected.clone());
                    }
                    Err(e) => {
                        self.work.stale = true;
                        self.error(e);
                    }
                }
            }
            Event::Write(res) => {
                self.working = false;
                match res {
                    Ok(message) => {
                        self.notice(message);
                        self.contracts = contracts::ContractDesk::default();
                        self.refresh(ctx, self.library.offset);
                        self.open(ctx, &self.work.selected.clone());
                    }
                    Err(err) => {
                        if err.starts_with("HTTP 409") || !err.starts_with("HTTP ") {
                            self.work.stale = true;
                        }
                        self.error(err);
                    }
                }
            }
            Event::Settings(generation, reply) => self.finish_settings(generation, reply),
            Event::Analysis(ticket, result) => {
                if ticket == self.work.ticket {
                    self.dashboard.receive_analysis(result);
                }
            }
            Event::DraftSaved(ticket, result) => {
                self.download.busy = false;
                self.download.draft = false;
                if ticket == self.work.ticket {
                    match result {
                        Ok(Some(path)) => {
                            self.notice(format!("已另存分析报告    {}", path.display()))
                        }
                        Ok(None) => {}
                        Err(e) => self.error(e),
                    }
                }
            }
            Event::Rendered(result) => {
                self.working = false;
                match result {
                    Ok(msg) => {
                        self.notice(msg);
                        self.open(ctx, &self.work.selected.clone());
                    }
                    Err(err) => {
                        self.work.stale = true;
                        self.error(err);
                    }
                }
            }
            Event::Saved(job, r) => {
                self.download.busy = false;
                match r {
                    Ok(Some((path, current))) => {
                        if job == self.work.selected {
                            self.download.path.clear();
                        }
                        if current {
                            self.notice(format!("摘要和版本已核对，已保存至 {}", path.display()));
                        } else {
                            if job == self.work.selected {
                                self.work.stale = true;
                            }
                            self.error(format!(
                                "文件摘要正确，当前有效性需重新核查。已保存至 {}",
                                path.display()
                            ));
                        }
                    }
                    Err(e) => self.error(e),
                    _ => {}
                }
            }
            Event::Inquired(result) => {
                self.working = false;
                self.tools.received_inquiry(result);
            }
            Event::Traced(result) => {
                self.working = false;
                self.tools.received_trace(result);
            }
        }
    }
    fn import_files(&mut self, paths: &[Option<PathBuf>]) -> bool {
        let mut source = None;
        let mut gallery = None;
        for path in paths {
            let Some(file) = path else { return false };
            if file
                .extension()
                .is_some_and(|v| v.eq_ignore_ascii_case("zip"))
            {
                if gallery.replace(file.clone()).is_some() {
                    return false;
                }
            } else if !file.to_str().is_some_and(source::accepted)
                || source.replace(file.clone()).is_some()
            {
                return false;
            }
        }
        self.space = Space::Import;
        if let Some(path) = source {
            self.input.stream = false;
            self.input.file.choose(path);
        }
        if let Some(path) = gallery {
            self.input.gallery = Some(path);
        }
        true
    }
    fn pump(&mut self, ctx: &Context) {
        while let Ok(Envelope { epoch, event }) = self.rx.try_recv() {
            if epoch == self.epoch {
                self.handle(ctx, event);
            }
        }
        let paths = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path.clone())
                .collect::<Vec<_>>()
        });
        if !paths.is_empty() && !self.working && !self.llm.is_open() && !self.import_files(&paths) {
            self.error("请拖入一份录像或一份图库 ZIP，也可以把两者一起拖入。");
        }
        let pending = self
            .work
            .detail
            .as_ref()
            .is_some_and(|d| d.job.status.active() || d.export_status == "preparing");
        if self.download.busy {
            ctx.request_repaint_after(Duration::from_millis(180));
        }
        if pending || self.library.jobs.iter().any(|j| j.status.active()) {
            if self.polling <= Instant::now() && !self.library.busy {
                self.refresh(ctx, self.library.offset);
                if pending && !self.work.stale {
                    self.open(ctx, &self.work.selected.clone())
                }
            }
            ctx.request_repaint_after(Duration::from_millis(450));
        }
        if self.llm.is_open() {
            return;
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::O)) {
            self.pick(ctx)
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::F5)) {
            self.refresh(ctx, self.library.offset);
            if !self.work.selected.is_empty() {
                self.open(ctx, &self.work.selected.clone());
            }
        }
    }
    fn bar(&mut self, ui: &mut Ui) {
        ui.horizontal_centered(|ui| {
            brand(ui);
            ui.spacing_mut().item_spacing.x = if ui.available_width() >= 880. {
                20.
            } else {
                10.
            };
            ui.add_space(9.);
            if self.match_view.is_some() && nav(ui, "比赛图库", self.space == Space::Match) {
                self.space = Space::Match;
                self.show_library = false;
            }
            if nav(ui, "01   导入", self.space == Space::Import) {
                self.space = Space::Import
            }
            if self.work.detail.as_ref().is_some_and(|d| d.job.done())
                && nav(ui, "02   复核", self.space == Space::Review)
            {
                self.space = Space::Review
            }
            if !self.work.selected.is_empty()
                && nav(
                    ui,
                    if self.work.detail.as_ref().is_some_and(|d| d.job.done()) {
                        "03   总结"
                    } else {
                        "分析中"
                    },
                    self.space == Space::Results,
                )
            {
                self.space = Space::Results
            }
            if self.work.acceptance.is_some()
                && self
                    .work
                    .detail
                    .as_ref()
                    .is_some_and(|d| d.job.source_kind != "image")
                && nav(
                    ui,
                    if self.revisions.pending() {
                        "修订 •"
                    } else {
                        "核算修订"
                    },
                    self.space == Space::Revision,
                )
            {
                self.space = Space::Revision;
            }
            if self.work.acceptance.is_some() && nav(ui, "合同验收", self.space == Space::Contract)
            {
                self.space = Space::Contract;
            }
            if nav(ui, "工具", self.space == Space::Tools) {
                self.space = Space::Tools;
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add_enabled(!self.working, action("  ＋  新建项目  "))
                    .clicked()
                {
                    self.space = Space::Import;
                    self.show_library = false;
                    self.pick(ui.ctx())
                }
                ui.add_space(7.);
                let (label, c) = self.connection.status();
                if ui
                    .add(egui::Button::new(text(format!("●  {label}"), 12., c)).frame(false))
                    .clicked()
                {
                    self.show_service = !self.show_service
                }
                if ui.available_width() > 135.
                    && let Some(cfg) = &self.connection.catalog
                {
                    ui.label(text(cfg.role.label(), 12., DIM));
                }
            });
        });
    }
    fn foot(&mut self, ui: &mut Ui) {
        ui.horizontal_centered(|ui| {
            if matches!(self.space, Space::Review | Space::Revision) && ui.available_width() < 996.
            {
                if ui.small_button("项目列表").clicked() {
                    self.show_library = true;
                    self.space = Space::Results;
                }
            } else if ui
                .small_button(if self.show_library {
                    "收起项目"
                } else {
                    "展开项目"
                })
                .clicked()
            {
                self.show_library = !self.show_library
            }
            if self.working || self.work.loading || self.connection.connecting || self.download.busy
            {
                ui.spinner();
                ui.label(text(
                    if self.download.draft {
                        "保存分析草稿…".into()
                    } else if self.download.busy {
                        format!(
                            "保存核验包    {}%",
                            self.download.progress.load(Ordering::Relaxed)
                        )
                    } else {
                        "正在处理本机请求".into()
                    },
                    11.,
                    AQUA,
                ));
            } else if let Some((msg, failed)) = &self.message {
                let copy = msg.clone();
                let failed = *failed;
                if ui.small_button("×").clicked() {
                    self.message = None
                }
                ui.add(
                    egui::Label::new(text(&copy, 12., if failed { GOLD } else { AQUA })).truncate(),
                )
                .on_hover_text(&copy);
            } else {
                ui.label(text(
                    if self.space == Space::Review {
                        "Space  播放    ← →  采样    M  标记    I / O  区间    1–4  视图    F  全片"
                    } else {
                        "本机工作区    /    Ctrl + O  选择录像      F5  刷新"
                    },
                    11.,
                    DIM,
                ));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        text(
                            format!("127.0.0.1   /   {}", self.connection.port),
                            11.,
                            DIM,
                        )
                        .monospace(),
                    );
                });
            }
        });
    }
    fn service(&mut self, ctx: &Context) {
        if !self.show_service {
            return;
        }
        let mut shown = true;
        let mut settings = false;
        egui::Window::new("连接与授权")
            .open(&mut shown)
            .default_width(372.)
            .resizable(true)
            .collapsible(false)
            .show(ctx, |ui| {
                ui.label(text("本机足球分析服务", 16., TYPE).strong());
                ui.label(text(api::endpoint(self.connection.port), 11., DIM).monospace());
                if let Some(h) = &self.connection.health {
                    ui.label(text(
                        format!("API {}    /    核心库 {}", h.version, h.core_version),
                        12.,
                        AQUA,
                    ));
                    if let Some(m) = &h.current_model {
                        ui.label(text(
                            format!(
                                "通用服务    {}   {}   {}",
                                m.display_name,
                                m.backend,
                                m.classes.join(" · ")
                            ),
                            12.,
                            DIM,
                        ));
                    }
                }
                if let Some(err) = &self.connection.error {
                    ui.label(text(err, 13., GOLD));
                    if self.connection.health.is_none() {
                        ui.label("在项目目录启动服务");
                        ui.monospace(format!(
                            "uv run --no-sync pitchside-api --port {} --alarm-class board",
                            self.connection.port
                        ));
                    }
                }
                if let Some(c) = &self.connection.catalog {
                    caption(ui, "授权范围", c.role.label());
                    ui.label(format!(
                        "签认身份    {}      中断恢复    {} 项",
                        if c.acceptance_ready {
                            "已配置"
                        } else {
                            "未配置"
                        },
                        c.recovered
                    ));
                    for (k, on) in &c.services {
                        ui.label(text(
                            format!("{}    {}", k, if *on { "启用" } else { "关闭" }),
                            12.,
                            DIM,
                        ));
                    }
                }
                ui.separator();
                if self.is_admin() {
                    settings = ui.button("报告模型设置").clicked();
                }
                ui.label("本机访问密钥");
                contracts::password(
                    ui,
                    &mut self.connection.key,
                    "service-secret",
                    "默认留空，仅本次会话使用",
                );
                if !self.connection.key.is_empty() && ui.small_button("清空输入").clicked() {
                    self.connection.key = String::new();
                }
                ui.label(text(
                    "连接会重新读取工作区，不保存未提交的修改。签认凭据与本机访问密钥分开使用。",
                    12.,
                    DIM,
                ));
                if ui
                    .add_enabled(
                        !self.connection.connecting
                            && !self.download.busy
                            && !self.working
                            && !self.input.picking,
                        action("重新连接"),
                    )
                    .clicked()
                {
                    self.connect(ctx)
                }
            });
        self.show_service = shown;
        if settings {
            self.open_settings(ctx);
        }
    }
}
impl eframe::App for Desktop {
    fn update(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        if self.demo.visible {
            self.demo.ui(ctx);
            if !self.demo.visible && self.connection.catalog.is_none() {
                self.connect(ctx);
            }
            return;
        }
        self.pump(ctx);
        egui::TopBottomPanel::top("command")
            .exact_height(52.)
            .frame(frame(BASE, 16, 0))
            .show(ctx, |ui| self.bar(ui));
        egui::TopBottomPanel::bottom("status")
            .exact_height(30.)
            .frame(frame(BASE, 12, 0))
            .show(ctx, |ui| self.foot(ui));
        if matches!(self.space, Space::Review | Space::Results | Space::Revision) {
            self.prepare_review(ctx)
        } else {
            self.review.pause();
            self.review.monitor.collect(ctx);
        }
        if self.show_library
            && (!matches!(self.space, Space::Review | Space::Revision | Space::Tools)
                || ctx.available_rect().width() >= 1020.)
        {
            let top = (ctx.screen_rect().width() * 0.28).min(410.);
            egui::SidePanel::left("library")
                .default_width(254.)
                .width_range(188.0..=top.max(188.))
                .resizable(true)
                .frame(frame(PANEL, 12, 13))
                .show(ctx, |ui| self.library_ui(ui));
        }
        match self.space {
            Space::Match => {
                if let Some(view) = &mut self.match_view {
                    view.ui(ctx)
                }
            }
            Space::Import => self.intake_ui(ctx),
            Space::Results => self.overview_ui(ctx),
            Space::Review => self.review_ui(ctx),
            Space::Contract => self.contract_ui(ctx),
            Space::Revision => self.revision_ui(ctx),
            Space::Tools => {
                let acceptance = self.work.acceptance.as_ref();
                let detail = self.work.detail.as_ref();
                if let Some(action) = self.tools.ui(ctx, acceptance, detail) {
                    match action {
                        tools::Action::Settings => self.open_settings(ctx),
                        tools::Action::Inquire(question) => self.inquire(ctx, question),
                        tools::Action::Trace(query) => self.trace(ctx, query),
                    }
                }
            }
        }
        if self.space != Space::Results || self.show_service {
            self.dashboard.clear_release();
        }
        if self.space != Space::Contract || self.show_service {
            self.contracts.dismiss();
        }
        if self.space != Space::Revision || self.show_service {
            self.revisions.dismiss();
        }
        self.service(ctx);
        self.settings_dialog(ctx);
        self.guard_leave(ctx);
        if let Some(id) = self.confirm_abort.clone() {
            egui::Window::new("取消分析")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, vec2(0., 0.))
                .show(ctx, |ui| {
                    ui.label("取消后不会生成报告。直播如需保留片段请用“结束并保留”。");
                    ui.horizontal(|ui| {
                        if ui.button("继续分析").clicked() {
                            self.confirm_abort = None
                        }
                        if ui.button("确认取消任务").clicked() {
                            self.interrupt(ctx, id, false);
                            self.confirm_abort = None
                        }
                    });
                });
        }
    }
}
