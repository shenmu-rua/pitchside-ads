//! Local match review. Frames and gallery arrive from an opt-in loopback service.
use super::*;
use serde::Deserialize;
use std::io::Read;
type Hit = (usize, [[u16; 2]; 4], bool);
#[derive(Deserialize)]
struct Brand {
    name: String,
    count: usize,
    seconds: f64,
}
#[derive(Deserialize)]
struct Index {
    #[serde(default)]
    video: bool,
    #[serde(default)]
    valuation: bool,
    #[serde(default)]
    actions: std::collections::HashMap<String, u8>,
    title: String,
    brands: Vec<Brand>,
    frames: Vec<(usize, Vec<Hit>)>,
    start: usize,
    baseline: usize,
    added: usize,
}
impl Index {
    fn validate(&self) -> Result<()> {
        if self.frames.is_empty()
            || self.start >= self.frames.len()
            || self.brands.is_empty()
            || self.brands.len() > 100
            || self.frames.iter().enumerate().any(|(t, (ms, h))| {
                (t > 0 && *ms <= self.frames[t - 1].0)
                    || (t == 0 && *ms >= 1000)
                    || h.iter().any(|(i, q, _)| {
                        *i >= self.brands.len() || q.iter().any(|[x, y]| *x >= 1920 || *y >= 1080)
                    })
            })
        {
            return Err("比赛索引、品牌或标记坐标无效".into());
        }
        Ok(())
    }
}
struct Service {
    base: String,
    key: String,
    agent: ureq::Agent,
}
impl Service {
    fn get(&self, file: &str) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.agent
            .get(&format!("{}/{}", self.base, file))
            .set("Authorization", &format!("Bearer {}", self.key))
            .call()
            .map_err(|_| "本场复核服务不可用")?
            .into_reader()
            .take(4_194_305)
            .read_to_end(&mut bytes)
            .map_err(|_| "读取失败")?;
        if bytes.len() > 4_194_304 {
            return Err("文件过大".into());
        }
        Ok(bytes)
    }
    fn image(&self, file: &str) -> Result<egui::ColorImage> {
        let b = self.get(file)?;
        let mut reader = image::ImageReader::new(std::io::Cursor::new(b))
            .with_guessed_format()
            .map_err(|_| "图片格式无效")?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(1920);
        limits.max_image_height = Some(1080);
        reader.limits(limits);
        let img = reader.decode().map_err(|_| "图片解码失败")?.to_rgb8();
        if file.ends_with(".jpg") && img.dimensions() != (1920, 1080) {
            return Err("画面尺寸不匹配".into());
        }
        Ok(egui::ColorImage::from_rgb(
            [img.width() as usize, img.height() as usize],
            img.as_raw(),
        ))
    }
}
enum Reply {
    Setup(Index, Vec<egui::ColorImage>),
    Frame(usize, egui::ColorImage),
}
struct Loaded {
    index: Index,
    logos: Vec<egui::TextureHandle>,
}
pub(super) struct View {
    source: Arc<Service>,
    loaded: Option<Loaded>,
    rx: Option<Receiver<Result<Reply>>>,
    error: Option<String>,
    current: usize,
    texture: Option<(usize, egui::TextureHandle)>,
    brand: Option<usize>,
    only_new: bool,
    show: bool,
    playback: Option<Playback>,
    selected: usize,
    save: Option<Save>,
    value: Valuation,
}
fn visible(a: &Hit, brand: Option<usize>, extra: bool) -> bool {
    brand.is_none_or(|i| i == a.0) && (!extra || a.2)
}
fn seek(index: &Index, at: usize, b: Option<usize>, extra: bool, forward: bool) -> Option<usize> {
    let len = index.frames.len();
    (1..=len)
        .map(|d| {
            if forward {
                (at + d) % len
            } else {
                (at + len - d) % len
            }
        })
        .find(|&i| index.frames[i].1.iter().any(|h| visible(h, b, extra)))
}
impl View {
    pub(super) fn configured() -> Option<Self> {
        let port = std::env::var("PITCHSIDE_REVIEW_PORT")
            .ok()?
            .parse::<u16>()
            .ok()?;
        let key = std::env::var("PITCHSIDE_REVIEW_KEY").ok()?;
        if key.len() != 64 || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let source = Arc::new(Service {
            base: format!("http://127.0.0.1:{port}/api/v1/review"),
            key,
            agent: ureq::AgentBuilder::new()
                .redirects(0)
                .timeout(Duration::from_secs(25))
                .build(),
        });
        Some(Self {
            source,
            loaded: None,
            rx: None,
            error: None,
            current: 0,
            texture: None,
            brand: None,
            only_new: false,
            show: true,
            playback: None,
            selected: 0,
            save: None,
            value: Valuation::default(),
        })
    }
    fn load(&mut self, ctx: &Context) {
        if let Some(rx) = &self.rx {
            match rx.try_recv() {
                Ok(Ok(Reply::Setup(index, images))) => {
                    self.current = index.start;
                    if index.valuation {
                        self.value.open = true;
                        self.value.refresh(self.source.clone(), ctx);
                    }
                    self.loaded = Some(Loaded {
                        index,
                        logos: images
                            .into_iter()
                            .enumerate()
                            .map(|(i, img)| {
                                ctx.load_texture(format!("brand-{i}"), img, Default::default())
                            })
                            .collect(),
                    })
                }
                Ok(Ok(Reply::Frame(t, img))) => {
                    self.texture =
                        Some((t, ctx.load_texture("match-frame", img, Default::default())))
                }
                Ok(Err(e)) => self.error = Some(e),
                Err(mpsc::TryRecvError::Empty) => return,
                Err(_) => self.error = Some("加载中断".into()),
            }
            self.rx = None;
        }
        if self.error.is_some() || self.texture.as_ref().is_some_and(|x| x.0 == self.current) {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        let service = self.source.clone();
        let ctx = ctx.clone();
        let t = self.current;
        let setup = self.loaded.is_none();
        std::thread::spawn(move || {
            let get = || -> Result<Reply> {
                if setup {
                    let index: Index = serde_json::from_slice(&service.get("index.json")?)
                        .map_err(|_| "索引不可用")?;
                    index.validate()?;
                    let images = (0..index.brands.len())
                        .map(|i| service.image(&format!("b{i}.png")))
                        .collect::<Result<Vec<_>>>()?;
                    Ok(Reply::Setup(index, images))
                } else {
                    Ok(Reply::Frame(t, service.image(&format!("{t}.jpg"))?))
                }
            };
            let _ = tx.send(get());
            ctx.request_repaint();
        });
    }
    pub(super) fn ui(&mut self, ctx: &Context) {
        self.value.poll();
        if let Some(rx) = &self.save {
            match rx.try_recv() {
                Ok(Ok((key, code))) => {
                    if let Some(data) = &mut self.loaded {
                        data.index.actions.insert(key, code);
                        if data.index.valuation {
                            self.value.refresh(self.source.clone(), ctx);
                        }
                    }
                    self.save = None;
                }
                Ok(Err(e)) => {
                    self.error = Some(e);
                    self.save = None;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.error = Some("保存中断".into());
                    self.save = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        if self.playback.is_none() {
            self.load(ctx);
        }
        if let Some(e) = &self.error {
            self.playback = None;
            if egui::CentralPanel::default()
                .show(ctx, |ui| {
                    ui.label(e);
                    ui.button("重试").clicked()
                })
                .inner
            {
                self.error = None;
                ctx.request_repaint()
            }
            return;
        }
        let Some(Loaded { index, logos }) = &self.loaded else {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.spinner();
                ui.label("加载本场图库与采样记录…");
            });
            return;
        };
        let mut changed = false;
        egui::SidePanel::left("match-brands")
            .exact_width(224.)
            .resizable(false)
            .frame(frame(PANEL, 12, 12))
            .show(ctx, |ui| {
                ui.heading("本场品牌图库");
                ui.label("点击品牌查看画面证据");
                if ui
                    .selectable_label(self.brand.is_none(), "全部品牌")
                    .clicked()
                {
                    self.brand = None;
                    changed = true
                }
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for (i, b) in index.brands.iter().enumerate() {
                        ui.separator();
                        let active = self.brand == Some(i);
                        if ui
                            .selectable_label(
                                active,
                                if index.valuation {
                                    format!("{}    ·    {} 图", b.name, b.count)
                                } else {
                                    format!("{}   {} 秒   ·   {} 图", b.name, b.seconds, b.count)
                                },
                            )
                            .clicked()
                        {
                            self.brand = Some(i);
                            changed = true
                        }
                        let tex = &logos[i];
                        let scale = (ui.available_width() / tex.size_vec2().x).min(1.);
                        if ui
                            .add(
                                egui::Image::new((tex.id(), tex.size_vec2() * scale))
                                    .sense(egui::Sense::click()),
                            )
                            .clicked()
                        {
                            self.brand = Some(i);
                            changed = true
                        }
                    }
                });
            });
        egui::CentralPanel::default()
            .frame(frame(BASE, 14, 12))
            .show(ctx, |ui| {
                ui.heading(&index.title);
                if changed {
                    self.value.open = false;
                }
                if index.valuation {
                    ui.horizontal(|ui| {
                        if ui
                            .selectable_label(self.value.open, "曝光与媒体价值")
                            .clicked()
                        {
                            self.value.open = true;
                            self.playback = None;
                        }
                        if ui.selectable_label(!self.value.open, "画面复核").clicked() {
                            self.value.open = false;
                        }
                    });
                    if self.value.open {
                        if let Some(i) = self.value.panel(ui, &self.source) {
                            self.brand = Some(i);
                            self.only_new = false;
                            self.value.open = false;
                            self.current =
                                seek(index, index.frames.len() - 1, self.brand, false, true)
                                    .unwrap_or(self.current);
                            ctx.request_repaint();
                        }
                        return;
                    }
                } else {
                    ui.colored_label(
                        DIM,
                        format!(
                            "{} 个采样点 · {} 个品牌 · 原检 {} 框 · 补检 {} 框",
                            index.frames.len(),
                            index.brands.len(),
                            index.baseline,
                            index.added
                        ),
                    );
                }
                ui.horizontal_wrapped(|ui| {
                    let back = ui.button("上一处").clicked();
                    let forward = ui.button("下一处").clicked();
                    if index.video
                        && ui
                            .button(if self.playback.is_some() {
                                "暂停复核"
                            } else {
                                "连续播放"
                            })
                            .clicked()
                    {
                        if self.playback.is_some() {
                            self.playback = None;
                        } else {
                            self.playback = Some(Playback::begin(
                                self.source.clone(),
                                index.frames[self.current].0,
                                ctx.clone(),
                            ));
                        }
                        ctx.request_repaint();
                    }
                    ui.checkbox(&mut self.show, "显示标记");
                    changed |= ui.checkbox(&mut self.only_new, "只看补检").changed();
                    if changed || back || forward {
                        self.playback = None;
                        let start = if changed {
                            index.frames.len() - 1
                        } else {
                            self.current
                        };
                        if let Some(t) = seek(index, start, self.brand, self.only_new, !back) {
                            self.current = t
                        }
                    }
                });
                if let Some(player) = &mut self.playback {
                    let status = player.advance(ctx);
                    if let Some((ms, _)) = &player.shown {
                        self.current = nearest(index, *ms)
                    }
                    match status {
                        Ok(true) => {}
                        Ok(false) => {
                            self.playback = None;
                            ctx.request_repaint()
                        }
                        Err(e) => {
                            self.error = Some(e);
                            self.playback = None;
                            ctx.request_repaint()
                        }
                    }
                }
                ui.spacing_mut().slider_width = (ui.available_width() - 12.).max(80.);
                if ui
                    .add(
                        egui::Slider::new(&mut self.current, 0..=index.frames.len() - 1)
                            .show_value(false),
                    )
                    .changed()
                {
                    self.playback = None
                }
                let t = self.current;
                let (ms, all) = &index.frames[t];
                let playing = self.playback.is_some();
                let shown = self.playback.as_ref().and_then(|p| p.shown.as_ref());
                let at = shown.map_or(*ms, |v| v.0);
                let hits = all
                    .iter()
                    .enumerate()
                    .filter(|(_, h)| visible(h, self.brand, self.only_new))
                    .collect::<Vec<_>>();
                let marked = at.abs_diff(*ms) < 20;
                ui.horizontal_wrapped(|ui| {
                    ui.strong(format!(
                        "{:02}:{:02}.{:03}",
                        at / 60000,
                        at / 1000 % 60,
                        at % 1000
                    ));
                    if playing {
                        ui.label("原片连续播放 · 暂停定位最近采样点");
                    } else {
                        ui.colored_label(LIME, "原检");
                        ui.colored_label(AQUA, "补检");
                        if hits.is_empty() {
                            ui.label("无匹配标记");
                        }
                        if !hits.iter().any(|h| h.0 == self.selected) {
                            self.selected = hits.first().map_or(0, |h| h.0)
                        }
                        if !hits.is_empty() {
                            egui::ComboBox::from_id_salt("hit")
                                .selected_text(format!(
                                    "#{} {}",
                                    self.selected + 1,
                                    index.brands[all[self.selected].0].name
                                ))
                                .show_ui(ui, |ui| {
                                    for &(i, h) in &hits {
                                        ui.selectable_value(
                                            &mut self.selected,
                                            i,
                                            format!("#{} {}", i + 1, index.brands[h.0].name),
                                        );
                                    }
                                });
                            let code = index
                                .actions
                                .get(&format!("{t}-{}", self.selected))
                                .copied()
                                .unwrap_or(0);
                            ui.label(match code {
                                1 => "已确认",
                                2 => "已排除",
                                _ => "待复核",
                            });
                            let ready = self.texture.as_ref().is_some_and(|x| x.0 == t)
                                && self.save.is_none();
                            for (a, label) in [(1, "确认"), (2, "排除"), (0, "撤销")] {
                                if ui
                                    .add_enabled(ready && code != a, egui::Button::new(label))
                                    .clicked()
                                {
                                    self.save = Some(decision(
                                        self.source.clone(),
                                        ctx.clone(),
                                        t,
                                        self.selected,
                                        a,
                                    ));
                                }
                            }
                        }
                    }
                });
                let tex = if playing {
                    shown.map(|x| &x.1)
                } else {
                    self.texture.as_ref().filter(|x| x.0 == t).map(|x| &x.1)
                };
                let Some(tex) = tex else {
                    ui.spinner();
                    ctx.request_repaint();
                    return;
                };
                let scale = (ui.available_width() / 1920.)
                    .min((ui.available_height() - 28.) / 1080.)
                    .max(0.1);
                let response = ui.add(
                    egui::Image::new((tex.id(), vec2(1920., 1080.) * scale))
                        .sense(egui::Sense::click()),
                );
                let rect = response.rect;
                if self.show && marked {
                    for (i, (brand, q, extra)) in hits {
                        let points = q
                            .iter()
                            .map(|[x, y]| rect.min + vec2(*x as f32, *y as f32) * scale)
                            .collect::<Vec<_>>();
                        let status = index.actions.get(&format!("{t}-{i}")).copied().unwrap_or(0);
                        if status == 2 {
                            continue;
                        }
                        let color = if status == 1 {
                            egui::Color32::WHITE
                        } else if *extra {
                            AQUA
                        } else {
                            LIME
                        };
                        if !playing && ui.rect_contains_pointer(egui::Rect::from_points(&points)) {
                            if response.clicked() {
                                self.selected = i
                            }
                            ui.painter().text(
                                points[0],
                                egui::Align2::LEFT_BOTTOM,
                                &index.brands[*brand].name,
                                egui::FontId::proportional(17.),
                                color,
                            );
                        }
                        let width = if !playing && self.selected == i {
                            2.5_f32
                        } else {
                            1.4_f32
                        };
                        ui.painter().add(egui::Shape::closed_line(
                            points,
                            egui::Stroke::new(width, color),
                        ));
                    }
                }
                let chosen=all.get(self.selected).filter(|_|!playing&&index.valuation&&!all.is_empty());
                if let Some((brand,_,_))=chosen{
                    if let Some(table)=&self.value.table{
                        if let Some(c)=table.by_sample.get(&format!("{t}-{brand}")){
                            let peers=if c.peers.is_empty(){"无".to_owned()}else{c.peers.join("、")};
                            ui.colored_label(AQUA,format!("{} · 候选试算 · {} 处取 #{} · 计时 {} ms · 等效 {:.1} ms · 同屏其他品牌 {}",index.brands[*brand].name,c.eligible,c.winner+1,c.ms,c.equivalent_ms,peers));
                        }else{ui.colored_label(DIM,"此品牌本段未达到有效曝光标准或已排除。");}
                    }else{ui.colored_label(DIM,"曝光结果待更新");}
                }else{ui.colored_label(DIM,"点击框选择目标 · 白色为已确认 · 复核记录保存在本机，保存后重算曝光与估值");}
            });
    }
}
type VideoFrame = (usize, egui::ColorImage);
struct Playback {
    rx: Receiver<Result<Option<VideoFrame>>>,
    start: Option<(Instant, usize)>,
    pending: Option<VideoFrame>,
    shown: Option<(usize, egui::TextureHandle)>,
}
impl Playback {
    fn begin(source: Arc<Service>, ms: usize, ctx: Context) -> Self {
        let (tx, rx) = mpsc::sync_channel(3);
        std::thread::spawn(move || {
            let run = || -> Result<()> {
                let agent = ureq::AgentBuilder::new()
                    .redirects(0)
                    .timeout_connect(Duration::from_secs(3))
                    .timeout_read(Duration::from_secs(6))
                    .build();
                let mut input = agent
                    .get(&format!("{}/play/{ms}", source.base))
                    .set("Authorization", &format!("Bearer {}", source.key))
                    .call()
                    .map_err(|_| "视频流连接失败")?
                    .into_reader();
                let mut bytes = vec![0u8; 960 * 540 * 4];
                loop {
                    let mut header = [0u8; 8];
                    input.read_exact(&mut header).map_err(|_| "视频流中断")?;
                    let pts = u64::from_le_bytes(header);
                    if pts == u64::MAX {
                        let _ = tx.send(Ok(None));
                        break;
                    }
                    input.read_exact(&mut bytes).map_err(|_| "视频画面不完整")?;
                    let image = egui::ColorImage::from_rgba_premultiplied([960, 540], &bytes);
                    if tx.send(Ok(Some((pts as usize, image)))).is_err() {
                        break;
                    }
                    ctx.request_repaint();
                }
                Ok(())
            };
            if let Err(e) = run() {
                let _ = tx.send(Err(e));
                ctx.request_repaint()
            }
        });
        Self {
            rx,
            start: None,
            pending: None,
            shown: None,
        }
    }
    fn advance(&mut self, ctx: &Context) -> Result<bool> {
        if self.pending.is_none() {
            match self.rx.try_recv() {
                Ok(Ok(None)) => return Ok(false),
                Ok(Ok(v)) => self.pending = v,
                Ok(Err(e)) => return Err(e),
                Err(mpsc::TryRecvError::Disconnected) => return Err("视频流中断".into()),
                Err(mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint_after(Duration::from_millis(10));
                    return Ok(true);
                }
            }
        }
        if let Some((pts, _)) = &self.pending {
            let (start, base) = *self.start.get_or_insert((Instant::now(), *pts));
            let target = Duration::from_millis(pts.saturating_sub(base) as u64);
            if let Some(wait) = target.checked_sub(start.elapsed()) {
                ctx.request_repaint_after(wait);
                return Ok(true);
            }
            if let Some((t, img)) = self.pending.take() {
                if let Some((ms, tex)) = &mut self.shown {
                    *ms = t;
                    tex.set(img, Default::default())
                } else {
                    self.shown = Some((t, ctx.load_texture("video", img, Default::default())))
                }
            }
        }
        ctx.request_repaint();
        Ok(true)
    }
}
type Save = Receiver<Result<(String, u8)>>;
fn decision(src: Arc<Service>, ctx: Context, t: usize, i: usize, action: u8) -> Save {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let result = src
            .agent
            .post(&format!("{}/decision/{t}/{i}/{action}", src.base))
            .set("Authorization", &format!("Bearer {}", src.key))
            .send_bytes(&[])
            .map(|_| (format!("{t}-{i}"), action))
            .map_err(|_| "复核保存失败，请重试".to_string());
        let _ = tx.send(result);
        ctx.request_repaint();
    });
    rx
}
fn nearest(index: &Index, ms: usize) -> usize {
    let i = index.frames.partition_point(|f| f.0 < ms);
    if i >= index.frames.len() || (i > 0 && ms - index.frames[i - 1].0 <= index.frames[i].0 - ms) {
        i - 1
    } else {
        i
    }
}

#[derive(Deserialize)]
struct Exposure {
    name: String,
    duration_ms: u64,
    equivalent_ms: f64,
    intervals: usize,
    amount: Option<String>,
    confirmed_ms: u64,
    confirmed_eq: f64,
    confirmed_amount: Option<String>,
    area: f64,
    position: f64,
    clarity: f64,
    clutter: f64,
}
#[derive(Deserialize)]
struct Contribution {
    winner: usize,
    eligible: usize,
    ms: u64,
    equivalent_ms: f64,
    peers: Vec<String>,
}
#[derive(Deserialize)]
struct ExposureTable {
    by_sample: std::collections::HashMap<String, Contribution>,
    rows: Vec<Exposure>,
    known_ms: u64,
    duration_ms: u64,
    confirmed_known_ms: u64,
    confirmed_hits: usize,
    price: Option<String>,
}
#[derive(Default)]
struct Valuation {
    open: bool,
    confirmed: bool,
    price: String,
    table: Option<ExposureTable>,
    error: Option<String>,
    receiver: Option<Receiver<Result<ExposureTable>>>,
}
impl Valuation {
    fn refresh(&mut self, service: Arc<Service>, ctx: &Context) {
        self.table = None;
        self.error = None;
        self.receiver = None;
        let price = self.price.trim().to_owned();
        if !price.is_empty()
            && (!price.bytes().all(|b| b.is_ascii_digit() || b == b'.')
                || price.parse::<f64>().is_err()
                || price.starts_with('.')
                || price.ends_with('.')
                || price.split('.').next().unwrap_or_default().len() > 10
                || price.split_once('.').is_some_and(|(_, s)| s.len() > 2))
        {
            self.error = Some("请填写非负单价，最多 10 位整数、2 位小数，或留空".into());
            return;
        }
        let (tx, rx) = mpsc::channel();
        let ctx = ctx.clone();
        self.receiver = Some(rx);
        std::thread::spawn(move || {
            let url = if price.is_empty() {
                "value".to_owned()
            } else {
                format!("value?price={price}")
            };
            let result = service.get(&url).and_then(|raw| {
                serde_json::from_slice(&raw).map_err(|_| "无法读取估值结果".to_owned())
            });
            let _ = tx.send(result);
            ctx.request_repaint();
        });
    }
    fn poll(&mut self) {
        if let Some(rx) = &self.receiver {
            match rx.try_recv() {
                Ok(Ok(table)) => self.table = Some(table),
                Ok(Err(e)) => self.error = Some(e),
                Err(mpsc::TryRecvError::Disconnected) => self.error = Some("估值计算中断".into()),
                Err(mpsc::TryRecvError::Empty) => return,
            }
            self.receiver = None;
        }
    }
    fn panel(&mut self, ui: &mut Ui, source: &Arc<Service>) -> Option<usize> {
        let mut selected = None;
        ui.horizontal_wrapped(|ui| {
            ui.label("情景单价（元 / 30 秒）");
            ui.add(
                egui::TextEdit::singleline(&mut self.price)
                    .desired_width(110.)
                    .hint_text("无报价留空"),
            );
            if ui
                .add_enabled(self.receiver.is_none(), egui::Button::new("重新估算"))
                .clicked()
            {
                self.refresh(source.clone(), ui.ctx());
            }
            if ui.button("清除单价").clicked() {
                self.price.clear();
                self.refresh(source.clone(), ui.ctx());
            }
        });
        if let Some(e) = &self.error {
            ui.colored_label(GOLD, e);
            return None;
        }
        let Some(data) = &self.table else {
            ui.spinner();
            ui.label("正在汇总同品牌时间并集与质量权重…");
            return None;
        };
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut self.confirmed, false, "候选试算");
            ui.selectable_value(&mut self.confirmed, true, "仅人工确认");
            let known = if self.confirmed {
                data.confirmed_known_ms
            } else {
                data.known_ms
            };
            ui.colored_label(
                AQUA,
                format!(
                    "至少一个有效品牌   {:.2} 秒  /  {:.0} 秒",
                    known as f64 / 1000.,
                    data.duration_ms as f64 / 1000.
                ),
            );
        });
        if let Some(rate) = &data.price {
            ui.colored_label(
                GOLD,
                format!("情景估值 · 已应用每 30 秒 {rate} 元。假设费率，未核验实际刊例。"),
            );
        } else {
            ui.colored_label(DIM, "未提供同平台、同时段的参考费率，仅报告等效秒数。");
        }
        ui.label(
            "同品牌同屏只取质量最高的一处。等效秒数按面积、位置、清晰度和其他品牌干扰逐段加权。",
        );
        ui.colored_label(
            DIM,
            "试算参数未校准 · 连续至少 1 秒 · 点击品牌查看证据 · 权重列显示有效时长加权平均值",
        );
        if self.confirmed && data.confirmed_hits == 0 {
            ui.colored_label(
                GOLD,
                "暂无人工确认。请在画面中确认品牌后查看，未复核不代表没有曝光。",
            );
            return None;
        }
        let mut order: Vec<_> = data.rows.iter().enumerate().collect();
        let eq = |b: &Exposure| {
            if self.confirmed {
                b.confirmed_eq
            } else {
                b.equivalent_ms
            }
        };
        order.sort_by(|a, b| eq(b.1).total_cmp(&eq(a.1)));
        ui.separator();
        egui::ScrollArea::both().id_salt("emv-grid").show(ui, |ui| {
            egui::Grid::new("emv-rows")
                .striped(true)
                .spacing([16., 9.])
                .show(ui, |ui| {
                    for header in ["品牌", "有效秒", "等效秒", "情景金额 / 元"] {
                        ui.strong(header);
                    }
                    if !self.confirmed {
                        for header in ["连续段", "面积", "位置", "清晰度", "干扰"] {
                            ui.strong(header);
                        }
                    }
                    ui.end_row();
                    for (i, b) in order {
                        let duration = if self.confirmed {
                            b.confirmed_ms
                        } else {
                            b.duration_ms
                        };
                        let amount = if self.confirmed {
                            &b.confirmed_amount
                        } else {
                            &b.amount
                        };
                        if ui.link(&b.name).clicked() {
                            selected = Some(i)
                        }
                        ui.label(format!("{:.2}", duration as f64 / 1000.));
                        ui.colored_label(LIME, format!("{:.3}", eq(b) / 1000.));
                        ui.label(amount.as_deref().unwrap_or("—"));
                        if !self.confirmed {
                            ui.label(b.intervals.to_string());
                            for factor in [b.area, b.position, b.clarity, b.clutter] {
                                ui.label(if duration == 0 {
                                    "—".to_string()
                                } else {
                                    format!("{factor:.3}")
                                });
                            }
                        }
                        ui.end_row();
                    }
                });
        });
        selected
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn filter_wraps_and_skips_empty_seconds() {
        let mut idx = Index {
            video: false,
            valuation: false,
            actions: Default::default(),
            title: String::new(),
            brands: vec![Brand {
                name: String::new(),
                count: 1,
                seconds: 2.,
            }],
            frames: vec![
                (480, vec![(0, [[2, 3]; 4], false)]),
                (1480, vec![]),
                (2480, vec![(0, [[2, 3]; 4], true)]),
            ],
            start: 0,
            baseline: 1,
            added: 1,
        };
        assert!(idx.validate().is_ok());
        assert_eq!(nearest(&idx, 1120), 1);
        assert_eq!(nearest(&idx, 0), 0);
        assert_eq!(nearest(&idx, 3000), 2);
        assert_eq!(seek(&idx, 0, None, true, true), Some(2));
        assert_eq!(seek(&idx, 0, Some(0), false, false), Some(2));
        assert_eq!(seek(&idx, 2, None, false, true), Some(0));
        assert_eq!(seek(&idx, 0, Some(1), false, true), None);
        idx.frames[0].1[0].0 = 1;
        assert!(idx.validate().is_err());
        idx.frames[0].1[0].0 = 0;
        idx.frames[0].0 = 1000;
        assert!(idx.validate().is_err());
    }
}
