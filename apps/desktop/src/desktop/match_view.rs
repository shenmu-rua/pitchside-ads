//! Read-only local match review. Frames and gallery arrive from an opt-in loopback service.
use super::*;
use serde::Deserialize;
use std::io::Read;
type Hit = (usize, [[u16; 2]; 4], bool);
#[derive(Deserialize)]
struct Brand {
    name: String,
    count: usize,
    seconds: usize,
}
#[derive(Deserialize)]
struct Index {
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
                ms / 1000 != t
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
    play: bool,
    next: Instant,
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
                .timeout(Duration::from_secs(6))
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
            play: false,
            next: Instant::now(),
        })
    }
    fn load(&mut self, ctx: &Context) {
        if let Some(rx) = &self.rx {
            match rx.try_recv() {
                Ok(Ok(Reply::Setup(index, images))) => {
                    self.current = index.start;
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
        self.load(ctx);
        if let Some(e) = &self.error {
            self.play = false;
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
                ui.label("同屏去重 · 估计秒数");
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
                                format!("{}   {} 秒   ·   {} 图", b.name, b.seconds, b.count),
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
        egui::CentralPanel::default().frame(frame(BASE,14,12)).show(ctx,|ui|{
 ui.heading(&index.title);
 ui.colored_label(DIM,format!("只读开发样本    /    {} 秒    ·    {} 个品牌    ·    原检 {} 框    ·    补检 {} 框",
index.frames.len(),index.brands.len(),index.baseline,index.added));
 ui.horizontal_wrapped(|ui|{
 let back=ui.button("上一处").clicked();
 let forward=ui.button("下一处").clicked();
 if ui.button(if self.play{"暂停"}else{"逐秒播放"}).clicked(){self.play = !self.play;self.next=Instant::now()+Duration::from_secs(1)}
 ui.checkbox(&mut self.show,"显示标记");
 changed|=ui.checkbox(&mut self.only_new,"只看补检").changed();
 if changed||back||forward{
 self.play=false;
 let start=if changed{index.frames.len()-1}else{self.current};
 if let Some(t)=seek(index,start,self.brand,self.only_new,!back){self.current=t}
 }
 });
 if self.play {
 if Instant::now()>=self.next&&self.rx.is_none(){
 if let Some(t)=seek(index,self.current,self.brand,self.only_new,true).filter(|&t|t>self.current){self.current=t}else{self.play=false}
 self.next=Instant::now()+Duration::from_secs(1)
 }
 ctx.request_repaint_after(Duration::from_millis(100));
 }
 ui.spacing_mut().slider_width=(ui.available_width()-12.).max(80.);
 if ui.add(egui::Slider::new(&mut self.current,0..=index.frames.len()-1).show_value(false)).changed(){self.play=false}
 let t=self.current;
 let (ms,all)=&index.frames[t];let hits=all.iter().filter(|h|visible(h,self.brand,self.only_new)).collect::<Vec<_>>();
 ui.horizontal_wrapped(|ui|{
 ui.strong(format!("{:02}:{:02}.{:03}    {} 框",t/60,t%60,ms%1000,hits.len()));
 ui.colored_label(LIME,"原检");ui.colored_label(AQUA,"补检");
 for (i,b) in index.brands.iter().enumerate(){if hits.iter().any(|h|h.0==i){ui.label(&b.name);}}
 });
 if hits.is_empty(){ui.label("此秒没有符合筛选的标记");}
 let Some((_,tex))=self.texture.as_ref().filter(|x|x.0==t)else{ui.spinner();ctx.request_repaint();return};
 let scale=(ui.available_width()/1920.).min((ui.available_height()-26.)/1080.).max(0.1);
 let rect=ui.image((tex.id(),tex.size_vec2()*scale)).rect;
 if self.show{
 for (i,q,extra) in hits{
 let points=q.iter().map(|[x,y]|rect.min+vec2(*x as f32,*y as f32)*scale).collect::<Vec<_>>();
 let color=if *extra{AQUA}else{LIME};
 if ui.rect_contains_pointer(egui::Rect::from_points(&points)){
 ui.painter().text(points[0],egui::Align2::LEFT_BOTTOM,&index.brands[*i].name,egui::FontId::proportional(17.),color);
 }
 ui.painter().add(egui::Shape::closed_line(points,egui::Stroke::new(1.6_f32,color)));
 }
 }
 ui.colored_label(DIM,"每秒采样一次，播放跳过无匹配秒。仅供复核，未确认商业曝光。");
 });
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn filter_wraps_and_skips_empty_seconds() {
        let mut idx = Index {
            title: String::new(),
            brands: vec![Brand {
                name: String::new(),
                count: 1,
                seconds: 2,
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
