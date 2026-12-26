//! Ticketed desktop monitor. UI reads can never see decoded frames from a previous job.
use crate::{
    client::{Client, Result},
    evidence::{Layer, Replay, Target},
    timeline::{Sample, Timeline},
};
use eframe::egui::{ColorImage, Context, TextureHandle, TextureOptions};
use std::{
    collections::{HashSet, VecDeque},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver, Sender},
    },
};

const PARALLEL: usize = 2;
const MAX_SLOTS: usize = 22;
const MAX_BYTES: usize = 96 * 1024 * 1024;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Source {
    pub job: String,
    pub still: bool,
    pub frames_sha256: Option<String>,
    pub file_sha256: Option<String>,
}
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Key {
    Evidence(usize, Layer),
    Thumbnail(usize),
    Replay(Target),
}
#[derive(Clone)]
pub struct Picture {
    pub texture: TextureHandle,
    pub replay: Option<Arc<Replay>>,
}
type Decoded = (ColorImage, Option<Replay>);
type Ticket = u64;
enum Reply {
    Page(Ticket, Result<Timeline>),
    Frame(Ticket, Key, Result<Box<Decoded>>),
}
struct Slot {
    key: Key,
    bytes: usize,
    image: Result<Picture>,
}
#[derive(Default)]
struct Cache {
    slots: VecDeque<Slot>,
    used: usize,
}
impl Cache {
    fn read(&mut self, key: Key) -> Option<Result<Picture>> {
        let i = self.slots.iter().position(|item| item.key == key)?;
        let hit = self.slots.remove(i)?;
        let result = hit.image.clone();
        self.slots.push_front(hit);
        Some(result)
    }
    fn insert(&mut self, item: Slot) {
        self.forget(item.key);
        self.used += item.bytes;
        self.slots.push_front(item);
        while (self.used > MAX_BYTES || self.slots.len() > MAX_SLOTS) && self.slots.len() > 1 {
            self.used -= self.slots.pop_back().unwrap().bytes;
        }
    }
    fn forget(&mut self, key: Key) {
        self.slots.retain(|s| {
            if s.key != key {
                return true;
            }
            self.used -= s.bytes;
            false
        });
    }
}
/// Only requested pictures enter the queue. Scrubbing cannot enqueue an entire recording.
/// Page requests also share a single lane across successive source changes.
pub struct Monitor {
    generation: Arc<AtomicU64>,
    tx: Sender<Reply>,
    rx: Receiver<Reply>,
    source: Option<Source>,
    loading_page: Option<Ticket>,
    busy: HashSet<(Ticket, Key)>,
    cache: Cache,
    pub timeline: Option<Timeline>,
    pub error: Option<String>,
}
impl Default for Monitor {
    fn default() -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            generation: Arc::new(AtomicU64::new(0)),
            tx,
            rx,
            source: None,
            loading_page: None,
            busy: HashSet::new(),
            cache: Cache::default(),
            timeline: None,
            error: None,
        }
    }
}
impl Drop for Monitor {
    fn drop(&mut self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
    }
}
impl Monitor {
    fn ticket(&self) -> Ticket {
        self.generation.load(Ordering::Relaxed)
    }
    pub fn idle(&self) -> bool {
        self.busy.is_empty() && self.loading_page.is_none()
    }
    pub fn source(&self) -> Option<&Source> {
        self.source.as_ref()
    }
    pub fn reset(&mut self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
        self.timeline = None;
        self.error = None;
        self.cache = Cache::default();
        self.source = None;
    }
    pub fn attach(&mut self, src: Source, client: &Client, ctx: &Context) {
        if self.source.as_ref() != Some(&src) {
            self.reset();
            self.source = Some(src.clone());
        }
        self.collect(ctx);
        if self.loading_page.is_some() || self.timeline.is_some() || self.error.is_some() {
            return;
        }
        let ticket = self.ticket();
        self.loading_page = Some(ticket);
        let generation = Arc::clone(&self.generation);
        let (tx, client, ctx) = (self.tx.clone(), client.clone(), ctx.clone());
        std::thread::spawn(move || {
            let result = client.timeline(&src.job, src.still, || {
                ticket == generation.load(Ordering::Relaxed)
            });
            let _ = tx.send(Reply::Page(ticket, result));
            ctx.request_repaint();
        });
    }
    pub fn collect(&mut self, ctx: &Context) {
        while let Ok(reply) = self.rx.try_recv() {
            match reply {
                Reply::Page(ticket, page) => {
                    if self.loading_page != Some(ticket) {
                        continue;
                    }
                    self.loading_page = None;
                    if ticket == self.ticket() {
                        match page {
                            Ok(t) => self.timeline = Some(t),
                            Err(e) => self.error = Some(e),
                        }
                    }
                }
                Reply::Frame(ticket, key, image) => {
                    if !self.busy.remove(&(ticket, key)) || ticket != self.ticket() {
                        continue;
                    }
                    let mut bytes = 0;
                    let image = image.map(|decoded| {
                        let (pixels, replay) = *decoded;
                        bytes = pixels.pixels.len() * 4;
                        let name = format!("evidence-{ticket}-{key:?}");
                        Picture {
                            texture: ctx.load_texture(name, pixels, TextureOptions::LINEAR),
                            replay: replay.map(Arc::new),
                        }
                    });
                    self.cache.insert(Slot { key, bytes, image });
                }
            }
        }
    }
    pub fn retry(&mut self, key: Key) {
        self.cache.forget(key);
    }
    /// None is a pending read, never a request to reuse the last picture.
    pub fn picture(&mut self, key: Key, client: &Client, ctx: &Context) -> Option<Result<Picture>> {
        if let Some(hit) = self.cache.read(key) {
            return Some(hit);
        }
        let ticket = self.ticket();
        // Source replay owns a single native decoder. A second rapid seek should wait
        // for the old response, not enter the error cache as a transient HTTP 429.
        if self.busy.len() >= PARALLEL
            || self.busy.contains(&(ticket, key))
            || (matches!(key, Key::Replay(_))
                && self.busy.iter().any(|(_, k)| matches!(k, Key::Replay(_))))
        {
            return None;
        }
        let src = self.source.as_ref()?.clone();
        let frame = match key {
            Key::Evidence(i, _) | Key::Thumbnail(i) => {
                let Some(sample) = self.timeline.as_ref()?.frames().get(i) else {
                    return Some(Err("采样序号已失效".into()));
                };
                Some(sample.clone())
            }
            Key::Replay(_) => None,
        };
        self.busy.insert((ticket, key));
        let (tx, client, ctx) = (self.tx.clone(), client.clone(), ctx.clone());
        std::thread::spawn(move || {
            let result = fetch(client, src, key, frame).map(Box::new);
            let _ = tx.send(Reply::Frame(ticket, key, result));
            ctx.request_repaint();
        });
        None
    }
}
fn thumbnail(full: ColorImage) -> ColorImage {
    let [w, h] = full.size;
    let scale = (w as f32 / 220.).max(h as f32 / 126.).max(1.);
    if scale == 1. {
        return full;
    }
    let tw = ((w as f32 / scale).round() as usize).max(1);
    let th = ((h as f32 / scale).round() as usize).max(1);
    let mut preview = ColorImage::new([tw, th], eframe::egui::Color32::BLACK);
    for y in 0..th {
        for x in 0..tw {
            let sx = (2 * x + 1) * w / (2 * tw);
            let sy = (2 * y + 1) * h / (2 * th);
            preview[(x, y)] = full[(sx, sy)];
        }
    }
    preview
}

fn fetch(client: Client, src: Source, key: Key, frame: Option<Sample>) -> Result<Decoded> {
    match key {
        Key::Thumbnail(_) => {
            let row = frame.ok_or("未找到缩略图采样")?;
            client
                .evidence(&src.job, &row, Layer::Original)
                .map(|image| (thumbnail(image), None))
        }
        Key::Evidence(_, layer) => {
            let row = frame.ok_or("未找到此采样")?;
            client
                .evidence(&src.job, &row, layer)
                .map(|image| (image, None))
        }
        Key::Replay(t) => {
            let hash = src.file_sha256.ok_or("只有保留原片的录像支持同源定位")?;
            if src.still {
                return Err("单图没有回放时间".into());
            }
            client
                .playback(&src.job, t, &hash)
                .map(|(image, meta)| (image, Some(meta)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn id(i: usize) -> Key {
        Key::Evidence(i, Layer::Overlay)
    }
    fn entry(i: usize, bytes: usize) -> Slot {
        Slot {
            key: id(i),
            bytes,
            image: Err(format!("error {i}")),
        }
    }
    #[test]
    fn cache_is_bounded_by_bytes_and_recent_use() {
        let mut c = Cache::default();
        c.insert(entry(1, MAX_BYTES / 2));
        c.insert(entry(2, MAX_BYTES / 2));
        assert!(c.read(id(1)).is_some());
        c.insert(entry(3, 2));
        assert!(c.read(id(2)).is_none());
        assert_eq!(c.used, MAX_BYTES / 2 + 2);
        c.insert(entry(1, 0));
        assert_eq!(c.used, 2);
        c.forget(id(3));
        assert_eq!(c.used, 0);
        for i in 0..100 {
            c.insert(entry(i, 0))
        }
        assert_eq!(c.slots.len(), MAX_SLOTS);
    }
    #[test]
    fn old_read_releases_lane_but_never_overwrites_new_source() {
        let mut monitor = Monitor::default();
        let old = monitor.ticket();
        monitor.loading_page = Some(old);
        monitor.busy.insert((old, id(4)));
        monitor.reset();
        let fresh = monitor.ticket();
        monitor.busy.insert((fresh, id(4)));
        monitor
            .tx
            .send(Reply::Page(old, Err("old page".into())))
            .unwrap();
        monitor
            .tx
            .send(Reply::Frame(fresh, id(4), Err("new".into())))
            .unwrap();
        monitor
            .tx
            .send(Reply::Frame(old, id(4), Err("old".into())))
            .unwrap();
        monitor.collect(&Context::default());
        assert_eq!(
            monitor.cache.read(id(4)).unwrap().err().as_deref(),
            Some("new")
        );
        assert!(monitor.loading_page.is_none() && monitor.busy.is_empty());
        assert!(monitor.error.is_none());
        monitor.reset();
        assert!(monitor.cache.read(id(4)).is_none());
    }
    #[test]
    fn thumbnails_are_bounded_preserve_aspect_and_sample_pixel_centers() {
        use eframe::egui::Color32;
        let mut original = ColorImage::new([440, 200], Color32::BLACK);
        original[(1, 1)] = Color32::WHITE;
        original[(439, 199)] = Color32::GOLD;
        let t = thumbnail(original);
        assert_eq!(t.size, [220, 100]);
        assert_eq!(t[(0, 0)], Color32::WHITE);
        assert_eq!(t[(219, 99)], Color32::GOLD);
        assert_eq!(
            thumbnail(ColorImage::new([1, 1024], Color32::WHITE)).size,
            [1, 126]
        );
    }
    #[test]
    fn replay_lane_is_serial_even_during_a_job_switch() {
        let ctx = Context::default();
        let mut m = Monitor::default();
        let c = Client::new(1, "").unwrap();
        let previous = Key::Replay(Target::Frame(12));
        m.busy.insert((m.ticket(), previous));
        m.reset();
        m.source = Some(Source {
            job: "x".into(),
            still: false,
            frames_sha256: None,
            file_sha256: None,
        });
        assert!(m.picture(Key::Replay(Target::Time(99)), &c, &ctx).is_none());
        assert_eq!(m.busy.len(), 1);
    }
    #[test]
    fn a_layer_frame_and_source_timestamp_can_never_alias() {
        let mut m = Monitor::default();
        m.cache.insert(entry(12, 0));
        assert!(m.cache.read(Key::Evidence(12, Layer::Mask)).is_none());
        assert!(m.cache.read(Key::Replay(Target::Frame(12))).is_none());
        assert!(m.cache.read(Key::Replay(Target::Time(12))).is_none());
        assert!(m.cache.read(id(12)).is_some());
        m.retry(id(12));
        assert!(m.cache.read(id(12)).is_none());
    }
}
