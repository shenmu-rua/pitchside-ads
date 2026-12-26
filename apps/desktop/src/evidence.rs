//! Image and archive reads are bounded and verified before display or publication.
use crate::{
    client::{Client, Result, bounded, path, receive},
    timeline::Sample,
    wire::Archive,
};
use eframe::egui::ColorImage;
use image::{ImageFormat, ImageReader, Limits};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Cursor, Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

const MAX_IMAGE: u64 = 32 * 1024 * 1024;
const MAX_ARCHIVE: u64 = 8 * 1024 * 1024 * 1024;
const MAX_PIXELS: u64 = 40_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Layer {
    Original,
    Overlay,
    Mask,
}
impl Layer {
    pub fn name(self) -> &'static str {
        match self {
            Self::Original => "原图",
            Self::Overlay => "标注",
            Self::Mask => "掩膜",
        }
    }
    fn slug(self) -> &'static str {
        match self {
            Self::Original => "original",
            Self::Overlay => "overlay",
            Self::Mask => "mask",
        }
    }
    fn digest(self, frame: &Sample) -> Option<&str> {
        match self {
            Self::Original => frame.original_sha256.as_deref(),
            Self::Overlay => frame.overlay_sha256.as_deref(),
            Self::Mask => frame.mask_sha256.as_deref(),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Replay {
    pub kind: String,
    pub archival: bool,
    pub requested_frame_index: Option<u64>,
    pub requested_time_ms: Option<u64>,
    pub frame_index: Option<u64>,
    pub source_ms: Option<u64>,
    pub exact: bool,
    pub method: String,
    pub width: u32,
    pub height: u32,
    pub source_sha256: String,
    pub jpeg_sha256: String,
    pub limitations: Vec<String>,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Target {
    Frame(u64),
    Time(u64),
}

fn validate_digest(digest: &str) -> bool {
    digest.len() == 64 && digest.bytes().all(|b| matches!(b,b'a'..=b'f'|b'0'..=b'9'))
}
fn archive_name(name: &str, revision: u64) -> bool {
    let Some((rev, nonce)) = name.strip_suffix(".zip").and_then(|s| s.split_once('-')) else {
        return false;
    };
    revision > 0
        && rev == format!("r{revision}")
        && nonce.len() == 16
        && nonce.bytes().all(|b| matches!(b,b'a'..=b'f'|b'0'..=b'9'))
}

fn decode(data: &[u8], fmt: ImageFormat, sha: &str, w: u32, h: u32) -> Result<ColorImage> {
    if !validate_digest(sha) || format!("{:x}", Sha256::digest(data)) != sha {
        return Err("图片摘要不符，已阻止显示".into());
    }
    if w == 0 || h == 0 || w > 16384 || h > 16384 || u64::from(w) * u64::from(h) > MAX_PIXELS {
        return Err("登记尺寸超出本机预览上限".into());
    }
    let dims = ImageReader::with_format(Cursor::new(data), fmt)
        .into_dimensions()
        .map_err(|_| "无法读取图片尺寸")?;
    if dims != (w, h) {
        return Err("图片与登记尺寸不一致".into());
    }
    let mut r = ImageReader::with_format(Cursor::new(data), fmt);
    let mut limits = Limits::default();
    limits.max_image_width = Some(w);
    limits.max_image_height = Some(h);
    limits.max_alloc = Some(256 * 1024 * 1024);
    r.limits(limits);
    let mut pixels = r.decode().map_err(|_| "图片无法安全解码")?;
    if w > 2560 || h > 1440 {
        pixels = pixels.thumbnail(2560, 1440);
    }
    let rgb = pixels.into_rgb8();
    Ok(ColorImage::from_rgb(
        [rgb.width() as usize, rgb.height() as usize],
        rgb.as_raw(),
    ))
}

impl Client {
    pub fn evidence(&self, job: &str, frame: &Sample, layer: Layer) -> Result<ColorImage> {
        let sha = layer.digest(frame).ok_or("当前采样没有留存此类证据")?;
        let url = format!(
            "{}/frames/{}/{}",
            path(job)?,
            frame.frame_index,
            layer.slug()
        );
        let res = receive(self.request("GET", &url).call())?;
        let fmt = if layer == Layer::Mask {
            ImageFormat::Png
        } else {
            ImageFormat::Jpeg
        };
        if res.content_type() != fmt.to_mime_type() {
            return Err("证据图片类型不符".into());
        }
        decode(
            &bounded(res, MAX_IMAGE)?,
            fmt,
            sha,
            frame.width,
            frame.height,
        )
    }
    pub fn playback(
        &self,
        job: &str,
        position: Target,
        source_sha: &str,
    ) -> Result<(ColorImage, Replay)> {
        let query = match position {
            Target::Frame(v) => format!("frame_index={v}"),
            Target::Time(v) => format!("time_ms={v}"),
        };
        let r = receive(
            self.request(
                "GET",
                &format!("{}/playback?{query}&max_width=1600", path(job)?),
            )
            .call(),
        )?;
        if r.content_type() != "image/jpeg" {
            return Err("预览图片类型不符".into());
        }
        let meta: Replay =
            serde_json::from_str(r.header("X-Playback-Meta").ok_or("预览缺少来源属性")?)
                .map_err(|_| "回放元数据不完整")?;
        let matched = match position {
            Target::Frame(v) => {
                meta.requested_frame_index == Some(v)
                    && meta.requested_time_ms.is_none()
                    && meta.frame_index == Some(v)
            }
            Target::Time(v) => {
                meta.requested_time_ms == Some(v)
                    && meta.requested_frame_index.is_none()
                    && meta
                        .source_ms
                        .is_some_and(|ms| ms <= v && (!meta.exact || ms == v))
            }
        };
        if !matched
            || meta.archival
            || meta.kind != "source_replay"
            || meta.source_sha256 != source_sha
            || !validate_digest(source_sha)
            || meta.width > 1600
            || meta.height > 1080
            || meta.limitations.is_empty()
        {
            return Err("回放的来源、位置或用途与当前任务不符".into());
        }
        let pic = decode(
            &bounded(r, 1024 * 1024)?,
            ImageFormat::Jpeg,
            &meta.jpeg_sha256,
            meta.width,
            meta.height,
        )?;
        Ok((pic, meta))
    }
    pub fn download(
        &self,
        job: &str,
        archive: &Archive,
        output: &Path,
        progress: impl Fn(u64, u64),
    ) -> Result<u64> {
        if !archive_name(&archive.archive, archive.revision)
            || !validate_digest(&archive.archive_sha256)
        {
            return Err("归档文件名或摘要格式错误".into());
        }
        validate_target(output, "zip")?;
        let route = format!("{}/exports/{}", path(job)?, archive.archive);
        let r = receive(
            self.request("GET", &route)
                .timeout(Duration::from_secs(900))
                .call(),
        )?;
        if r.content_type() != "application/zip" {
            return Err("返回内容不是核验包".into());
        }
        let len = r
            .header("Content-Length")
            .and_then(|v| v.parse::<u64>().ok())
            .ok_or("服务未告知归档长度")?;
        persist(
            r.into_reader(),
            len,
            &archive.archive_sha256,
            output,
            progress,
        )
    }
}
fn validate_target(dest: &Path, suffix: &str) -> Result<()> {
    let value = dest.to_str().ok_or("导出路径无效")?;
    if !dest.is_absolute()
        || value.starts_with("//")
        || value.starts_with(r"\\")
        || value.contains(['\r', '\n', '\0'])
        || !dest
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case(suffix))
    {
        return Err(format!("请指定本机绝对路径，扩展名为 .{suffix}"));
    }
    if fs::symlink_metadata(dest).is_ok() {
        return Err("目标已存在，请为本次导出选择新文件名".into());
    }
    Ok(())
}
struct Part(PathBuf);
impl Drop for Part {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
fn stage(dest: &Path) -> Result<(Part, File)> {
    let parent = dest.parent().ok_or("必须指定导出目录")?;
    let mut nonce = [0; 16];
    getrandom::fill(&mut nonce).map_err(|_| "临时文件名生成失败")?;
    let path = parent.join(format!(
        ".sideline-{:032x}.part",
        u128::from_be_bytes(nonce)
    ));
    let f = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&path)
        .map_err(|_| "不能在指定目录写入临时文件，请检查目录与权限")?;
    Ok((Part(path), f))
}
fn persist(
    mut reader: impl Read,
    expected: u64,
    sha: &str,
    dest: &Path,
    progress: impl Fn(u64, u64),
) -> Result<u64> {
    if expected == 0 || expected > MAX_ARCHIVE || !validate_digest(sha) {
        return Err("核验包长度或摘要无效".into());
    }
    let (part, mut file) = stage(dest)?;
    let mut hash = Sha256::new();
    let mut total = 0;
    let mut chunk = vec![0u8; 128 * 1024];
    loop {
        let n = reader.read(&mut chunk).map_err(|_| "归档下载中断")?;
        if n == 0 {
            break;
        }
        total += n as u64;
        if total > expected {
            return Err("实际文件超过登记长度".into());
        }
        let data = &chunk[..n];
        hash.update(data);
        file.write_all(data)
            .map_err(|_| "写入失败，请检查磁盘空间")?;
        progress(total, expected);
    }
    if total != expected || format!("{:x}", hash.finalize()) != sha {
        return Err("文件不完整或 SHA-256 不符，未交付".into());
    }
    file.sync_all().map_err(|_| "无法确认文件已落盘")?;
    drop(file);
    // Publish without overwriting a destination that appeared during download.
    publish(&part.0, dest)?;
    Ok(total)
}
#[cfg(not(windows))]
fn publish(part: &Path, dest: &Path) -> Result<()> {
    fs::hard_link(part, dest).map_err(|_| "不能安全写入新文件，请检查目标重名和文件系统支持".into())
}
#[cfg(windows)]
fn publish(part: &Path, dest: &Path) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{MOVEFILE_WRITE_THROUGH, MoveFileExW};
    let wide = |p: &Path| {
        p.as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect::<Vec<_>>()
    };
    let (src, to) = (wide(part), wide(dest));
    // SAFETY: both paths are valid NUL-terminated buffers. No replace-existing flag.
    if unsafe { MoveFileExW(src.as_ptr(), to.as_ptr(), MOVEFILE_WRITE_THROUGH) } == 0 {
        Err("不能安全交付新文件，请检查重名和目录权限".into())
    } else {
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_archive_parts() {
        assert!(archive_name("r2-01abcdef23abcdef.zip", 2));
        for path in [
            "r1-01abcdef23abcdef.zip",
            "r2-01abcdef23abcdef.zip?x",
            "../r2-01abcdef23abcdef.zip",
            "r2-01abcdef23abcdeZ.zip",
        ] {
            assert!(!archive_name(path, 2))
        }
        assert!(!validate_digest(&"0".repeat(63)));
        assert!(validate_target(Path::new("x.zip"), "zip").is_err());
    }
    #[test]
    fn no_partial_or_overwritten_file() {
        let root = std::env::temp_dir().join(format!("sideline-proof-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let file = root.join("核验.zip");
        let data = b"proof".as_slice();
        let sha = format!("{:x}", Sha256::digest(data));
        assert!(persist(data, 42, &sha, &file, |_, _| {}).is_err());
        assert!(persist(data, 5, &"f".repeat(64), &file, |_, _| {}).is_err());
        assert!(persist(data, 1, &sha, &file, |_, _| {}).is_err());
        assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
        assert_eq!(persist(data, 5, &sha, &file, |_, _| {}).unwrap(), 5);
        assert!(persist(data, 5, &sha, &file, |_, _| {}).is_err());
        assert_eq!(fs::read(&file).unwrap(), data);
        fs::remove_file(file).unwrap();
        fs::remove_dir(root).unwrap();
    }
    #[test]
    fn checks_image_hash_and_dimensions() {
        let mut data = Cursor::new(Vec::new());
        image::GrayImage::new(3, 5)
            .write_to(&mut data, ImageFormat::Png)
            .unwrap();
        let bytes = data.into_inner();
        let sha = format!("{:x}", Sha256::digest(&bytes));
        let fmt = ImageFormat::Png;
        assert_eq!(decode(&bytes, fmt, &sha, 3, 5).unwrap().size, [3, 5]);
        assert!(decode(&bytes, fmt, &sha, 5, 3).is_err());
        assert!(decode(&bytes, fmt, &"a".repeat(64), 3, 5).is_err());
        assert!(decode(&bytes, fmt, &sha, u32::MAX, u32::MAX).is_err());
        assert!(decode(&bytes, ImageFormat::Jpeg, &sha, 3, 5).is_err());
    }
}
