//! The client holds a user-selected source path. The service owns all analysis evidence.
use std::path::PathBuf;

#[derive(Default)]
pub struct Source {
    pub input: String,
    pub title: String,
    pub warning: Option<String>,
}

impl Source {
    pub fn choose(&mut self, path: PathBuf) {
        self.warning = None;
        let Some(value) = path.to_str() else {
            self.warning = Some("文件名无法显示，请改用 Unicode 路径。".into());
            return;
        };
        if !accepted(value) {
            self.warning = Some("请选择 MP4、MOV、WebM、MKV、AVI 录像或 JPEG、PNG 图片。".into());
            return;
        }
        self.input = value.to_string();
        self.title = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into();
    }
}

pub fn accepted(name: &str) -> bool {
    let name = name.trim();
    if name.starts_with(r"\\")
        || name.starts_with("//")
        || name.contains("://")
        || name.contains(['\r', '\n', '\0'])
    {
        return false;
    }
    std::path::Path::new(name)
        .extension()
        .and_then(|v| v.to_str())
        .is_some_and(|e| {
            matches!(
                e.to_ascii_lowercase().as_str(),
                "webm" | "mov" | "avi" | "mkv" | "mp4" | "jpg" | "jpeg" | "png"
            )
        })
}

#[cfg(windows)]
pub fn browse() -> Result<Option<PathBuf>, String> {
    use std::{ffi::OsString, os::windows::ffi::OsStringExt};
    use windows_sys::Win32::UI::Controls::Dialogs::{
        CommDlgExtendedError, GetOpenFileNameW, OFN_EXPLORER, OFN_FILEMUSTEXIST, OFN_NOCHANGEDIR,
        OFN_PATHMUSTEXIST, OPENFILENAMEW,
    };
    let mut buf = vec![0u16; 32768];
    let filter:Vec<u16>="比赛录像与图片\0*.mp4;*.mov;*.avi;*.webm;*.mkv;*.png;*.jpg;*.jpeg\0比赛录像\0*.mp4;*.mov;*.avi;*.webm;*.mkv\0单帧诊断\0*.png;*.jpg;*.jpeg\0\0".encode_utf16().collect();
    let mut options = OPENFILENAMEW {
        lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
        lpstrFile: buf.as_mut_ptr(),
        nMaxFile: buf.len() as u32,
        lpstrFilter: filter.as_ptr(),
        nFilterIndex: 1,
        Flags: OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR,
        ..Default::default()
    };
    // SAFETY: buffers and the structure stay valid for the synchronous dialog call.
    if unsafe { GetOpenFileNameW(&mut options) } == 0 {
        // SAFETY: queried immediately on the dialog thread, no arguments or retained pointers.
        return if unsafe { CommDlgExtendedError() } == 0 {
            Ok(None)
        } else {
            Err("系统对话框无法打开。请拖入录像。".into())
        };
    }
    let end = buf.iter().position(|v| *v == 0).ok_or("本地路径过长")?;
    Ok(Some(PathBuf::from(OsString::from_wide(&buf[..end]))))
}

#[cfg(not(windows))]
pub fn browse() -> Result<Option<PathBuf>, String> {
    Err("请拖放本地录像或填写完整文件路径。".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_only() {
        for f in ["球场 01.WEBM", "D:/footage/比赛.Mp4", "画面.png"] {
            assert!(accepted(f))
        }
        for f in [
            "http://localhost/v.mp4",
            r"\\remote\foo.MP4",
            "abc.m3u8",
            "a.jpg.exe",
            "a.mp4\nb.png",
        ] {
            assert!(!accepted(f))
        }
    }
    #[test]
    fn failed_drop_keeps_last_choice() {
        let mut s = Source::default();
        s.choose(PathBuf::from("比赛 1.webm"));
        s.choose(PathBuf::from("bad.sh"));
        assert_eq!(s.title, "比赛 1");
        assert!(s.warning.is_some());
    }
}
