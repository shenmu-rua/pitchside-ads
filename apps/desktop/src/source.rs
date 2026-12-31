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
            self.warning =
                Some("请选择 MP4、M4V、MOV、WebM、MKV、AVI 录像或 JPEG、PNG 图片。".into());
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
    pitchside_desktop::client::extension(std::path::Path::new(name.trim())).is_ok()
}

#[cfg(windows)]
pub fn browse() -> Result<Option<PathBuf>, String> {
    browse_kind(false)
}
#[cfg(not(windows))]
pub fn browse_kind(_: bool) -> Result<Option<PathBuf>, String> {
    Err("请拖放本机文件".into())
}
#[cfg(windows)]
pub fn browse_kind(gallery: bool) -> Result<Option<PathBuf>, String> {
    use std::{ffi::OsString, os::windows::ffi::OsStringExt};
    use windows_sys::Win32::UI::Controls::Dialogs::{
        CommDlgExtendedError, GetOpenFileNameW, OFN_EXPLORER, OFN_FILEMUSTEXIST, OFN_NOCHANGEDIR,
        OFN_PATHMUSTEXIST, OPENFILENAMEW,
    };
    let mut buf = vec![0u16; 32768];
    let filter:Vec<u16>=if gallery { "品牌图库 ZIP\0*.zip\0\0" } else { "比赛录像与图片\0*.mp4;*.m4v;*.mov;*.avi;*.webm;*.mkv;*.png;*.jpg;*.jpeg\0比赛录像\0*.mp4;*.m4v;*.mov;*.avi;*.webm;*.mkv\0单帧诊断\0*.png;*.jpg;*.jpeg\0\0" }.encode_utf16().collect();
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

#[cfg(windows)]
pub fn save_as(name: &str) -> Result<Option<PathBuf>, String> {
    save_file(
        name,
        "离线核验包\0*.zip\0\0",
        "zip\0",
        "另存核验包 · 请选择新文件名\0",
    )
}

#[cfg(windows)]
pub fn save_draft(document: &str) -> Result<Option<PathBuf>, String> {
    use std::io::Write;
    let Some(path) = save_file(
        "足球广告分析草稿.txt",
        "纯文本报告\0*.txt\0\0",
        "txt\0",
        "另存分析报告 · 请选择新文件名\0",
    )?
    else {
        return Ok(None);
    };
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("txt"))
        || path.to_string_lossy().starts_with(r"\\")
    {
        return Err("请选择本机 .txt 文件。".into());
    }
    let mut file = std::fs::File::create_new(&path)
        .map_err(|_| "无法新建报告，请检查目录并使用未占用的文件名。")?;
    file.write_all(document.as_bytes())
        .and_then(|_| file.sync_all())
        .map_err(|_| "报告写入未完成，请检查磁盘空间。")?;
    Ok(Some(path))
}

#[cfg(not(windows))]
pub fn save_draft(_: &str) -> Result<Option<PathBuf>, String> {
    Err("请复制报告正文并在本机保存。".into())
}

#[cfg(windows)]
fn save_file(name: &str, filter: &str, ext: &str, title: &str) -> Result<Option<PathBuf>, String> {
    use std::{ffi::OsString, os::windows::ffi::OsStringExt};
    use windows_sys::Win32::UI::Controls::Dialogs::{
        CommDlgExtendedError, GetSaveFileNameW, OFN_EXPLORER, OFN_NOCHANGEDIR, OFN_PATHMUSTEXIST,
        OPENFILENAMEW,
    };
    let mut buf = vec![0u16; 32768];
    if name.len() > 96 || name.contains(['\\', '/', ':', '\0']) {
        return Err("归档名称无效".into());
    }
    let original: Vec<u16> = name.encode_utf16().collect();
    buf[..original.len()].copy_from_slice(&original);
    let filter: Vec<u16> = filter.encode_utf16().collect();
    let ext: Vec<u16> = ext.encode_utf16().collect();
    let title: Vec<u16> = title.encode_utf16().collect();
    let mut options = OPENFILENAMEW {
        lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
        lpstrFile: buf.as_mut_ptr(),
        nMaxFile: buf.len() as u32,
        lpstrFilter: filter.as_ptr(),
        nFilterIndex: 1,
        lpstrTitle: title.as_ptr(),
        lpstrDefExt: ext.as_ptr(),
        Flags: OFN_EXPLORER | OFN_NOCHANGEDIR | OFN_PATHMUSTEXIST,
        ..Default::default()
    };
    // SAFETY: all strings remain allocated until the modal dialog returns.
    if unsafe { GetSaveFileNameW(&mut options) } == 0 {
        // SAFETY: same thread, immediately after the failed dialog.
        return if unsafe { CommDlgExtendedError() } == 0 {
            Ok(None)
        } else {
            Err("无法打开另存为对话框。请填写文件路径。".into())
        };
    }
    let end = buf.iter().position(|v| *v == 0).ok_or("输出路径过长")?;
    Ok(Some(PathBuf::from(OsString::from_wide(&buf[..end]))))
}

#[cfg(not(windows))]
pub fn save_as(_: &str) -> Result<Option<PathBuf>, String> {
    Err("请填写新 ZIP 文件的绝对路径。".into())
}

#[cfg(windows)]
pub fn save_table(document: &str) -> Result<Option<PathBuf>, String> {
    use std::io::Write;
    let Some(path) = save_file(
        "品牌媒体价值.csv",
        "CSV 表格\0*.csv\0\0",
        "csv\0",
        "导出品牌价值\0",
    )?
    else {
        return Ok(None);
    };
    if !path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("csv"))
        || path.to_string_lossy().starts_with(r"\\")
    {
        return Err("请选择本机 CSV 文件".into());
    }
    let mut f = std::fs::File::create_new(&path).map_err(|_| "请使用未占用的文件名")?;
    f.write_all(document.as_bytes())
        .and_then(|_| f.sync_all())
        .map_err(|_| "表格写入未完成")?;
    Ok(Some(path))
}
#[cfg(not(windows))]
pub fn save_table(_: &str) -> Result<Option<PathBuf>, String> {
    Err("请使用 Windows 桌面端导出 CSV".into())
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
