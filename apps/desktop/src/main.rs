#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod api;
mod desktop;
mod source;
mod style;

use eframe::egui;

fn main() -> eframe::Result {
    if std::env::args().nth(1).as_deref() == Some("--verify-demo") {
        if let Err(e) = desktop::verify_sample() {
            eprintln!("{e}");
            std::process::exit(1);
        }
        return Ok(());
    }
    let port = match std::env::var("PITCHSIDE_API_PORT") {
        Ok(value) => value
            .parse::<u16>()
            .ok()
            .filter(|p| *p > 0)
            .unwrap_or_else(|| {
                eprintln!("PITCHSIDE_API_PORT 必须是 1 至 65535 之间的整数");
                std::process::exit(2);
            }),
        Err(_) => 8000,
    };
    if std::env::args().nth(1).as_deref() == Some("--probe") {
        match api::probe(port) {
            Ok(health) => println!("API {} / Core {}", health.version, health.core_version),
            Err(error) => {
                eprintln!("{error}");
                std::process::exit(1);
            }
        }
        return Ok(());
    }
    #[cfg(debug_assertions)]
    if std::env::args().nth(1).as_deref() == Some("--inspect-ui") {
        return desktop::capture::run(port);
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1520., 920.])
            .with_min_inner_size([860., 570.]),
        ..Default::default()
    };
    eframe::run_native(
        "SIDELINE   ·   场边视界    /    足球广告核验工作台",
        options,
        Box::new(move |cc| {
            style::configure(&cc.egui_ctx);
            Ok(Box::new(desktop::Desktop::new(port, &cc.egui_ctx)))
        }),
    )
}
