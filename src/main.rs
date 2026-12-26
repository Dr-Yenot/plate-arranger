#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]
mod app;
mod cube;
mod layout;
mod model;
mod render;
#[cfg(test)]
mod tests;
mod theme;

use std::path::PathBuf;

fn main() -> eframe::Result {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let open = args.first().map(PathBuf::from);
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1400.0, 900.0])
            .with_title("Plate Arranger")
            .with_icon(eframe::egui::IconData { rgba: include_bytes!("../assets/icon.rgba").to_vec(), width: 128, height: 128 })
            .with_drag_and_drop(true),
        depth_buffer: 32,
        multisampling: 4,
        ..Default::default()
    };
    eframe::run_native("Plate Arranger", options, Box::new(move |cc| Ok(Box::new(app::App::new(cc, open)))))
}
