//! The view cube and the toolbar's line icons.
use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke, Vec2};
use glam::Vec3;

/// name, outward normal, direction the label reads, label's up
const FACES: [(&str, Vec3, Vec3, Vec3); 6] = [
    ("Front", Vec3::NEG_Y, Vec3::X, Vec3::Z),
    ("Back", Vec3::Y, Vec3::NEG_X, Vec3::Z),
    ("Left", Vec3::NEG_X, Vec3::NEG_Y, Vec3::Z),
    ("Right", Vec3::X, Vec3::Y, Vec3::Z),
    ("Top", Vec3::Z, Vec3::X, Vec3::Y),
    ("Bottom", Vec3::NEG_Z, Vec3::X, Vec3::NEG_Y),
];

/// Camera (yaw, pitch) for each entry in the View menu, in the order of `FACES`.
pub fn view_angles(face: usize) -> (f32, f32) {
    use std::f32::consts::{FRAC_PI_2, PI};
    match face {
        0 => (-FRAC_PI_2, 0.0),
        1 => (FRAC_PI_2, 0.0),
        2 => (PI, 0.0),
        3 => (0.0, 0.0),
        4 => (-FRAC_PI_2, 1.57),
        _ => (-FRAC_PI_2, -1.57),
    }
}
pub fn view_names() -> [&'static str; 6] { FACES.map(|f| f.0) }

pub struct Look { pub right: Vec3, pub up: Vec3, pub back: Vec3 }

/// Draws the cube in `rect`. Returns the response and the face that was clicked.
pub fn view_cube(ui: &mut egui::Ui, painter: &egui::Painter, rect: Rect, look: &Look, axis: [Color32; 3], base: Color32, text: Color32, accent: Color32) -> (egui::Response, Option<usize>) {
    let resp = ui.interact(rect, ui.scope_id().with("view cube"), Sense::click_and_drag());
    let half = rect.width() * 0.29;
    let at = |p: Vec3| rect.center() + Vec2::new(p.dot(look.right), -p.dot(look.up)) * half;
    let mouse = ui.input(|i| i.pointer.hover_pos()).filter(|_| resp.hovered());
    let mut under = None;
    for (n, (name, normal, u, v)) in FACES.iter().enumerate() {
        let facing = normal.dot(look.back);
        if facing <= 0.01 { continue; }
        let quad = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(a, b)| at(*normal + *u * a + *v * b));
        let hover = mouse.is_some_and(|m| (0..4).all(|k| {
            let (a, b) = (quad[k], quad[(k + 1) % 4]);
            (b - a).x * (m - a).y - (b - a).y * (m - a).x <= 0.0
        }));
        if hover { under = Some(n); }
        let fill = if hover { accent } else { base.lerp_to_gamma(Color32::BLACK, 0.28 * (1.0 - facing)) };
        painter.add(egui::Shape::convex_polygon(quad.to_vec(), fill, Stroke::new(1.0, text.gamma_multiply(0.35))));

        // Lay the word out flat, then map each corner of each letter onto the face.
        let galley = painter.layout_no_wrap(name.to_string(), egui::FontId::proportional(30.0), text);
        let res = ui.ctx().fonts(|f| f.font_image_resolution());
        let mid = galley.rect.center();
        let k = 1.0 / 62.0;
        for row in &galley.rows {
            let mut mesh = row.row.visuals.mesh.clone();
            for q in &mut mesh.vertices {
                let p = q.pos + row.pos.to_vec2() - mid;
                q.pos = at(*normal + *u * p.x * k - *v * p.y * k);
                q.uv = Pos2::new(q.uv.x / res[0] as f32, q.uv.y / res[1] as f32);
                q.color = text;
            }
            painter.add(egui::Shape::mesh(mesh));
        }
    }
    // Axes along the edges that meet at the front left corner.
    let corner = Vec3::new(-1.0, -1.0, -1.0) * 1.04;
    for (k, dir) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
        // Hidden when both faces touching that edge look away.
        let shown = (0..3).any(|j| j != k && look.back[j] < -0.01);
        let col = if shown { axis[k] } else { axis[k].gamma_multiply(0.3) };
        let end = corner + dir * 2.35;
        painter.line_segment([at(corner), at(end)], Stroke::new(2.0, col));
        painter.text(at(corner + dir * 2.68), egui::Align2::CENTER_CENTER, ["X", "Y", "Z"][k], egui::FontId::proportional(12.0), axis[k]);
    }
    let face = under.filter(|_| resp.clicked());
    (resp, face)
}

#[derive(Clone, Copy)]
pub enum Icon { Undo, Redo, Move, Rotate, Scale, Face, Merge, Split, Snap, Grid, Arrange, Plate }

/// A toolbar button: line drawing above its label, so it doesn't depend on any icon font.
pub fn icon_button(ui: &mut egui::Ui, icon: Icon, label: &str, tip: &str, labels: bool, enabled: bool, selected: bool) -> egui::Response {
    ui.add_enabled_ui(enabled, |ui| {
        // "&" marks the hotkey letter, which gets underlined.
        let key = label.find('&');
        let text = ui.painter().layout_no_wrap(label.replace('&', ""), egui::FontId::proportional(13.0), Color32::PLACEHOLDER);
        let size = if labels { Vec2::new((text.size().x + 16.0).max(58.0), 54.0) } else { Vec2::splat(42.0) };
        let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
        let v = ui.style().interact_selectable(&resp, selected);
        if selected || resp.hovered() {
            ui.painter().rect(rect, 6.0, v.weak_bg_fill, v.bg_stroke, egui::StrokeKind::Inside);
        }
        let y = if labels { rect.top() + 19.0 } else { rect.center().y };
        draw_icon(ui.painter(), icon, Pos2::new(rect.center().x, y), Stroke::new(1.8, v.fg_stroke.color));
        if labels {
            let at = Pos2::new(rect.center().x - text.size().x * 0.5, rect.bottom() - 5.0 - text.size().y);
            if let Some(i) = key {
                let x = |i: usize| at.x + text.pos_from_cursor(egui::text::CCursor::new(i)).left();
                ui.painter().hline(x(i) + 0.5..=x(i + 1) - 0.5, at.y + text.size().y - 1.0, Stroke::new(1.3, v.fg_stroke.color));
            }
            ui.painter().galley(at, text, v.fg_stroke.color);
        }
        resp.on_hover_text(tip)
    }).inner
}

fn draw_icon(p: &egui::Painter, icon: Icon, c: Pos2, s: Stroke) {
    let at = |x: f32, y: f32| c + Vec2::new(x, y) * 1.45;
    let line = |pts: &[(f32, f32)]| { p.add(egui::Shape::line(pts.iter().map(|&(x, y)| at(x, y)).collect(), s)); };
    let square = |x: f32, y: f32, r: f32| line(&[(x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y + r), (x - r, y - r)]);
    match icon {
        Icon::Undo | Icon::Redo => {
            let f = if matches!(icon, Icon::Undo) { 1.0 } else { -1.0 };
            let mut arc = vec![(-6.0 * f, -2.5)];
            arc.extend((0..=14).map(|i| { let a = -std::f32::consts::FRAC_PI_2 + i as f32 / 14.0 * std::f32::consts::PI; ((2.0 + 4.0 * a.cos()) * f, 1.5 + 4.0 * a.sin()) }));
            arc.push((-3.0 * f, 5.5));
            line(&arc);
            line(&[(-2.5 * f, -6.0), (-6.0 * f, -2.5), (-2.5 * f, 1.0)]);
        }
        Icon::Move => {
            line(&[(-7.0, 0.0), (7.0, 0.0)]);
            line(&[(0.0, -7.0), (0.0, 7.0)]);
            for (dx, dy) in [(1.0f32, 0.0f32), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                line(&[(dx * 5.0 - dy * 2.0, dy * 5.0 + dx * 2.0), (dx * 7.0, dy * 7.0), (dx * 5.0 + dy * 2.0, dy * 5.0 - dx * 2.0)]);
            }
        }
        Icon::Rotate => {
            let arc: Vec<(f32, f32)> = (0..=20).map(|i| { let a = 0.3 + i as f32 / 20.0 * 4.9; (6.0 * a.cos(), 6.0 * a.sin()) }).collect();
            line(&arc);
            let (x, y) = arc[20];
            line(&[(x - 4.0, y - 0.5), (x, y), (x - 0.5, y + 4.0)]);
        }
        Icon::Scale => {
            line(&[(-6.0, 0.0), (0.0, 0.0), (0.0, 6.0), (-6.0, 6.0), (-6.0, 0.0)]);
            line(&[(0.0, 0.0), (6.0, -6.0)]);
            line(&[(1.0, -6.0), (6.0, -6.0), (6.0, -1.0)]);
        }
        Icon::Face => {
            line(&[(-7.0, 6.0), (7.0, 6.0)]);
            line(&[(-5.0, 6.0), (-3.0, -4.0), (3.0, -4.0), (5.0, 6.0)]);
        }
        Icon::Merge => {
            line(&[(-6.0, -6.0), (0.0, 0.0), (7.0, 0.0)]);
            line(&[(-6.0, 6.0), (0.0, 0.0)]);
            line(&[(4.0, -3.0), (7.0, 0.0), (4.0, 3.0)]);
        }
        Icon::Split => {
            line(&[(-7.0, 0.0), (0.0, 0.0), (6.0, -6.0)]);
            line(&[(0.0, 0.0), (6.0, 6.0)]);
            line(&[(2.0, -6.0), (6.0, -6.0), (6.0, -2.0)]);
            line(&[(2.0, 6.0), (6.0, 6.0), (6.0, 2.0)]);
        }
        Icon::Snap => {
            line(&[(-7.0, 7.0), (7.0, 7.0)]);
            line(&[(0.0, -7.0), (0.0, 4.0)]);
            line(&[(-4.0, 0.0), (0.0, 4.0), (4.0, 0.0)]);
        }
        Icon::Grid => {
            for k in [-3.5, 3.5] {
                line(&[(k, -7.0), (k, 7.0)]);
                line(&[(-7.0, k), (7.0, k)]);
            }
            p.circle_filled(at(-3.5, 3.5), 4.0, s.color);
        }
        Icon::Arrange => { for (x, y) in [(-4.0, -4.0), (4.0, -4.0), (-4.0, 4.0), (4.0, 4.0)] { square(x, y, 2.6); } }
        Icon::Plate => {
            square(0.0, 0.0, 6.0);
            line(&[(-3.0, 0.0), (3.0, 0.0)]);
            line(&[(0.0, -3.0), (0.0, 3.0)]);
        }
    }
}
