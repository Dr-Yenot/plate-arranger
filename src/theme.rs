use eframe::egui::{self, Color32};

pub struct Theme {
    pub name: &'static str,
    pub dark: bool,
    pub bg: [u8; 3],
    pub panel: [u8; 3],
    pub widget: [u8; 3],
    pub text: [u8; 3],
    pub accent: [u8; 3],
    pub accent2: [u8; 3],
    pub plate: [u8; 3],
    pub grid: [u8; 3],
    pub model: [u8; 3],
    pub selected: [u8; 3],
}

const fn mix1(a: u8, b: u8, k: f32) -> u8 { (a as f32 * (1.0 - k) + b as f32 * k) as u8 }
const fn mix(a: [u8; 3], b: [u8; 3], k: f32) -> [u8; 3] { [mix1(a[0], b[0], k), mix1(a[1], b[1], k), mix1(a[2], b[2], k)] }

/// Everything follows from a surface, a text colour and two accents. `second`: highlight selected models in the second accent.
const fn theme(name: &'static str, dark: bool, surface: [u8; 3], text: [u8; 3], accent: [u8; 3], accent2: [u8; 3], second: bool) -> Theme {
    // Single-accent themes keep a neutral plate.
    let tint = if accent[0] == accent2[0] && accent[1] == accent2[1] && accent[2] == accent2[2] { mix(surface, text, 0.5) } else { accent2 };
    let bg = if dark { mix(surface, text, 0.07) } else { mix(surface, text, 0.10) };
    let plate = if dark { mix(mix(surface, text, 0.17), tint, 0.05) } else { mix(mix(surface, text, 0.24), tint, 0.06) };
    Theme {
        name, dark, bg, panel: surface, text, accent, accent2, plate,
        widget: if dark { mix(surface, text, 0.13) } else { mix(surface, text, 0.09) },
        grid: if dark { mix(mix(surface, text, 0.32), tint, 0.15) } else { mix(mix(surface, text, 0.40), tint, 0.10) },
        model: if dark { mix(mix(surface, text, 0.68), tint, 0.12) } else { mix(mix(surface, text, 0.50), tint, 0.12) },
        selected: if second { accent2 } else { accent },
    }
}

pub static THEMES: [Theme; 17] = [
    theme("Light", false, [255, 255, 255], [21, 23, 26], [255, 209, 0], [255, 209, 0], false),
    theme("Dark", true, [30, 33, 37], [243, 243, 241], [255, 209, 0], [255, 209, 0], false),
    theme("Leonida", false, [178, 214, 199], [15, 36, 36], [4, 176, 204], [47, 117, 88], false),
    theme("Neon", true, [11, 28, 71], [238, 244, 255], [255, 79, 176], [31, 200, 255], false),
    theme("Vice", false, [255, 214, 234], [45, 18, 48], [255, 111, 187], [63, 220, 164], true),
    theme("Vice Dusk", true, [71, 36, 80], [255, 242, 250], [255, 119, 200], [61, 240, 176], true),
    theme("Sunset", true, [58, 26, 43], [255, 241, 232], [255, 154, 61], [255, 111, 163], false),
    theme("Ocean", true, [12, 49, 72], [236, 248, 255], [46, 230, 214], [124, 196, 255], false),
    theme("Jungle", true, [22, 51, 27], [245, 248, 230], [255, 210, 31], [134, 224, 76], false),
    theme("Fern Light", false, [255, 255, 255], [16, 38, 26], [21, 122, 65], [143, 224, 176], false),
    theme("Fern Dark", true, [25, 32, 28], [238, 246, 241], [53, 194, 111], [165, 232, 191], false),
    theme("Matcha", false, [198, 223, 156], [30, 44, 21], [127, 184, 62], [51, 86, 31], false),
    theme("Honey", false, [255, 223, 142], [51, 33, 10], [247, 168, 0], [106, 61, 0], false),
    theme("Neapolitan", false, [251, 221, 226], [58, 33, 24], [242, 139, 164], [90, 52, 36], false),
    theme("Espresso", true, [47, 31, 22], [251, 241, 228], [224, 173, 120], [245, 227, 203], false),
    theme("Paper", false, [252, 246, 232], [42, 34, 24], [255, 209, 0], [255, 209, 0], false),
    theme("Lilac", false, [241, 235, 250], [52, 36, 78], [126, 87, 194], [236, 104, 190], true),
];

/// A theme's card: surface, icon and accent bar.
pub fn swatch(p: &egui::Painter, r: egui::Rect, k: usize) {
    use egui::{CornerRadius, Rect, Stroke, StrokeKind};
    let t = &THEMES[k];
    let bar = r.bottom() - r.height() * 0.17;
    p.rect_filled(r, 5, c(t.panel));
    let (l, m) = (Rect::from_min_max(egui::pos2(r.left(), bar), egui::pos2(r.center().x, r.bottom())), Rect::from_min_max(egui::pos2(r.center().x, bar), r.max));
    p.rect_filled(l, CornerRadius { sw: 5, ..CornerRadius::ZERO }, c(t.accent));
    p.rect_filled(m, CornerRadius { se: 5, ..CornerRadius::ZERO }, c(t.accent2));
    p.rect_stroke(r, 5, Stroke::new(1.0, c(mix(t.panel, t.text, 0.3))), StrokeKind::Inside);
    let size = (bar - r.top()) / 25.0;
    icon(p, k, egui::pos2(r.center().x, (r.top() + bar) * 0.5), size, Stroke::new((size * 2.0).max(1.2), c(t.text)));
}

/// Line drawings on a grid of about -10..10.
fn icon(p: &egui::Painter, k: usize, at: egui::Pos2, size: f32, s: egui::Stroke) {
    use std::f32::consts::PI;
    type P = (f32, f32);
    let map = |v: &[P]| v.iter().map(|&(x, y)| at + egui::vec2(x, y) * size).collect::<Vec<_>>();
    let line = |v: &[P]| { p.add(egui::Shape::line(map(v), s)); };
    let shape = |v: &[P]| { p.add(egui::Shape::closed_line(map(v), s)); };
    // Angles in turns of PI, clockwise from the right.
    let arc = |c: P, r: f32, a: f32, b: f32| (0..=16).map(|i| { let t = (a + (b - a) * i as f32 / 16.0) * PI; (c.0 + r * t.cos(), c.1 + r * t.sin()) }).collect::<Vec<P>>();
    let leaf = |a: P, b: P, w: f32| {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let l = dx.hypot(dy);
        let side = |i: i32, f: f32| { let t = i as f32 / 10.0; let o = f * w * (t * PI).sin(); (a.0 + dx * t - dy / l * o, a.1 + dy * t + dx / l * o) };
        shape(&(0..=10).map(|i| side(i, 1.0)).chain((1..10).rev().map(|i| side(i, -1.0))).collect::<Vec<P>>());
    };
    let steam = |x: f32, y: f32| line(&[(x + 0.6, y), (x - 0.5, y + 1.4), (x + 0.5, y + 2.8), (x - 0.4, y + 4.2)]);
    match THEMES[k].name {
        "Light" => {
            shape(&arc((0.0, 0.0), 4.0, 0.0, 1.88));
            for i in 0..8 { let a = i as f32 * PI / 4.0; line(&[(6.8 * a.cos(), 6.8 * a.sin()), (9.5 * a.cos(), 9.5 * a.sin())]); }
        }
        "Dark" => {
            let mut v = arc((0.0, 0.0), 8.0, 0.063, 1.475);
            v.extend(arc((4.5, -4.0), 6.5, 1.21, 0.33));
            shape(&v);
        }
        "Leonida" => {
            line(&[(0.0, -3.0), (0.6, 2.0), (-0.8, 8.0)]);
            line(&[(-4.5, 8.6), (4.0, 8.6)]);
            for f in [-1.0, 1.0] {
                line(&[(0.0, -3.0), (3.0 * f, -5.2), (6.0 * f, -4.6), (8.5 * f, -1.5)]);
                line(&[(0.0, -3.0), (3.0 * f, -2.4), (5.0 * f, 1.8)]);
                line(&[(0.0, -3.0), (1.6 * f, -7.0), (5.0 * f, -8.6)]);
            }
        }
        "Neon" => shape(&[(2.0, -9.0), (-6.5, 1.8), (-0.8, 1.8), (-2.0, 9.0), (6.5, -1.8), (0.8, -1.8)]),
        "Vice" => {
            line(&[(-9.5, -4.0), (9.5, -4.0)]);
            for f in [-1.0, 1.0] { line(&[(9.0 * f, -4.0), (8.8 * f, 0.5), (7.0 * f, 3.6), (4.0 * f, 3.6), (1.8 * f, 1.2), (1.0 * f, -4.0)]); }
        }
        "Vice Dusk" => {
            shape(&[(-8.0, -6.5), (8.0, -6.5), (0.0, 1.8)]);
            line(&[(0.0, 1.8), (0.0, 8.5)]);
            line(&[(-4.5, 8.5), (4.5, 8.5)]);
            line(&[(3.0, -3.0), (8.0, -9.5)]);
        }
        "Sunset" => {
            line(&[(-9.5, 3.5), (9.5, 3.5)]);
            line(&[(-6.0, 7.5), (6.0, 7.5)]);
            line(&arc((0.0, 3.5), 4.6, 1.0, 2.0));
            for a in [1.25f32, 1.5, 1.75] { let (x, y) = ((a * PI).cos(), (a * PI).sin()); line(&[(7.5 * x, 3.5 + 7.5 * y), (10.5 * x, 3.5 + 10.5 * y)]); }
        }
        "Ocean" => for y in [-3.6, 3.6] { line(&(0..=24).map(|i| { let x = i as f32 / 24.0; (-9.5 + 19.0 * x, y - 2.0 * (x * PI * 4.0).sin()) }).collect::<Vec<P>>()); },
        "Jungle" => {
            leaf((-7.5, 8.0), (8.0, -8.0), 6.0);
            line(&[(-7.5, 8.0), (4.0, -4.0)]);
            line(&[(-2.6, -2.0), (-2.2, 2.6), (2.6, 3.0)]);
        }
        "Fern Light" => {
            line(&[(0.0, 9.0), (0.0, 0.5)]);
            leaf((0.0, 0.5), (-8.5, -6.0), 3.0);
            leaf((0.0, -0.5), (8.5, -7.5), 3.0);
        }
        "Fern Dark" => {
            line(&[(0.0, 9.5), (0.0, -9.0)]);
            for f in [-1.0, 1.0] { for (y, l) in [(-3.5, 4.0), (0.5, 6.2), (4.8, 7.5)] { line(&[(0.0, y), (l * f, y - l * 0.75)]); } }
        }
        "Matcha" => {
            line(&[(-9.5, -2.0), (9.5, -2.0)]);
            line(&[(-8.5, -2.0), (-7.2, 2.6), (-3.5, 6.0), (3.5, 6.0), (7.2, 2.6), (8.5, -2.0)]);
            line(&[(-3.2, 8.8), (3.2, 8.8)]);
            steam(-2.2, -9.5); steam(2.2, -9.5);
        }
        "Honey" => for (x, y) in [(0.0, -4.4), (-3.8, 2.2), (3.8, 2.2)] {
            shape(&(0..6).map(|i| { let a = (i as f32 / 3.0 + 0.5) * PI; (x + 4.4 * a.cos(), y + 4.4 * a.sin()) }).collect::<Vec<P>>());
        },
        "Neapolitan" => {
            shape(&[(-5.6, -1.0), (5.6, -1.0), (0.0, 9.5)]);
            line(&arc((0.0, -1.6), 5.8, 0.96, 2.04));
            line(&[(-2.2, -1.0), (2.4, 5.0)]);
            line(&[(2.2, -1.0), (-2.4, 5.0)]);
        }
        "Espresso" => {
            shape(&[(-8.0, -3.0), (5.0, -3.0), (5.0, 2.0), (2.6, 5.2), (-5.6, 5.2), (-8.0, 2.0)]);
            line(&[(5.0, -2.0), (8.0, -2.0), (9.4, 0.2), (8.0, 2.4), (5.0, 2.4)]);
            line(&[(-8.0, 9.0), (5.0, 9.0)]);
            steam(-3.4, -9.5); steam(0.6, -9.5);
        }
        "Paper" => {
            shape(&[(-8.5, -6.2), (-3.0, -8.4), (3.0, -6.2), (8.5, -8.4), (8.5, 6.2), (3.0, 8.4), (-3.0, 6.2), (-8.5, 8.4)]);
            line(&[(-3.0, -8.4), (-3.0, 6.2)]);
            line(&[(3.0, -6.2), (3.0, 8.4)]);
        }
        _ => for i in 0..5 {
            let a = (i as f32 * 0.4 - 0.5) * PI;
            shape(&arc((5.0 * a.cos(), 5.0 * a.sin()), 3.4, 0.0, 1.88));
        },
    }
}

pub fn c(v: [u8; 3]) -> Color32 { Color32::from_rgb(v[0], v[1], v[2]) }
pub fn f(v: [u8; 3]) -> [f32; 3] { [v[0] as f32 / 255.0, v[1] as f32 / 255.0, v[2] as f32 / 255.0] }

impl Theme {
    pub fn apply(&self, ctx: &egui::Context) {
        ctx.set_theme(if self.dark { egui::Theme::Dark } else { egui::Theme::Light });
        let mut v = if self.dark { egui::Visuals::dark() } else { egui::Visuals::light() };
        v.panel_fill = c(self.panel);
        v.window_fill = c(self.panel);
        v.extreme_bg_color = c(self.bg);
        v.override_text_color = Some(c(self.text));
        v.selection.bg_fill = c(self.accent).gamma_multiply(0.55);
        v.selection.stroke.color = c(self.text);
        for w in [&mut v.widgets.inactive, &mut v.widgets.open] {
            w.bg_fill = c(self.widget);
            w.weak_bg_fill = c(self.widget);
        }
        v.widgets.hovered.bg_stroke.color = c(self.accent);
        v.widgets.active.bg_stroke.color = c(self.accent);
        ctx.set_visuals(v);
        ctx.all_styles_mut(|s| {
            for (k, size) in [(egui::TextStyle::Body, 14.5), (egui::TextStyle::Button, 14.5)] { s.text_styles.insert(k, egui::FontId::proportional(size)); }
            s.spacing.button_padding = egui::vec2(9.0, 4.0);
            s.spacing.interact_size.y = 25.0;
        });
    }
}
