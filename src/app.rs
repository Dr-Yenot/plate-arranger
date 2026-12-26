use crate::cube::{self, icon_button, Icon};
use crate::layout;
use crate::model::{self, Obj, Project};
use crate::render::{Frame, Gpu, ObjU, Scene, Vert};
use crate::theme::{c, f, swatch, Theme, THEMES};
use eframe::egui::{self, Color32, Key, Modifiers, PointerButton, Pos2, Rect, Sense, Stroke, Vec2};
use eframe::egui_wgpu;
use glam::{DMat3, DMat4, DQuat, DVec3, EulerRot, Mat3, Mat4, Vec3, Vec4};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};

#[derive(Clone, Copy, PartialEq)]
enum Tool { Move, Rotate, Scale, Face, Arrange }
#[derive(Clone, Copy, PartialEq)]
enum Scope { Selected, Plate, All }
#[derive(Clone, Copy, PartialEq)]
enum Handle { Axis(usize), Uniform }

enum Drag {
    None,
    Orbit(Vec3),
    Look,
    Pan,
    Box(Pos2),
    Gizmo { h: Handle, pivot: DVec3, axis: DVec3, start_hit: DVec3, start_mouse: Pos2, before: Vec<(usize, DMat4)> },
    Slide { z: f64, start_hit: DVec3, from: DVec3, before: Vec<(usize, DMat4)> },
}

enum Msg { Loaded(Result<Box<Project>, String>, PathBuf), Saved(Result<PathBuf, String>, u64), Imported(Vec<Result<model::Imported, String>>), Touching(HashSet<usize>, u64), Autosaved }

/// Everything undo restores.
struct State { objects: Vec<Obj>, plates: Vec<String>, plate_src: Vec<Option<usize>>, selected: Vec<bool> }

/// Flat areas of an object's convex hull (object space) for "lay on face".
struct Faces { object: u64, faces: Vec<(Vec3, Vec<[Vec3; 3]>)> }

enum Renaming { Plate(usize), Object(usize) }

struct Camera { target: Vec3, yaw: f32, pitch: f32, dist: f32 }
impl Camera {
    fn eye(&self) -> Vec3 {
        self.target + self.dist * Vec3::new(self.pitch.cos() * self.yaw.cos(), self.pitch.cos() * self.yaw.sin(), self.pitch.sin())
    }
    fn basis(&self) -> Mat3 {
        let back = (self.eye() - self.target).normalize();
        let right = Vec3::new(-self.yaw.sin(), self.yaw.cos(), 0.0);
        Mat3::from_cols(right, back.cross(right), back)
    }
    /// Swing the whole camera around `pivot`, so the view doesn't jump.
    fn turn(&mut self, pivot: Vec3, yaw: f32, pitch: f32) {
        let before = self.basis();
        self.yaw = yaw;
        self.pitch = pitch.clamp(-1.57, 1.57);
        self.target = pivot + self.basis() * (before.transpose() * (self.target - pivot));
    }
    fn view_proj(&self, aspect: f32) -> Mat4 {
        glam::camera::rh::proj::directx::perspective(0.7, aspect.max(0.1), self.dist * 0.02, self.dist * 20.0) * glam::camera::rh::view::look_at_mat4(self.eye(), self.target, Vec3::Z)
    }
}

/// Screen <-> world helpers for the current frame.
#[derive(Clone, Copy)]
struct View { vp: Mat4, inv: Mat4, rect: Rect }
impl View {
    fn project(&self, p: DVec3) -> Option<Pos2> {
        let v: Vec4 = self.vp * p.as_vec3().extend(1.0);
        (v.w > 0.0).then(|| Pos2::new(
            self.rect.left() + (v.x / v.w * 0.5 + 0.5) * self.rect.width(),
            self.rect.top() + (0.5 - v.y / v.w * 0.5) * self.rect.height()))
    }
    fn ray(&self, m: Pos2) -> (Vec3, Vec3) {
        let x = (m.x - self.rect.left()) / self.rect.width() * 2.0 - 1.0;
        let y = 1.0 - (m.y - self.rect.top()) / self.rect.height() * 2.0;
        let a = self.inv.project_point3(Vec3::new(x, y, 0.0));
        let b = self.inv.project_point3(Vec3::new(x, y, 1.0));
        (a, (b - a).normalize())
    }
    fn on_plane(&self, m: Pos2, point: DVec3, normal: DVec3) -> Option<DVec3> {
        let (o, d) = self.ray(m);
        let (o, d) = (o.as_dvec3(), d.as_dvec3());
        let den = d.dot(normal);
        if den.abs() < 0.02 { return None; }
        let t = (point - o).dot(normal) / den;
        (t > 0.0).then(|| o + d * t)
    }
    /// Distance along `axis` of the point closest to the mouse ray.
    fn along(&self, m: Pos2, pivot: DVec3, axis: DVec3) -> f64 {
        let (o, d) = self.ray(m);
        let (o, d) = (o.as_dvec3(), d.as_dvec3());
        let w = pivot - o;
        let b = axis.dot(d);
        let den = 1.0 - b * b;
        if den < 1e-4 { return 0.0; }
        (b * d.dot(w) - axis.dot(w)) / den
    }
}

fn ray_box(o: Vec3, d: Vec3, lo: Vec3, hi: Vec3) -> bool {
    let inv = d.recip();
    let (a, b) = ((lo - o) * inv, (hi - o) * inv);
    a.max(b).min_element() >= a.min(b).max_element().max(0.0)
}
fn ray_tri(o: Vec3, d: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    let (e1, e2) = (b - a, c - a);
    let p = d.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-9 { return None; }
    let t = o - a;
    let u = t.dot(p) / det;
    let q = t.cross(e1);
    let v = d.dot(q) / det;
    if u < 0.0 || v < 0.0 || u + v > 1.0 { return None; }
    let dist = e2.dot(q) / det;
    (dist > 0.0).then_some(dist)
}
fn seg_dist(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_sq().max(1e-6)).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

const AXES: [DVec3; 3] = [DVec3::X, DVec3::Y, DVec3::Z];
const AXIS_COLORS: [Color32; 3] = [Color32::from_rgb(230, 60, 60), Color32::from_rgb(60, 200, 80), Color32::from_rgb(70, 130, 240)];

pub struct App {
    toolbar_end: Pos2,
    project: Option<Project>,
    path: PathBuf,
    selected: Vec<bool>,
    tool: Tool,
    theme: usize,
    /// Themes the theme button steps through.
    cycle: [bool; THEMES.len()],
    cam: Camera,
    drag: Drag,
    undo: Vec<State>,
    redo: Vec<State>,
    clipboard: Vec<Obj>,
    /// Snap to grid, and its step in mm.
    snap: bool,
    step: f64,
    /// Where the camera is turning to after a click on the view cube.
    goal: Option<(Vec3, f32, f32)>,
    /// Where the view is gliding to after a double-click on a plate.
    glide: Option<Vec3>,
    cursor: Option<DVec3>,
    /// The opened file, until it is first overwritten (a backup is kept then).
    original: Option<PathBuf>,
    on_disk: bool,
    title: String,
    shortcuts_open: bool,
    about_open: bool,
    /// Counts edits, so saving knows what it covered.
    rev: u64,
    saved_rev: u64,
    panel_width: f32,
    scope: Scope,
    gap: f64,
    same_way: bool,
    copies: usize,
    /// Models that touch another, and the edit they were worked out for.
    touching: HashSet<usize>,
    touch_rev: Option<u64>,
    touch_busy: bool,
    recent: Vec<PathBuf>,
    auto_rev: u64,
    auto_at: std::time::Instant,
    auto_busy: bool,
    /// Held while the app runs, so another window can tell this one hasn't crashed.
    _lock: Option<std::fs::File>,
    /// Original path of a project being recovered.
    recovering: Option<PathBuf>,
    rs: egui_wgpu::RenderState,
    stale: bool,
    editing: bool,
    uniform: bool,
    faces: Option<Faces>,
    renaming: Option<(Renaming, String)>,
    queue: Vec<PathBuf>,
    rx: mpsc::Receiver<Msg>,
    tx: mpsc::Sender<Msg>,
    busy: Option<&'static str>,
    progress: (Arc<AtomicUsize>, Arc<AtomicUsize>),
    status: String,
}

/// Where settings live.
fn data_dir() -> Option<PathBuf> {
    let d = PathBuf::from(std::env::var_os("APPDATA")?).join("PlateArranger");
    std::fs::create_dir_all(&d).ok()?;
    Some(d)
}
fn setting(key: &str) -> Option<String> {
    let text = std::fs::read_to_string(data_dir()?.join("settings.txt")).ok()?;
    text.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix('=').map(str::to_string))
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, open: Option<PathBuf>) -> Self {
        let rs = cc.wgpu_render_state.as_ref().expect("wgpu renderer");
        rs.renderer.write().callback_resources.insert(Gpu::new(rs, 4));
        // Older versions kept only the theme, in its own file.
        let old = || std::env::var_os("APPDATA").and_then(|d| std::fs::read_to_string(PathBuf::from(d).join("PlateArranger.theme")).ok());
        let saved = setting("theme").or_else(old);
        let theme = saved.and_then(|s| THEMES.iter().position(|t| t.name == s.trim())).unwrap_or(1);
        THEMES[theme].apply(&cc.egui_ctx);
        let (tx, rx) = mpsc::channel();
        let mut app = App {
            project: None, path: PathBuf::new(), selected: Vec::new(), tool: Tool::Move, theme,
            cycle: { let on = setting("cycle").unwrap_or_else(|| "Light,Dark".into()); std::array::from_fn(|i| on.split(',').any(|n| n == THEMES[i].name)) },
            cam: Camera { target: Vec3::new(90.0, 90.0, 0.0), yaw: -1.5708, pitch: 0.9, dist: 420.0 },
            toolbar_end: Pos2::ZERO, drag: Drag::None, undo: Vec::new(), redo: Vec::new(), clipboard: Vec::new(), snap: setting("snap").is_some_and(|v| v == "true"), step: setting("step").and_then(|v| v.parse().ok()).unwrap_or(5.0), goal: None, glide: None, cursor: None, original: None, on_disk: false, title: String::new(), shortcuts_open: false, about_open: false, rev: 0, saved_rev: 0, panel_width: 400.0,
            scope: Scope::Selected, gap: setting("gap").and_then(|v| v.parse().ok()).unwrap_or(2.0), same_way: setting("same_way").is_none_or(|v| v == "true"), copies: 10,
            touching: HashSet::new(), touch_rev: None, touch_busy: false, recent: data_dir().and_then(|d| std::fs::read_to_string(d.join("recent.txt")).ok()).map(|t| t.lines().map(PathBuf::from).collect()).unwrap_or_default(),
            auto_rev: 0, auto_at: std::time::Instant::now(), auto_busy: false, _lock: None, recovering: None,
             rs: rs.clone(), stale: false, editing: false, uniform: true, faces: None, renaming: None, queue: Vec::new(), rx, tx, busy: None,
            progress: Default::default(), status: "Open a 3MF, or drop 3MF or STL files onto the window.".into(),
        };
        app.find_crashed(&cc.egui_ctx);
        if let Some(p) = open.filter(|_| app.recovering.is_none()) {
            if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("stl")) { app.queue.extend(std::env::args_os().skip(1).map(PathBuf::from)); }
            else { app.load(p, &cc.egui_ctx); }
        }
        app
    }

    fn load(&mut self, path: PathBuf, ctx: &egui::Context) {
        if self.busy.is_some() { return; }
        self.busy = Some("Loading");
        self.progress.0.store(0, Ordering::Relaxed);
        self.progress.1.store(0, Ordering::Relaxed);
        let (tx, ctx, done, total) = (self.tx.clone(), ctx.clone(), self.progress.0.clone(), self.progress.1.clone());
        std::thread::spawn(move || {
            let r = std::panic::catch_unwind(|| model::load(&path, &done, &total)).unwrap_or_else(|_| Err("could not read this file".into()));
            let _ = tx.send(Msg::Loaded(r.map(Box::new), path));
            ctx.request_repaint();
        });
    }

    fn open_dialog(&mut self, ctx: &egui::Context) {
        if self.has_changes() && !confirm("Open another file and lose unsaved changes?") { return; }
        if let Some(p) = rfd::FileDialog::new().add_filter("3MF project", &["3mf"]).pick_file() { self.load(p, ctx); }
    }

    fn save_as(&mut self, ctx: &egui::Context) {
        if self.busy.is_some() || self.project.is_none() { return; }
        let stem = self.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let name = if self.original.is_some() { format!("{stem} - arranged.3mf") } else { format!("{stem}.3mf") };
        let Some(out) = rfd::FileDialog::new().add_filter("3MF project", &["3mf"]).set_file_name(name).save_file() else { return };
        self.save_to(out, ctx);
    }

    fn save(&mut self, ctx: &egui::Context) {
        if self.on_disk { self.save_to(self.path.clone(), ctx); } else { self.save_as(ctx); }
    }

    fn save_to(&mut self, out: PathBuf, ctx: &egui::Context) {
        let Some(p) = &self.project else { return };
        if self.busy.is_some() { return; }
        // The first overwrite of an opened file keeps the original next to it.
        let backup = (self.original.as_ref() == Some(&out)).then(|| {
            let stem = out.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            out.with_file_name(format!("{stem} - backup.3mf"))
        });
        let job = p.save_job();
        self.busy = Some("Saving");
        let (tx, ctx, rev) = (self.tx.clone(), ctx.clone(), self.rev);
        std::thread::spawn(move || {
            let _ = tx.send(Msg::Saved(job.write(&out, backup.as_deref()).map(|_| out), rev));
            ctx.request_repaint();
        });
    }

    fn remember(&mut self, path: &std::path::Path) {
        self.recent.retain(|p| p != path);
        self.recent.insert(0, path.to_path_buf());
        self.recent.truncate(8);
        self.save_recent();
    }
    fn save_recent(&self) {
        if let Some(d) = data_dir() { let _ = std::fs::write(d.join("recent.txt"), self.recent.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join("\n")); }
    }
    fn open_recent(&mut self, path: PathBuf, ctx: &egui::Context) {
        if !path.exists() {
            self.recent.retain(|p| *p != path);
            self.save_recent();
            self.status = format!("{} is no longer there", path.display());
        } else if !self.has_changes() || confirm("Open another file and lose unsaved changes?") { self.load(path, ctx); }
    }

    fn autosave_file() -> Option<PathBuf> { Some(data_dir()?.join(format!("autosave-{}.3mf", std::process::id()))) }
    fn drop_autosave(&self) {
        if let Some(f) = Self::autosave_file() {
            let _ = std::fs::remove_file(f.with_extension("txt"));
            let _ = std::fs::remove_file(f);
        }
    }

    /// Every five minutes, if something changed.
    fn autosave(&mut self, ctx: &egui::Context) {
        const EVERY: std::time::Duration = std::time::Duration::from_secs(300);
        if !self.has_changes() || self.rev == self.auto_rev { self.auto_at = self.auto_at.max(std::time::Instant::now() - EVERY); return; }
        let wait = EVERY.saturating_sub(self.auto_at.elapsed());
        if !wait.is_zero() { ctx.request_repaint_after(wait); return; }
        if self.auto_busy || self.busy.is_some() || !matches!(self.drag, Drag::None) { return; }
        let (Some(p), Some(file)) = (&self.project, Self::autosave_file()) else { return };
        let (job, tx, ctx, path) = (p.save_job(), self.tx.clone(), ctx.clone(), self.path.display().to_string());
        self.auto_busy = true;
        self.auto_rev = self.rev;
        self.auto_at = std::time::Instant::now();
        std::thread::spawn(move || {
            if job.write(&file, None).is_ok() { let _ = std::fs::write(file.with_extension("txt"), path); }
            let _ = tx.send(Msg::Autosaved);
            ctx.request_repaint();
        });
    }

    /// Offer to recover a project whose window ended without closing normally.
    fn find_crashed(&mut self, ctx: &egui::Context) {
        let Some(dir) = data_dir() else { return };
        for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let f = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            let Some(id) = name.strip_prefix("session-").and_then(|n| n.strip_suffix(".lock")) else { continue };
            let Ok(lock) = std::fs::File::open(&f) else { continue };
            if lock.try_lock().is_err() { continue; }
            drop(lock);
            let _ = std::fs::remove_file(&f);
            let _ = std::fs::remove_file(dir.join(format!("autosave-{id}.3mf.tmp")));
            let auto = dir.join(format!("autosave-{id}.3mf"));
            let note = auto.with_extension("txt");
            let Some(path) = std::fs::read_to_string(&note).ok().filter(|_| auto.exists() && self.recovering.is_none()).map(PathBuf::from) else { continue };
            let title = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            if confirm(&format!("\"{title}\" was not saved before the app closed. Recover it?\n\nNo discards the recovered copy.")) {
                let Some(mine) = Self::autosave_file() else { continue };
                if std::fs::rename(&auto, &mine).is_ok() {
                    let _ = std::fs::rename(&note, mine.with_extension("txt"));
                    self.recovering = Some(path);
                    self.load(mine, ctx);
                }
            } else {
                let _ = std::fs::remove_file(auto);
                let _ = std::fs::remove_file(note);
            }
        }
        self._lock = std::fs::File::create(dir.join(format!("session-{}.lock", std::process::id()))).ok().filter(|f| f.try_lock().is_ok());
    }

    /// Look for models that touch, in the background, whenever something changed.
    fn check_touching(&mut self, ctx: &egui::Context) {
        if self.touch_busy || self.touch_rev == Some(self.rev) || !matches!(self.drag, Drag::None) { return; }
        let Some(p) = &self.project else { return };
        self.touch_busy = true;
        let (objects, tx, ctx, rev) = (p.objects.clone(), self.tx.clone(), ctx.clone(), self.rev);
        std::thread::spawn(move || {
            let set = std::panic::catch_unwind(|| layout::touching(&objects)).unwrap_or_default();
            let _ = tx.send(Msg::Touching(set, rev));
            ctx.request_repaint();
        });
    }

    /// Run a layout change as one undo step; on failure put everything back.
    fn rearrange(&mut self, act: impl FnOnce(&mut Project) -> Result<String, String>) {
        if self.busy.is_some() { return; }
        self.checkpoint();
        let Some(p) = &mut self.project else { return };
        match act(p) {
            Ok(s) => {
                self.selected.resize(p.objects.len(), true);
                self.stale = true;
                self.status = s;
                self.rev += 1;
            }
            Err(e) => {
                if let Some(s) = self.undo.pop() { self.restore(s); }
                self.status = e;
            }
        }
    }

    fn new_project(&mut self) {
        if self.busy.is_some() || (self.has_changes() && !confirm("Start a new project and lose unsaved changes?")) { return; }
        match model::blank() {
            Ok(p) => { self.drop_autosave(); self.set_project(p, PathBuf::from("New project.3mf"), false); self.fit(None); self.status = "New project".into(); }
            Err(e) => self.status = e,
        }
    }

    fn save_settings(&self) {
        if let Some(d) = data_dir() {
            let _ = std::fs::write(d.join("settings.txt"), format!("theme={}\nsnap={}\nstep={}\ngap={}\nsame_way={}\ncycle={}\n", THEMES[self.theme].name, self.snap, self.step, self.gap, self.same_way,
                THEMES.iter().zip(self.cycle).filter(|x| x.1).map(|x| x.0.name).collect::<Vec<_>>().join(",")));
        }
    }

    fn has_changes(&self) -> bool { self.project.is_some() && self.rev != self.saved_rev }

    fn receive(&mut self, ui: &egui::Ui) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                Msg::Touching(set, rev) => { self.touch_busy = false; self.touch_rev = Some(rev); self.touching = set; continue; }
                Msg::Autosaved => { self.auto_busy = false; if !self.has_changes() { self.drop_autosave(); } continue; }
                _ => self.busy = None,
            }
            match msg {
                Msg::Touching(..) | Msg::Autosaved => {}
                Msg::Loaded(Ok(p), path) => {
                    self.status = format!("{} objects loaded", p.objects.len());
                    if let Some(old) = self.recovering.take() {
                        let on_disk = old.exists();
                        self.set_project(*p, old, on_disk);
                        self.rev += 1;
                        self.status = "Recovered. Save to keep it.".into();
                    } else {
                        self.drop_autosave();
                        self.remember(&path);
                        self.set_project(*p, path, true);
                    }
                    self.fit(None);
                }
                Msg::Loaded(Err(e), _) => { self.recovering = None; self.status = format!("Could not open: {e}"); }
                Msg::Saved(Ok(p), rev) => {
                    self.saved_rev = rev;
                    self.status = format!("Saved {}", p.display());
                    if self.original.as_ref() == Some(&p) { self.original = None; }
                    self.remember(&p);
                    self.path = p;
                    self.on_disk = true;
                    if !self.has_changes() { self.drop_autosave(); }
                }
                Msg::Saved(Err(e), _) => self.status = format!("Save failed: {e}"),
                Msg::Imported(list) => self.add_imported(list),
            }
            ui.ctx().request_repaint();
        }
    }

    fn set_project(&mut self, p: Project, path: PathBuf, on_disk: bool) {
        self.selected = vec![false; p.objects.len()];
        self.undo.clear();
        self.redo.clear();
        self.rev += 1;
        self.saved_rev = self.rev;
        self.auto_rev = self.rev;
        self.touching.clear();
        self.original = on_disk.then(|| path.clone());
        self.on_disk = on_disk;
        self.goal = None;
        self.glide = None;
        self.stale = true;
        self.faces = None;
        self.renaming = None;
        self.drag = Drag::None;
        self.project = Some(p);
        self.path = path;
    }

    fn import(&mut self, paths: Vec<PathBuf>, ctx: &egui::Context) {
        if paths.is_empty() || self.busy.is_some() { return; }
        self.busy = Some("Importing");
        let (tx, ctx) = (self.tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            let list = paths.iter().map(|p| std::panic::catch_unwind(|| model::load_stl(p)).unwrap_or_else(|_| Err("could not read STL".into()))).collect();
            let _ = tx.send(Msg::Imported(list));
            ctx.request_repaint();
        });
    }

    fn import_dialog(&mut self, ctx: &egui::Context) {
        if let Some(p) = rfd::FileDialog::new().add_filter("STL model", &["stl", "STL"]).pick_files() { self.import(p, ctx); }
    }

    fn add_imported(&mut self, list: Vec<Result<model::Imported, String>>) {
        if self.project.is_none() {
            match model::blank() {
                Ok(p) => { self.set_project(p, PathBuf::from("New project.3mf"), false); self.fit(None); }
                Err(e) => { self.status = e; return; }
            }
        }
        self.checkpoint();
        let plate = self.current_plate();
        let p = self.project.as_mut().unwrap();
        self.selected.iter_mut().for_each(|s| *s = false);
        let (mut added, mut failed) = (0, None);
        for item in list {
            match item {
                Ok(m) => { p.add_mesh(m, plate); self.selected.push(true); added += 1; }
                Err(e) => failed = Some(e),
            }
        }
        self.stale = true;
        self.status = failed.unwrap_or_else(|| format!("Imported {added} onto plate {}", plate + 1));
    }

    /// Remember the current state before changing it.
    fn checkpoint(&mut self) {
        let Some(s) = self.state() else { return };
        self.undo.push(s);
        self.redo.clear();
        if self.undo.len() > 100 { self.undo.remove(0); }
        self.rev += 1;
    }

    fn state(&self) -> Option<State> {
        self.project.as_ref().map(|p| State { objects: p.objects.clone(), plates: p.plate_names.clone(), plate_src: p.plate_src.clone(), selected: self.selected.clone() })
    }

    fn copy(&mut self, ctx: &egui::Context) {
        let ids = self.selection();
        let Some(p) = self.project.as_ref().filter(|_| !ids.is_empty()) else { return };
        self.clipboard = ids.iter().map(|&i| p.objects[i].clone()).collect();
        ctx.copy_text(self.clipboard.iter().map(|o| o.name.as_str()).collect::<Vec<_>>().join("\n"));
        self.status = format!("Copied {}", count(ids.len()));
    }

    fn paste(&mut self) {
        if self.clipboard.is_empty() || self.project.is_none() || self.busy.is_some() || !matches!(self.drag, Drag::None) { return; }
        self.checkpoint();
        let plate = self.current_plate();
        // With snap on, the free grid position closest to the cursor.
        let (step, gap, near) = if self.snap { (self.step, 1.0, Some(self.cursor.unwrap_or(self.cam.target.as_dvec3()))) } else { (4.0, 2.0, None) };
        let p = self.project.as_mut().unwrap();
        match p.paste(&self.clipboard, step, gap, near, plate) {
            Ok(made) => {
                self.selected = vec![false; p.objects.len()];
                for &i in &made { self.selected[i] = true; }
                self.stale = true;
                self.status = format!("Pasted {}", count(made.len()));
            }
            Err(e) => { self.undo.pop(); self.status = e; }
        }
    }

    /// The plate the camera is looking at.
    fn current_plate(&self) -> usize {
        let Some(p) = &self.project else { return 0 };
        let target = self.cam.target.as_dvec3().truncate();
        let dist = |i: usize| (p.plate_origin(i) + p.size * 0.5).truncate().distance(target);
        (0..p.plate_names.len()).min_by(|&a, &b| dist(a).total_cmp(&dist(b))).unwrap_or(0)
    }

    /// Closest grid point to `at`, on the grid of the nearest plate.
    fn on_grid(&self, at: DVec3) -> DVec3 {
        let Some(p) = &self.project else { return at };
        let o = (0..p.plate_names.len()).map(|i| p.plate_origin(i))
            .min_by(|a, b| (*a + p.size * 0.5).truncate().distance(at.truncate()).total_cmp(&(*b + p.size * 0.5).truncate().distance(at.truncate()))).unwrap_or_default();
        let r = |v: f64, o: f64| o + ((v - o) / self.step).round() * self.step;
        DVec3::new(r(at.x, o.x), r(at.y, o.y), at.z)
    }

    fn merge(&mut self) {
        let ids = self.selection();
        self.checkpoint();
        let Some(p) = &mut self.project else { return };
        match p.merge(&ids) {
            Ok(i) => {
                self.selected = vec![false; p.objects.len()];
                self.selected[i] = true;
                self.stale = true;
                self.status = "Merged. Split separates the parts again.".into();
            }
            Err(e) => { self.undo.pop(); self.status = e; }
        }
    }

    fn split(&mut self) {
        let ids = self.selection();
        let [i] = ids.as_slice() else { self.status = "Select one object to split".into(); return };
        self.checkpoint();
        let Some(p) = &mut self.project else { return };
        match p.split(*i) {
            Ok(made) => {
                self.selected = vec![false; p.objects.len()];
                for &k in &made { self.selected[k] = true; }
                self.stale = true;
                self.status = format!("Split into {} objects", made.len());
            }
            Err(e) => { self.undo.pop(); self.status = e; }
        }
    }

    fn add_plate(&mut self) {
        self.checkpoint();
        let Some(p) = &mut self.project else { return };
        p.add_plate();
        self.selected.iter_mut().for_each(|s| *s = false);
        let n = p.plate_names.len();
        self.status = format!("Added plate {n}");
        self.fit(Some(n - 1));
    }

    fn remove_plate(&mut self, i: usize) {
        self.checkpoint();
        let Some(p) = &mut self.project else { return };
        let moved = p.objects.iter().filter(|o| o.plate == Some(i)).count();
        p.remove_plate(i);
        self.status = if moved == 0 { "Plate removed".into() } else { format!("Plate removed. Its {moved} objects are left of the plates.") };
        self.fit(None);
    }

    fn delete_selected(&mut self) {
        let ids = self.selection();
        if ids.is_empty() || !matches!(self.drag, Drag::None) { return; }
        self.checkpoint();
        let Some(p) = &mut self.project else { return };
        for &i in ids.iter().rev() { p.objects.remove(i); }
        self.selected = vec![false; p.objects.len()];
        self.stale = true;
        self.status = format!("Deleted {} (Ctrl+Z to undo)", ids.len());
    }

    /// What left-drag turns around: the selection, else the plate being looked at.
    fn orbit_pivot(&self) -> Vec3 {
        if let Some(c) = self.pivot() { return c.as_vec3(); }
        let Some(p) = &self.project else { return self.cam.target };
        let t = self.cam.target.as_dvec3().truncate();
        (0..p.plate_names.len()).map(|i| p.plate_origin(i) + DVec3::new(p.size.x * 0.5, p.size.y * 0.5, 0.0))
            .min_by(|a, b| a.truncate().distance(t).total_cmp(&b.truncate().distance(t)))
            .map_or(self.cam.target, |c| c.as_vec3())
    }

    /// Frame one plate, or all of them.
    fn fit(&mut self, plate: Option<usize>) {
        let Some(p) = &self.project else { return };
        let (mut lo, mut hi) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
        for i in 0..p.plate_names.len() {
            if plate.is_some_and(|x| x != i) { continue; }
            let o = p.plate_origin(i);
            lo = lo.min(o);
            hi = hi.max(o + DVec3::new(p.size.x, p.size.y, 0.0));
        }
        if plate.is_none() {
            for o in p.objects.iter().filter(|o| o.plate.is_none()) { lo = lo.min(o.lo); hi = hi.max(o.hi); }
        }
        self.glide = None;
        self.cam.target = ((lo + hi) * 0.5).as_vec3();
        self.cam.dist = (hi - lo).length() as f32 * 1.15;
    }

    fn selection(&self) -> Vec<usize> { (0..self.selected.len()).filter(|&i| self.selected[i]).collect() }

    fn pivot(&self) -> Option<DVec3> {
        let p = self.project.as_ref()?;
        let (mut lo, mut hi) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
        for i in self.selection() {
            lo = lo.min(p.objects[i].lo);
            hi = hi.max(p.objects[i].hi);
        }
        (lo.x <= hi.x).then(|| (lo + hi) * 0.5)
    }

    fn snapshot(&self) -> Vec<(usize, DMat4)> {
        let p = self.project.as_ref().unwrap();
        self.selection().into_iter().map(|i| (i, p.objects[i].xf)).collect()
    }

    /// Recompute bounds and plate membership after a transform.
    fn settle(&mut self, ids: &[usize], drop: bool) {
        self.rev += 1;
        let Some(p) = &mut self.project else { return };
        for &i in ids {
            let o = &mut p.objects[i];
            o.update_bounds();
            if drop {
                o.xf = DMat4::from_translation(DVec3::new(0.0, 0.0, -o.lo.z)) * o.xf;
                o.update_bounds();
            }
            let c = o.center();
            let same = o.xf == o.orig;
            let plate = if same && !p.plates_changed() { p.objects[i].orig_plate } else { p.plate_at(c) };
            p.objects[i].plate = plate;
        }
    }

    fn undo(&mut self) {
        let Some(now) = self.state().filter(|_| !self.undo.is_empty()) else { return };
        let state = self.undo.pop().unwrap();
        self.redo.push(now);
        self.status = "Undone".into();
        self.restore(state);
    }

    fn redo(&mut self) {
        let Some(now) = self.state().filter(|_| !self.redo.is_empty()) else { return };
        let state = self.redo.pop().unwrap();
        self.undo.push(now);
        self.status = "Redone".into();
        self.restore(state);
    }

    fn restore(&mut self, state: State) {
        let Some(p) = &mut self.project else { return };
        p.objects = state.objects;
        p.plate_names = state.plates;
        p.plate_src = state.plate_src;
        self.selected = state.selected;
        self.stale = true;
        self.rev += 1;
    }

    fn drop_to_bed(&mut self) {
        let ids = self.selection();
        if ids.is_empty() { return; }
        self.checkpoint();
        self.settle(&ids, true);
    }

    /// Flat faces of the selected object's convex hull.
    fn update_faces(&mut self) {
        let ids = self.selection();
        let (Some(p), [i], Tool::Face) = (&self.project, ids.as_slice(), self.tool) else { self.faces = None; return };
        let mesh = &p.objects[*i].mesh;
        let key = Arc::as_ptr(mesh) as u64;
        if self.faces.as_ref().is_some_and(|f| f.object == key) { return; }
        self.faces = Some(Faces { object: key, faces: hull_faces(&mesh.pos) });
    }

    fn face_under(&self, view: View, m: Pos2) -> Option<usize> {
        let (faces, p) = (self.faces.as_ref()?, self.project.as_ref()?);
        let ids = self.selection();
        let [i] = ids.as_slice() else { return None };
        let xf = p.objects[*i].xf.as_mat4();
        let inv = xf.inverse();
        let (o, d) = view.ray(m);
        let (o, d) = (inv.transform_point3(o), inv.transform_vector3(d));
        let mut best: Option<(f32, usize)> = None;
        for (n, face) in faces.faces.iter().enumerate() {
            for t in &face.1 {
                if let Some(dist) = ray_tri(o, d, t[0], t[1], t[2]) {
                    if best.is_none_or(|b| dist < b.0) { best = Some((dist, n)); }
                }
            }
        }
        best.map(|b| b.1)
    }

    fn lay_on(&mut self, face: usize) {
        let ids = self.selection();
        let [i] = ids.as_slice() else { return };
        let i = *i;
        let Some(normal) = self.faces.as_ref().map(|f| f.faces[face].0.as_dvec3()) else { return };
        self.checkpoint();
        let o = &mut self.project.as_mut().unwrap().objects[i];
        let n = DMat3::from_mat4(o.xf).inverse().transpose() * normal;
        let c = o.center();
        let turn = DQuat::from_rotation_arc(n.normalize(), -DVec3::Z);
        o.xf = DMat4::from_translation(c) * DMat4::from_quat(turn) * DMat4::from_translation(-c) * o.xf;
        self.settle(&[i], true);
    }

    fn draw_faces(&self, painter: &egui::Painter, view: View, hover: Option<usize>) {
        let (Some(faces), Some(p)) = (&self.faces, &self.project) else { return };
        let ids = self.selection();
        let [i] = ids.as_slice() else { return };
        let xf = p.objects[*i].xf.as_mat4();
        let normal = glam::Mat3::from_mat4(xf).inverse().transpose();
        let eye = self.cam.eye();
        for (n, (dir, tris)) in faces.faces.iter().enumerate() {
            let world = normal * *dir;
            let fill = if hover == Some(n) { Color32::from_rgba_unmultiplied(255, 220, 60, 170) } else { Color32::from_rgba_unmultiplied(255, 255, 255, 55) };
            let mut mesh = egui::Mesh::default();
            for t in tris {
                let w = t.map(|v| xf.transform_point3(v));
                if world.dot(eye - w[0]) <= 0.0 { continue; }
                let (Some(a), Some(b), Some(c)) = (view.project(w[0].as_dvec3()), view.project(w[1].as_dvec3()), view.project(w[2].as_dvec3())) else { continue };
                let k = mesh.vertices.len() as u32;
                for q in [a, b, c] { mesh.colored_vertex(q, fill); }
                mesh.add_triangle(k, k + 1, k + 2);
            }
            painter.add(egui::Shape::mesh(mesh));
        }
    }

    fn pick(&self, view: View, m: Pos2) -> Option<usize> {
        let p = self.project.as_ref()?;
        let (o, d) = view.ray(m);
        let mut best: Option<(f32, usize)> = None;
        for (i, obj) in p.objects.iter().enumerate() {
            if !ray_box(o, d, obj.lo.as_vec3(), obj.hi.as_vec3()) { continue; }
            let inv = obj.xf.as_mat4().inverse();
            let (lo, ld) = (inv.transform_point3(o), inv.transform_vector3(d));
            for t in obj.mesh.idx.chunks_exact(3) {
                let v = |k: usize| Vec3::from_array(obj.mesh.pos[t[k] as usize]);
                if let Some(dist) = ray_tri(lo, ld, v(0), v(1), v(2)) {
                    if best.is_none_or(|b| dist < b.0) { best = Some((dist, i)); }
                }
            }
        }
        best.map(|b| b.1)
    }

    /// Handle directions for the current tool.
    fn axes(&self) -> [DVec3; 3] {
        let sel = self.selection();
        match (&self.project, self.tool, sel.as_slice()) {
            (Some(p), Tool::Scale, [i]) => {
                let m = p.objects[*i].xf;
                [0, 1, 2].map(|k| m.col(k).truncate().normalize_or_zero())
            }
            _ => AXES,
        }
    }

    fn gizmo_size(&self, view: View, pivot: DVec3) -> f64 {
        // World length that covers about 90 px on screen.
        let depth = (pivot.as_vec3() - self.cam.eye()).length();
        (90.0 * 2.0 * (0.35f32).tan() * depth / view.rect.height()) as f64
    }

    fn ring(&self, view: View, pivot: DVec3, axis: usize, r: f64) -> Vec<Pos2> {
        let (a, b) = (AXES[(axis + 1) % 3], AXES[(axis + 2) % 3]);
        (0..=64).filter_map(|k| {
            let t = k as f64 / 64.0 * std::f64::consts::TAU;
            view.project(pivot + (a * t.cos() + b * t.sin()) * r)
        }).collect()
    }

    fn hit_gizmo(&self, view: View, m: Pos2) -> Option<Handle> {
        if matches!(self.tool, Tool::Face | Tool::Arrange) { return None; }
        let pivot = self.pivot()?;
        let len = self.gizmo_size(view, pivot);
        let single = self.selection().len() == 1;
        if self.tool == Tool::Scale && view.project(pivot)?.distance(m) < 12.0 { return Some(Handle::Uniform); }
        let mut best: Option<(f32, Handle)> = None;
        for k in 0..3 {
            let d = if self.tool == Tool::Rotate {
                self.ring(view, pivot, k, len).windows(2).map(|w| seg_dist(m, w[0], w[1])).fold(f32::MAX, f32::min)
            } else {
                if self.tool == Tool::Scale && !single { continue; }
                let dir = self.axes()[k];
                match (view.project(pivot + dir * len * 0.2), view.project(pivot + dir * len)) {
                    (Some(a), Some(b)) => seg_dist(m, a, b).min(m.distance(b) - 6.0),
                    _ => continue,
                }
            };
            if d < 9.0 && best.is_none_or(|b| d < b.0) { best = Some((d, Handle::Axis(k))); }
        }
        best.map(|b| b.1)
    }

    fn draw_gizmo(&self, painter: &egui::Painter, view: View, hover: Option<Handle>) {
        if matches!(self.tool, Tool::Face | Tool::Arrange) { return; }
        let Some(pivot) = self.pivot() else { return };
        let Some(center) = view.project(pivot) else { return };
        let len = self.gizmo_size(view, pivot);
        let single = self.selection().len() == 1;
        let active = match &self.drag { Drag::Gizmo { h, .. } => Some(*h), _ => hover };
        for k in 0..3 {
            let on = active == Some(Handle::Axis(k));
            let col = if on { Color32::YELLOW } else { AXIS_COLORS[k] };
            let w = if on { 4.0 } else { 2.5 };
            if self.tool == Tool::Rotate {
                painter.add(egui::Shape::line(self.ring(view, pivot, k, len), Stroke::new(w, col)));
                continue;
            }
            if self.tool == Tool::Scale && !single { continue; }
            let Some(tip) = view.project(pivot + self.axes()[k] * len) else { continue };
            painter.line_segment([center, tip], Stroke::new(w, col));
            if self.tool == Tool::Move {
                let dir = (tip - center).normalized();
                let side = Vec2::new(-dir.y, dir.x);
                painter.add(egui::Shape::convex_polygon(vec![tip + dir * 12.0, tip + side * 6.0, tip - side * 6.0], col, Stroke::NONE));
            } else {
                painter.rect_filled(Rect::from_center_size(tip, Vec2::splat(11.0)), 1.0, col);
            }
        }
        let mid = if active == Some(Handle::Uniform) { Color32::YELLOW } else { Color32::WHITE };
        if self.tool == Tool::Scale {
            painter.rect(Rect::from_center_size(center, Vec2::splat(14.0)), 2.0, mid, Stroke::new(1.5, Color32::BLACK), egui::StrokeKind::Outside);
        } else {
            painter.circle(center, 4.0, mid, Stroke::new(1.0, Color32::BLACK));
        }
    }

    fn start_drag(&mut self, view: View, m: Pos2, button: PointerButton, mods: Modifiers) {
        let turn = self.orbit_pivot();
        self.drag = match button {
            PointerButton::Middle => Drag::Look,
            PointerButton::Secondary => Drag::Pan,
            _ if self.project.is_none() => Drag::Orbit(turn),
            _ => {
                if let Some(h) = self.hit_gizmo(view, m) {
                    let pivot = self.pivot().unwrap();
                    let axis = match h { Handle::Axis(k) => self.axes()[k], Handle::Uniform => DVec3::Z };
                    let start_hit = match self.tool {
                        Tool::Move => DVec3::splat(view.along(m, pivot, axis)),
                        _ => view.on_plane(m, pivot, axis).unwrap_or(pivot),
                    };
                    let before = self.snapshot();
                    self.checkpoint();
                    Drag::Gizmo { h, pivot, axis, start_hit, start_mouse: m, before }
                } else if mods.shift {
                    Drag::Box(m)
                } else if let Some(i) = self.pick(view, m) {
                    if !self.selected[i] {
                        if !mods.command { self.selected.iter_mut().for_each(|s| *s = false); }
                        self.selected[i] = true;
                    }
                    let z = self.project.as_ref().unwrap().objects[i].center().z;
                    match view.on_plane(m, DVec3::new(0.0, 0.0, z), DVec3::Z) {
                        Some(start_hit) => {
                            let (before, from) = (self.snapshot(), self.pivot().unwrap_or(start_hit));
                            self.checkpoint();
                            Drag::Slide { z, start_hit, from, before }
                        }
                        None => Drag::Orbit(turn),
                    }
                } else {
                    Drag::Orbit(turn)
                }
            }
        };
    }

    fn update_drag(&mut self, view: View, m: Pos2, delta: Vec2, mods: Modifiers) {
        match &self.drag {
            Drag::None | Drag::Box(_) => {}
            Drag::Orbit(turn) => {
                self.cam.turn(*turn, self.cam.yaw - delta.x * 0.008, (self.cam.pitch + delta.y * 0.008).clamp(-1.55, 1.55));
            }
            Drag::Look => {
                // Turn the camera where it stands.
                let eye = self.cam.eye();
                self.cam.yaw -= delta.x * 0.004;
                self.cam.pitch = (self.cam.pitch + delta.y * 0.004).clamp(-1.55, 1.55);
                self.cam.target += eye - self.cam.eye();
            }
            Drag::Pan => {
                let fwd = (self.cam.target - self.cam.eye()).normalize();
                let right = fwd.cross(Vec3::Z).normalize_or_zero();
                let up = right.cross(fwd);
                let k = self.cam.dist * 0.73 / view.rect.height();
                self.cam.target += (-right * delta.x + up * delta.y) * k;
            }
            Drag::Slide { z, start_hit, from, before } => {
                let Some(hit) = view.on_plane(m, DVec3::new(0.0, 0.0, *z), DVec3::Z) else { return };
                let mut d = DVec3::new(hit.x - start_hit.x, hit.y - start_hit.y, 0.0);
                if self.snap { d = self.on_grid(*from + d) - *from; }
                let t = DMat4::from_translation(d);
                let p = self.project.as_mut().unwrap();
                for (i, m0) in before {
                    let old = p.objects[*i].xf;
                    let new = t * *m0;
                    let d = new.w_axis.truncate() - old.w_axis.truncate();
                    let o = &mut p.objects[*i];
                    o.xf = new;
                    o.lo += d;
                    o.hi += d;
                }
            }
            Drag::Gizmo { h, pivot, axis, start_hit, start_mouse, before } => {
                let (pivot, axis) = (*pivot, *axis);
                let around = |op: DMat4| DMat4::from_translation(pivot) * op * DMat4::from_translation(-pivot);
                let mut slide = axis * (view.along(m, pivot, axis) - start_hit.x);
                if self.snap && self.tool == Tool::Move && axis.z == 0.0 { slide = (self.on_grid(pivot + slide) - pivot) * axis.abs(); }
                let p = self.project.as_mut().unwrap();
                let center = view.project(pivot).unwrap_or(*start_mouse);
                let factor = (m.distance(center) / start_mouse.distance(center).max(8.0)).clamp(0.02, 50.0) as f64;
                for (i, m0) in before {
                    let o = &mut p.objects[*i];
                    o.xf = match self.tool {
                        Tool::Face | Tool::Arrange => *m0,
                        Tool::Move => DMat4::from_translation(slide) * *m0,
                        Tool::Rotate => {
                            let angle = match view.on_plane(m, pivot, axis) {
                                Some(hit) => {
                                    let (a, b) = (*start_hit - pivot, hit - pivot);
                                    axis.dot(a.cross(b)).atan2(a.dot(b))
                                }
                                None => ((m.x - start_mouse.x) * 0.01) as f64,
                            };
                            // Shift snaps to 45 degrees.
                            let step = if mods.shift { 45f64 } else { 1.0 }.to_radians();
                            around(DMat4::from_axis_angle(axis, (angle / step).round() * step)) * *m0
                        }
                        Tool::Scale => match h {
                            Handle::Uniform => around(DMat4::from_scale(DVec3::splat(factor))) * *m0,
                            Handle::Axis(k) => {
                                // Scale along the object's own axis so it never shears.
                                let c = ((o.mesh.lo + o.mesh.hi) * 0.5).as_dvec3();
                                let mut s = DVec3::ONE;
                                s[*k] = factor;
                                *m0 * DMat4::from_translation(c) * DMat4::from_scale(s) * DMat4::from_translation(-c)
                            }
                        },
                    };
                    o.update_bounds();
                }
            }
        }
    }

    fn end_drag(&mut self, view: View, m: Option<Pos2>, mods: Modifiers) {
        match std::mem::replace(&mut self.drag, Drag::None) {
            Drag::Box(a) => {
                let (Some(b), Some(p)) = (m, &self.project) else { return };
                let area = Rect::from_two_pos(a, b);
                for (i, o) in p.objects.iter().enumerate() {
                    let inside = view.project(o.center()).is_some_and(|s| area.contains(s));
                    self.selected[i] = inside || (mods.command && self.selected[i]);
                }
            }
            Drag::Gizmo { before, .. } => self.commit(before, self.tool != Tool::Move),
            Drag::Slide { before, .. } => self.commit(before, false),
            _ => {}
        }
    }

    fn commit(&mut self, before: Vec<(usize, DMat4)>, drop: bool) {
        let p = self.project.as_ref().unwrap();
        if before.iter().all(|(i, m)| p.objects[*i].xf == *m) { self.undo.pop(); return; }
        let ids: Vec<usize> = before.iter().map(|b| b.0).collect();
        self.settle(&ids, drop);
    }

    fn scene(&self, view: View) -> Frame {
        let t: &Theme = &THEMES[self.theme];
        let mut frame = Frame { view_proj: view.vp, light: (self.cam.eye() - self.cam.target).normalize() + Vec3::new(0.3, 0.2, 0.6), objects: Vec::new(), tris: Vec::new(), lines: Vec::new() };
        let (plates, size): (Vec<DVec3>, DVec3) = match &self.project {
            Some(p) => ((0..p.plate_names.len()).map(|i| p.plate_origin(i)).collect(), p.size),
            None => (vec![DVec3::ZERO], DVec3::splat(180.0)),
        };
        for o in plates {
            let o = o.as_vec3();
            let (w, h) = (size.x as f32, size.y as f32);
            let v = |x: f32, y: f32, z: f32, col: [u8; 3]| Vert { pos: (o + Vec3::new(x, y, z)).to_array(), color: f(col) };
            let mix = |a: [u8; 3], b: [u8; 3], k: f32| [0, 1, 2].map(|i| (a[i] as f32 * (1.0 - k) + b[i] as f32 * k) as u8);
            let (edge, bold) = (mix(t.plate, [0; 3], 0.35), mix(t.grid, t.text, 0.35));
            let mut quad = |q: [(f32, f32, f32); 4], col: [u8; 3]| { for k in [0, 1, 2, 0, 2, 3] { let (x, y, z) = q[k]; frame.tris.push(v(x, y, z, col)); } };
            // The plate, its thickness, and a tab marking the front.
            let (top, low, tab) = (-0.3, -3.0, 7.0);
            quad([(0.0, 0.0, top), (w, 0.0, top), (w, h, top), (0.0, h, top)], t.plate);
            for (a, b) in [((0.0, 0.0), (w, 0.0)), ((w, 0.0), (w, h)), ((w, h), (0.0, h)), ((0.0, h), (0.0, 0.0))] {
                quad([(a.0, a.1, low), (b.0, b.1, low), (b.0, b.1, top), (a.0, a.1, top)], edge);
            }
            let (l, r) = (w * 0.5 - 26.0, w * 0.5 + 26.0);
            quad([(l, 0.0, top), (l + tab, -tab, top), (r - tab, -tab, top), (r, 0.0, top)], mix(t.plate, t.grid, 0.4));
            quad([(l + tab, -tab, low), (r - tab, -tab, low), (r - tab, -tab, top), (l + tab, -tab, top)], edge);
            // Bolder lines every 50 mm.
            let b = (self.cam.dist * 0.0007).clamp(0.12, 0.8);
            let mut x = 0.0;
            while x <= w + 0.1 { quad([(x - b, 0.0, -0.15), (x + b, 0.0, -0.15), (x + b, h, -0.15), (x - b, h, -0.15)], bold); x += 50.0; }
            let mut y = 0.0;
            while y <= h + 0.1 { quad([(0.0, y - b, -0.15), (w, y - b, -0.15), (w, y + b, -0.15), (0.0, y + b, -0.15)], bold); y += 50.0; }
            // Axes at the plate's zero point.
            let a = b * 2.5;
            quad([(0.0, -a, 0.0), (20.0, -a, 0.0), (20.0, a, 0.0), (0.0, a, 0.0)], [230, 60, 60]);
            quad([(-a, 0.0, 0.0), (a, 0.0, 0.0), (a, 20.0, 0.0), (-a, 20.0, 0.0)], [60, 200, 80]);
            quad([(-a, 0.0, 0.0), (a, 0.0, 0.0), (a, 0.0, 20.0), (-a, 0.0, 20.0)], [70, 130, 240]);
            quad([(0.0, -a, 0.0), (0.0, a, 0.0), (0.0, a, 20.0), (0.0, -a, 20.0)], [70, 130, 240]);
            let mut x = 0.0;
            while x <= w + 0.1 { frame.lines.extend([v(x, 0.0, -0.2, t.grid), v(x, h, -0.2, t.grid)]); x += 10.0; }
            let mut y = 0.0;
            while y <= h + 0.1 { frame.lines.extend([v(0.0, y, -0.2, t.grid), v(w, y, -0.2, t.grid)]); y += 10.0; }
        }
        if let Some(p) = &self.project {
            for (i, o) in p.objects.iter().enumerate() {
                let col = if self.selected[i] { f(t.selected) } else if self.touching.contains(&i) || (o.xf != o.orig && p.outside(o)) { [0.9, 0.2, 0.2] } else { f(t.model) };
                frame.objects.push(ObjU { model: o.xf.as_mat4().to_cols_array_2d(), color: [col[0], col[1], col[2], 1.0], pad: [0.0; 44] });
            }
            // XY footprint of each selected object, flat on the plate.
            for (i, o) in p.objects.iter().enumerate() {
                if !self.selected[i] { continue; }
                let (lo, hi) = (o.lo.as_vec3(), o.hi.as_vec3());
                let w = (self.cam.dist * 0.0022).clamp(0.2, 1.5);
                let col = if self.touching.contains(&i) { [0.95, 0.2, 0.2] } else { f(t.selected) };
                let mut bar = |x0: f32, y0: f32, x1: f32, y1: f32| {
                    for (x, y) in [(x0, y0), (x1, y0), (x1, y1), (x0, y0), (x1, y1), (x0, y1)] { frame.tris.push(Vert { pos: [x, y, 0.05], color: col }); }
                };
                bar(lo.x - w, lo.y - w, hi.x + w, lo.y);
                bar(lo.x - w, hi.y, hi.x + w, hi.y + w);
                bar(lo.x - w, lo.y, lo.x, hi.y);
                bar(hi.x, lo.y, hi.x + w, hi.y);
            }
        }
        frame
    }

    fn viewport(&mut self, ui: &mut egui::Ui) {
        let rect = ui.available_rect_before_wrap();
        let resp = ui.allocate_rect(rect, Sense::click_and_drag());
        let t = &THEMES[self.theme];
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, c(t.bg));
        let make_view = |cam: &Camera| {
            let vp = cam.view_proj(rect.width() / rect.height());
            View { vp, inv: vp.inverse(), rect }
        };
        self.fly(ui);
        if let Some((pivot, yaw, pitch)) = self.goal {
            let k = 1.0 - (-14.0 * ui.input(|i| i.stable_dt.min(0.05))).exp();
            let turn = (yaw - self.cam.yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
            let tilt = pitch - self.cam.pitch;
            if turn.abs() + tilt.abs() < 0.004 { self.cam.turn(pivot, yaw, pitch); self.goal = None; }
            else { self.cam.turn(pivot, self.cam.yaw + turn * k, self.cam.pitch + tilt * k); }
            ui.ctx().request_repaint();
        }
        if let Some(to) = self.glide {
            let k = 1.0 - (-11.0 * ui.input(|i| i.stable_dt.min(0.05))).exp();
            self.cam.target = self.cam.target.lerp(to, k);
            if self.cam.target.distance(to) < 0.05 { self.cam.target = to; self.glide = None; }
            ui.ctx().request_repaint();
        }
        let view = make_view(&self.cam);
        let (mods, pointer, scroll, press) = ui.input(|i| (i.modifiers, i.pointer.latest_pos(), i.smooth_scroll_delta.y, i.pointer.press_origin()));
        self.cursor = pointer.filter(|_| resp.contains_pointer()).and_then(|m| view.on_plane(m, DVec3::ZERO, DVec3::Z));
        if resp.hovered() && scroll != 0.0 {
            self.cam.dist = (self.cam.dist * (-scroll * 0.0025).exp()).clamp(20.0, 5000.0);
        }
        for button in [PointerButton::Primary, PointerButton::Secondary, PointerButton::Middle] {
            if resp.drag_started_by(button) {
                self.goal = None;
                self.glide = None;
                if let Some(at) = press { self.start_drag(view, at, button, mods); }
            }
        }
        if resp.dragged() {
            if let Some(m) = pointer { self.update_drag(view, m, resp.drag_delta(), mods); }
        }
        if resp.drag_stopped() { self.end_drag(view, pointer, mods); }
        self.update_faces();
        if resp.clicked() {
            if let Some(m) = pointer {
                if let Some(face) = self.face_under(view, m) {
                    self.lay_on(face);
                } else if self.hit_gizmo(view, m).is_none() {
                    let hit = self.pick(view, m);
                    if !mods.command { self.selected.iter_mut().for_each(|s| *s = false); }
                    if let Some(i) = hit { self.selected[i] = !self.selected[i]; }
                    self.update_faces();
                    if resp.double_clicked() { self.glide_to_plate(view, m, hit); }
                }
            }
        }

        if std::mem::take(&mut self.stale) {
            if let Some(p) = &self.project {
                self.rs.renderer.write().callback_resources.get_mut::<Gpu>().expect("gpu").sync(&self.rs.device, &p.objects);
            }
        }
        let view = make_view(&self.cam);
        let scene = Scene { frame: self.scene(view), buffers: Default::default() };
        painter.add(egui_wgpu::Callback::new_paint_callback(rect, scene));
        // Faint copy of each footprint on top, so edges hidden under other models still read.
        if let Some(p) = &self.project {
            let faint = c(THEMES[self.theme].selected).gamma_multiply(0.45);
            for (i, o) in p.objects.iter().enumerate() {
                if !self.selected[i] { continue; }
                let corners = [(o.lo.x, o.lo.y), (o.hi.x, o.lo.y), (o.hi.x, o.hi.y), (o.lo.x, o.hi.y)].map(|(x, y)| view.project(DVec3::new(x, y, 0.05)));
                for k in 0..4 {
                    if let (Some(a), Some(b)) = (corners[k], corners[(k + 1) % 4]) { painter.line_segment([a, b], Stroke::new(1.0, faint)); }
                }
            }
        }
        self.plate_labels(ui, &painter, view);
        let hover = pointer.filter(|_| resp.hovered()).and_then(|m| self.hit_gizmo(view, m));
        self.draw_faces(&painter, view, pointer.filter(|_| resp.hovered()).and_then(|m| self.face_under(view, m)));
        self.draw_gizmo(&painter, view, hover);
        if let (Drag::Box(a), Some(b)) = (&self.drag, pointer) {
            let r = Rect::from_two_pos(*a, b);
            painter.rect(r, 0.0, c(t_accent(self.theme)).gamma_multiply(0.15), Stroke::new(1.0, c(t_accent(self.theme))), egui::StrokeKind::Inside);
        }
        if let Some(p) = &self.project {
            let n = p.objects.len();
            let shown = painter.text(rect.left_bottom() + Vec2::new(14.0, -10.0), egui::Align2::LEFT_BOTTOM, count(n), egui::FontId::proportional(15.0), c(THEMES[self.theme].text));
            if !self.touching.is_empty() {
                painter.text(shown.right_bottom() + Vec2::new(12.0, 0.0), egui::Align2::LEFT_BOTTOM, format!("{} touching", self.touching.len()), egui::FontId::proportional(15.0), Color32::from_rgb(235, 80, 80));
            }
        }
        let size = 128.0;
        let area = Rect::from_min_size(rect.left_bottom() + Vec2::new(6.0, -34.0 - size), Vec2::splat(size));
        let b = self.cam.basis();
        let look = cube::Look { right: b.x_axis, up: b.y_axis, back: b.z_axis };
        let (cube, face) = cube::view_cube(ui, &painter, area, &look, AXIS_COLORS, c(t.widget).lerp_to_gamma(c(t.text), 0.22), c(t.text), c(t.accent));
        if let Some(k) = face { self.look_from(k); }
        if cube.dragged() {
            self.goal = None;
            self.glide = None;
            let (pivot, d) = (self.orbit_pivot(), cube.drag_delta());
            self.cam.turn(pivot, self.cam.yaw - d.x * 0.012, (self.cam.pitch + d.y * 0.012).clamp(-1.55, 1.55));
        }
        let ctx = ui.ctx().clone();
        self.toolbar(&ctx, rect);
        self.help_windows(&ctx);
        self.tool_window(&ctx, rect);
        self.rename_window(&ctx);
    }

    /// Centre the plate under the mouse, keeping the viewing angle and zoom.
    fn glide_to_plate(&mut self, view: View, m: Pos2, hit: Option<usize>) {
        let Some(p) = &self.project else { return };
        let plate = hit.and_then(|i| p.objects[i].plate).or_else(|| view.on_plane(m, DVec3::ZERO, DVec3::Z).and_then(|q| p.plate_at(q)));
        let Some(k) = plate else { return };
        let to = p.plate_origin(k) + DVec3::new(p.size.x * 0.5, p.size.y * 0.5, 0.0);
        // After looking around, the camera's target can be off the plates: measure the zoom to the bed instead.
        let eye = self.cam.eye();
        let dir = (self.cam.target - eye).normalize();
        let d = -eye.z / dir.z;
        if dir.z.abs() > 0.05 && (20.0..5000.0).contains(&d) {
            self.cam.dist = d;
            self.cam.target = eye + dir * d;
        }
        self.goal = None;
        self.glide = Some(to.as_vec3());
    }

    /// Turn the camera to face one side of the view cube.
    fn look_from(&mut self, face: usize) {
        let (yaw, pitch) = cube::view_angles(face);
        self.glide = None;
        self.goal = Some((self.orbit_pivot(), yaw, pitch));
    }

    /// Shift + WASD/QE moves the camera.
    fn fly(&mut self, ui: &egui::Ui) {
        if ui.ctx().egui_wants_keyboard_input() || self.renaming.is_some() { return; }
        let (keys, mods, dt) = ui.input(|i| ([Key::W, Key::S, Key::D, Key::A, Key::E, Key::Q].map(|k| i.key_down(k) as i32 as f32), i.modifiers, i.stable_dt.min(0.05)));
        if !mods.shift || mods.command { return; }
        let [w, s, d, a, e, q] = keys;
        let forward = (self.cam.target - self.cam.eye()).normalize();
        let right = forward.cross(Vec3::Z).normalize_or_zero();
        let step = forward * (w - s) + right * (d - a) + Vec3::Z * (e - q);
        if step != Vec3::ZERO {
            self.glide = None;
            self.cam.target += step.normalize_or_zero() * self.cam.dist.max(60.0) * 0.8 * dt;
            ui.ctx().request_repaint();
        }
    }

    /// Plate names at the top of each plate, with a pencil to rename.
    fn plate_labels(&mut self, ui: &mut egui::Ui, painter: &egui::Painter, view: View) {
        let Some(p) = &self.project else { return };
        let t = &THEMES[self.theme];
        let mut start = None;
        for (i, name) in p.plate_names.iter().enumerate() {
            let Some(at) = view.project(p.plate_origin(i) + DVec3::new(0.0, p.size.y, 0.0)) else { continue };
            if !view.rect.contains(at) { continue; }
            let label = if name.is_empty() { format!("Plate {}", i + 1) } else { format!("Plate {}: {name}", i + 1) };
            let text = painter.text(at + Vec2::new(22.0, -6.0), egui::Align2::LEFT_BOTTOM, label, egui::FontId::proportional(15.0), c(t.text));
            let button = Rect::from_min_size(Pos2::new(at.x, text.center().y - 9.0), Vec2::splat(18.0));
            let hit = ui.interact(button.union(text), ui.scope_id().with(("plate", i)), Sense::click()).on_hover_text("Rename plate");
            let col = if hit.hovered() { c(t.accent) } else { c(t.text) };
            let (a, b) = (button.left_bottom() + Vec2::new(4.0, -4.0), button.right_top() + Vec2::new(-3.0, 3.0));
            painter.line_segment([a + (b - a) * 0.25, b], Stroke::new(4.0, col));
            painter.line_segment([a, a + (b - a) * 0.25], Stroke::new(1.5, col));
            painter.line_segment([button.left_bottom() + Vec2::new(2.0, 0.0), button.right_bottom() + Vec2::new(-2.0, 0.0)], Stroke::new(1.5, col));
            if hit.clicked() { start = Some((Renaming::Plate(i), name.clone())); }
        }
        if start.is_some() { self.renaming = start; }
    }

    fn rename_window(&mut self, ctx: &egui::Context) {
        let Some((what, text)) = &mut self.renaming else { return };
        let (mut apply, mut cancel) = (false, false);
        egui::Window::new("Rename").collapsible(false).resizable(false).anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO).show(ctx, |ui| {
            let r = ui.text_edit_singleline(text);
            if r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) { apply = true; }
            else if !r.has_focus() && !r.lost_focus() { r.request_focus(); }
            ui.horizontal(|ui| {
                if ui.button("OK").clicked() { apply = true; }
                if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(Key::Escape)) { cancel = true; }
            });
        });
        if apply {
            let (text, plate, object) = (text.trim().to_string(), matches!(what, Renaming::Plate(_)), match what { Renaming::Plate(i) | Renaming::Object(i) => *i });
            self.checkpoint();
            if let Some(p) = &mut self.project {
                if plate { p.plate_names[object] = text; } else if !text.is_empty() { p.objects[object].name = text; }
            }
        }
        if apply || cancel { self.renaming = None; }
    }

    fn menu_bar(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let (free, open) = (self.busy.is_none(), self.project.is_some());
        let n = self.selection().len();
        let item = |ui: &mut egui::Ui, on: bool, text: &str, key: &str| ui.add_enabled(on, egui::Button::new(text).shortcut_text(key)).clicked();
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("File", |ui| {
                ui.set_min_width(200.0);
                if item(ui, free, "New", "Ctrl+N") { self.new_project(); }
                if item(ui, free, "Open...", "Ctrl+O") { self.open_dialog(&ctx); }
                ui.add_enabled_ui(free && !self.recent.is_empty(), |ui| ui.menu_button("Open Recent", |ui| {
                    let mut pick = None;
                    for p in &self.recent {
                        if ui.button(p.file_name().unwrap_or_default().to_string_lossy()).on_hover_text(p.display().to_string()).clicked() { pick = Some(p.clone()); }
                    }
                    if let Some(p) = pick { self.open_recent(p, &ctx); }
                }));
                if item(ui, free, "Import STL...", "Ctrl+I") { self.import_dialog(&ctx); }
                ui.separator();
                if item(ui, free && open, "Save", "Ctrl+S") { self.save(&ctx); }
                if item(ui, free && open, "Save As...", "Ctrl+Shift+S") { self.save_as(&ctx); }
                ui.separator();
                if item(ui, true, "Exit", "") { ctx.send_viewport_cmd(egui::ViewportCommand::Close); }
            });
            ui.menu_button("Edit", |ui| {
                ui.set_min_width(200.0);
                if item(ui, !self.undo.is_empty(), "Undo", "Ctrl+Z") { self.undo(); }
                if item(ui, !self.redo.is_empty(), "Redo", "Ctrl+Y") { self.redo(); }
                ui.separator();
                if item(ui, n > 0, "Cut", "Ctrl+X") { self.copy(&ctx); self.delete_selected(); }
                if item(ui, n > 0, "Copy", "Ctrl+C") { self.copy(&ctx); }
                if item(ui, free && !self.clipboard.is_empty(), "Paste", "Ctrl+V") { self.paste(); }
                if item(ui, n > 0, "Delete", "Del") { self.delete_selected(); }
                ui.separator();
                if item(ui, open, "Select All", "Ctrl+A") { self.selected.iter_mut().for_each(|x| *x = true); }
                if item(ui, n > 0, "Clear Selection", "Esc") { self.selected.iter_mut().for_each(|x| *x = false); }
            });
            ui.menu_button("Tools", |ui| {
                ui.set_min_width(200.0);
                for (tool, name, key) in [(Tool::Move, "Move", "M"), (Tool::Rotate, "Rotate", "R"), (Tool::Scale, "Scale", "S"), (Tool::Face, "Lay On Face", "F"), (Tool::Arrange, "Arrange", "A")] {
                    if item(ui, true, name, key) { self.tool = tool; }
                }
                ui.separator();
                if item(ui, free && n > 1, "Merge", "") { self.merge(); }
                if item(ui, free && n == 1, "Split", "") { self.split(); }
                if item(ui, n > 0, "Snap To Plate", "") { self.drop_to_bed(); }
                ui.separator();
                let mut changed = ui.checkbox(&mut self.snap, "Snap To Grid (G)").changed();
                ui.menu_button("Grid Step", |ui| {
                    for s in [1.0, 2.0, 5.0, 10.0] { changed |= ui.radio_value(&mut self.step, s, format!("{s} mm")).changed(); }
                });
                if changed { self.save_settings(); }
                ui.separator();
                if item(ui, free && open, "Add Plate", "") { self.add_plate(); }
            });
            ui.menu_button("View", |ui| {
                ui.set_min_width(180.0);
                if item(ui, open, "View All", "Z") { self.fit(None); }
                ui.separator();
                for (k, name) in cube::view_names().into_iter().enumerate() { if item(ui, true, name, "") { self.look_from(k); } }
            });
            ui.menu_button("Help", |ui| {
                ui.set_min_width(180.0);
                if item(ui, true, "Keyboard Shortcuts", "F1") { self.shortcuts_open = true; }
                if item(ui, true, "About", "") { self.about_open = true; }
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| self.theme_button(ui));
        });
    }

    fn set_theme(&mut self, k: usize, ctx: &egui::Context) {
        self.theme = k;
        THEMES[k].apply(ctx);
        self.save_settings();
    }

    /// Click for the next ticked theme, right click for the list.
    fn theme_button(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let t = &THEMES[self.theme];
        let text = ui.painter().layout_no_wrap(t.name.into(), egui::FontId::proportional(14.5), c(t.text));
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(text.size().x + 58.0, 28.0), Sense::click());
        if resp.hovered() { ui.painter().rect_filled(rect, 5, c(t.widget)); }
        swatch(ui.painter(), Rect::from_min_size(rect.min + Vec2::splat(2.0), Vec2::new(36.0, 24.0)), self.theme);
        ui.painter().galley(Pos2::new(rect.left() + 46.0, rect.center().y - text.size().y * 0.5), text, c(t.text));
        if resp.clicked() {
            let n = THEMES.len();
            if let Some(k) = (1..n).map(|d| (self.theme + d) % n).find(|&k| self.cycle[k]) { self.set_theme(k, &ctx); }
        }
        egui::Popup::from_response(&resp).open_memory(resp.secondary_clicked().then_some(egui::SetOpenCommand::Toggle)).align(egui::RectAlign::BOTTOM_END).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
            let mut save = false;
            ui.spacing_mut().item_spacing = Vec2::splat(6.0);
            for row in 0..THEMES.len().div_ceil(2) { ui.horizontal(|ui| {
                for k in (row * 2..row * 2 + 2).filter(|&k| k < THEMES.len()) {
                    let now = &THEMES[self.theme];
                    let (r, card) = ui.allocate_exact_size(Vec2::new(196.0, 40.0), Sense::click());
                    if card.hovered() { ui.painter().rect_filled(r, 6, c(now.widget)); }
                    let edge = if k == self.theme { Stroke::new(2.0, c(now.text)) } else { Stroke::new(1.0, c(now.text).gamma_multiply(0.3)) };
                    ui.painter().rect_stroke(r, 6, edge, egui::StrokeKind::Inside);
                    swatch(ui.painter(), Rect::from_min_size(r.min + Vec2::splat(5.0), Vec2::new(42.0, 30.0)), k);
                    ui.painter().text(Pos2::new(r.left() + 56.0, r.center().y), egui::Align2::LEFT_CENTER, THEMES[k].name, egui::FontId::proportional(14.5), c(now.text));
                    let hit = Rect::from_min_max(Pos2::new(r.right() - 42.0, r.top()), r.max);
                    let tick = ui.interact(hit, ui.scope_id().with(("tick", k)), Sense::click()).on_hover_text("Include when clicking through themes");
                    if tick.clicked() { self.cycle[k] = !self.cycle[k]; save = true; }
                    let b = Rect::from_center_size(hit.center(), Vec2::splat(19.0));
                    let on = self.cycle[k];
                    ui.painter().rect(b, 4, if on { c(now.accent) } else { c(now.widget) }, Stroke::new(1.0, c(now.text).gamma_multiply(if tick.hovered() { 1.0 } else { 0.5 })), egui::StrokeKind::Inside);
                    if on {
                        // Dark or light mark, whichever reads better on the accent.
                        let [x, y, z] = now.accent.map(|v| v as u32);
                        let mark = if x * 3 + y * 6 + z > 1300 { Color32::from_gray(20) } else { Color32::WHITE };
                        ui.painter().add(egui::Shape::line([(-5.0, 0.5), (-1.5, 4.0), (5.5, -4.0)].map(|(x, y)| b.center() + Vec2::new(x, y)).to_vec(), Stroke::new(2.4, mark)));
                    }
                    if card.clicked() { self.set_theme(k, &ctx); }
                }
            }); }
            ui.horizontal(|ui| {
                if ui.button("Tick all").clicked() { self.cycle = [true; THEMES.len()]; save = true; }
                if ui.button("Only Light and Dark").clicked() { self.cycle = std::array::from_fn(|i| i < 2); save = true; }
            });
            if save { self.save_settings(); }
        });
        resp.on_hover_text("Click for the next theme, right click to choose");
    }

    fn help_windows(&mut self, ctx: &egui::Context) {
        egui::Window::new("Keyboard Shortcuts").open(&mut self.shortcuts_open).collapsible(false).resizable(false).pivot(egui::Align2::CENTER_CENTER).default_pos(ctx.content_rect().center()).show(ctx, |ui| {
            egui::Grid::new("keys").num_columns(2).striped(true).spacing([28.0, 6.0]).show(ui, |ui| {
                for (k, v) in [("Left drag", "Orbit, or move a model"), ("Right drag", "Pan"), ("Middle drag", "Look around"), ("Wheel", "Zoom"), ("Double-click a plate", "Centre it"), ("Shift + WASD, QE", "Move the camera"),
                    ("Ctrl + click", "Add to selection"), ("Shift + drag", "Box select"), ("Shift while rotating", "45° steps"), ("Z", "View All"), ("G", "Snap to grid"), ("M, R, S, F, A", "Move, rotate, scale, lay on face, arrange"),
                    ("Ctrl + C, X, V", "Copy, cut, paste"), ("Ctrl + Z, Y", "Undo, redo"), ("Delete", "Delete"), ("Ctrl + A, Esc", "Select all, none"), ("Ctrl + N, O, I", "New, open, import STL"), ("Ctrl + S", "Save")] {
                    ui.strong(k); ui.label(v); ui.end_row();
                }
            });
        });
        egui::Window::new("About").open(&mut self.about_open).collapsible(false).resizable(false).pivot(egui::Align2::CENTER_CENTER).default_pos(ctx.content_rect().center()).show(ctx, |ui| {
            ui.heading("Plate Arranger");
            ui.label(concat!("Version ", env!("CARGO_PKG_VERSION")));
        });
    }

    fn toolbar(&mut self, ctx: &egui::Context, rect: Rect) {
        let labels = rect.width() > 960.0;
        let shown = egui::Area::new(egui::Id::unique("toolbar")).pivot(egui::Align2::CENTER_TOP).fixed_pos(rect.center_top() + Vec2::new(0.0, 12.0)).show(ctx, |ui| {
            egui::Frame::popup(ui.style()).inner_margin(6).show(ui, |ui| {
                let (free, open) = (self.busy.is_none(), self.project.is_some());
                let n = self.selection().len();
                ui.spacing_mut().item_spacing.x = 3.0;
                ui.horizontal(|ui| {
                    let b = |ui: &mut egui::Ui, icon, label: &str, tip: &str, on: bool, sel: bool| icon_button(ui, icon, label, tip, labels, on, sel).clicked();
                    if b(ui, Icon::Undo, "Undo", "Undo (Ctrl+Z)", !self.undo.is_empty(), false) { self.undo(); }
                    if b(ui, Icon::Redo, "Redo", "Redo (Ctrl+Y)", !self.redo.is_empty(), false) { self.redo(); }
                    ui.separator();
                    for (tool, icon, label, tip) in [(Tool::Move, Icon::Move, "&Move", "Move (M)"), (Tool::Rotate, Icon::Rotate, "&Rotate", "Rotate (R)"), (Tool::Scale, Icon::Scale, "&Scale", "Scale (S)"), (Tool::Face, Icon::Face, "Lay On &Face", "Lay On Face (F)"), (Tool::Arrange, Icon::Arrange, "&Arrange", "Arrange (A)")] {
                        if b(ui, icon, label, tip, true, self.tool == tool) { self.tool = tool; }
                    }
                    ui.separator();
                    if b(ui, Icon::Merge, "Merge", "Merge", free && n > 1, false) { self.merge(); }
                    if b(ui, Icon::Split, "Split", "Split", free && n == 1, false) { self.split(); }
                    if b(ui, Icon::Snap, "Snap To Plate", "Snap To Plate", n > 0, false) { self.drop_to_bed(); }
                    ui.separator();
                    let tip = format!("Snap To Grid, {} mm (G)", self.step);
                    if b(ui, Icon::Grid, "Snap To &Grid", &tip, true, self.snap) { self.snap = !self.snap; self.save_settings(); }
                    if b(ui, Icon::Plate, "Add Plate", "Add Plate", free && open, false) { self.add_plate(); }
                });
            });
        }).response.rect;
        self.toolbar_end = shown.max;
    }

    /// Pinned top right; drops below the toolbar when the window is too narrow for both.
    fn panel_at(&self, ctx: &egui::Context, rect: Rect) -> Vec2 {
        let y = if self.toolbar_end.x > rect.right() - self.panel_width - 28.0 { self.toolbar_end.y - rect.top() + 12.0 } else { 36.0 };
        Vec2::new(rect.right() - ctx.content_rect().right() - 16.0, rect.top() - ctx.content_rect().top() + y)
    }

    fn arrange_window(&mut self, ctx: &egui::Context, rect: Rect) {
        let ids = self.selection();
        let Some(p) = &self.project else { return };
        let looked_at = self.current_plate();
        let scope = if ids.is_empty() && self.scope == Scope::Selected { Scope::Plate } else { self.scope };
        let (chosen, plate): (Vec<usize>, usize) = match scope {
            Scope::Selected => (ids.clone(), p.objects[ids[0]].plate.unwrap_or(looked_at)),
            Scope::Plate => ((0..p.objects.len()).filter(|&i| p.objects[i].plate == Some(looked_at)).collect(), looked_at),
            Scope::All => ((0..p.objects.len()).collect(), 0),
        };
        enum Act { Rows, Compact, Fill(Option<usize>), Align(usize, i32), Spread(usize) }
        let mut act = None;
        let mut save = false;
        let free = self.busy.is_none();
        let offset = self.panel_at(ctx, rect);
        let shown = egui::Window::new("Arrange").id(egui::Id::unique("arrange")).collapsible(false).resizable(false).anchor(egui::Align2::RIGHT_TOP, offset).show(ctx, |ui| {
            ui.set_width(330.0);
            ui.horizontal(|ui| {
                let mut now = scope;
                ui.add_enabled_ui(!ids.is_empty(), |ui| ui.selectable_value(&mut now, Scope::Selected, format!("Selected ({})", ids.len())));
                ui.selectable_value(&mut now, Scope::Plate, format!("Plate {}", looked_at + 1));
                ui.selectable_value(&mut now, Scope::All, "All plates");
                if now != scope { self.scope = now; }
            });
            ui.horizontal(|ui| {
                ui.label("Spacing");
                save |= ui.add_sized([72.0, 26.0], egui::DragValue::new(&mut self.gap).speed(0.1).range(0.0..=50.0).fixed_decimals(1).suffix(" mm")).changed();
                save |= ui.checkbox(&mut self.same_way, "Same direction").on_hover_text("Turns every model to match the first one's rotation").changed();
            });
            ui.add_enabled_ui(free && !chosen.is_empty(), |ui| ui.columns(2, |c| {
                if c[0].add_sized([c[0].available_width(), 32.0], egui::Button::new("Neat rows")).clicked() { act = Some(Act::Rows); }
                if c[1].add_sized([c[1].available_width(), 32.0], egui::Button::new("Compact")).clicked() { act = Some(Act::Compact); }
            }));
            ui.separator();
            ui.strong("Copies");
            ui.add_enabled_ui(free && ids.len() == 1, |ui| ui.horizontal(|ui| {
                ui.label("Total");
                ui.add_sized([64.0, 26.0], egui::DragValue::new(&mut self.copies).range(2..=500));
                if ui.button("Make copies").clicked() { act = Some(Act::Fill(Some(self.copies))); }
                if ui.button("Fill plate").clicked() { act = Some(Act::Fill(None)); }
            }));
            ui.separator();
            ui.strong("Align");
            ui.add_enabled_ui(free && ids.len() > 1, |ui| egui::Grid::new("align").num_columns(5).show(ui, |ui| {
                for (axis, name, words) in [(0, "X", ["Left", "Centre", "Right"]), (1, "Y", ["Front", "Centre", "Back"])] {
                    ui.colored_label(AXIS_COLORS[axis], name);
                    for (k, w) in words.iter().enumerate() { if ui.button(*w).clicked() { act = Some(Act::Align(axis, k as i32 - 1)); } }
                    if ui.add_enabled(ids.len() > 2, egui::Button::new("Even gaps")).clicked() { act = Some(Act::Spread(axis)); }
                    ui.end_row();
                }
            }));
        });
        if let Some(s) = shown { self.panel_width = s.response.rect.width(); }
        if save { self.save_settings(); }
        let Some(act) = act else { return };
        let opt = layout::Options { gap: self.gap, same_way: self.same_way, grid: self.snap.then_some(self.step) };
        let plates = |n: usize| if n > 1 { format!(" on {n} plates") } else { String::new() };
        match act {
            Act::Rows => self.rearrange(|p| p.neat_rows(&chosen, plate, &opt).map(|n| format!("Arranged {}{}", count(chosen.len()), plates(n)))),
            Act::Compact => self.rearrange(|p| p.compact(&chosen, plate, &opt).map(|n| format!("Arranged {}{}", count(chosen.len()), plates(n)))),
            Act::Fill(n) => {
                let plate = self.project.as_ref().and_then(|p| p.objects[ids[0]].plate).unwrap_or(looked_at);
                self.rearrange(|p| {
                    let n = n.unwrap_or_else(|| p.capacity(ids[0], plate, &opt));
                    if n < 2 { return Err("No room for more on this plate".into()); }
                    p.fill(ids[0], n, plate, &opt).map(|v| format!("{} of this model", v.len()))
                });
            }
            Act::Align(axis, side) => { self.rearrange(|p| { p.align(&ids, axis, side); Ok("Aligned".into()) }); self.settle(&ids, false); }
            Act::Spread(axis) => { self.rearrange(|p| { p.distribute(&ids, axis); Ok("Gaps evened".into()) }); self.settle(&ids, false); }
        }
    }

    /// Numeric settings for the active tool, after Bambu Studio's.
    fn tool_window(&mut self, ctx: &egui::Context, rect: Rect) {
        if self.tool == Tool::Arrange { return self.arrange_window(ctx, rect); }
        let ids = self.selection();
        let Some(p) = &self.project else { return };
        if ids.is_empty() && self.tool != Tool::Face { return; }
        let single = (ids.len() == 1).then(|| p.objects[ids[0]].clone());
        let origin = single.as_ref().and_then(|o| o.plate).map(|k| p.plate_origin(k)).unwrap_or_default();
        let pivot = self.pivot().unwrap_or_default();
        let title = match self.tool { Tool::Move => "Move", Tool::Rotate => "Rotate", Tool::Scale => "Scale", Tool::Face | Tool::Arrange => "Lay On Face" };

        enum Edit { Shift(DVec3), Turn(usize, f64), Rotation(DQuat), Scale(DVec3), Uniform(f64), Reset }
        let mut edit = None;
        let mut focused = false;
        let mut uniform = self.uniform;
        let field = |ui: &mut egui::Ui, v: &mut f64, speed: f64, focused: &mut bool| {
            let r = ui.add_sized([72.0, 26.0], egui::DragValue::new(v).speed(speed).fixed_decimals(2).update_while_editing(false));
            *focused |= r.has_focus() || r.dragged();
            r.changed()
        };
        let header = |ui: &mut egui::Ui, text: &str| {
            ui.label(text);
            for (axis, col) in ["X", "Y", "Z"].iter().zip(AXIS_COLORS) { ui.vertical_centered(|ui| ui.colored_label(col, *axis)); }
            ui.end_row();
        };
        let offset = self.panel_at(ctx, rect);
        let shown = egui::Window::new(title).id(egui::Id::unique("tool")).collapsible(false).resizable(false)
            .anchor(egui::Align2::RIGHT_TOP, offset).show(ctx, |ui| {
            egui::Grid::new("fields").num_columns(5).show(ui, |ui| match self.tool {
                Tool::Move => {
                    header(ui, "World coordinates");
                    let now = single.as_ref().map(|o| o.center()).unwrap_or(pivot) - origin;
                    let mut v = now;
                    ui.label("Position");
                    for k in 0..3 { if field(ui, &mut v[k], 0.2, &mut focused) { edit = Some(Edit::Shift(v - now)); } }
                    ui.label("mm");
                }
                Tool::Rotate => {
                    header(ui, "World coordinates");
                    ui.label("Rotate (relative)");
                    for k in 0..3 {
                        let mut v = 0.0;
                        if field(ui, &mut v, 0.5, &mut focused) && v != 0.0 { edit = Some(Edit::Turn(k, v)); }
                    }
                    ui.label("°");
                    ui.end_row();
                    if let Some(o) = &single {
                        let (_, q, _) = o.xf.to_scale_rotation_translation();
                        let (z, y, x) = q.to_euler(EulerRot::ZYX);
                        let mut v = DVec3::new(x.to_degrees(), y.to_degrees(), z.to_degrees());
                        for k in 0..3 { if v[k].abs() < 0.005 { v[k] = 0.0; } }
                        ui.label("Rotate (absolute)");
                        for k in 0..3 {
                            if field(ui, &mut v[k], 0.5, &mut focused) {
                                edit = Some(Edit::Rotation(DQuat::from_euler(EulerRot::ZYX, v.z.to_radians(), v.y.to_radians(), v.x.to_radians())));
                            }
                        }
                        ui.label("°");
                    }
                }
                Tool::Scale => {
                    header(ui, "Object coordinates");
                    let scale = single.as_ref().map(|o| o.xf.to_scale_rotation_translation().0.abs()).unwrap_or(DVec3::ONE);
                    let mut percent = scale * 100.0;
                    ui.label("Scale");
                    for k in 0..3 {
                        let old = percent[k];
                        if field(ui, &mut percent[k], 0.5, &mut focused) && percent[k] > 0.1 {
                            let f = percent[k] / old;
                            edit = Some(if uniform || single.is_none() { Edit::Uniform(f) } else { let mut s = DVec3::ONE; s[k] = f; Edit::Scale(s) });
                        }
                    }
                    ui.label("%");
                    ui.end_row();
                    if let Some(o) = &single {
                        let mut size = (o.mesh.hi - o.mesh.lo).as_dvec3() * scale;
                        ui.label("Size");
                        for k in 0..3 {
                            let old = size[k];
                            if field(ui, &mut size[k], 0.1, &mut focused) && size[k] > 0.05 && old > 0.0 {
                                let f = size[k] / old;
                                edit = Some(if uniform { Edit::Uniform(f) } else { let mut s = DVec3::ONE; s[k] = f; Edit::Scale(s) });
                            }
                        }
                        ui.label("mm");
                    }
                }
                Tool::Face | Tool::Arrange => {
                    ui.label(if single.is_some() { "Click a highlighted face to put it on the plate." } else { "Select one object." });
                }
            });
            if self.tool == Tool::Scale { ui.checkbox(&mut uniform, "uniform scale"); }
            if let Some(o) = &single {
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label(&o.name);
                    if ui.button("Rename").clicked() { self.renaming = Some((Renaming::Object(ids[0]), o.name.clone())); }
                    if matches!(self.tool, Tool::Rotate | Tool::Scale) && ui.button("Reset").clicked() { edit = Some(Edit::Reset); }
                });
            } else if !ids.is_empty() {
                ui.label(format!("{} objects selected", ids.len()));
            }
        });
        if let Some(s) = shown { self.panel_width = s.response.rect.width(); }
        self.uniform = uniform;

        if let Some(edit) = edit {
            // One undo step per drag or typed value.
            if !self.editing { self.checkpoint(); self.editing = true; }
            let tool = self.tool;
            let p = self.project.as_mut().unwrap();
            for &i in &ids {
                let o = &mut p.objects[i];
                let c = o.center();
                let about = |m: DMat4| DMat4::from_translation(pivot) * m * DMat4::from_translation(-pivot);
                let local = ((o.mesh.lo + o.mesh.hi) * 0.5).as_dvec3();
                let own = |s: DVec3| DMat4::from_translation(local) * DMat4::from_scale(s) * DMat4::from_translation(-local);
                let (scale, _, at) = o.xf.to_scale_rotation_translation();
                o.xf = match &edit {
                    Edit::Shift(d) => DMat4::from_translation(*d) * o.xf,
                    Edit::Turn(k, deg) => about(DMat4::from_axis_angle(AXES[*k], deg.to_radians())) * o.xf,
                    Edit::Rotation(q) => DMat4::from_scale_rotation_translation(scale, *q, at),
                    Edit::Scale(s) => o.xf * own(*s),
                    Edit::Uniform(f) => about(DMat4::from_scale(DVec3::splat(*f))) * o.xf,
                    Edit::Reset if tool == Tool::Rotate => DMat4::from_scale_rotation_translation(scale, DQuat::IDENTITY, at),
                    Edit::Reset => o.xf * own(scale.recip()),
                };
                if matches!(edit, Edit::Rotation(_) | Edit::Reset) {
                    o.update_bounds();
                    let d = c - o.center();
                    o.xf = DMat4::from_translation(DVec3::new(d.x, d.y, 0.0)) * o.xf;
                }
            }
            self.settle(&ids, tool != Tool::Move);
        }
        if !focused && !ctx.input(|i| i.pointer.any_down()) { self.editing = false; }
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() || self.renaming.is_some() { return; }
        // Read modifiers from each key event: in a slow frame Ctrl may already be up again.
        for e in ctx.input(|i| i.events.clone()) {
            match e {
                egui::Event::Copy => self.copy(ctx),
                egui::Event::Cut => { self.copy(ctx); self.delete_selected(); }
                egui::Event::Paste(_) => self.paste(),
                egui::Event::Key { key, pressed: true, repeat, modifiers: m, .. } => {
                    if repeat && !matches!(key, Key::Z | Key::Y) { continue; }
                    match (m.command, m.shift, key) {
                        (true, false, Key::Z) => self.undo(),
                        (true, true, Key::Z) | (true, _, Key::Y) => self.redo(),
                        (true, _, Key::N) => self.new_project(),
                        (true, _, Key::A) => self.selected.iter_mut().for_each(|x| *x = true),
                        (true, true, Key::S) => self.save_as(ctx),
                        (true, false, Key::S) => self.save(ctx),
                        (true, _, Key::O) => self.open_dialog(ctx),
                        (true, _, Key::I) => self.import_dialog(ctx),
                        (true, ..) => {}
                        (_, _, Key::Delete | Key::Backspace) => self.delete_selected(),
                        (_, _, Key::Escape) => self.selected.iter_mut().for_each(|x| *x = false),
                        (_, _, Key::F1) => self.shortcuts_open = !self.shortcuts_open,
                        (_, false, Key::G) => { self.snap = !self.snap; self.save_settings(); }
                        (_, false, Key::Z) => self.fit(None),
                        (_, false, Key::M) => self.tool = Tool::Move,
                        (_, false, Key::R) => self.tool = Tool::Rotate,
                        (_, false, Key::S) => self.tool = Tool::Scale,
                        (_, false, Key::F) => self.tool = Tool::Face,
                        (_, false, Key::A) => self.tool = Tool::Arrange,
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        let Some(p) = &self.project else { return };
        let mut focus = None;
        let (mut add, mut remove) = (false, None);
        ui.strong("Plates");
        for i in 0..p.plate_names.len() {
            let n = p.objects.iter().filter(|o| o.plate == Some(i)).count();
            let name = if p.plate_names[i].is_empty() { format!("Plate {}", i + 1) } else { p.plate_names[i].clone() };
            ui.horizontal(|ui| {
                if ui.button(format!("{name}  ({n})")).clicked() { focus = Some(i); }
                if p.plate_names.len() > 1 && ui.small_button("×").on_hover_text("Remove plate (objects are kept)").clicked() { remove = Some(i); }
            });
        }
        if ui.button("+ Add Plate").clicked() { add = true; }
        let off = p.objects.iter().filter(|o| o.plate.is_none()).count();
        if off > 0 { ui.colored_label(Color32::from_rgb(230, 80, 80), format!("{off} off every plate")); }
        ui.separator();
        ui.strong(format!("Objects ({} selected)", self.selection().len()));
        let mut click = None;
        let mut rename = None;
        let row = ui.spacing().interact_size.y;
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
        egui::ScrollArea::vertical().auto_shrink(false).show_rows(ui, row, p.objects.len(), |ui, range| {
            for i in range {
                let r = ui.selectable_label(self.selected[i], &p.objects[i].name).on_hover_text("Double-click to rename");
                if r.double_clicked() { rename = Some((Renaming::Object(i), p.objects[i].name.clone())); }
                else if r.clicked() { click = Some(i); }
            }
        });
        if let Some(i) = click {
            if !ui.input(|x| x.modifiers.command) { self.selected.iter_mut().for_each(|s| *s = false); }
            self.selected[i] = !self.selected[i];
        }
        if rename.is_some() { self.renaming = rename; }
        if let Some(i) = focus { self.selected.iter_mut().for_each(|s| *s = false); self.fit(Some(i)); }
        if add { self.add_plate(); }
        if let Some(i) = remove { self.remove_plate(i); }
    }
}

fn count(n: usize) -> String { format!("{n} model{}", if n == 1 { "" } else { "s" }) }

fn t_accent(theme: usize) -> [u8; 3] { THEMES[theme].accent }

/// Largest flat areas of the convex hull, biggest first.
fn hull_faces(points: &[[f32; 3]]) -> Vec<(Vec3, Vec<[Vec3; 3]>)> {
    // Extreme points in many directions describe the hull well and keep it fast.
    let mut keep = std::collections::BTreeSet::new();
    let n = 1200;
    for k in 0..n {
        let z = 1.0 - 2.0 * (k as f32 + 0.5) / n as f32;
        let (r, a) = ((1.0 - z * z).sqrt(), k as f32 * 2.399963);
        let d = Vec3::new(r * a.cos(), r * a.sin(), z);
        if let Some((i, _)) = points.iter().enumerate().max_by(|a, b| Vec3::from_array(*a.1).dot(d).total_cmp(&Vec3::from_array(*b.1).dot(d))) { keep.insert(i); }
    }
    for d in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z] {
        // All corners of axis-aligned flats.
        let top = points.iter().map(|p| Vec3::from_array(*p).dot(d)).fold(f32::MIN, f32::max);
        let flat: Vec<usize> = (0..points.len()).filter(|&i| Vec3::from_array(points[i]).dot(d) > top - 0.01).collect();
        for u in 0..16 {
            let a = u as f32 / 16.0 * std::f32::consts::TAU;
            let e = d.any_orthonormal_vector();
            let dir = e * a.cos() + d.cross(e) * a.sin();
            if let Some(&i) = flat.iter().max_by(|&&a, &&b| Vec3::from_array(points[a]).dot(dir).total_cmp(&Vec3::from_array(points[b]).dot(dir))) { keep.insert(i); }
        }
    }
    let input: Vec<Vec<f64>> = keep.iter().map(|&i| points[i].iter().map(|&x| x as f64).collect()).collect();
    let hull = std::panic::catch_unwind(|| chull::ConvexHullWrapper::try_new(&input, Some(100_000)).ok().map(|h| h.vertices_indices()));
    let Ok(Some((v, idx))) = hull else { return Vec::new() };
    let v: Vec<Vec3> = v.iter().map(|p| Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32)).collect();
    let centre = v.iter().copied().sum::<Vec3>() / v.len().max(1) as f32;
    let mut tris: Vec<(f32, Vec3, [Vec3; 3])> = idx.chunks_exact(3).filter_map(|t| {
        let mut t = [v[t[0]], v[t[1]], v[t[2]]];
        let mut n = (t[1] - t[0]).cross(t[2] - t[0]);
        if n.dot(t[0] - centre) < 0.0 { t.swap(1, 2); n = -n; }
        let area = n.length() * 0.5;
        (area > 1e-6).then(|| (area, n.normalize(), t))
    }).collect();
    tris.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut faces: Vec<(f32, Vec3, Vec<[Vec3; 3]>)> = Vec::new();
    for (area, n, t) in tris {
        match faces.iter_mut().find(|f| f.1.dot(n) > 0.9975) {
            Some(f) => { f.0 += area; f.2.push(t); }
            None => faces.push((area, n, vec![t])),
        }
    }
    faces.sort_by(|a, b| b.0.total_cmp(&a.0));
    let floor = faces.first().map(|f| f.0 * 0.04).unwrap_or(0.0);
    faces.into_iter().filter(|f| f.0 >= floor).take(40).map(|f| (f.1, f.2)).collect()
}

fn confirm(text: &str) -> bool {
    rfd::MessageDialog::new().set_title("Plate Arranger").set_description(text).set_buttons(rfd::MessageButtons::YesNo).show() == rfd::MessageDialogResult::Yes
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.receive(ui);
        if ctx.input(|i| i.viewport().close_requested()) && self.has_changes() && !confirm("Close and lose unsaved changes?") {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
        }
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        let is = |p: &PathBuf, e: &str| p.extension().is_some_and(|x| x.eq_ignore_ascii_case(e));
        if let Some(p) = dropped.iter().find(|p| is(p, "3mf")) {
            if !self.has_changes() || confirm("Open another file and lose unsaved changes?") { self.load(p.clone(), &ctx); }
        }
        self.queue.extend(dropped.into_iter().filter(|p| is(p, "stl")));
        if self.busy.is_none() && !self.queue.is_empty() {
            let q = std::mem::take(&mut self.queue);
            self.import(q, &ctx);
        }
        if matches!(self.drag, Drag::None) { self.shortcuts(&ctx); }
        self.autosave(&ctx);
        self.check_touching(&ctx);

        let title = match &self.project {
            Some(_) => format!("{}{} - Plate Arranger", if self.has_changes() { "*" } else { "" }, self.path.file_stem().unwrap_or_default().to_string_lossy()),
            None => "Plate Arranger".into(),
        };
        if title != self.title { ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone())); self.title = title; }
        egui::Panel::top("menu").show(ui, |ui| self.menu_bar(ui));
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.horizontal(|ui| {
                if let Some(b) = self.busy {
                    ui.spinner();
                    let total = self.progress.1.load(Ordering::Relaxed);
                    if b == "Loading" && total > 0 {
                        ui.add(egui::ProgressBar::new(self.progress.0.load(Ordering::Relaxed) as f32 / total as f32).desired_width(220.0));
                    }
                    ui.label(b);
                    ctx.request_repaint_after(std::time::Duration::from_millis(100));
                } else {
                    ui.label(&self.status);
                }
            });
        });
        if self.project.is_some() {
            egui::Panel::right("side").default_size(230.0).show(ui, |ui| self.side_panel(ui));
        }
        egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| self.viewport(ui));
    }

    fn on_exit(&mut self) {
        self.drop_autosave();
        if let Some(d) = data_dir() { self._lock = None; let _ = std::fs::remove_file(d.join(format!("session-{}.lock", std::process::id()))); }
    }
}
