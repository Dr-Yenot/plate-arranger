//! Bambu/Orca 3MF loading and saving. Saving rewrites only transforms and plate membership;
//! every other zip entry is copied byte for byte.
use glam::{DMat4, DVec3, Vec3};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::io::{Cursor, Read, Write as _};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use zip::{write::SimpleFileOptions, ZipArchive, ZipWriter};

pub type Res<T> = Result<T, String>;
fn err<E: std::fmt::Display>(e: E) -> String { e.to_string() }
const MAIN: &str = "3D/3dmodel.model";
const SETTINGS: &str = "Metadata/model_settings.config";
const CUT: &str = "Metadata/cut_information.xml";
const RELS: &str = "3D/_rels/3dmodel.model.rels";


#[derive(Clone)]
pub struct Part {
    pub raw: Arc<Raw>,
    pub xf: DMat4,
    pub id: u32,
    pub name: String,
    pub subtype: String,
    /// Other per-part settings, verbatim.
    pub meta: String,
}
impl Part {
    fn visible(&self) -> bool { self.subtype == "normal_part" }
}

pub struct Mesh {
    pub parts: Vec<Part>,
    /// Lightweight display copy (object space).
    pub pos: Vec<[f32; 3]>,
    pub idx: Vec<u32>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub tris: usize,
    pub lo: Vec3,
    pub hi: Vec3,
}

#[derive(Clone)]
pub struct Obj {
    pub object_id: u32,
    pub instance: u32,
    pub name: String,
    pub orig_name: String,
    /// Other per-object settings, verbatim.
    pub meta: String,
    pub mesh: Arc<Mesh>,
    /// File ids of the mesh's parts; copies share the mesh but not these.
    pub part_ids: Vec<u32>,
    pub xf: DMat4,
    pub orig: DMat4,
    pub plate: Option<usize>,
    pub orig_plate: Option<usize>,
    pub lo: DVec3,
    pub hi: DVec3,
}

impl Obj {
    /// Exact world bounds from the full-resolution vertices.
    pub fn update_bounds(&mut self) {
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for part in self.mesh.parts.iter().filter(|p| p.visible()) {
            let m = (self.xf * part.xf).as_mat4();
            for p in &part.raw.v {
                let w = m.transform_point3(Vec3::from_array(*p));
                lo = lo.min(w);
                hi = hi.max(w);
            }
        }
        self.lo = lo.as_dvec3();
        self.hi = hi.as_dvec3();
    }
    pub fn center(&self) -> DVec3 { (self.lo + self.hi) * 0.5 }
    fn parts(&self) -> impl Iterator<Item = (u32, &Part)> { self.part_ids.iter().copied().zip(&self.mesh.parts) }
    pub fn shift(&mut self, d: DVec3) {
        self.xf = DMat4::from_translation(d) * self.xf;
        self.lo += d;
        self.hi += d;
    }
    fn drop_to_bed(&mut self) {
        self.update_bounds();
        self.xf = DMat4::from_translation(DVec3::new(0.0, 0.0, -self.lo.z)) * self.xf;
        self.update_bounds();
    }
}

pub struct Project {
    pub source: Arc<Vec<u8>>,
    pub objects: Vec<Obj>,
    pub plate_names: Vec<String>,
    pub orig_plate_names: Vec<String>,
    pub size: DVec3,
    /// Object ids present in the source file.
    pub original: HashSet<u32>,
    pub next_id: u32,
    /// For each plate, the source plate it came from (None if added here).
    pub plate_src: Vec<Option<usize>>,
    /// (object id, instance) of everything placed in the source file.
    pub orig_items: HashSet<(u32, u32)>,
}

impl Project {
    pub fn plate_origin(&self, i: usize) -> DVec3 {
        let n = self.plate_names.len().max(1) as f64;
        let root = n.sqrt();
        let cols = if root > root.round() { root.round() + 1.0 } else { root.round() } as usize;
        // Bambu spaces plates 1.2 plate widths apart, rows running towards -Y.
        DVec3::new((i % cols) as f64 * self.size.x * 1.2, -((i / cols) as f64) * self.size.y * 1.2, 0.0)
    }
    pub fn plate_at(&self, p: DVec3) -> Option<usize> {
        (0..self.plate_names.len()).find(|&i| {
            let o = self.plate_origin(i);
            p.x >= o.x && p.x <= o.x + self.size.x && p.y >= o.y && p.y <= o.y + self.size.y
        })
    }
    pub fn plates_changed(&self) -> bool { plates_changed(&self.plate_src, self.orig_plate_names.len()) }

    pub fn add_plate(&mut self) {
        let map: Vec<Option<usize>> = (0..self.plate_names.len()).map(Some).collect();
        self.reflow(&map, |p| { p.plate_names.push(String::new()); p.plate_src.push(None); });
    }

    /// Remove a plate. Its objects are set down left of the grid, not deleted.
    pub fn remove_plate(&mut self, i: usize) {
        let n = self.plate_names.len();
        if n < 2 || i >= n { return; }
        let map: Vec<Option<usize>> = (0..n).map(|k| (k != i).then(|| k - (k > i) as usize)).collect();
        self.reflow(&map, |p| { p.plate_names.remove(i); p.plate_src.remove(i); });
    }

    /// The grid layout depends on the plate count, so objects travel with their plate.
    fn reflow(&mut self, map: &[Option<usize>], change: impl FnOnce(&mut Self)) {
        let old: Vec<DVec3> = (0..self.plate_names.len()).map(|i| self.plate_origin(i)).collect();
        change(self);
        let aside = DVec3::new(-self.size.x * 1.2, 0.0, 0.0);
        for k in 0..self.objects.len() {
            let Some(i) = self.objects[k].plate else { continue };
            let new = map[i];
            let shift = new.map_or(aside, |j| self.plate_origin(j)) - old[i];
            let o = &mut self.objects[k];
            o.plate = new;
            if shift != DVec3::ZERO {
                o.xf = DMat4::from_translation(shift) * o.xf;
                o.update_bounds();
            }
        }
    }

    pub fn outside(&self, o: &Obj) -> bool {
        let Some(i) = o.plate else { return true };
        let p = self.plate_origin(i);
        let e = 0.01;
        o.lo.x < p.x - e || o.lo.y < p.y - e || o.hi.x > p.x + self.size.x + e || o.hi.y > p.y + self.size.y + e || o.hi.z > self.size.z + e
    }
    fn new_id(&mut self) -> u32 {
        self.next_id += 1;
        self.next_id - 1
    }
    fn make_obj(&self, id: u32, name: String, meta: String, parts: Vec<Part>, xf: DMat4) -> Obj {
        let part_ids = parts.iter().map(|p| p.id).collect();
        let mesh = Arc::new(build_mesh(parts, 120_000));
        let mut o = Obj { part_ids, object_id: id, instance: 0, orig_name: name.clone(), name, meta, mesh, xf, orig: xf, plate: None, orig_plate: None, lo: DVec3::ZERO, hi: DVec3::ZERO };
        o.update_bounds();
        o.plate = self.plate_at(o.center());
        o
    }

    /// Place an imported mesh on a free spot of `plate`.
    pub fn add_mesh(&mut self, m: Imported, plate: usize) -> usize {
        let part_id = self.new_id();
        let id = self.new_id();
        let part = Part { raw: m.raw, xf: DMat4::IDENTITY, id: part_id, name: m.name.clone(), subtype: "normal_part".into(),
            meta: format!("<metadata key=\"source_file\" value=\"{}\"/>\n", escape(&m.name)) };
        let mut o = self.make_obj(id, m.name, "<metadata key=\"extruder\" value=\"1\"/>\n".into(), vec![part], DMat4::IDENTITY);
        let half = (o.hi - o.lo) * 0.5;
        let origin = self.plate_origin(plate);
        let mid = origin + self.size * 0.5;
        // Search outwards from the plate centre for a gap.
        let mut spots = Vec::new();
        let (nx, ny) = ((self.size.x / 4.0) as i32, (self.size.y / 4.0) as i32);
        for i in 0..=nx {
            for j in 0..=ny {
                let p = DVec3::new(origin.x + i as f64 * 4.0, origin.y + j as f64 * 4.0, 0.0);
                if p.x - half.x >= origin.x && p.x + half.x <= origin.x + self.size.x && p.y - half.y >= origin.y && p.y + half.y <= origin.y + self.size.y {
                    spots.push(p);
                }
            }
        }
        spots.sort_by(|a, b| (a.truncate() - mid.truncate()).length_squared().total_cmp(&(b.truncate() - mid.truncate()).length_squared()));
        let free = spots.iter().find(|p| self.objects.iter().filter(|q| q.plate == Some(plate)).all(|q| {
            p.x + half.x + 2.0 < q.lo.x || p.x - half.x - 2.0 > q.hi.x || p.y + half.y + 2.0 < q.lo.y || p.y - half.y - 2.0 > q.hi.y
        }));
        let at = free.copied().unwrap_or(mid);
        let c = o.center();
        o.xf = DMat4::from_translation(DVec3::new(at.x - c.x, at.y - c.y, -o.lo.z));
        o.orig = o.xf;
        o.update_bounds();
        o.plate = Some(plate);
        self.objects.push(o);
        self.objects.len() - 1
    }

    /// How far to move a group so it lands on a free spot. Spots are `step` apart;
    /// `near` picks the closest to a point, otherwise `plate` is filled from its centre first.
    fn free_spot(&self, group: &[Obj], step: f64, gap: f64, near: Option<DVec3>, plate: usize) -> Option<DVec3> {
        let lo = group.iter().fold(DVec3::splat(f64::MAX), |a, o| a.min(o.lo));
        let hi = group.iter().fold(DVec3::splat(f64::MIN), |a, o| a.max(o.hi));
        let (c, half, e) = ((lo + hi) * 0.5, (hi - lo) * 0.5, 0.01);
        let mut spots = Vec::new();
        for i in 0..self.plate_names.len() {
            let o = self.plate_origin(i);
            let goal = near.unwrap_or(o + self.size * 0.5);
            let rank = if near.is_none() && i != plate { 1e9 * (1 + i) as f64 } else { 0.0 };
            for x in 0..=(self.size.x / step) as i32 {
                for y in 0..=(self.size.y / step) as i32 {
                    let p = o + DVec3::new(x as f64 * step, y as f64 * step, 0.0);
                    let inside = p.x - half.x >= o.x - e && p.x + half.x <= o.x + self.size.x + e && p.y - half.y >= o.y - e && p.y + half.y <= o.y + self.size.y + e;
                    if inside { spots.push((rank + p.truncate().distance_squared(goal.truncate()), p)); }
                }
            }
        }
        spots.sort_by(|a, b| a.0.total_cmp(&b.0));
        spots.into_iter().map(|(_, p)| DVec3::new(p.x - c.x, p.y - c.y, 0.0)).find(|d| group.iter().all(|g| {
            let (a, b) = (g.lo + *d, g.hi + *d);
            self.objects.iter().all(|q| b.x + gap <= q.lo.x + e || a.x - gap >= q.hi.x - e || b.y + gap <= q.lo.y + e || a.y - gap >= q.hi.y - e)
        }))
    }

    /// A new object that shares `o`'s geometry.
    pub fn copy_of(&mut self, o: &Obj) -> Obj {
        let part_ids = o.part_ids.iter().map(|_| self.new_id()).collect();
        Obj { part_ids, object_id: self.new_id(), instance: 0, orig: o.xf, orig_name: o.name.clone(), orig_plate: None, ..o.clone() }
    }

    /// Put copies on free spots: as a group if it fits, otherwise one by one.
    pub fn paste(&mut self, items: &[Obj], step: f64, gap: f64, near: Option<DVec3>, plate: usize) -> Res<Vec<usize>> {
        let start = self.objects.len();
        let groups: Vec<&[Obj]> = if self.free_spot(items, step, gap, near, plate).is_some() { vec![items] } else { items.chunks(1).collect() };
        for g in groups {
            let Some(d) = self.free_spot(g, step, gap, near, plate) else {
                self.objects.truncate(start);
                return Err("No free space. Add a plate first.".into());
            };
            for o in g {
                let mut o = self.copy_of(o);
                o.shift(d);
                o.orig = o.xf;
                o.plate = self.plate_at(o.center());
                self.objects.push(o);
            }
        }
        Ok((start..self.objects.len()).collect())
    }

    fn has_copies(&self, i: usize) -> bool {
        let id = self.objects[i].object_id;
        self.objects.iter().filter(|o| o.object_id == id).count() > 1
    }

    /// Like Bambu's Assemble: one object whose parts keep their positions.
    pub fn merge(&mut self, ids: &[usize]) -> Res<usize> {
        if ids.len() < 2 { return Err("Select two or more objects to merge".into()); }
        if ids.iter().any(|&i| self.has_copies(i)) { return Err("Objects with linked copies can't be merged yet".into()); }
        let (mut lo, mut hi) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
        for &i in ids {
            lo = lo.min(self.objects[i].lo);
            hi = hi.max(self.objects[i].hi);
        }
        let c = (lo + hi) * 0.5;
        let mut parts = Vec::new();
        for &i in ids {
            let o = self.objects[i].clone();
            let extruder = meta(&o.meta, "extruder").map(str::to_string);
            for p in &o.mesh.parts {
                let mut p = p.clone();
                p.xf = DMat4::from_translation(-c) * o.xf * p.xf;
                p.id = self.new_id();
                if let Some(e) = &extruder {
                    if meta(&p.meta, "extruder").is_none() { p.meta.push_str(&format!("<metadata key=\"extruder\" value=\"{e}\"/>\n")); }
                }
                parts.push(p);
            }
        }
        let first = self.objects[ids[0]].clone();
        let id = self.new_id();
        let mut o = self.make_obj(id, format!("{} (merged)", first.name), first.meta, parts, DMat4::from_translation(c));
        o.plate = self.plate_at(o.center());
        for &i in ids.iter().rev() { self.objects.remove(i); }
        self.objects.push(o);
        Ok(self.objects.len() - 1)
    }

    /// Separate an assembly into its parts, or one mesh into its unconnected pieces.
    pub fn split(&mut self, i: usize) -> Res<Vec<usize>> {
        if self.has_copies(i) { return Err("Objects with linked copies can't be split yet".into()); }
        let o = self.objects[i].clone();
        if o.mesh.parts.iter().any(|p| !p.visible()) { return Err("This object has modifiers or blockers, so it can't be split yet".into()); }
        // (part, raw piece)
        let pieces: Vec<(&Part, Arc<Raw>)> = if o.mesh.parts.len() > 1 {
            o.mesh.parts.iter().map(|p| (p, p.raw.clone())).collect()
        } else {
            let p = &o.mesh.parts[0];
            let shells = shells(&p.raw);
            if shells.len() < 2 { return Err("This model is one connected piece".into()); }
            if shells.len() > 300 { return Err(format!("This would make {} pieces; the mesh probably needs repair", shells.len())); }
            shells.into_iter().map(|r| (p, Arc::new(r))).collect()
        };
        let mut made = Vec::new();
        for (n, (part, raw)) in pieces.into_iter().enumerate() {
            let (raw, centre) = centred(raw);
            let part_id = self.new_id();
            let id = self.new_id();
            let name = if o.mesh.parts.len() > 1 { part.name.clone() } else { format!("{}_{}", o.name, n + 1) };
            let xf = o.xf * part.xf * DMat4::from_translation(centre);
            let new_part = Part { raw, xf: DMat4::IDENTITY, id: part_id, name: name.clone(), subtype: "normal_part".into(), meta: part.meta.clone() };
            let mut new = self.make_obj(id, name, o.meta.clone(), vec![new_part], xf);
            new.drop_to_bed();
            new.orig = new.xf;
            new.plate = self.plate_at(new.center());
            made.push(new);
        }
        self.objects.remove(i);
        let start = self.objects.len();
        self.objects.extend(made);
        Ok((start..self.objects.len()).collect())
    }
}

/// Re-centre a mesh on its bounding box; returns the offset removed.
fn centred(raw: Arc<Raw>) -> (Arc<Raw>, DVec3) {
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for p in &raw.v {
        lo = lo.min(Vec3::from_array(*p));
        hi = hi.max(Vec3::from_array(*p));
    }
    let c = (lo + hi) * 0.5;
    let v = raw.v.iter().map(|p| (Vec3::from_array(*p) - c).to_array()).collect();
    (Arc::new(Raw { v, t: raw.t.clone(), extra: raw.extra.clone() }), c.as_dvec3())
}

/// Connected pieces of a mesh (triangles sharing vertices).
fn shells(raw: &Raw) -> Vec<Raw> {
    fn find(p: &mut [u32], mut i: u32) -> u32 {
        while p[i as usize] != i {
            p[i as usize] = p[p[i as usize] as usize];
            i = p[i as usize];
        }
        i
    }
    let mut parent: Vec<u32> = (0..raw.v.len() as u32).collect();
    for t in &raw.t {
        let a = find(&mut parent, t[0]);
        for &k in &t[1..] {
            let b = find(&mut parent, k);
            parent[b as usize] = a;
        }
    }
    let mut slot: HashMap<u32, usize> = HashMap::new();
    let mut out: Vec<Raw> = Vec::new();
    let mut remap = vec![u32::MAX; raw.v.len()];
    for (n, t) in raw.t.iter().enumerate() {
        let root = find(&mut parent, t[0]);
        let s = *slot.entry(root).or_insert_with(|| {
            out.push(Raw { v: Vec::new(), t: Vec::new(), extra: HashMap::new() });
            out.len() - 1
        });
        let r = &mut out[s];
        let nt = t.map(|k| {
            if remap[k as usize] == u32::MAX {
                remap[k as usize] = r.v.len() as u32;
                r.v.push(raw.v[k as usize]);
            }
            remap[k as usize]
        });
        if let Some(e) = raw.extra.get(&(n as u32)) { r.extra.insert(r.t.len() as u32, e.clone()); }
        r.t.push(nt);
    }
    out
}

pub struct Imported { pub name: String, pub raw: Arc<Raw> }

pub fn load_stl(path: &Path) -> Res<Imported> {
    let name = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model.stl".into());
    let b = std::fs::read(path).map_err(err)?;
    let count = if b.len() >= 84 { u32::from_le_bytes(b[80..84].try_into().unwrap()) as usize } else { 0 };
    let mut corners: Vec<[f32; 3]> = Vec::new();
    if b.len() >= 84 && count.checked_mul(50).and_then(|n| n.checked_add(84)) == Some(b.len()) {
        for k in 0..count {
            for v in 0..3 {
                let at = 84 + 50 * k + 12 + 12 * v;
                corners.push([0, 1, 2].map(|a| f32::from_le_bytes(b[at + 4 * a..at + 4 * a + 4].try_into().unwrap())));
            }
        }
    } else {
        let text = String::from_utf8_lossy(&b);
        let mut words = text.split_ascii_whitespace();
        while let Some(w) = words.next() {
            if w == "vertex" {
                let mut p = [0f32; 3];
                for a in &mut p { *a = words.next().and_then(|x| x.parse().ok()).ok_or_else(|| format!("{name}: bad STL"))?; }
                corners.push(p);
            }
        }
    }
    // Weld identical corners into shared vertices.
    let mut seen: HashMap<[u32; 3], u32> = HashMap::new();
    let (mut v, mut t) = (Vec::new(), Vec::new());
    for tri in corners.chunks_exact(3) {
        if tri.iter().flatten().any(|x| !x.is_finite()) { continue; }
        let ids = [0, 1, 2].map(|k| {
            let p = tri[k].map(|x| x + 0.0);
            *seen.entry(p.map(f32::to_bits)).or_insert_with(|| { v.push(p); v.len() as u32 - 1 })
        });
        if ids[0] != ids[1] && ids[1] != ids[2] && ids[0] != ids[2] { t.push(ids); }
    }
    if t.is_empty() { return Err(format!("{name}: no triangles found")); }
    let (raw, _) = centred(Arc::new(Raw { v, t, extra: HashMap::new() }));
    Ok(Imported { name, raw })
}

/// An empty one-plate project, so STL files can be dropped into a fresh window.
pub fn blank() -> Res<Project> {
    let mut w = ZipWriter::new(Cursor::new(Vec::new()));
    let files = [
        ("[Content_Types].xml", "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\n <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\n <Default Extension=\"model\" ContentType=\"application/vnd.ms-package.3dmanufacturing-3dmodel+xml\"/>\n</Types>\n"),
        ("_rels/.rels", "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n <Relationship Target=\"/3D/3dmodel.model\" Id=\"rel-1\" Type=\"http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel\"/>\n</Relationships>\n"),
        (MAIN, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<model unit=\"millimeter\" xml:lang=\"en-US\" xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\" xmlns:BambuStudio=\"http://schemas.bambulab.com/package/2021\" xmlns:p=\"http://schemas.microsoft.com/3dmanufacturing/production/2015/06\" requiredextensions=\"p\">\n <metadata name=\"Application\">BambuStudio-02.08.02.61</metadata>\n <metadata name=\"BambuStudio:3mfVersion\">1</metadata>\n <resources>\n </resources>\n <build>\n </build>\n</model>\n"),
        (SETTINGS, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<config>\n  <plate>\n    <metadata key=\"plater_id\" value=\"1\"/>\n    <metadata key=\"plater_name\" value=\"\"/>\n    <metadata key=\"locked\" value=\"false\"/>\n  </plate>\n</config>\n"),
    ];
    for (name, text) in files {
        w.start_file(name, SimpleFileOptions::default()).map_err(err)?;
        w.write_all(text.as_bytes()).map_err(err)?;
    }
    let source = Arc::new(w.finish().map_err(err)?.into_inner());
    Ok(Project { plate_src: vec![Some(0)], orig_items: HashSet::new(), source, objects: Vec::new(), plate_names: vec![String::new()], orig_plate_names: vec![String::new()],
        size: DVec3::splat(180.0), original: HashSet::new(), next_id: 1 })
}

fn escape(s: &str) -> String { s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;") }
fn unescape(s: &str) -> String { s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace("&amp;", "&") }

// ---- tiny XML helpers (3MF XML is machine written) ----
fn attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let mut from = 0;
    while let Some(i) = tag[from..].find(name) {
        let s = from + i;
        let rest = &tag[s + name.len()..];
        if rest.starts_with("=\"") && tag[..s].ends_with(|c: char| c.is_whitespace()) {
            let v = &rest[2..];
            return v.find('"').map(|e| &v[..e]);
        }
        from = s + name.len();
    }
    None
}
/// Start tags `<name ...>` with their byte offsets.
fn tags<'a>(s: &'a str, name: &str) -> impl Iterator<Item = (usize, &'a str)> + 'a {
    let open = format!("<{name}");
    let mut from = 0;
    std::iter::from_fn(move || loop {
        let i = from + s[from..].find(&open)?;
        let after = i + open.len();
        from = after;
        if !s[after..].starts_with(|c: char| c.is_whitespace() || c == '>' || c == '/') { continue; }
        let end = after + s[after..].find('>')?;
        return Some((i, &s[i..=end]));
    })
}
/// `<name ...> ... </name>` blocks.
fn blocks<'a>(s: &'a str, name: &str) -> Vec<(usize, &'a str)> {
    let close = format!("</{name}>");
    tags(s, name)
        .map(|(i, t)| {
            if t.ends_with("/>") { return (i, t); }
            let end = s[i..].find(&close).map(|e| i + e + close.len()).unwrap_or(s.len());
            (i, &s[i..end])
        })
        .collect()
}
fn meta<'a>(block: &'a str, key: &str) -> Option<&'a str> {
    tags(block, "metadata").find(|(_, t)| attr(t, "key") == Some(key)).and_then(|(_, t)| attr(t, "value"))
}
fn matrix(s: Option<&str>) -> DMat4 {
    let v: Vec<f64> = s.unwrap_or("").split_whitespace().filter_map(|x| x.parse().ok()).collect();
    if v.len() != 12 { return DMat4::IDENTITY; }
    DMat4::from_cols_array(&[v[0], v[1], v[2], 0., v[3], v[4], v[5], 0., v[6], v[7], v[8], 0., v[9], v[10], v[11], 1.])
}
fn matrix_str(m: DMat4) -> String {
    let a = m.to_cols_array();
    [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14].iter().map(|&i| format!("{}", a[i])).collect::<Vec<_>>().join(" ")
}

fn read_text(z: &mut ZipArchive<Cursor<&[u8]>>, name: &str) -> Res<String> {
    let mut f = z.by_name(name).map_err(|e| format!("{name}: {e}"))?;
    let mut s = String::with_capacity(f.size().min(1 << 28) as usize);
    f.read_to_string(&mut s).map_err(err)?;
    Ok(s)
}

pub struct Raw {
    pub v: Vec<[f32; 3]>,
    pub t: Vec<[u32; 3]>,
    /// Extra triangle attributes (paint data) kept verbatim.
    pub extra: HashMap<u32, String>,
}
/// All meshes in one .model file, keyed by object id.
fn parse_meshes(xml: &str) -> HashMap<u32, Raw> {
    let mut out = HashMap::new();
    let finder = memchr::memmem::Finder::new("<object ");
    let starts: Vec<usize> = finder.find_iter(xml.as_bytes()).collect();
    for (k, &s) in starts.iter().enumerate() {
        let body = &xml[s..starts.get(k + 1).copied().unwrap_or(xml.len())];
        let Some(id) = attr(&body[..body.find('>').unwrap_or(0) + 1], "id").and_then(|v| v.parse().ok()) else { continue };
        let (mut v, mut t, mut extra) = (Vec::new(), Vec::new(), HashMap::new());
        // Each '<' starts an element; read quoted values in order.
        for i in memchr::memchr_iter(b'<', body.as_bytes()) {
            let rest = &body[i + 1..];
            if rest.starts_with("vertex ") {
                let mut q = rest.split('"');
                let mut p = [0f32; 3];
                for _ in 0..3 {
                    let name = q.next().unwrap_or("").trim_end_matches('=').trim_end();
                    let val = q.next().and_then(|x| x.parse().ok()).unwrap_or(0.0);
                    p[match name.as_bytes().last() { Some(b'y') => 1, Some(b'z') => 2, _ => 0 }] = val;
                }
                v.push(p);
            } else if rest.starts_with("triangle ") {
                let tag = &rest[..rest.find('>').unwrap_or(0)];
                let mut tri = [0u32; 3];
                let mut q = tag.split('"');
                let mut got = 0;
                while let (Some(n), Some(val)) = (q.next(), q.next()) {
                    let slot = if n.ends_with("v1=") { 0 } else if n.ends_with("v2=") { 1 } else if n.ends_with("v3=") { 2 } else { continue };
                    tri[slot] = val.parse().unwrap_or(0);
                    got += 1;
                }
                if got == 3 {
                    let tag = tag.trim_end_matches('/').trim_end();
                    if let Some(p) = tag.find(" paint_").into_iter().chain(tag.find(" face_property")).min() {
                        extra.insert(t.len() as u32, tag[p..].to_string());
                    }
                    t.push(tri);
                }
            }
        }
        if !t.is_empty() && t.iter().flatten().all(|&i| (i as usize) < v.len()) { out.insert(id, Raw { v, t, extra }); }
    }
    out
}

fn build_mesh(parts: Vec<Part>, budget: usize) -> Mesh {
    let (mut full, mut idx) = (Vec::new(), Vec::new());
    for part in parts.iter().filter(|p| p.visible()) {
        let base = full.len() as u32;
        let m = part.xf.as_mat4();
        full.extend(part.raw.v.iter().map(|p| m.transform_point3(Vec3::from_array(*p)).to_array()));
        idx.extend(part.raw.t.iter().flatten().map(|i| i + base));
    }
    let tris = idx.len() / 3;
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for p in &full {
        lo = lo.min(Vec3::from_array(*p));
        hi = hi.max(Vec3::from_array(*p));
    }
    // Lightweight display copy. The originals are never modified.
    let mut lod = idx;
    if tris > budget {
        let adapter = meshopt::VertexDataAdapter::new(bytemuck::cast_slice(&full), 12, 0).expect("vertex layout");
        let mut s = meshopt::simplify(&lod, &adapter, budget * 3, 0.005, meshopt::SimplifyOptions::None, None);
        // Only very stubborn meshes get the rougher method.
        if s.len() > budget * 12 { s = meshopt::simplify_sloppy(&s, &adapter, budget * 6, 0.005, None); }
        lod = s;
    }
    let mut remap = vec![u32::MAX; full.len()];
    let mut pos = Vec::new();
    for i in lod.iter_mut() {
        let o = *i as usize;
        if remap[o] == u32::MAX {
            remap[o] = pos.len() as u32;
            pos.push(full[o]);
        }
        *i = remap[o];
    }
    Mesh { parts, pos, idx: lod, tris, lo, hi }
}

/// Per-object or per-part settings lines, without the ones we regenerate.
fn other_meta(block: &str) -> String {
    block.lines().map(str::trim)
        .filter(|l| (l.starts_with("<metadata ") || l.starts_with("<mesh_stat ")) && !l.contains("key=\"name\"") && !l.contains("key=\"matrix\""))
        .map(|l| format!("{l}\n")).collect()
}
pub fn load(path: &Path, done: &AtomicUsize, total: &AtomicUsize) -> Res<Project> {
    let source = Arc::new(std::fs::read(path).map_err(err)?);
    let mut z = ZipArchive::new(Cursor::new(source.as_slice())).map_err(err)?;
    let main = read_text(&mut z, MAIN)?;
    let settings = read_text(&mut z, SETTINGS).unwrap_or_default();

    // Printer bed size (A1 mini by default).
    let mut size = DVec3::new(180.0, 180.0, 180.0);
    if let Ok(ps) = read_text(&mut z, "Metadata/project_settings.config") {
        let value = |key: &str| ps.find(&format!("\"{key}\"")).map(|i| &ps[i + key.len() + 2..]);
        if let Some(v) = value("printable_area") {
            for pt in v[..v.find(']').unwrap_or(0)].split('"') {
                if let Some((x, y)) = pt.split_once('x') {
                    if let (Ok(x), Ok(y)) = (x.parse::<f64>(), y.parse::<f64>()) {
                        if x > 0.0 && y > 0.0 { size.x = x; size.y = y; }
                    }
                }
            }
        }
        if let Some(h) = value("printable_height").and_then(|v| v.split('"').nth(1)).and_then(|x| x.parse().ok()) { size.z = h; }
    }

    // Object definitions: list of (file, inner object id, transform).
    let mut defs: HashMap<u32, Vec<(String, u32, DMat4)>> = HashMap::new();
    for (_, b) in blocks(&main, "object") {
        let Some(id) = tags(b, "object").next().and_then(|(_, t)| attr(t, "id")).and_then(|v| v.parse::<u32>().ok()) else { continue };
        let comps: Vec<_> = tags(b, "component")
            .filter_map(|(_, t)| {
                let file = attr(t, "p:path").map(|p| p.trim_start_matches('/').to_string()).unwrap_or_else(|| MAIN.into());
                Some((file, attr(t, "objectid")?.parse().ok()?, matrix(attr(t, "transform"))))
            })
            .collect();
        defs.insert(id, if comps.is_empty() { vec![(MAIN.into(), id, DMat4::IDENTITY)] } else { comps });
    }

    // Names, settings and part types.
    struct PartInfo { name: String, subtype: String, meta: String }
    let (mut names, mut metas) = (HashMap::new(), HashMap::new());
    let mut part_info: HashMap<(u32, u32), PartInfo> = HashMap::new();
    for (_, b) in blocks(&settings, "object") {
        let Some(id) = tags(b, "object").next().and_then(|(_, t)| attr(t, "id")).and_then(|v| v.parse::<u32>().ok()) else { continue };
        let head = &b[..b.find("<part").unwrap_or(b.len())];
        if let Some(n) = meta(head, "name") { names.insert(id, unescape(n)); }
        metas.insert(id, other_meta(head));
        for (_, p) in blocks(b, "part") {
            let t = tags(p, "part").next().map(|x| x.1).unwrap_or("");
            if let Some(pid) = attr(t, "id").and_then(|v| v.parse::<u32>().ok()) {
                part_info.insert((id, pid), PartInfo {
                    name: meta(p, "name").map(unescape).unwrap_or_default(),
                    subtype: attr(t, "subtype").unwrap_or("normal_part").into(),
                    meta: other_meta(p),
                });
            }
        }
    }
    let next_id = defs.keys().copied().chain(defs.values().flatten().map(|c| c.1)).max().unwrap_or(0) + 1;

    // Parse mesh files in parallel.
    let files: Vec<String> = {
        let mut f: Vec<String> = defs.values().flatten().map(|c| c.0.clone()).collect();
        f.sort();
        f.dedup();
        f
    };
    let items: Vec<(u32, DMat4)> = tags(&main, "item")
        .filter_map(|(_, t)| Some((attr(t, "objectid")?.parse().ok()?, matrix(attr(t, "transform")))))
        .collect();
    let mut ids: Vec<u32> = items.iter().map(|i| i.0).collect();
    ids.sort();
    ids.dedup();
    total.store(files.len() + ids.len(), Ordering::Relaxed);
    let raws: HashMap<(String, u32), Arc<Raw>> = files
        .par_iter()
        .map_init(|| z.clone(), |z, name| -> Res<Vec<((String, u32), Arc<Raw>)>> {
            let xml = read_text(z, name)?;
            let m = parse_meshes(&xml).into_iter().map(|(id, r)| ((name.clone(), id), Arc::new(r))).collect();
            done.fetch_add(1, Ordering::Relaxed);
            Ok(m)
        })
        .collect::<Res<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    let budget = (6_000_000 / ids.len().max(1)).clamp(30_000, 250_000);
    let meshes: HashMap<u32, Arc<Mesh>> = ids
        .par_iter()
        .filter_map(|id| {
            let parts: Vec<Part> = defs.get(id)?.iter()
                .filter_map(|c| {
                    let info = part_info.get(&(*id, c.1));
                    Some(Part {
                        raw: raws.get(&(c.0.clone(), c.1))?.clone(), xf: c.2, id: c.1,
                        name: info.map(|i| i.name.clone()).unwrap_or_default(),
                        subtype: info.map(|i| i.subtype.clone()).unwrap_or_else(|| "normal_part".into()),
                        meta: info.map(|i| i.meta.clone()).unwrap_or_default(),
                    })
                })
                .collect();
            done.fetch_add(1, Ordering::Relaxed);
            parts.iter().any(|p| p.visible()).then(|| (*id, Arc::new(build_mesh(parts, budget))))
        })
        .collect();

    // Plates.
    let mut plate_names = Vec::new();
    let mut member = HashMap::new();
    for (i, (_, p)) in blocks(&settings, "plate").into_iter().enumerate() {
        let head = &p[..p.find("<model_instance").unwrap_or(p.len())];
        plate_names.push(unescape(meta(head, "plater_name").unwrap_or("")));
        for (_, mi) in blocks(p, "model_instance") {
            if let (Some(o), Some(n)) = (meta(mi, "object_id"), meta(mi, "instance_id")) {
                member.insert((o.parse::<u32>().unwrap_or(0), n.parse::<u32>().unwrap_or(0)), i);
            }
        }
    }
    let has_plates = !plate_names.is_empty();
    if !has_plates { plate_names.push(String::new()); }

    let original = ids.iter().copied().collect();
    let mut project = Project { plate_src: (0..plate_names.len()).map(Some).collect(), orig_items: HashSet::new(), source: source.clone(), objects: Vec::new(), orig_plate_names: plate_names.clone(), plate_names, size, original, next_id };
    let mut seen: HashMap<u32, u32> = HashMap::new();
    for (id, xf) in items {
        let n = seen.entry(id).or_insert(0);
        let instance = *n;
        *n += 1;
        let Some(mesh) = meshes.get(&id) else { return Err(format!("object {id} has no readable mesh")) };
        let mut o = Obj {
            object_id: id, instance, part_ids: mesh.parts.iter().map(|p| p.id).collect(), mesh: mesh.clone(), xf, orig: xf, plate: None, orig_plate: None,
            name: names.get(&id).cloned().unwrap_or_else(|| format!("Object {id}")),
            orig_name: names.get(&id).cloned().unwrap_or_else(|| format!("Object {id}")),
            meta: metas.get(&id).cloned().unwrap_or_default(),
            lo: DVec3::ZERO, hi: DVec3::ZERO,
        };
        o.update_bounds();
        o.plate = if has_plates { member.get(&(id, instance)).copied() } else { project.plate_at(o.center()) };
        o.orig_plate = o.plate;
        project.orig_items.insert((id, instance));
        project.objects.push(o);
    }
    Ok(project)
}

// ---- saving ----
pub struct SaveJob {
    source: Arc<Vec<u8>>,
    objects: Vec<Obj>,
    plate_names: Vec<String>,
    orig_plate_names: Vec<String>,
    original: HashSet<u32>,
    plate_src: Vec<Option<usize>>,
    orig_items: HashSet<(u32, u32)>,
}
impl Project {
    pub fn save_job(&self) -> SaveJob {
        SaveJob { source: self.source.clone(), objects: self.objects.clone(), plate_names: self.plate_names.clone(),
            orig_plate_names: self.orig_plate_names.clone(), original: self.original.clone(),
            plate_src: self.plate_src.clone(), orig_items: self.orig_items.clone() }
    }
}

fn plates_changed(src: &[Option<usize>], was: usize) -> bool {
    src.len() != was || src.iter().enumerate().any(|(i, s)| *s != Some(i))
}

/// Replace byte ranges of `s` (ranges must not overlap).
fn splice(s: &str, mut edits: Vec<(usize, usize, String)>) -> String {
    edits.sort_by_key(|e| (e.0, e.1));
    let (mut out, mut last) = (String::with_capacity(s.len()), 0);
    for (a, b, text) in edits {
        out.push_str(&s[last..a]);
        out.push_str(&text);
        last = b;
    }
    out.push_str(&s[last..]);
    out
}
fn set_meta(block: &str, key: &str, value: &str) -> String {
    let line = format!("<metadata key=\"{key}\" value=\"{}\"/>", escape(value));
    match tags(block, "metadata").find(|(_, t)| attr(t, "key") == Some(key)) {
        Some((at, t)) => splice(block, vec![(at, at + t.len(), line)]),
        None => match block.find('\n') {
            Some(nl) => splice(block, vec![(nl + 1, nl + 1, format!("    {line}\n"))]),
            None => block.to_string(),
        },
    }
}
fn instance_entry(entries: &HashMap<(u32, u32), &str>, k: (u32, u32)) -> String {
    entries.get(&k).map(|s| s.to_string()).unwrap_or_else(|| format!(
        "<model_instance>\n      <metadata key=\"object_id\" value=\"{}\"/>\n      <metadata key=\"instance_id\" value=\"{}\"/>\n      <metadata key=\"identify_id\" value=\"{}\"/>\n    </model_instance>",
        k.0, k.1, 100_000 + k.0 * 100 + k.1))
}
fn uuid(kind: u32, id: u32) -> String { format!("{id:08x}-{kind:04x}-4c03-9d28-80fed5dfa1dc") }
fn part_path(id: u32) -> String { format!("3D/Objects/pa_object_{id}.model") }

fn mesh_xml(id: u32, part: &Part) -> String {
    let r = &part.raw;
    let mut s = String::with_capacity(r.v.len() * 56 + r.t.len() * 48 + 1024);
    s.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<model unit=\"millimeter\" xml:lang=\"en-US\" xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\" xmlns:BambuStudio=\"http://schemas.bambulab.com/package/2021\" xmlns:p=\"http://schemas.microsoft.com/3dmanufacturing/production/2015/06\" requiredextensions=\"p\">\n <metadata name=\"BambuStudio:3mfVersion\">1</metadata>\n <resources>\n");
    let _ = write!(s, "  <object id=\"{}\" p:UUID=\"{}\" type=\"model\">\n   <mesh>\n    <vertices>\n", id, uuid(1, id));
    for p in &r.v { let _ = writeln!(s, "     <vertex x=\"{}\" y=\"{}\" z=\"{}\"/>", p[0], p[1], p[2]); }
    s.push_str("    </vertices>\n    <triangles>\n");
    for (n, t) in r.t.iter().enumerate() {
        let extra = r.extra.get(&(n as u32)).map(String::as_str).unwrap_or("");
        let _ = writeln!(s, "     <triangle v1=\"{}\" v2=\"{}\" v3=\"{}\"{extra}/>", t[0], t[1], t[2]);
    }
    s.push_str("    </triangles>\n   </mesh>\n  </object>\n </resources>\n <build/>\n</model>\n");
    s
}

impl SaveJob {
    fn main_xml(&self, main: &str, removed: &HashSet<u32>, new: &[&Obj]) -> String {
        let by_key: HashMap<(u32, u32), &Obj> = self.objects.iter().map(|o| ((o.object_id, o.instance), o)).collect();
        let id_of = |t: &str, a: &str| attr(t, a).and_then(|v| v.parse::<u32>().ok());
        let mut edits = Vec::new();
        for (at, b) in blocks(main, "object") {
            if tags(b, "object").next().and_then(|(_, t)| id_of(t, "id")).is_some_and(|id| removed.contains(&id)) {
                edits.push((at, at + b.len(), String::new()));
            }
        }
        let mut seen: HashMap<u32, u32> = HashMap::new();
        for (at, tag) in tags(main, "item") {
            let Some(id) = id_of(tag, "objectid") else { continue };
            let n = seen.entry(id).or_insert(0);
            let key = (id, *n);
            *n += 1;
            if removed.contains(&id) { edits.push((at, at + tag.len(), String::new())); continue; }
            if !by_key.contains_key(&key) && self.orig_items.contains(&key) { edits.push((at, at + tag.len(), String::new())); continue; }
            let Some(o) = by_key.get(&key).filter(|o| o.xf != o.orig) else { continue };
            let m = matrix_str(o.xf);
            let text = match attr(tag, "transform") {
                Some(old) => tag.replacen(&format!(" transform=\"{old}\""), &format!(" transform=\"{m}\""), 1),
                None => tag.replacen("<item", &format!("<item transform=\"{m}\""), 1),
            };
            edits.push((at, at + tag.len(), text));
        }
        let (mut res, mut build) = (String::new(), String::new());
        for o in new {
            let _ = write!(res, "  <object id=\"{}\" p:UUID=\"{}\" type=\"model\">\n   <components>\n", o.object_id, uuid(2, o.object_id));
            for (id, p) in o.parts() {
                let _ = writeln!(res, "    <component p:path=\"/{}\" objectid=\"{}\" p:UUID=\"{}\" transform=\"{}\"/>", part_path(id), id, uuid(3, id), matrix_str(p.xf));
            }
            res.push_str("   </components>\n  </object>\n");
            let _ = writeln!(build, "  <item objectid=\"{}\" p:UUID=\"{}\" transform=\"{}\" printable=\"1\"/>", o.object_id, uuid(4, o.object_id), matrix_str(o.xf));
        }
        if !new.is_empty() {
            if let Some(at) = main.find("</resources>") { edits.push((at, at, res)); }
            if let Some(at) = main.find("</build>") { edits.push((at, at, build)); }
        }
        splice(main, edits)
    }

    fn settings_xml(&self, settings: &str, removed: &HashSet<u32>, new: &[&Obj]) -> String {
        let id_of = |t: &str, a: &str| attr(t, a).and_then(|v| v.parse::<u32>().ok());
        let mut edits = Vec::new();
        for (at, b) in blocks(settings, "object") {
            let Some(id) = tags(b, "object").next().and_then(|(_, t)| id_of(t, "id")) else { continue };
            if removed.contains(&id) {
                edits.push((at, at + b.len(), String::new()));
            } else if let Some(o) = self.objects.iter().find(|o| o.object_id == id && o.name != o.orig_name) {
                let head = b.find("<part").unwrap_or(b.len());
                edits.push((at, at + head, set_meta(&b[..head], "name", &o.name)));
            }
        }
        for (at, t) in tags(settings, "assemble_item") {
            if id_of(t, "object_id").is_some_and(|id| removed.contains(&id)) { edits.push((at, at + t.len(), String::new())); }
        }
        let mut defs = String::new();
        for o in new {
            let _ = write!(defs, "  <object id=\"{}\">\n    <metadata key=\"name\" value=\"{}\"/>\n", o.object_id, escape(&o.name));
            for l in o.meta.lines().filter(|l| !l.contains("face_count")) { let _ = writeln!(defs, "    {l}"); }
            for (id, p) in o.parts() {
                let m = p.xf.transpose().to_cols_array().map(|x| x.to_string()).join(" ");
                let _ = write!(defs, "    <part id=\"{}\" subtype=\"{}\">\n      <metadata key=\"name\" value=\"{}\"/>\n      <metadata key=\"matrix\" value=\"{m}\"/>\n", id, p.subtype, escape(&p.name));
                for l in p.meta.lines().filter(|l| !l.starts_with("<mesh_stat")) { let _ = writeln!(defs, "      {l}"); }
                defs.push_str("    </part>\n");
            }
            defs.push_str("  </object>\n");
        }
        if !new.is_empty() {
            let at = settings.find("<plate>").or_else(|| settings.find("</config>")).unwrap_or(settings.len());
            edits.push((at, at, defs));
        }

        // Plates: move model_instance entries and apply new names.
        let key = |mi: &str| Some((meta(mi, "object_id")?.parse::<u32>().ok()?, meta(mi, "instance_id")?.parse::<u32>().ok()?));
        let wanted: HashMap<(u32, u32), Option<usize>> = self.objects.iter().map(|o| ((o.object_id, o.instance), o.plate)).collect();
        let entries: HashMap<(u32, u32), &str> = blocks(settings, "model_instance").into_iter().filter_map(|(_, mi)| Some((key(mi)?, mi))).collect();
        let restructured = plates_changed(&self.plate_src, self.orig_plate_names.len());
        if restructured { self.rebuild_plates(settings, removed, &entries, &mut edits); }
        for (i, (at, p)) in blocks(settings, "plate").into_iter().enumerate() {
            if restructured { break; }
            let mut text = p.to_string();
            let mut here = HashSet::new();
            for (_, mi) in blocks(p, "model_instance") {
                let Some(k) = key(mi) else { continue };
                if removed.contains(&k.0) || wanted.get(&k).is_some_and(|w| *w != Some(i)) { text = text.replacen(mi, "", 1); } else { here.insert(k); }
            }
            for o in self.objects.iter().filter(|o| o.plate == Some(i)) {
                let k = (o.object_id, o.instance);
                if here.contains(&k) || (o.plate == o.orig_plate && self.original.contains(&k.0)) { continue; }
                let entry = instance_entry(&entries, k);
                let end = text.rfind("</plate>").unwrap_or(text.len());
                text.insert_str(end, &format!("  {entry}\n  "));
            }
            if self.plate_names.get(i) != self.orig_plate_names.get(i) { text = set_meta(&text, "plater_name", &self.plate_names[i]); }
            if text != p { edits.push((at, at + p.len(), text)); }
        }
        self.renumber(splice(settings, edits))
    }

    /// Plates were added or removed: write the plate list afresh.
    fn rebuild_plates(&self, settings: &str, removed: &HashSet<u32>, entries: &HashMap<(u32, u32), &str>, edits: &mut Vec<(usize, usize, String)>) {
        let old = blocks(settings, "plate");
        let bare = |p: &str| {
            let cuts = blocks(p, "model_instance").into_iter().map(|(at, mi)| (at, at + mi.len(), String::new())).collect();
            let text = splice(p, cuts);
            // Thumbnails and similar are named by the old plate number; the slicer remakes them.
            let stale = ["thumbnail_file", "thumbnail_no_light_file", "top_file", "pick_file", "pattern_bbox_file", "gcode_file"];
            let cuts = tags(&text, "metadata").filter(|(_, t)| attr(t, "key").is_some_and(|k| stale.contains(&k)))
                .map(|(at, t)| (at, at + t.len(), String::new())).collect();
            splice(&text, cuts)
        };
        let template = old.first().map(|(_, p)| bare(p))
            .unwrap_or_else(|| "<plate>\n    <metadata key=\"plater_id\" value=\"1\"/>\n  </plate>".into());
        let mut all = String::new();
        for (i, src) in self.plate_src.iter().enumerate() {
            let mut text = src.and_then(|k| old.get(k)).map(|(_, p)| bare(p)).unwrap_or_else(|| template.clone());
            text = set_meta(&text, "plater_id", &(i + 1).to_string());
            text = set_meta(&text, "plater_name", &self.plate_names[i]);
            for o in self.objects.iter().filter(|o| o.plate == Some(i) && !removed.contains(&o.object_id)) {
                let end = text.rfind("</plate>").unwrap_or(text.len());
                text.insert_str(end, &format!("  {}\n  ", instance_entry(entries, (o.object_id, o.instance))));
            }
            all.push_str(&text);
            all.push_str("\n  ");
        }
        match old.first() {
            Some(&(at, p)) => {
                edits.push((at, at + p.len(), all));
                for &(at, p) in &old[1..] { edits.push((at, at + p.len(), String::new())); }
            }
            None => {
                let at = settings.find("<assemble>").or_else(|| settings.find("</config>")).unwrap_or(settings.len());
                edits.push((at, at, all));
            }
        }
    }

    /// Copies are numbered by their order in the build list, so close the gaps left by deleted ones.
    fn renumber(&self, mut settings: String) -> String {
        let mut left: Vec<(u32, u32)> = self.objects.iter().map(|o| (o.object_id, o.instance)).collect();
        left.sort();
        let mut map = HashMap::new();
        let mut count: HashMap<u32, u32> = HashMap::new();
        for k in left {
            let n = count.entry(k.0).or_insert(0);
            if *n != k.1 { map.insert(k, *n); }
            *n += 1;
        }
        let gone: HashSet<(u32, u32)> = self.orig_items.iter().copied()
            .filter(|k| !self.objects.iter().any(|o| (o.object_id, o.instance) == *k)).collect();
        if map.is_empty() && gone.is_empty() { return settings; }
        let id_of = |t: &str, a: &str| attr(t, a).and_then(|v| v.parse::<u32>().ok());
        let mut edits = Vec::new();
        for (at, t) in tags(&settings, "assemble_item") {
            let (Some(o), Some(n)) = (id_of(t, "object_id"), id_of(t, "instance_id")) else { continue };
            if gone.contains(&(o, n)) { edits.push((at, at + t.len(), String::new())); }
            else if let Some(new) = map.get(&(o, n)) {
                edits.push((at, at + t.len(), t.replacen(&format!(" instance_id=\"{n}\""), &format!(" instance_id=\"{new}\""), 1)));
            }
        }
        for (at, mi) in blocks(&settings, "model_instance") {
            let (Some(o), Some(n)) = (meta(mi, "object_id").and_then(|v| v.parse().ok()), meta(mi, "instance_id").and_then(|v| v.parse().ok())) else { continue };
            if let Some(new) = map.get(&(o, n)) { edits.push((at, at + mi.len(), set_meta(mi, "instance_id", &new.to_string()))); }
        }
        settings = splice(&settings, edits);
        settings
    }

    /// Per-plate pause and colour changes follow their plate.
    fn gcode_xml(&self, s: &str) -> String {
        let mut edits = Vec::new();
        for (at, b) in blocks(s, "plate") {
            let Some((t_at, t)) = tags(b, "plate_info").next() else { continue };
            let Some(id) = attr(t, "id").and_then(|v| v.parse::<usize>().ok()) else { continue };
            match self.plate_src.iter().position(|src| *src == id.checked_sub(1)) {
                Some(i) => edits.push((at + t_at, at + t_at + t.len(), t.replacen(&format!("id=\"{id}\""), &format!("id=\"{}\"", i + 1), 1))),
                None => edits.push((at, at + b.len(), String::new())),
            }
        }
        splice(s, edits)
    }

    /// `backup`: move the file being replaced here first.
    pub fn write(&self, path: &Path, backup: Option<&Path>) -> Res<()> {
        let mut z = ZipArchive::new(Cursor::new(self.source.as_slice())).map_err(err)?;
        let present: HashSet<u32> = self.objects.iter().map(|o| o.object_id).collect();
        let removed: HashSet<u32> = self.original.difference(&present).copied().collect();
        let new: Vec<&Obj> = self.objects.iter().filter(|o| !self.original.contains(&o.object_id)).collect();
        let structural = !new.is_empty() || !removed.is_empty();
        let restructured = plates_changed(&self.plate_src, self.orig_plate_names.len());
        let deleted = self.orig_items.iter().any(|k| !self.objects.iter().any(|o| (o.object_id, o.instance) == *k));
        let edited = structural || restructured || deleted
            || self.plate_names != self.orig_plate_names
            || self.objects.iter().any(|o| o.xf != o.orig || o.plate != o.orig_plate || o.name != o.orig_name);

        let mut changed: HashMap<String, String> = HashMap::new();
        let mut unused: HashSet<String> = HashSet::new();
        if edited {
            let main = read_text(&mut z, MAIN)?;
            let new_main = self.main_xml(&main, &removed, &new);
            let settings = read_text(&mut z, SETTINGS).unwrap_or_else(|_| "<config>\n</config>\n".into());
            changed.insert(SETTINGS.into(), self.settings_xml(&settings, &removed, &new));
            if structural {
                let paths = |s: &str| tags(s, "component").filter_map(|(_, t)| attr(t, "p:path").map(|p| p.trim_start_matches('/').to_string())).collect::<HashSet<_>>();
                let now = paths(&new_main);
                unused = paths(&main).difference(&now).cloned().collect();
                let mut rels = read_text(&mut z, RELS).unwrap_or_else(|_| "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n</Relationships>\n".into());
                let cuts: Vec<_> = tags(&rels, "Relationship")
                    .filter(|(_, t)| attr(t, "Target").is_some_and(|p| unused.contains(p.trim_start_matches('/'))))
                    .map(|(at, t)| (at, at + t.len(), String::new())).collect();
                rels = splice(&rels, cuts);
                let mut add = String::new();
                for (id, _) in new.iter().flat_map(|o| o.parts()) {
                    let _ = writeln!(add, " <Relationship Target=\"/{}\" Id=\"rel-pa-{}\" Type=\"http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel\"/>", part_path(id), id);
                }
                if let Some(at) = rels.find("</Relationships>") { rels.insert_str(at, &add); }
                changed.insert(RELS.into(), rels);
                // Cut-tool history is indexed by object order, so it no longer applies.
                unused.insert(CUT.into());
            }
            changed.insert(MAIN.into(), new_main);
            const GCODE: &str = "Metadata/custom_gcode_per_layer.xml";
            if restructured {
                if let Ok(g) = read_text(&mut z, GCODE) { changed.insert(GCODE.into(), self.gcode_xml(&g)); }
            }
        }

        let tmp = path.with_extension("3mf.tmp");
        let mut w = ZipWriter::new(std::io::BufWriter::new(std::fs::File::create(&tmp).map_err(err)?));
        let put = |w: &mut ZipWriter<std::io::BufWriter<std::fs::File>>, name: &str, text: &str| -> Res<()> {
            w.start_file(name, SimpleFileOptions::default()).map_err(err)?;
            w.write_all(text.as_bytes()).map_err(err)
        };
        for i in 0..z.len() {
            let name = z.by_index_raw(i).map_err(err)?.name().map_err(err)?.into_owned();
            if unused.contains(&name) { continue; }
            match changed.remove(&name) {
                Some(text) => put(&mut w, &name, &text)?,
                None => w.raw_copy_file(z.by_index_raw(i).map_err(err)?).map_err(err)?,
            }
        }
        for (name, text) in &changed { put(&mut w, name, text)?; }
        // New meshes compress in parallel, a few at a time.
        let parts: Vec<(u32, &Part)> = new.iter().flat_map(|o| o.parts()).collect();
        for chunk in parts.chunks(rayon::current_num_threads().max(1) * 2) {
            let packed: Vec<Res<Vec<u8>>> = chunk.par_iter().map(|(id, p)| {
                let mut z = ZipWriter::new(Cursor::new(Vec::new()));
                z.start_file(part_path(*id), SimpleFileOptions::default()).map_err(err)?;
                z.write_all(mesh_xml(*id, p).as_bytes()).map_err(err)?;
                Ok(z.finish().map_err(err)?.into_inner())
            }).collect();
            for bytes in packed {
                let mut one = ZipArchive::new(Cursor::new(bytes?)).map_err(err)?;
                w.raw_copy_file(one.by_index_raw(0).map_err(err)?).map_err(err)?;
            }
        }
        w.finish().map_err(err)?.flush().map_err(err)?;
        let moved = match backup { Some(b) if !b.exists() && path.exists() => { std::fs::rename(path, b).map_err(err)?; Some(b) } _ => None };
        std::fs::rename(&tmp, path).map_err(|e| {
            if let Some(b) = moved { let _ = std::fs::rename(b, path); }
            err(e)
        })
    }
}
