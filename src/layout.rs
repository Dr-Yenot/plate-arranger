//! Arranging: neat rows, compact packing, filling with copies, aligning, and finding models that touch.
use crate::model::{Obj, Project};
use glam::{DMat4, DQuat, DVec2, DVec3, Vec3};
use rayon::prelude::*;
use std::collections::HashSet;

#[derive(Clone, Copy)]
struct Area { lo: DVec2, hi: DVec2 }
impl Area {
    fn hits(&self, o: &Area) -> bool { self.lo.x < o.hi.x - 1e-6 && self.hi.x > o.lo.x + 1e-6 && self.lo.y < o.hi.y - 1e-6 && self.hi.y > o.lo.y + 1e-6 }
    fn size(&self) -> DVec2 { self.hi - self.lo }
}

pub struct Options { pub gap: f64, pub same_way: bool, pub grid: Option<f64> }

/// Heading of a model: the part of its rotation about the vertical axis.
fn heading(o: &Obj) -> DQuat {
    let (_, q, _) = o.xf.to_scale_rotation_translation();
    let l = (q.z * q.z + q.w * q.w).sqrt();
    if l < 1e-6 { DQuat::IDENTITY } else { DQuat::from_xyzw(0.0, 0.0, q.z / l, q.w / l) }
}
fn spin(o: &mut Obj, q: DQuat) {
    let c = o.center();
    o.xf = DMat4::from_translation(c) * DMat4::from_quat(q) * DMat4::from_translation(-c) * o.xf;
    o.update_bounds();
}

impl Project {
    fn others(&self, plate: usize, ids: &HashSet<usize>, gap: f64) -> Vec<Area> {
        let o = self.plate_origin(plate);
        self.objects.iter().enumerate().filter(|(i, q)| !ids.contains(i) && q.plate == Some(plate))
            .map(|(_, q)| Area { lo: q.lo.truncate() - o.truncate() - gap, hi: q.hi.truncate() - o.truncate() + gap }).collect()
    }
    /// Move object `i` so its footprint centre is at `at` on `plate`, standing on the bed.
    fn put(&mut self, i: usize, plate: usize, at: DVec2) {
        let o = self.plate_origin(plate);
        let q = &mut self.objects[i];
        let c = q.center();
        q.shift(DVec3::new(o.x + at.x - c.x, o.y + at.y - c.y, -q.lo.z));
        q.plate = Some(plate);
    }
    /// The next plate to spill onto: an empty one after `plate`, or a new one.
    fn next_plate(&mut self, plate: usize, ids: &HashSet<usize>) -> usize {
        for i in plate + 1..self.plate_names.len() {
            if !self.objects.iter().enumerate().any(|(k, o)| o.plate == Some(i) && !ids.contains(&k)) { return i; }
        }
        // Models still waiting for a place must not be dragged along with their old plate.
        self.add_plate();
        self.plate_names.len() - 1
    }

    fn face_same_way(&mut self, ids: &[usize]) {
        let goal = heading(&self.objects[ids[0]]);
        for &i in &ids[1..] {
            let turn = goal * heading(&self.objects[i]).inverse();
            if turn.angle_between(DQuat::IDENTITY) > 1e-4 { spin(&mut self.objects[i], turn); }
        }
    }

    /// Cell size for equal spacing.
    fn cell(&self, ids: &[usize], opt: &Options) -> DVec2 {
        let mut s = DVec2::ZERO;
        for &i in ids { s = s.max((self.objects[i].hi - self.objects[i].lo).truncate()); }
        s += opt.gap;
        // With snap to grid on, spacing is a whole number of grid steps.
        if let Some(g) = opt.grid { s = (s / g - 1e-6).ceil() * g; }
        s
    }

    /// Cell centres for up to `n` models on one plate: the squarest free block, else whatever cells are free.
    fn cells(&self, n: usize, cell: DVec2, model: DVec2, opt: &Options, busy: &[Area]) -> Vec<DVec2> {
        let size = self.size.truncate();
        let max = ((size - model) / cell + 1.0 + 1e-6).floor();
        if max.x < 1.0 || max.y < 1.0 { return Vec::new(); }
        let (mx, my) = (max.x as usize, max.y as usize);
        let n = n.min(mx * my);
        let snap = |v: f64| match opt.grid { Some(g) => (v / g).round() * g, None => v };
        let fits = |at: DVec2| {
            let a = Area { lo: at - model * 0.5, hi: at + model * 0.5 };
            a.lo.min_element() >= -1e-6 && a.hi.x <= size.x + 1e-6 && a.hi.y <= size.y + 1e-6 && busy.iter().all(|b| !a.hits(b))
        };
        let block = |cols: usize, rows: usize, mid: DVec2| {
            let first = DVec2::new(snap(mid.x - (cols - 1) as f64 * cell.x * 0.5), snap(mid.y + (rows - 1) as f64 * cell.y * 0.5));
            // Left to right, back row first; a short last row stays at the front.
            (0..n).map(|k| first + DVec2::new((k % cols) as f64 * cell.x, -((k / cols) as f64) * cell.y)).collect::<Vec<_>>()
        };
        // Block shapes, squarest first.
        let mut shapes: Vec<(usize, usize)> = (1..=mx).map(|c| (c, n.div_ceil(c))).filter(|s| s.1 <= my && s.0 <= n).collect();
        let shape_cost = |s: &(usize, usize)| {
            let (w, h) = (s.0 as f64 * cell.x, s.1 as f64 * cell.y);
            (w - h).abs() + (s.0 * s.1 - n) as f64 * cell.min_element() * 0.5
        };
        shapes.sort_by(|a, b| shape_cost(a).total_cmp(&shape_cost(b)));
        let mut mids: Vec<DVec2> = Vec::new();
        if busy.is_empty() { mids.push(size * 0.5); } else {
            for x in 0..=(size.x / 5.0) as i32 { for y in 0..=(size.y / 5.0) as i32 { mids.push(DVec2::new(x as f64 * 5.0, y as f64 * 5.0)); } }
            mids.sort_by(|a, b| a.distance_squared(size * 0.5).total_cmp(&b.distance_squared(size * 0.5)));
        }
        for &(c, r) in &shapes {
            for &m in &mids {
                let spots = block(c, r, m);
                if spots.iter().all(|&p| fits(p)) { return spots; }
            }
        }
        // No room for a whole block: use the free cells of a full-plate grid.
        let first = DVec2::new(snap(size.x * 0.5 - (mx - 1) as f64 * cell.x * 0.5), snap(size.y * 0.5 + (my - 1) as f64 * cell.y * 0.5));
        let mut best = Vec::new();
        for (dx, dy) in [(0.0, 0.0), (-0.5, 0.0), (0.5, 0.0), (0.0, 0.5), (0.0, -0.5)] {
            let f = first + DVec2::new(snap(dx * cell.x), snap(dy * cell.y));
            let free: Vec<DVec2> = (0..mx * my).map(|k| f + DVec2::new((k % mx) as f64 * cell.x, -((k / mx) as f64) * cell.y)).filter(|&p| fits(p)).collect();
            if free.len() > best.len() { best = free; }
        }
        best.truncate(n);
        best
    }

    /// Equal spacing in straight rows. Extra models go onto following plates.
    pub fn neat_rows(&mut self, ids: &[usize], plate: usize, opt: &Options) -> Result<usize, String> {
        if ids.is_empty() { return Err("No models to arrange".into()); }
        if opt.same_way { self.face_same_way(ids); }
        self.check_size(ids)?;
        let set: HashSet<usize> = ids.iter().copied().collect();
        let cell = self.cell(ids, opt);
        let model = ids.iter().fold(DVec2::ZERO, |s, &i| s.max((self.objects[i].hi - self.objects[i].lo).truncate()));
        let (mut left, mut at, mut used) = (ids, plate, 0);
        while !left.is_empty() {
            let busy = self.others(at, &set, opt.gap);
            let spots = self.cells(left.len(), cell, model, opt, &busy);
            for (&i, &p) in left.iter().zip(&spots) { self.put(i, at, p); }
            if !spots.is_empty() { used += 1; }
            left = &left[spots.len()..];
            if left.is_empty() { break; }
            if spots.is_empty() && busy.is_empty() { return Err("These models are too big for the plate".into()); }
            at = self.next_plate(at, &set);
        }
        Ok(used)
    }

    /// Tight packing by footprint growing outwards from the front left, biggest first.
    pub fn compact(&mut self, ids: &[usize], plate: usize, opt: &Options) -> Result<usize, String> {
        if ids.is_empty() { return Err("No models to arrange".into()); }
        if opt.same_way { self.face_same_way(ids); }
        self.check_size(ids)?;
        let set: HashSet<usize> = ids.iter().copied().collect();
        let size = self.size.truncate();
        let foot = |p: &Project, i: usize| (p.objects[i].hi - p.objects[i].lo).truncate();
        let mut left = ids.to_vec();
        left.sort_by(|&a, &b| foot(self, b).max_element().total_cmp(&foot(self, a).max_element()));
        let (mut at, mut used) = (plate, 0);
        while !left.is_empty() {
            let busy = self.others(at, &set, opt.gap);
            // The plate grows by one gap so models may touch its edge.
            let mut free = vec![Area { lo: DVec2::ZERO, hi: size + opt.gap }];
            for b in &busy { cut(&mut free, b); }
            let (mut placed, mut rest) = (Vec::new(), Vec::new());
            for &i in &left {
                let s = foot(self, i) + opt.gap;
                let best = free.iter().filter(|f| f.size().x >= s.x - 1e-6 && f.size().y >= s.y - 1e-6)
                    .min_by(|a, b| { let k = |f: &Area| { let e = f.lo + s; (e.max_element(), e.x + e.y) }; let (a, b) = (k(a), k(b)); a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)) }).copied();
                match best {
                    Some(f) => { let a = Area { lo: f.lo, hi: f.lo + s }; cut(&mut free, &a); placed.push((i, a.lo + (s - opt.gap) * 0.5, a)); }
                    None => rest.push(i),
                }
            }
            if placed.is_empty() && busy.is_empty() { return Err("These models are too big for the plate".into()); }
            // Centre the block when it has the plate to itself.
            let hi = placed.iter().fold(DVec2::ZERO, |m, p| m.max(p.2.hi - opt.gap));
            let nudge = if busy.is_empty() { (size - hi) * 0.5 } else { DVec2::ZERO };
            for &(i, c, _) in &placed { self.put(i, at, c + nudge); }
            if !placed.is_empty() { used += 1; }
            left = rest;
            if !left.is_empty() { at = self.next_plate(at, &set); }
        }
        Ok(used)
    }

    fn check_size(&self, ids: &[usize]) -> Result<(), String> {
        match ids.iter().map(|&i| &self.objects[i]).find(|o| o.hi.x - o.lo.x > self.size.x || o.hi.y - o.lo.y > self.size.y) {
            Some(o) => Err(format!("{} is bigger than the plate", o.name)),
            None => Ok(()),
        }
    }

    /// How many of model `i` (itself included) fit in neat rows on `plate` around the other models.
    pub fn capacity(&self, i: usize, plate: usize, opt: &Options) -> usize {
        let set = HashSet::from([i]);
        let model = (self.objects[i].hi - self.objects[i].lo).truncate();
        self.cells(usize::MAX, self.cell(&[i], opt), model, opt, &self.others(plate, &set, opt.gap)).len()
    }

    /// Make copies of model `i` until there are `n`, in neat rows. Returns all of them.
    pub fn fill(&mut self, i: usize, n: usize, plate: usize, opt: &Options) -> Result<Vec<usize>, String> {
        let base = self.objects[i].clone();
        let mut ids = vec![i];
        for _ in 1..n {
            let o = self.copy_of(&base);
            self.objects.push(o);
            ids.push(self.objects.len() - 1);
        }
        self.neat_rows(&ids, plate, opt)?;
        for &k in &ids[1..] { self.objects[k].orig = self.objects[k].xf; }
        Ok(ids)
    }

    /// Line footprints up along `axis`: side -1 low edge, 0 centre, 1 high edge of the selection.
    pub fn align(&mut self, ids: &[usize], axis: usize, side: i32) {
        let lo = ids.iter().map(|&i| self.objects[i].lo[axis]).fold(f64::MAX, f64::min);
        let hi = ids.iter().map(|&i| self.objects[i].hi[axis]).fold(f64::MIN, f64::max);
        for &i in ids {
            let o = &mut self.objects[i];
            let mut d = DVec3::ZERO;
            d[axis] = match side { -1 => lo - o.lo[axis], 1 => hi - o.hi[axis], _ => (lo + hi) * 0.5 - o.center()[axis] };
            o.shift(d);
        }
    }

    /// Equal gaps between neighbours along `axis`; the outer two stay put.
    pub fn distribute(&mut self, ids: &[usize], axis: usize) {
        let mut order = ids.to_vec();
        order.sort_by(|&a, &b| self.objects[a].center()[axis].total_cmp(&self.objects[b].center()[axis]));
        let (Some(&first), Some(&last)) = (order.first(), order.last()) else { return };
        let total: f64 = order.iter().map(|&i| self.objects[i].hi[axis] - self.objects[i].lo[axis]).sum();
        let gap = (self.objects[last].hi[axis] - self.objects[first].lo[axis] - total) / (order.len() - 1).max(1) as f64;
        let mut at = self.objects[first].lo[axis];
        for i in order {
            let o = &mut self.objects[i];
            let mut d = DVec3::ZERO;
            d[axis] = at - o.lo[axis];
            o.shift(d);
            at = o.hi[axis] + gap;
        }
    }
}

/// Remove `a` from the free rectangles, keeping only the largest leftovers.
fn cut(free: &mut Vec<Area>, a: &Area) {
    let mut next = Vec::new();
    for f in free.drain(..) {
        if !f.hits(a) { next.push(f); continue; }
        if a.lo.x > f.lo.x { next.push(Area { lo: f.lo, hi: DVec2::new(a.lo.x, f.hi.y) }); }
        if a.hi.x < f.hi.x { next.push(Area { lo: DVec2::new(a.hi.x, f.lo.y), hi: f.hi }); }
        if a.lo.y > f.lo.y { next.push(Area { lo: f.lo, hi: DVec2::new(f.hi.x, a.lo.y) }); }
        if a.hi.y < f.hi.y { next.push(Area { lo: DVec2::new(f.lo.x, a.hi.y), hi: f.hi }); }
    }
    let within = |a: &Area, b: &Area| a.lo.x >= b.lo.x && a.lo.y >= b.lo.y && a.hi.x <= b.hi.x && a.hi.y <= b.hi.y;
    for i in 0..next.len() {
        let inside = (0..next.len()).any(|j| i != j && within(&next[i], &next[j]) && !(within(&next[j], &next[i]) && j > i));
        if !inside { free.push(next[i]); }
    }
}

/// Models whose surfaces cross or all but touch.
pub fn touching(objects: &[Obj]) -> HashSet<usize> {
    let mut order: Vec<usize> = (0..objects.len()).collect();
    order.sort_by(|&a, &b| objects[a].lo.x.total_cmp(&objects[b].lo.x));
    let mut pairs = Vec::new();
    for (k, &a) in order.iter().enumerate() {
        for &b in &order[k + 1..] {
            let (p, q) = (&objects[a], &objects[b]);
            if q.lo.x > p.hi.x { break; }
            if p.lo.y < q.hi.y && p.hi.y > q.lo.y && p.lo.z < q.hi.z && p.hi.z > q.lo.z { pairs.push((a, b)); }
        }
    }
    pairs.par_iter().filter(|&&(a, b)| close(&objects[a], &objects[b])).flat_map_iter(|&(a, b)| [a, b]).collect()
}

fn close(a: &Obj, b: &Obj) -> bool {
    const CELL: f32 = 0.3;
    let lo = a.lo.max(b.lo).as_vec3() - CELL;
    let hi = a.hi.min(b.hi).as_vec3() + CELL;
    // Sample each surface inside the shared box into small cells, then compare.
    let sample = |o: &Obj, hit: &mut dyn FnMut([i32; 3]) -> bool| -> bool {
        let m = o.xf.as_mat4();
        for t in o.mesh.idx.chunks_exact(3) {
            let v = [0, 1, 2].map(|k| m.transform_point3(Vec3::from_array(o.mesh.pos[t[k] as usize])));
            if v[0].min(v[1]).min(v[2]).cmpgt(hi).any() || v[0].max(v[1]).max(v[2]).cmplt(lo).any() { continue; }
            let long = (v[1] - v[0]).length().max((v[2] - v[0]).length()).max((v[2] - v[1]).length());
            let n = ((long / (CELL * 0.7)).ceil() as i32).clamp(1, 400);
            for i in 0..=n {
                for j in 0..=n - i {
                    let p = v[0] + (v[1] - v[0]) * (i as f32 / n as f32) + (v[2] - v[0]) * (j as f32 / n as f32);
                    if p.cmpge(lo).all() && p.cmple(hi).all() && hit(((p - lo) / CELL).as_ivec3().to_array()) { return true; }
                }
            }
        }
        false
    };
    let mut cells = HashSet::new();
    sample(a, &mut |c| { cells.insert(c); false });
    !cells.is_empty() && sample(b, &mut |c| cells.contains(&c))
}
