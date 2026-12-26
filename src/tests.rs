//! Edit projects in every way the app can, save them, load them back and compare.
use crate::layout::{self, Options};
use crate::model::{self, Project};
use glam::DVec3;
use std::path::PathBuf;
use std::sync::atomic::AtomicUsize;

/// A folder that is removed afterwards.
struct Temp(PathBuf);
impl Temp {
    fn new(name: &str) -> Self {
        let d = std::env::temp_dir().join(format!("plate-arranger-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Temp(d)
    }
}
impl Drop for Temp { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }

/// A box as an ASCII STL.
fn box_stl(dir: &Temp, name: &str, size: [f32; 3]) -> PathBuf {
    let mut s = String::from("solid box\n");
    for f in [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]] {
        for t in [[f[0], f[1], f[2]], [f[0], f[2], f[3]]] {
            s += "facet normal 0 0 0\nouter loop\n";
            for c in t { s += &format!("vertex {} {} {}\n", size[0] * (c & 1) as f32, size[1] * (c >> 1 & 1) as f32, size[2] * (c >> 2) as f32); }
            s += "endloop\nendfacet\n";
        }
    }
    let path = dir.0.join(name);
    std::fs::write(&path, s + "endsolid box\n").unwrap();
    path
}

fn project(dir: &Temp) -> Project {
    let mut p = model::blank().unwrap();
    for (name, size) in [("a.stl", [20.0, 10.0, 15.0]), ("b.stl", [12.0, 25.0, 8.0]), ("c & d.stl", [30.0, 30.0, 5.0])] {
        p.add_mesh(model::load_stl(&box_stl(dir, name, size)).unwrap(), 0);
    }
    p
}

fn round_trip(dir: &Temp, p: &Project) -> Project {
    let path = dir.0.join("saved.3mf");
    p.save_job().write(&path, None).unwrap();
    let q = model::load(&path, &AtomicUsize::new(0), &AtomicUsize::new(0)).unwrap();
    assert_eq!((p.objects.len(), &p.plate_names), (q.objects.len(), &q.plate_names));
    for a in &p.objects {
        let b = q.objects.iter().find(|b| b.object_id == a.object_id && b.instance == a.instance).expect("model missing after saving");
        assert_eq!((&a.name, a.plate, a.mesh.tris), (&b.name, b.plate, b.mesh.tris));
        assert!(a.lo.abs_diff_eq(b.lo, 1e-3) && a.hi.abs_diff_eq(b.hi, 1e-3), "{} moved after saving", a.name);
    }
    q
}

fn assert_clear(p: &Project, gap: f64) {
    for (i, a) in p.objects.iter().enumerate() {
        assert!(a.plate.is_some() && !p.outside(a), "{} is off its plate", a.name);
        for b in &p.objects[..i] {
            let apart = |k: usize| a.hi[k] + gap <= b.lo[k] + 1e-3 || a.lo[k] >= b.hi[k] + gap - 1e-3;
            assert!(apart(0) || apart(1), "{} and {} are too close", a.name, b.name);
        }
    }
}

#[test]
fn saves_and_reloads() {
    let dir = Temp::new("save");
    let mut p = project(&dir);
    assert_clear(&p, 0.0);
    p.plate_names[0] = "Name with <&> in it".into();
    let mut q = round_trip(&dir, &p);
    // Changes to a file that was opened, not made here.
    q.objects[1].shift(DVec3::new(7.0, -3.0, 0.0));
    q.objects[0].name = "Renamed".into();
    round_trip(&dir, &q);
}

#[test]
fn merges_and_splits() {
    let dir = Temp::new("merge");
    let mut p = project(&dir);
    let merged = p.merge(&[0, 1]).unwrap();
    assert_eq!(p.objects.len(), 2);
    let mut p = round_trip(&dir, &p);
    assert_eq!(p.split(merged).unwrap().len(), 2);
    round_trip(&dir, &p);
}

#[test]
fn adds_and_removes_plates() {
    let dir = Temp::new("plates");
    let mut p = round_trip(&dir, &project(&dir));
    for _ in 0..4 { p.add_plate(); }
    let p2 = round_trip(&dir, &p);
    assert!(p2.objects.iter().all(|o| o.plate == Some(0)));
    p.remove_plate(0);
    assert!(p.objects.iter().all(|o| o.plate.is_none()));
    round_trip(&dir, &p);
    p.objects.remove(0);
    round_trip(&dir, &p);
}

#[test]
fn arranges_without_overlaps() {
    let dir = Temp::new("arrange");
    let mut p = project(&dir);
    for grid in [None, Some(5.0)] {
        let opt = Options { gap: 2.0, same_way: true, grid };
        let n = p.objects.len() + 20;
        p.fill(0, 21, 0, &opt).unwrap();
        assert_eq!(p.objects.len(), n);
        assert_clear(&p, 2.0);
        let all: Vec<usize> = (0..n).collect();
        p.neat_rows(&all, 0, &opt).unwrap();
        assert_clear(&p, 2.0);
        p.compact(&all, 0, &opt).unwrap();
        assert_clear(&p, 2.0);
    }
    round_trip(&dir, &p);
}

#[test]
fn pastes_on_the_grid_and_finds_touching_models() {
    let dir = Temp::new("paste");
    let mut p = project(&dir);
    let copy = vec![p.objects[0].clone()];
    let made = p.paste(&copy, 5.0, 1.0, Some(DVec3::new(31.0, 152.0, 0.0)), 0).unwrap();
    let c = p.objects[made[0]].center();
    assert_eq!((c.x.round(), c.y.round()), (30.0, 150.0));
    assert!(layout::touching(&p.objects).is_empty());
    let d = p.objects[1].center() - c;
    p.objects[made[0]].shift(DVec3::new(d.x, d.y, 0.0));
    assert_eq!(layout::touching(&p.objects), [1, made[0]].into());
}
