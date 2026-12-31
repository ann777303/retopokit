//! 分辨道具和生物：道具依板件拆，人和動物依身體部位拆。

use crate::geom::{dot, V3};
use crate::unwrap::{Mesh, NONE};

fn angle(a: V3, b: V3) -> f64 {
    dot(a, b).clamp(-1.0, 1.0).acos().to_degrees()
}

/// 有多少比例的面積是平的。人和動物幾乎是 0，道具通常一成以上。
fn flatness(m: &Mesh, faces: &[u32], size: f64) -> f64 {
    let mut flat = 0.0;
    let mut path = Vec::new();
    for &f in faces {
        let r = m.corners(f);
        let n = r.len() as f64;
        let turn: f64 = r.map(|c| {
            crate::seams::walk(m, c, 0.06 * size, &mut path);
            path.iter().filter(|q| q.1 != NONE).map(|q| angle(m.normal[q.1 as usize], m.normal[f as usize])).fold(0.0, f64::max)
        }).sum();
        if turn / n < 4.0 {
            flat += m.area[f as usize];
        }
    }
    flat / (size * size)
}

/// 杯子、鍋子、燈罩、瓶子：大部分的面都繞著同一根軸。
pub fn turned(m: &Mesh, faces: &[u32], area: f64) -> Option<usize> {
    let mid = |f: u32| {
        let r = m.corners(f);
        let n = r.len() as f64;
        r.map(|c| m.p[m.v[c] as usize]).fold([0.0; 3], |s, p| [s[0] + p[0] / n, s[1] + p[1] / n, s[2] + p[2] / n])
    };
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for c in faces.iter().flat_map(|&f| m.corners(f)) {
        let p = m.p[m.v[c] as usize];
        (0..3).for_each(|k| { lo[k] = lo[k].min(p[k]); hi[k] = hi[k].max(p[k]); });
    }
    (0..3).find(|&axis| {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        // 法線在圓的平面上都指向圓心：用最小平方找圓心
        let (mut a, mut b) = ([0.0; 3], [0.0; 2]);
        for &f in faces {
            let (n, p, w) = (m.normal[f as usize], mid(f), m.area[f as usize]);
            let (x, y) = (-n[v], n[u]); // 和法線垂直
            let d = x * p[u] + y * p[v];
            a[0] += w * x * x;
            a[1] += w * x * y;
            a[2] += w * y * y;
            b[0] += w * x * d;
            b[1] += w * y * d;
        }
        let det = a[0] * a[2] - a[1] * a[1];
        if det < 1e-4 * area * area {
            return false; // 幾乎都是平面，不是轉出來的
        }
        let c = [(a[2] * b[0] - a[1] * b[1]) / det, (a[0] * b[1] - a[1] * b[0]) / det];
        let hit: f64 = faces.iter().filter(|&&f| {
            let (n, p) = (m.normal[f as usize], mid(f));
            let (x, y) = (p[u] - c[0], p[v] - c[1]);
            (n[u] * y - n[v] * x).abs() < 0.12 * x.hypot(y).max(1e-12)
        }).map(|&f| m.area[f as usize]).sum();
        hit > 0.8 * area
    })
}

/// 看起來是不是道具。parts 是認出幾個身體部位。
/// 對照過的模型裡，人和動物至少有 4 個部位；道具最多 3 個，或是大部分都是平面（桌子、椅子）。
pub fn is_prop(m: &Mesh, faces: &[u32], parts: usize) -> bool {
    let area: f64 = faces.iter().map(|&f| m.area[f as usize]).sum();
    let flat = flatness(m, faces, area.sqrt());
    flat >= 0.5 || (parts < 4 && (flat >= 0.12 || turned(m, faces, area).is_some()))
}
