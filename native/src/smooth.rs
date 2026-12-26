//! 網格點和 UV 的平均化。算式和計算順序都跟 retopokit.py 的 Python 版一樣。

use crate::geom::{lerp, V3};
use crate::surface::Surface;

/// 每個點的鄰居：第 i 個點的鄰居是 idx[off[i]..off[i + 1]]。
pub struct Neighbors<'a> {
    off: &'a [i32],
    idx: &'a [i32],
}

impl<'a> Neighbors<'a> {
    /// 先檢查完所有索引，後面計算時就不會超出範圍。
    pub fn new(off: &'a [i32], idx: &'a [i32], n: usize) -> Option<Self> {
        let ok = off.len() == n + 1
            && off[0] == 0
            && off[n] as usize == idx.len()
            && off.windows(2).all(|w| w[0] <= w[1])
            && idx.iter().all(|&i| i >= 0 && (i as usize) < n);
        ok.then_some(Neighbors { off, idx })
    }

    #[inline]
    fn of(&self, i: usize) -> &'a [i32] {
        &self.idx[self.off[i] as usize..self.off[i + 1] as usize]
    }
}

#[inline]
fn mean<const D: usize>(pos: &[[f64; D]], nb: &[i32]) -> [f64; D] {
    let mut s = [0.0; D];
    for &j in nb {
        for k in 0..D {
            s[k] += pos[j as usize][k];
        }
    }
    s.map(|v| v / nb.len() as f64)
}

/// 逐點移到鄰居的平均位置，算好的點馬上給下一個點用（Gauss-Seidel）。
/// 一輪裡最大的移動量小於 tol 就提早結束。回傳做了幾輪。
pub fn average<const D: usize>(
    pos: &mut [[f64; D]],
    nb: &Neighbors,
    ids: &[i32],
    iterations: usize,
    tol: f64,
) -> usize {
    for round in 0..iterations {
        let mut moved = 0.0f64;
        for &i in ids {
            let i = i as usize;
            let list = nb.of(i);
            if list.is_empty() {
                continue;
            }
            let new = mean(pos, list);
            moved = moved.max((0..D).map(|k| (new[k] - pos[i][k]).abs()).sum());
            pos[i] = new;
        }
        if moved < tol {
            return round + 1;
        }
    }
    iterations
}

/// 同上，但每 snap_every 輪（和最後一輪）把點貼回表面。
pub fn average_on_surface(
    pos: &mut [V3],
    nb: &Neighbors,
    ids: &[i32],
    iterations: usize,
    snap_every: usize,
    surface: &Surface,
) {
    let mut side: Vec<V3> = ids.iter().map(|&i| surface.facing(pos[i as usize])).collect();
    let mut done = 0;
    while done < iterations {
        let step = snap_every.min(iterations - done);
        average(pos, nb, ids, step, -1.0);
        for (&i, n) in ids.iter().zip(&mut side) {
            pos[i as usize] = surface.closest_same_side(pos[i as usize], n);
        }
        done += step;
    }
}

/// Laplacian 鬆弛：一輪裡全部用上一輪的位置計算（Jacobi）。
pub fn relax(
    pos: &mut [V3],
    nb: &Neighbors,
    ids: &[i32],
    iterations: usize,
    strength: f64,
    surface: Option<&Surface>,
) {
    let mut new = Vec::with_capacity(ids.len());
    let mut side: Vec<V3> = surface.map_or(Vec::new(), |s| ids.iter().map(|&i| s.facing(pos[i as usize])).collect());
    for _ in 0..iterations {
        new.clear();
        new.extend(ids.iter().enumerate().map(|(k, &i)| {
            let i = i as usize;
            let list = nb.of(i);
            if list.is_empty() {
                return pos[i];
            }
            let p = lerp(pos[i], mean(pos, list), strength);
            surface.map_or(p, |s| s.closest_same_side(p, &mut side[k]))
        }));
        for (&i, &p) in ids.iter().zip(&new) {
            pos[i as usize] = p;
        }
    }
}
