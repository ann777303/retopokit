//! 認出身體部位：頭、軀幹、手臂、手、腿、腳、尾巴、耳朵、角。
//!
//! 從每個凸出的末端（頭頂、指尖、腳尖）往回走，記下走到多遠時「一圈有多長」。
//! 圈長突然變大的地方就是肩膀、髖部這種接到身體的位置；先變窄再變寬的地方是脖子、手腕、腳踝。
//! 找到大概位置後，再用最小切割讓線貼到凹下去、最短的一圈。

use crate::geom::{cross, dist2, len, sub};
use crate::unwrap::{Flow, Mesh, Mirror, Near, NONE};
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::f64::consts::PI;

/// 從一塊面建出來的圖。頂點和面都用自己的編號。
struct Area<'a> {
    m: &'a Mesh,
    faces: Vec<u32>,
    verts: Vec<u32>,
    near: Vec<Vec<(u32, f64)>>,
    corner: Vec<Vec<u32>>,
    size: Vec<f64>,
    total: f64,
    /// (面, 面, 長度, 切開的代價)
    pairs: Vec<(usize, usize, f64, f64)>,
    /// 每個面和這一塊以外的面相鄰的長度
    rim: Vec<f64>,
}

struct Cut {
    inside: Vec<bool>,
    area: f64,
    score: f64,
}

impl<'a> Area<'a> {
    fn new(m: &'a Mesh, faces: Vec<u32>) -> Area<'a> {
        let index: HashMap<u32, usize> = faces.iter().enumerate().map(|(i, &f)| (f, i)).collect();
        let mut ids: HashMap<u32, u32> = HashMap::new();
        let mut verts = Vec::new();
        let corner: Vec<Vec<u32>> = faces
            .iter()
            .map(|&f| {
                m.corners(f)
                    .map(|c| {
                        *ids.entry(m.v[c]).or_insert_with(|| {
                            verts.push(m.v[c]);
                            verts.len() as u32 - 1
                        })
                    })
                    .collect()
            })
            .collect();
        let mut near: Vec<Vec<(u32, f64)>> = vec![Vec::new(); verts.len()];
        for l in &corner {
            // 四邊面的對角線也能走，距離才不會有格子感
            for i in 0..l.len() {
                for j in i + 1..l.len() {
                    if l.len() > 4 && j != i + 1 && !(i == 0 && j == l.len() - 1) {
                        continue;
                    }
                    let (a, b) = (l[i], l[j]);
                    if a != b && !near[a as usize].iter().any(|n| n.0 == b) {
                        let d = len(sub(m.p[verts[a as usize] as usize], m.p[verts[b as usize] as usize]));
                        near[a as usize].push((b, d));
                        near[b as usize].push((a, d));
                    }
                }
            }
        }
        let mut pairs = Vec::new();
        let mut rim = vec![0.0; faces.len()];
        for (i, &f) in faces.iter().enumerate() {
            for c in m.corners(f) {
                let t = m.twin[c];
                if t == NONE {
                    continue;
                }
                match index.get(&m.face[t as usize]) {
                    Some(&j) if (c as u32) < t => {
                        let along = sub(m.p[m.v[m.next[c] as usize] as usize], m.p[m.v[c] as usize]);
                        let g = m.face[t as usize] as usize;
                        let concave = crate::geom::dot(cross(m.normal[f as usize], m.normal[g]), along) < 0.0;
                        let w = if m.like[c] > -9.0 && crate::unwrap::knob("PW", 1.0) > 0.0 { m.cost[c] } else { m.elen[c] * if concave { 1.0 - 0.75 * (2.0 * m.sharp[c]).min(1.0) } else { 1.0 + 0.3 * m.sharp[c] } };
                        pairs.push((i, j, m.elen[c], w));
                    }
                    Some(_) => {}
                    None => rim[i] += m.elen[c],
                }
            }
        }
        let size: Vec<f64> = faces.iter().map(|&f| m.area[f as usize]).collect();
        Area { m, faces, verts, near, corner, total: size.iter().sum(), size, pairs, rim }
    }

    /// 網格本身開口的邊有多長。
    fn rim_open(&self) -> f64 {
        self.faces.iter().flat_map(|&f| self.m.corners(f)).filter(|&c| self.m.twin[c] == NONE).map(|c| self.m.elen[c]).sum()
    }

    fn walk(&self, from: usize, limit: f64) -> Vec<f64> {
        let mut d = vec![f64::INFINITY; self.verts.len()];
        d[from] = 0.0;
        let mut heap = BinaryHeap::from([Near { d: 0.0, i: from }]);
        while let Some(Near { d: x, i }) = heap.pop() {
            if x > d[i] {
                continue;
            }
            for &(j, l) in &self.near[i] {
                let y = x + l;
                if y < d[j as usize] && y <= limit {
                    d[j as usize] = y;
                    heap.push(Near { d: y, i: j as usize });
                }
            }
        }
        d
    }

    /// 凸出的末端：到其他地方平均最遠的那些點。
    fn tips(&self) -> Vec<usize> {
        let n = self.verts.len();
        let mut weight = vec![0.0; n];
        for (l, a) in self.corner.iter().zip(&self.size) {
            l.iter().for_each(|&v| weight[v as usize] += a / l.len() as f64);
        }
        let far = |d: &[f64]| (0..n).filter(|&i| d[i].is_finite()).max_by(|&a, &b| d[a].total_cmp(&d[b]).then(b.cmp(&a))).unwrap_or(0);
        let mut seeds = vec![far(&self.walk(0, f64::INFINITY))];
        let mut least = self.walk(seeds[0], f64::INFINITY);
        let mut all = vec![least.clone()];
        let mut own = vec![0usize; n];
        for k in 1..if n > 30000 { 24 } else { 40 } {
            let s = far(&least);
            if least[s] <= 0.0 {
                break;
            }
            let d = self.walk(s, f64::INFINITY);
            for i in 0..n {
                if d[i] < least[i] {
                    least[i] = d[i];
                    own[i] = k;
                }
            }
            seeds.push(s);
            all.push(d);
        }
        let mut share = vec![0.0; seeds.len()];
        (0..n).for_each(|i| share[own[i]] += weight[i]);
        let mean: Vec<f64> = (0..n).map(|i| all.iter().zip(&share).map(|(d, w)| if d[i].is_finite() { d[i] * w } else { 0.0 }).sum::<f64>()).collect();
        let radius = 0.1 * self.total.sqrt();
        let mut out = HashSet::new();
        for &s in &seeds {
            let mut s = s;
            for _ in 0..40 {
                let d = self.walk(s, radius);
                let b = (0..n).filter(|&i| d[i].is_finite()).max_by(|&a, &b| mean[a].total_cmp(&mean[b]).then(b.cmp(&a))).unwrap();
                if b == s {
                    break;
                }
                s = b;
            }
            out.insert(s);
        }
        let mut out: Vec<usize> = out.into_iter().collect();
        out.sort_by(|&a, &b| mean[b].total_cmp(&mean[a]).then(a.cmp(&b)));
        out
    }

    /// 從一個末端出發，找出值得切開的位置。jump、neck 是圈長要變大多少倍才算。
    fn cuts(&self, tip: usize, jump: f64, neck: f64) -> Vec<Cut> {
        const N: usize = 200;
        let d = self.walk(tip, f64::INFINITY);
        let end = d.iter().copied().filter(|x| x.is_finite()).fold(0.0, f64::max);
        if !(end > 0.0) {
            return Vec::new();
        }
        let step = end / N as f64;
        // 等距線的總長（每個三角形上是一小段直線）和走過的面積
        let (mut ring, mut area) = (vec![0.0; N + 1], vec![0.0; N + 1]);
        let mut value = vec![f64::INFINITY; self.faces.len()];
        let local: HashMap<u32, u32> = self.verts.iter().enumerate().map(|(i, &v)| (v, i as u32)).collect();
        for (i, &f) in self.faces.iter().enumerate() {
            value[i] = self.corner[i].iter().map(|&v| d[v as usize]).sum::<f64>() / self.corner[i].len() as f64;
            if !value[i].is_finite() {
                continue;
            }
            area[((value[i] / step) as usize).min(N)] += self.size[i];
            for t in &self.m.tris[f as usize] {
                let mut q = t.map(|c| {
                    let v = self.m.v[c as usize];
                    (d[local[&v] as usize], self.m.p[v as usize])
                });
                q.sort_by(|a, b| a.0.total_cmp(&b.0));
                let [a, b, c] = q;
                if c.0 - a.0 <= 1e-12 {
                    continue;
                }
                let mix = |p: [f64; 3], r: [f64; 3], k: f64| crate::geom::lerp(p, r, k);
                let mid = mix(a.1, c.1, (b.0 - a.0) / (c.0 - a.0));
                let widest = dist2(mid, b.1).sqrt();
                for k in (a.0 / step).ceil() as usize..=((c.0 / step) as usize).min(N) {
                    let x = k as f64 * step;
                    let part = if x < b.0 { (x - a.0) / (b.0 - a.0) } else if c.0 > b.0 { (c.0 - x) / (c.0 - b.0) } else { 1.0 };
                    ring[k] += widest * part.clamp(0.0, 1.0);
                }
            }
        }
        (1..=N).for_each(|k| area[k] += area[k - 1]);
        // 面很大的模型，圈長會隨格子忽大忽小，用一格的長度抹平
        let cell = self.pairs.iter().map(|p| p.2).sum::<f64>() / self.pairs.len().max(1) as f64;
        let blur = (0.6 * cell / step).max(1.0);
        let reach = (2.0 * blur).ceil() as usize;
        let smooth: Vec<f64> = (0..=N).map(|k| {
            let (mut s, mut w) = (0.0, 0.0);
            for i in k.saturating_sub(reach)..=(k + reach).min(N) {
                let g = (-0.5 * ((i as f64 - k as f64) / blur).powi(2)).exp();
                s += g * ring[i];
                w += g;
            }
            (s / w).max(1e-9)
        }).collect();
        let q: Vec<f64> = (0..=N).map(|k| area[k] / (smooth[k] * smooth[k])).collect();
        let across = |k: usize| smooth[k] / PI / step; // 直徑相當於幾步
        let most = |a: usize, b: usize| smooth[a.min(N)..=b.min(N)].iter().copied().fold(0.0, f64::max);
        let grow: Vec<f64> = (0..=N).map(|k| if k >= N { 1.0 } else { most(k + 1, k + ((1.5 * across(k)).round() as usize).max(2)) / smooth[k] }).collect();
        // 錐形（髮束、角）本來就一路變粗，要比前面變粗的速度更突然才算接到別的部位
        let least = |a: usize, b: usize| smooth[a..=b].iter().copied().fold(f64::INFINITY, f64::min);
        let grow: Vec<f64> = (0..=N).map(|k| grow[k] / (smooth[k] / least(k.saturating_sub((0.6 * across(k)).round() as usize), k)).max(1.0).sqrt()).collect();
        let pinch: Vec<f64> = (0..=N).map(|k| if k >= N { 1.0 } else { most(0, k).min(most(k + 1, k + ((4.0 * across(k)).round() as usize).max(3))) / smooth[k] }).collect();
        let worth: Vec<f64> = (0..=N).map(|k| grow[k] * q[k].min(0.9).powf(0.35)).collect();
        let mut out = Vec::new();
        for k in 2..N - 1 {
            if area[k] < 0.006 * self.total || area[k] > 0.72 * self.total || q[k] < 0.15 {
                continue;
            }
            let w = (across(k).round() as usize).max(2);
            let (a, b) = (k.saturating_sub(w), (k + w).min(N));
            let gain = if grow[k] >= jump && (a..=b).all(|i| worth[i] <= worth[k]) {
                grow[k]
            } else if pinch[k] >= neck + 0.25 * cell / (smooth[k] / PI) && (a..=b).all(|i| smooth[i] >= smooth[k]) {
                1.15 * pinch[k]
            } else {
                continue;
            };
            if let Some(inside) = self.tighten(&value, &smooth, k, step) {
                out.extend(self.judge(inside, gain));
            }
        }
        out
    }

    /// 在 k 附近一個直徑的範圍裡，找最短、最凹的一圈。
    fn tighten(&self, value: &[f64], ring: &[f64], k: usize, step: f64) -> Option<Vec<bool>> {
        let (at, wide) = (k as f64 * step, 0.9 * ring[k] / PI);
        let nf = self.faces.len();
        let (src, dst) = (nf, nf + 1);
        let mut flow = Flow::new(nf + 2);
        let first = (0..nf).min_by(|&a, &b| value[a].total_cmp(&value[b]))?;
        let mut last = false;
        for i in 0..nf {
            if value[i] <= at - wide || i == first {
                flow.link(src, i, f64::INFINITY, 0.0);
            } else if !(value[i] < at + wide) {
                flow.link(i, dst, f64::INFINITY, 0.0);
                last = true;
            }
        }
        if !last {
            return None;
        }
        let local = |i: usize| ring[((value[i] / step) as usize).min(ring.len() - 1)];
        for &(i, j, _, w) in &self.pairs {
            // 除以那裡的圈長：一路變細的手臂，才不會每次都滑到最細的地方切
            let c = w * 2.0 * ring[k] / (local(i) + local(j)).max(1e-9);
            flow.link(i, j, c, c);
        }
        let mut side = flow.cut(src, dst);
        side.truncate(nf);
        Some(side)
    }

    fn judge(&self, inside: Vec<bool>, gain: f64) -> Option<Cut> {
        let area: f64 = (0..inside.len()).filter(|&i| inside[i]).map(|i| self.size[i]).sum();
        let edge = self.pairs.iter().filter(|p| inside[p.0] != inside[p.1]).map(|p| p.2).sum::<f64>()
            + (0..inside.len()).filter(|&i| inside[i]).map(|i| self.rim[i]).sum::<f64>();
        // 凸出的程度：面積相對於切口的大小。半球大約是 0.16
        let out = area / (edge * edge).max(1e-18);
        let ok = area > 0.005 * self.total && area < 0.75 * self.total && out > if gain > 2.5 { 0.14 } else { 0.2 };
        ok.then(|| Cut { inside, area, score: gain.min(3.5) * out.min(0.9).sqrt() })
    }

    fn shared(&self, a: &[bool], b: &[bool]) -> f64 {
        (0..a.len()).filter(|&i| a[i] && b[i]).map(|i| self.size[i]).sum()
    }

    /// 從所有候選裡挑出互相不衝突的，左右對稱的一起挑。
    fn choose(&self, mut all: Vec<Cut>, mirror: Option<&Mirror>) -> Vec<Cut> {
        let index: HashMap<u32, usize> = self.faces.iter().enumerate().map(|(i, &f)| (f, i)).collect();
        let flip = |c: &[bool]| -> Option<Vec<bool>> {
            let s = mirror?;
            let mut out = vec![false; c.len()];
            let (mut hit, mut miss) = (0.0, 0.0);
            for i in (0..c.len()).filter(|&i| c[i]) {
                match index.get(&s.face[self.faces[i] as usize]) {
                    Some(&j) => {
                        out[j] = true;
                        hit += self.size[i];
                    }
                    None => miss += self.size[i],
                }
            }
            (miss < 0.05 * hit).then_some(out)
        };
        all.sort_by(|a, b| b.score.total_cmp(&a.score).then(b.area.total_cmp(&a.area)));
        let mut keep: Vec<Cut> = Vec::new();
        let fits = |keep: &[Cut], c: &Cut| {
            keep.iter().all(|k| {
                let both = self.shared(&c.inside, &k.inside);
                let (small, large) = (c.area.min(k.area), c.area.max(k.area));
                both <= 0.1 * small || (both >= 0.92 * small && small <= 0.8 * large)
            })
        };
        for c in all {
            if !fits(&keep, &c) {
                continue;
            }
            let other = match flip(&c.inside) {
                None => {
                    keep.push(c);
                    continue;
                }
                Some(o) => o,
            };
            let both = self.shared(&c.inside, &other);
            if both > 0.8 * c.area {
                // 頭、尾巴這種跨中線的，兩邊合起來
                let inside: Vec<bool> = c.inside.iter().zip(&other).map(|(a, b)| *a || *b).collect();
                keep.extend(self.judge(inside, 3.5).map(|j| Cut { score: c.score, ..j }).filter(|j| fits(&keep, j)));
            } else if both < 0.05 * c.area {
                let area = (0..other.len()).filter(|&i| other[i]).map(|i| self.size[i]).sum();
                let o = Cut { inside: other, area, score: c.score };
                if fits(&keep, &o) {
                    keep.push(c);
                    keep.push(o);
                }
            }
        }
        // 部位裡面的小部位（頭上的角、耳朵）要夠明顯才分，嘴、鼻子不分
        let sure: Vec<bool> = keep.iter().map(|c| c.score >= 1.25 || !keep.iter().any(|k| k.area > c.area && self.shared(&c.inside, &k.inside) > 0.92 * c.area)).collect();
        let mut sure = sure.into_iter();
        keep.retain(|_| sure.next().unwrap());
        // 一條手臂（腿）只能再分出最末端的手（腳），不從手肘、膝蓋切
        keep.sort_by(|a, b| b.area.total_cmp(&a.area));
        let mut i = 0;
        while i < keep.len() {
            if keep[i].area < 0.4 * self.total {
                let (big, size) = (keep[i].inside.clone(), keep[i].area);
                let mut k = 0;
                keep.retain(|c| {
                    k += 1;
                    k - 1 <= i || self.shared(&c.inside, &big) < 0.92 * c.area || c.area < 0.33 * size
                });
            }
            i += 1;
        }
        keep
    }
}

/// 每個面屬於哪個部位。認不出部位的東西（箱子、球、單片頭髮）整個算同一個。
pub fn label(m: &Mesh, groups: &[Vec<u32>], mirror: Option<&Mirror>) -> Vec<u32> {
    let mut out = vec![0u32; m.area.len()];
    let mut next = 0;
    // 左右分開的兩個物件（例如一雙鞋）各自處理，不用照鏡子
    for g in groups {
        next += 1;
        g.iter().for_each(|&f| out[f as usize] = next);
        let whole: f64 = g.iter().map(|&f| m.area[f as usize]).sum();
        let mut todo = vec![g.clone()];
        for level in 0..3 {
            let mut later = Vec::new();
            for faces in std::mem::take(&mut todo) {
                if faces.len() < 60 {
                    continue;
                }
                let a = Area::new(m, faces);
                // 開口很大的薄片（布、面片、花瓣）沒有部位可分
                if level == 0 && a.rim_open() > 2.5 * a.total.sqrt() {
                    continue;
                }
                if a.total < 0.12 * whole {
                    continue;
                }
                let (jump, neck) = if level == 0 { (1.6, 1.35) } else { (1.45, 1.15) };
                let tips = a.tips();
                let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
                let all: Vec<Cut> = crate::unwrap::share(tips.len(), if a.faces.len() > 500 { threads } else { 1 }, |i| a.cuts(tips[i], jump, neck)).into_iter().flatten().filter(|c| level == 0 || c.area > 0.01 * whole).collect();
                let chosen = a.choose(all, mirror);
                if chosen.is_empty() {
                    continue;
                }
                let mut l = vec![0usize; a.faces.len()];
                for (k, c) in chosen.iter().enumerate() {
                    (0..l.len()).filter(|&i| c.inside[i]).for_each(|i| l[i] = k + 1);
                }
                for k in 0..=chosen.len() {
                    let part: Vec<u32> = (0..l.len()).filter(|&i| l[i] == k).map(|i| a.faces[i]).collect();
                    if part.is_empty() {
                        continue;
                    }
                    if k > 0 {
                        next += 1;
                        part.iter().for_each(|&f| out[f as usize] = next);
                    }
                    let size: f64 = part.iter().map(|&f| m.area[f as usize]).sum();
                    if k == 0 || size > 0.25 * whole {
                        later.push(part);
                    }
                }
            }
            todo = later;
        }
        tidy(m, g, &mut out, 0.004 * whole);
    }
    out
}

/// 切完剩下的零星碎片併給旁邊。
fn tidy(m: &Mesh, faces: &[u32], out: &mut [u32], small: f64) {
    let mut seen: HashSet<u32> = HashSet::new();
    for &s in faces {
        if !seen.insert(s) {
            continue;
        }
        let mut part = vec![s];
        let mut k = 0;
        let mut beside: HashMap<u32, f64> = HashMap::new();
        while k < part.len() {
            for c in m.corners(part[k]) {
                let t = m.twin[c];
                if t == NONE {
                    continue;
                }
                let g = m.face[t as usize];
                if out[g as usize] == out[s as usize] {
                    if seen.insert(g) {
                        part.push(g);
                    }
                } else {
                    *beside.entry(out[g as usize]).or_insert(0.0) += m.elen[c];
                }
            }
            k += 1;
        }
        if part.iter().map(|&f| m.area[f as usize]).sum::<f64>() < small {
            if let Some((&to, _)) = beside.iter().max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(a.0))) {
                part.iter().for_each(|&f| out[f as usize] = to);
            }
        }
    }
}
