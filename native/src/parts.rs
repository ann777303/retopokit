//! 認出身體部位：頭、軀幹、手臂、手、腿、腳、尾巴、耳朵、角。
//!
//! 從每個凸出的末端（頭頂、指尖、腳尖）往回走，記下走到多遠時「一圈有多長」。
//! 圈長突然變大的地方就是肩膀、髖部這種接到身體的位置；先變窄再變寬的地方是脖子、手腕、腳踝。
//! 找到大概位置後，再用最小切割讓線貼到凹下去、最短的一圈。

use crate::geom::{cross, dist2, len, sub};
use crate::unwrap::{Flow, Mesh, Mirror, Near, NONE};
use crate::geom::{HashMap, HashSet};
use std::collections::{BTreeMap, BinaryHeap};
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
        let mut ids: HashMap<u32, u32> = HashMap::default();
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
        self.walk_all(&[from], limit)
    }

    fn walk_all(&self, from: &[usize], limit: f64) -> Vec<f64> {
        let mut d = vec![f64::INFINITY; self.verts.len()];
        from.iter().for_each(|&i| d[i] = 0.0);
        let mut heap: BinaryHeap<Near> = from.iter().map(|&i| Near { d: 0.0, i }).collect();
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
        let mut out = HashSet::default();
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
        let first = (0..nf).min_by(|&a, &b| value[a].total_cmp(&value[b]))?;
        // 只有等距線附近的一圈要算，兩邊各自縮成一個點，面很多時快很多
        let (src, dst) = (0, 1);
        let mut many = 2;
        let node: Vec<usize> = (0..nf).map(|i| {
            if value[i] <= at - wide || i == first {
                src
            } else if !(value[i] < at + wide) {
                dst
            } else {
                many += 1;
                many - 1
            }
        }).collect();
        if !node.contains(&dst) {
            return None;
        }
        let mut flow = Flow::new(many);
        let local = |i: usize| ring[((value[i] / step) as usize).min(ring.len() - 1)];
        for &(i, j, _, w) in &self.pairs {
            if node[i].max(node[j]) < 2 {
                continue;
            }
            // 除以那裡的圈長：一路變細的手臂，才不會每次都滑到最細的地方切
            let c = w * 2.0 * ring[k] / (local(i) + local(j)).max(1e-9);
            flow.link(node[i], node[j], c, c);
        }
        let side = flow.cut(src, dst);
        Some(node.into_iter().map(|n| side[n]).collect())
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
        // 洞很多的（棧板、籃子、格柵）不會是生物，不用找手腳，找起來又特別慢
        if g.len() > 3000 && holes(m, g) > (g.len() as i64 / 350).max(40) {
            continue;
        }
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

/// 有幾個洞：每個穿過去的洞算 2，每圈開口算 1。只是裂開一條縫（點疊著沒有合併）的不算。
fn holes(m: &Mesh, g: &[u32]) -> i64 {
    let inside: HashSet<u32> = g.iter().copied().collect();
    let verts: HashSet<u32> = g.iter().flat_map(|&f| m.corners(f)).map(|c| m.v[c]).collect();
    let sum: usize = g.iter().map(|&f| m.corners(f).len()).sum();
    let joined = |c: u32| m.twin[c as usize] != NONE && inside.contains(&m.face[m.twin[c as usize] as usize]);
    let rim: Vec<u32> = g.iter().flat_map(|&f| m.corners(f)).map(|c| c as u32).filter(|&c| !joined(c)).collect();
    let shared = sum - rim.len();
    let mut seen: HashSet<u32> = HashSet::default();
    let mut cracks = 0;
    for &s in &rim {
        if !seen.insert(s) {
            continue;
        }
        let o = m.p[m.v[s as usize] as usize];
        let (mut long, mut area) = (0.0, [0.0; 3]);
        let mut c = s;
        loop {
            let (a, b) = (m.p[m.v[c as usize] as usize], m.p[m.v[m.next[c as usize] as usize] as usize]);
            long += m.elen[c as usize];
            let k = cross(sub(a, o), sub(b, o));
            (0..3).for_each(|i| area[i] += 0.5 * k[i]);
            let mut d = m.next[c as usize];
            while joined(d) {
                d = m.next[m.twin[d as usize] as usize];
            }
            if d == s || !seen.insert(d) {
                break;
            }
            c = d;
        }
        // 圍起來的面積和周長比起來幾乎是零
        cracks += (12.6 * len(area) < 0.05 * long * long) as i64;
    }
    2 - (verts.len() as i64 - (sum - shared / 2) as i64 + g.len() as i64) - cracks
}

/// 是不是棧板、籃子、格柵這種到處都是洞的。只是破了幾個洞的石頭、肉不算。
pub fn lattice(m: &Mesh, g: &[u32]) -> bool {
    let n = holes(m, g);
    n > 8 && (g.len() as i64) < 350 * n
}

/// 切完剩下的零星碎片併給旁邊。
fn tidy(m: &Mesh, faces: &[u32], out: &mut [u32], small: f64) {
    let mut seen: HashSet<u32> = HashSet::default();
    for &s in faces {
        if !seen.insert(s) {
            continue;
        }
        let mut part = vec![s];
        let mut k = 0;
        let mut beside: HashMap<u32, f64> = HashMap::default();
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

/// 每個面在身體上是什麼。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    /// 頭、軀幹、尾巴……照原本的方法處理
    Other,
    /// 整條手臂或腿：只開一條縫，中間不橫切
    Limb,
    /// 手背、手心
    Hand,
    /// 腳背、腳底
    Foot,
}

/// label 只管「哪裡像關節」，這裡整理成拿來上材質的部位：
/// 手臂、腿整條一組（膝蓋、手肘不切），手分成手背和手心，腳分成腳背和腳底。
/// 只有下半身的模型沒有軀幹可以留，照內搭褲的打版，把骨盆分給左右兩條腿。
pub fn dress(m: &Mesh, groups: &[Vec<u32>], raw: &[u32], mirror: Option<&Mirror>) -> (Vec<u32>, Vec<Role>) {
    let mut out = raw.to_vec();
    let mut role = vec![Role::Other; raw.len()];
    let mut next = raw.iter().copied().max().unwrap_or(0) + 1;
    let ground = m.v.iter().map(|&v| m.p[v as usize][1]).fold(f64::INFINITY, f64::min);
    let height = m.v.iter().map(|&v| m.p[v as usize][1]).fold(f64::NEG_INFINITY, f64::max) - ground;
    for g in groups {
        let whole: f64 = g.iter().map(|&f| m.area[f as usize]).sum();
        // 部位之間怎麼接的
        let mut size: BTreeMap<u32, f64> = BTreeMap::new();
        let mut touch: BTreeMap<u32, BTreeMap<u32, f64>> = BTreeMap::new();
        for &f in g {
            *size.entry(raw[f as usize]).or_default() += m.area[f as usize];
            for c in m.corners(f).filter(|&c| m.twin[c] != NONE) {
                let o = raw[m.face[m.twin[c] as usize] as usize];
                if o != raw[f as usize] {
                    *touch.entry(raw[f as usize]).or_default().entry(o).or_default() += m.elen[c];
                }
            }
        }
        if size.len() < 2 {
            continue;
        }
        // 最先編號的是軀幹；萬一被併掉了，就用接最多部位的那個
        let first = *size.keys().next().unwrap();
        let root = if touch.get(&first).map_or(0, |t| t.len()) > 1 { first } else { *size.keys().max_by_key(|k| (touch.get(k).map_or(0, |t| t.len()), std::cmp::Reverse(**k))).unwrap() };
        let mut up: BTreeMap<u32, u32> = BTreeMap::from([(root, root)]);
        let mut order = vec![root];
        let mut k = 0;
        while k < order.len() {
            let a = order[k];
            for &b in touch.get(&a).into_iter().flat_map(|t| t.keys()) {
                if !up.contains_key(&b) {
                    up.insert(b, a);
                    order.push(b);
                }
            }
            k += 1;
        }
        let kids = |a: u32| -> Vec<u32> { order.iter().copied().filter(|&b| b != a && up[&b] == a).collect() };
        // 從軀幹往外，一節接一節沒有分岔的就是同一條手腳（脖子接頭也是）
        let mut limbs: Vec<Vec<u32>> = Vec::new();
        for &a in &order {
            if a == root || (up[&a] != root && kids(up[&a]).len() == 1) {
                continue;
            }
            let mut chain = vec![a];
            while let [b] = kids(*chain.last().unwrap())[..] {
                chain.push(b);
            }
            if kids(*chain.last().unwrap()).is_empty() {
                limbs.push(chain);
            }
        }
        // 要處理的手腳：(面, 認出來的末端)
        let stance = stance(m, g, ground, height);
        let mut jobs: Vec<(Vec<u32>, HashSet<u32>)> = Vec::new();
        if let Some(s) = stance.as_ref().filter(|s| s.legs_only) {
            // 只有下半身：沒有軀幹可以留，骨盆分給左右兩條腿
            let mut two = [s.legs[0].clone(), s.legs[1].clone()];
            let have: HashSet<u32> = two.iter().flatten().copied().collect();
            let x = |l: &[u32]| l.iter().map(|&f| m.area[f as usize] * middle(m, f)).sum::<f64>() / l.iter().map(|&f| m.area[f as usize]).sum::<f64>();
            let left = x(&two[0]) < x(&two[1]);
            let hips: Vec<u32> = g.iter().copied().filter(|f| !have.contains(f)).collect();
            let half = halve(m, &hips, &two, s.x, left);
            hips.iter().zip(half).for_each(|(&f, k)| two[k as usize].push(f));
            jobs.extend(two.into_iter().map(|l| (l, HashSet::default())));
        } else {
            for chain in &limbs {
                let last = *chain.last().unwrap();
                let mut faces: Vec<u32> = g.iter().copied().filter(|&f| chain.contains(&raw[f as usize])).collect();
                let size_of = |l: &[u32]| l.iter().map(|&f| m.area[f as usize]).sum::<f64>();
                // 大腿被算到軀幹去的腿，把胯下以下的面收回來
                for leg in stance.iter().flat_map(|s| &s.legs) {
                    let have: HashSet<u32> = faces.iter().copied().collect();
                    let miss: Vec<u32> = leg.iter().copied().filter(|f| !have.contains(f)).collect();
                    let (part, all) = (size_of(&miss), size_of(leg));
                    if part < 0.8 * all && part > 0.1 * all {
                        faces.extend(miss);
                    }
                }
                let area = size_of(&faces);
                let end = if chain.len() > 1 && size[&last] < 0.33 * area { faces.iter().copied().filter(|&f| raw[f as usize] == last).collect() } else { HashSet::default() };
                jobs.push((faces, end));
            }
        }
        let mut done: HashSet<u32> = HashSet::default();
        for (faces, near) in &jobs {
            if faces.iter().any(|f| done.contains(f)) {
                continue;
            }
            let area: f64 = faces.iter().map(|&f| m.area[f as usize]).sum();
            let Some(tube) = Tube::new(m, faces) else { continue };
            // 手腳是細長的一條；頭、耳朵、角、尾巴不是，或是不用再分
            let stands = tube.low < ground + 0.03 * height && tube.high - tube.low > 0.2 * height;
            // 四隻腳的動物維持原本的切法；沒有手腕的（耳朵、鰭）也不當成手
            if stands && stance.is_none() || !stands && (near.is_empty() || !tube.fingers(m)) || area < 0.02 * whole {
                continue;
            }
            let mut end = if stands { tube.foot(m).unwrap_or_default() } else { HashSet::default() };
            if end.is_empty() {
                end = near.clone();
            }
            let sides = if end.is_empty() { None } else { split_sides(m, &end, stands) };
            // 左右對稱的兩條用同一種切法
            let twin: Option<Vec<u32>> = mirror.and_then(|s| {
                let own: HashSet<u32> = faces.iter().copied().collect();
                let t: Vec<u32> = faces.iter().map(|&f| s.face[f as usize]).collect();
                t.iter().all(|t| *t != NONE && !own.contains(t)).then_some(t)
            });
            for list in [Some(faces), twin.as_ref()].into_iter().flatten() {
                for (&f, &src) in list.iter().zip(faces) {
                    done.insert(f);
                    let part = match (&sides, end.contains(&src)) {
                        (Some(s), true) => 1 + s.contains(&src) as u32,
                        (None, true) => 1,
                        _ => 0,
                    };
                    out[f as usize] = next + part;
                    role[f as usize] = if part == 0 { Role::Limb } else if sides.is_none() { Role::Other } else if stands { Role::Foot } else { Role::Hand };
                }
                next += 3;
            }
        }
    }
    (out, role)
}

/// 把骨盆沿著中線分給兩條腿，盡量走直線。回傳每個面是不是屬於第二條腿。
fn halve(m: &Mesh, hips: &[u32], legs: &[Vec<u32>; 2], x: f64, left: bool) -> Vec<bool> {
    let index: HashMap<u32, usize> = hips.iter().enumerate().map(|(i, &f)| (f, i)).collect();
    let owner: HashMap<u32, usize> = legs.iter().enumerate().flat_map(|(k, l)| l.iter().map(move |&f| (f, k))).collect();
    let n = hips.len();
    let area: f64 = hips.iter().map(|&f| m.area[f as usize]).sum();
    let band = 0.04 * area.sqrt();
    let mut flow = Flow::new(n + 2);
    for (i, &f) in hips.iter().enumerate() {
        let d = middle(m, f) - x;
        let pull = m.area[f as usize] * d.abs() / band / band + 1e-9;
        if (d < 0.0) == left {
            flow.link(n, i, pull, 0.0);
        } else {
            flow.link(i, n + 1, pull, 0.0);
        }
        for c in m.corners(f).filter(|&c| m.twin[c] != NONE) {
            let g = m.face[m.twin[c] as usize];
            match (index.get(&g), owner.get(&g)) {
                (Some(&j), _) if (c as u32) < m.twin[c] => flow.link(i, j, m.elen[c], m.elen[c]),
                (None, Some(0)) => flow.link(n, i, m.elen[c], 0.0),
                (None, Some(_)) => flow.link(i, n + 1, m.elen[c], 0.0),
                _ => {}
            }
        }
    }
    flow.cut(n, n + 1)[..n].iter().map(|s| !s).collect()
}

/// 兩隻腳站著的樣子。
struct Stance {
    /// 胯下以下，左右各一條
    legs: [Vec<u32>; 2],
    /// 胯下的左右位置
    x: f64,
    /// 胯下以上只有骨盆，沒有上半身
    legs_only: bool,
}

/// 從地面往上看，兩條腿在哪裡接起來。四隻腳的動物、裙子、穿著靴子的單腳都是 None。
fn stance(m: &Mesh, g: &[u32], ground: f64, height: f64) -> Option<Stance> {
    let whole: f64 = g.iter().map(|&f| m.area[f as usize]).sum();
    let ys = |f: u32| m.corners(f).map(|c| m.p[m.v[c] as usize][1]);
    let mut order: Vec<(f64, u32)> = g.iter().map(|&f| (ys(f).fold(f64::NEG_INFINITY, f64::max), f)).collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let index: HashMap<u32, usize> = order.iter().enumerate().map(|(i, q)| (q.1, i)).collect();
    let mut up: Vec<usize> = (0..order.len()).collect();
    fn root(up: &mut [usize], mut i: usize) -> usize {
        while up[i] != i {
            up[i] = up[up[i]];
            i = up[i];
        }
        i
    }
    let mut area: Vec<f64> = order.iter().map(|q| m.area[q.1 as usize]).collect();
    let mut stands: Vec<bool> = order.iter().map(|q| ys(q.1).fold(f64::INFINITY, f64::min) < ground + 0.03 * height).collect();
    let mut found: Option<Stance> = None;
    for i in 0..order.len() {
        let f = order[i].1;
        for c in m.corners(f).filter(|&c| m.twin[c] != NONE) {
            let Some(&j) = index.get(&m.face[m.twin[c] as usize]) else { continue };
            if j > i {
                continue;
            }
            let (a, b) = (root(&mut up, i), root(&mut up, j));
            if a == b {
                continue;
            }
            if stands[a] && stands[b] && area[a].min(area[b]) > 0.05 * whole {
                if found.is_some() {
                    return None; // 不只兩條腿
                }
                let mut legs = [Vec::new(), Vec::new()];
                for k in 0..i {
                    let r = root(&mut up, k);
                    if r == a || r == b {
                        legs[(r == b) as usize].push(order[k].1);
                    }
                }
                let below = area[a] + area[b];
                let (top, fork) = (order.last().unwrap().0, order[i].0);
                let alike = area[a].min(area[b]) > 0.4 * area[a].max(area[b]);
                found = alike.then(|| Stance { legs, x: 0.5 * (m.p[m.v[c] as usize][0] + m.p[m.v[m.next[c] as usize] as usize][0]), legs_only: top - fork < 0.7 * (fork - ground) && below > 0.45 * whole });
                found.as_ref()?;
            }
            up[b] = a;
            area[a] += area[b];
            stands[a] |= stands[b];
        }
    }
    // 膝蓋的高度剛好只有兩條腿才算；牛、馬有四條
    let fork = found.as_ref()?.legs.iter().flatten().map(|&f| ys(f).fold(f64::NEG_INFINITY, f64::max)).fold(ground, f64::max);
    let low: HashSet<u32> = g.iter().copied().filter(|&f| ys(f).fold(f64::NEG_INFINITY, f64::max) < ground + 0.5 * (fork - ground)).collect();
    let mut seen: HashSet<u32> = HashSet::default();
    let mut count = 0;
    for &s in g.iter().filter(|f| low.contains(f)) {
        if !seen.insert(s) {
            continue;
        }
        let mut part = vec![s];
        let mut k = 0;
        while k < part.len() {
            for c in m.corners(part[k]).filter(|&c| m.twin[c] != NONE) {
                let f = m.face[m.twin[c] as usize];
                if low.contains(&f) && seen.insert(f) {
                    part.push(f);
                }
            }
            k += 1;
        }
        let size: f64 = part.iter().map(|&f| m.area[f as usize]).sum();
        count += (size > 0.005 * whole && part.iter().any(|&f| ys(f).any(|y| y < ground + 0.05 * height))) as usize;
    }
    if count == 2 { found } else { None }
}

fn middle(m: &Mesh, f: u32) -> f64 {
    m.corners(f).map(|c| m.p[m.v[c] as usize][0]).sum::<f64>() / m.corners(f).len() as f64
}

/// 一條手腳。
struct Tube {
    faces: Vec<u32>,
    low: f64,
    high: f64,
}

impl Tube {
    fn new(m: &Mesh, faces: &[u32]) -> Option<Tube> {
        let y = |&f: &u32| m.corners(f).map(|c| m.p[m.v[c] as usize][1]).collect::<Vec<f64>>();
        let all: Vec<f64> = faces.iter().flat_map(y).collect();
        (faces.len() > 30).then(|| Tube { faces: faces.to_vec(), low: all.iter().copied().fold(f64::INFINITY, f64::min), high: all.iter().copied().fold(f64::NEG_INFINITY, f64::max) })
    }

    /// 末端有沒有三根以上的手指（腳趾）。
    fn fingers(&self, m: &Mesh) -> bool {
        let a = Area::new(m, self.faces.clone());
        a.tips().len() >= 4
    }

    /// 站在地上的腿，腳是哪些面：從地面往上，一圈的長度縮到差不多最細的地方就是腳踝。
    fn foot(&self, m: &Mesh) -> Option<HashSet<u32>> {
        const N: usize = 160;
        let step = (self.high - self.low) / N as f64;
        let mut ring = vec![0.0; N + 1];
        for &f in &self.faces {
            for t in &m.tris[f as usize] {
                let mut q = t.map(|c| m.p[m.v[c as usize] as usize]);
                q.sort_by(|a, b| a[1].total_cmp(&b[1]));
                let [a, b, c] = q;
                if c[1] - a[1] < 1e-12 {
                    continue;
                }
                let mid = crate::geom::lerp(a, c, (b[1] - a[1]) / (c[1] - a[1]));
                let widest = dist2(mid, b).sqrt();
                for k in ((a[1] - self.low) / step).ceil() as usize..=(((c[1] - self.low) / step) as usize).min(N) {
                    let y = self.low + k as f64 * step;
                    let part = if y < b[1] { (y - a[1]) / (b[1] - a[1]) } else if c[1] > b[1] { (c[1] - y) / (c[1] - b[1]) } else { 1.0 };
                    ring[k] += widest * part.clamp(0.0, 1.0);
                }
            }
        }
        // 腳踝不會高過腿的四成；太靠近地面的地方還在腳底
        let (from, to) = ((0.02 * N as f64) as usize, (0.4 * N as f64) as usize);
        let thin = (from..to).map(|k| ring[k]).fold(f64::INFINITY, f64::min);
        let wide = (0..to).map(|k| ring[k]).fold(0.0, f64::max);
        if !(thin > 0.0) || wide < 1.25 * thin {
            return None;
        }
        let top = (from..to).max_by(|&a, &b| ring[a].total_cmp(&ring[b]).then(b.cmp(&a)))?;
        // 最寬的在上面表示那是小腿肚，改從地面開始找
        let start = if ring[from] > 1.15 * thin { from } else { top.min(to - 1) };
        let k = (start..to).find(|&k| ring[k] < 1.12 * thin)?;
        let at = self.low + (k as f64 + 1.0) * step;
        let band = 0.35 * thin / PI;
        // 貼著網格的一圈，盡量水平
        let index: HashMap<u32, usize> = self.faces.iter().enumerate().map(|(i, &f)| (f, i)).collect();
        let n = self.faces.len();
        let mut flow = Flow::new(n + 2);
        let mut last = false;
        for (i, &f) in self.faces.iter().enumerate() {
            let y = m.corners(f).map(|c| m.p[m.v[c] as usize][1]).sum::<f64>() / m.corners(f).len() as f64;
            let pull = 0.6 * m.area[f as usize] * (y - at).abs() / band / band;
            if y < at - band {
                flow.link(n, i, f64::INFINITY, 0.0);
            } else if y > at + band {
                flow.link(i, n + 1, f64::INFINITY, 0.0);
                last = true;
            } else if y < at {
                flow.link(n, i, pull, 0.0);
            } else {
                flow.link(i, n + 1, pull, 0.0);
            }
            for c in m.corners(f) {
                let t = m.twin[c];
                if t != NONE && (c as u32) < t {
                    if let Some(&j) = index.get(&m.face[t as usize]) {
                        flow.link(i, j, m.elen[c], m.elen[c]);
                    }
                }
            }
        }
        if !last {
            return None;
        }
        let side = flow.cut(n, n + 1);
        Some((0..n).filter(|&i| side[i]).map(|i| self.faces[i]).collect())
    }
}

/// 把手分成手心和手背、腳分成腳底和腳背。回傳手心（腳底）那一面；分不開就是 None。
fn split_sides(m: &Mesh, end: &HashSet<u32>, stands: bool) -> Option<HashSet<u32>> {
    let mut faces: Vec<u32> = end.iter().copied().collect();
    faces.sort_unstable();
    let area: f64 = faces.iter().map(|&f| m.area[f as usize]).sum();
    // 腳看地面；手看哪個方向的面最多，那就是手心、手背朝的方向
    let (axis, line) = if stands {
        ([0.0, -1.0, 0.0], 0.45)
    } else {
        let mut s = [[0.0; 3]; 3];
        for &f in &faces {
            let n = m.normal[f as usize];
            (0..3).for_each(|i| (0..3).for_each(|j| s[i][j] += m.area[f as usize] * n[i] * n[j]));
        }
        let mut v = [0.36, 0.8, 0.48];
        for _ in 0..200 {
            let w = [0, 1, 2].map(|i| s[i][0] * v[0] + s[i][1] * v[1] + s[i][2] * v[2]);
            let l = len(w).max(1e-300);
            v = w.map(|k| k / l);
        }
        // 手心朝下、朝後
        let down = -v[1] - 0.5 * v[2];
        (if down < 0.0 { v.map(|k| -k) } else { v }, 0.0)
    };
    let dot = |f: u32| crate::geom::dot(m.normal[f as usize], axis);
    if stands && faces.iter().filter(|&&f| dot(f) > 0.8).map(|&f| m.area[f as usize]).sum::<f64>() < 0.12 * area {
        return None; // 圓圓的腳掌（動物），沒有平的腳底
    }
    let index: HashMap<u32, usize> = faces.iter().enumerate().map(|(i, &f)| (f, i)).collect();
    let n = faces.len();
    let front = if stands { toward_toes(m, &faces) } else { vec![1.0; n] };
    let mut flow = Flow::new(n + 2);
    for (i, &f) in faces.iter().enumerate() {
        // 腳跟、腳側的線壓低一點，才不會從旁邊看到；腳趾切在正側面，上下各半才攤得平
        let toe = ((front[i] - 0.6) / 0.15).clamp(0.0, 1.0);
        let line = if stands { 0.35 - 0.33 * toe } else { line };
        // 比這個窄的凹凸就不跟著彎
        let wide = (0.045 - 0.025 * toe) * area.sqrt();
        let k = m.area[f as usize] / wide * (dot(f) - line);
        if k > 0.0 {
            flow.link(n, i, k, 0.0);
        } else {
            flow.link(i, n + 1, -k, 0.0);
        }
        for c in m.corners(f) {
            let t = m.twin[c];
            if t != NONE && (c as u32) < t {
                if let Some(&j) = index.get(&m.face[t as usize]) {
                    let w = m.elen[c] * (1.0 - 0.5 * m.sharp[c]);
                    flow.link(i, j, w, w);
                }
            }
        }
    }
    let side = flow.cut(n, n + 1);
    let inside: HashSet<u32> = (0..n).filter(|&i| side[i]).map(|i| faces[i]).collect();
    // 兩邊都只留最大的一塊，零星的翻到另一邊
    let keep = biggest(m, &inside);
    let other: HashSet<u32> = faces.iter().copied().filter(|f| !keep.contains(f)).collect();
    let back = biggest(m, &other);
    let keep: HashSet<u32> = faces.into_iter().filter(|f| !back.contains(f)).collect();
    let a: f64 = keep.iter().map(|&f| m.area[f as usize]).sum();
    (a > 0.12 * area && a < 0.88 * area).then_some(keep)
}

/// 每個面在腳跟（0）到腳尖（1）之間的哪裡。
fn toward_toes(m: &Mesh, faces: &[u32]) -> Vec<f64> {
    let at: Vec<[f64; 2]> = faces.iter().map(|&f| {
        let c = m.corners(f);
        let k = 1.0 / c.len() as f64;
        c.fold([0.0; 2], |s, c| { let p = m.p[m.v[c] as usize]; [s[0] + k * p[0], s[1] + k * p[2]] })
    }).collect();
    let w: Vec<f64> = faces.iter().map(|&f| m.area[f as usize]).collect();
    let sum: f64 = w.iter().sum();
    let mid = [0, 1].map(|i| at.iter().zip(&w).map(|(p, w)| p[i] * w).sum::<f64>() / sum);
    let (mut a, mut b, mut d) = (0.0, 0.0, 0.0);
    for (p, w) in at.iter().zip(&w) {
        let q = [p[0] - mid[0], p[1] - mid[1]];
        a += w * q[0] * q[0];
        b += w * q[0] * q[1];
        d += w * q[1] * q[1];
    }
    let t = 0.5 * (2.0 * b).atan2(a - d);
    let mut dir = [t.cos(), t.sin()];
    // 腳踝的開口在腳跟那一邊
    let inside: HashSet<u32> = faces.iter().copied().collect();
    let (mut hole, mut long) = ([0.0; 2], 0.0);
    for (&f, p) in faces.iter().zip(&at) {
        for c in m.corners(f).filter(|&c| m.twin[c] == NONE || !inside.contains(&m.face[m.twin[c] as usize])) {
            long += m.elen[c];
            (0..2).for_each(|i| hole[i] += m.elen[c] * (p[i] - mid[i]));
        }
    }
    if long > 0.0 && hole[0] * dir[0] + hole[1] * dir[1] > 0.0 {
        dir = [-dir[0], -dir[1]];
    }
    let x: Vec<f64> = at.iter().map(|p| p[0] * dir[0] + p[1] * dir[1]).collect();
    let (lo, hi) = x.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |s, &x| (s.0.min(x), s.1.max(x)));
    x.into_iter().map(|x| (x - lo) / (hi - lo).max(1e-12)).collect()
}

fn biggest(m: &Mesh, faces: &HashSet<u32>) -> HashSet<u32> {
    let mut left: Vec<u32> = faces.iter().copied().collect();
    left.sort_unstable();
    let mut seen = HashSet::default();
    let mut best = (0.0, HashSet::default());
    for s in left {
        if !seen.insert(s) {
            continue;
        }
        let mut part = vec![s];
        let mut k = 0;
        while k < part.len() {
            for c in m.corners(part[k]).filter(|&c| m.twin[c] != NONE) {
                let g = m.face[m.twin[c] as usize];
                if faces.contains(&g) && seen.insert(g) {
                    part.push(g);
                }
            }
            k += 1;
        }
        let a: f64 = part.iter().map(|&f| m.area[f as usize]).sum();
        if a > best.0 {
            best = (a, part.into_iter().collect());
        }
    }
    best.1
}

/// 眉毛、睫毛、髮束這種細長條：一根沒有分岔的管子，頭尾越來越細，不是柱子或箱子。
/// 這種就算有稜角也不沿著稜線切，整條攤成一片。
pub fn strand(m: &Mesh, g: &[u32]) -> bool {
    if g.len() < 8 || g.len() > 4000 {
        return false;
    }
    let a = Area::new(m, g.to_vec());
    let far = |d: &[f64]| (0..d.len()).max_by(|&i, &j| d[i].total_cmp(&d[j]).then(j.cmp(&i))).unwrap();
    let start = far(&a.walk(0, f64::INFINITY));
    // 從端面的整個蓋子開始量，只從一個角量的話每一圈都會是斜的
    let d = {
        let d = a.walk(start, f64::INFINITY);
        let long = d[far(&d)];
        let at = |i: usize| a.corner[i].iter().map(|&v| d[v as usize]).sum::<f64>() / a.corner[i].len() as f64 / long;
        let place = |v: usize| m.p[a.verts[v] as usize];
        let tail = (0..d.len()).filter(|&v| d[v] > 0.25 * long && d[v] < 0.5 * long).collect::<Vec<_>>();
        let head = (0..d.len()).filter(|&v| d[v] < 0.12 * long).collect::<Vec<_>>();
        let mean = |l: &[usize]| [0, 1, 2].map(|k| l.iter().map(|&v| place(v)[k]).sum::<f64>() / l.len().max(1) as f64);
        let out = sub(mean(&head), mean(&tail));
        let l = len(out).max(1e-300);
        let lid: HashSet<usize> = (0..g.len()).filter(|&i| at(i) < 0.25 && crate::geom::dot(m.normal[g[i] as usize], out) > 0.8 * l)
            .flat_map(|i| a.corner[i].iter().map(|&v| v as usize)).collect();
        if tail.is_empty() || lid.is_empty() { d } else { let mut lid: Vec<usize> = lid.into_iter().collect(); lid.sort_unstable(); a.walk_all(&lid, f64::INFINITY) }
    };
    let long = d[far(&d)];
    if !long.is_finite() || long <= 0.0 {
        return false;
    }
    let girth = a.total / long; // 平均一圈多長
    if long < 1.5 * girth {
        return false;
    }
    let value: Vec<f64> = a.corner.iter().map(|l| l.iter().map(|&v| d[v as usize]).sum::<f64>() / l.len() as f64 / long).collect();
    // 有分岔的話，從某個距離切開會變成好幾塊
    let mut near: Vec<Vec<usize>> = vec![Vec::new(); g.len()];
    for p in &a.pairs {
        near[p.0].push(p.1);
        near[p.1].push(p.0);
    }
    let whole = |keep: &dyn Fn(usize) -> bool| {
        let Some(s) = (0..g.len()).find(|&i| keep(i)) else { return true };
        let mut seen = vec![false; g.len()];
        seen[s] = true;
        let mut todo = vec![s];
        while let Some(i) = todo.pop() {
            for &j in &near[i] {
                if keep(j) && !seen[j] {
                    seen[j] = true;
                    todo.push(j);
                }
            }
        }
        (0..g.len()).filter(|&i| keep(i) && !seen[i]).map(|i| a.size[i]).sum::<f64>() < 0.02 * a.total
    };
    if !(1..8).all(|k| { let t = k as f64 / 8.0; whole(&|i| value[i] <= t) && whole(&|i| value[i] > t) }) {
        return false;
    }
    // 兩頭：平平的蓋子（柱子、箱子）或開口有多大
    let center = |lo: f64, hi: f64| {
        let (mut c, mut w) = ([0.0; 3], 0.0);
        for i in (0..g.len()).filter(|&i| value[i] >= lo && value[i] <= hi) {
            let l = &a.corner[i];
            for &v in l {
                let p = m.p[a.verts[v as usize] as usize];
                (0..3).for_each(|k| c[k] += a.size[i] / l.len() as f64 * p[k]);
            }
            w += a.size[i];
        }
        (w > 0.0).then(|| c.map(|k| k / w))
    };
    // 中段最粗的一圈有多長
    const N: usize = 40;
    let mut ring = vec![0.0; N + 1];
    let local: HashMap<u32, usize> = a.verts.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    for &f in g {
        for t in &m.tris[f as usize] {
            let mut q = t.map(|c| { let v = m.v[c as usize]; (d[local[&v]] / long * N as f64, m.p[v as usize]) });
            q.sort_by(|x, y| x.0.total_cmp(&y.0));
            let [x, y, z] = q;
            if z.0 - x.0 <= 1e-9 {
                continue;
            }
            let widest = dist2(crate::geom::lerp(x.1, z.1, (y.0 - x.0) / (z.0 - x.0)), y.1).sqrt();
            for k in x.0.ceil() as usize..=(z.0 as usize).min(N) {
                let h = k as f64;
                let part = if h < y.0 { (h - x.0) / (y.0 - x.0) } else if z.0 > y.0 { (z.0 - h) / (z.0 - y.0) } else { 1.0 };
                ring[k] += widest * part.clamp(0.0, 1.0);
            }
        }
    }
    let thick = (N / 6..=N - N / 6).map(|k| (ring[k - 1] + ring[k] + ring[k + 1]) / 3.0).fold(girth, f64::max);
    // 彎的才像眉毛、髮束；直的（刀、木樁）要兩頭都很細才算
    let spine: Vec<[f64; 3]> = (0..6).filter_map(|k| center(k as f64 / 6.0, (k + 1) as f64 / 6.0)).collect();
    let bent = {
        let (p, q) = (spine[0], spine[spine.len() - 1]);
        let line = sub(q, p);
        let l = len(line).max(1e-300);
        spine.iter().map(|&c| len(cross(sub(c, p), line)) / l).fold(0.0, f64::max) > 0.035 * long
    };
    let limit = if bent { 0.82 } else { 0.55 } * thick;
    let mut open = 0;
    for (lo, hi, tail) in [(0.0, 0.2, (0.2, 0.45)), (0.8, 1.0, (0.55, 0.8))] {
        let (Some(p), Some(q)) = (center(lo, hi), center(tail.0, tail.1)) else { return false };
        let out = sub(p, q);
        let l = len(out).max(1e-300);
        let flat = |i: usize| value[i] >= lo && value[i] <= hi && crate::geom::dot(m.normal[g[i] as usize], out) > 0.8 * l;
        let mut rim = a.pairs.iter().filter(|p| flat(p.0) != flat(p.1)).map(|p| p.2).sum::<f64>();
        let hole: f64 = (0..g.len()).filter(|&i| value[i] >= lo && value[i] <= hi).flat_map(|i| m.corners(g[i])).filter(|&c| m.twin[c] == NONE).map(|c| m.elen[c]).sum();
        if hole > 0.0 {
            open += 1;
            rim = 0.0;
        }
        if rim > limit {
            return false;
        }
    }
    // 開口只能在根部那一頭；兩頭都開的是水管
    let inside: f64 = (0..g.len()).filter(|&i| value[i] > 0.2 && value[i] < 0.8).flat_map(|i| m.corners(g[i])).filter(|&c| m.twin[c] == NONE).map(|c| m.elen[c]).sum();
    open < 2 && inside <= 0.0
}
