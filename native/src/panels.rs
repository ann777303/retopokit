//! 道具（非生物）的分片：照美術的習慣，沿著硬邊和倒角分成一塊塊的板件。
//!
//! 對照過幾十個美術自己拆的道具：接近 90 度的硬邊大多會切開，平的地方幾乎不切。
//! 倒角（用兩三排窄面做出來的圓邊）也算硬邊，窄面跟著比較大的那一塊走。

use crate::geom::{cross, dot, len, sub, V3};
use crate::unwrap::{Mesh, NONE};
use std::collections::{BTreeMap, HashMap, HashSet};

/// 折超過這個角度就是硬邊。六角柱是 60 度，要留在一起。
const HARD: f64 = 62.0;

fn angle(a: V3, b: V3) -> f64 {
    dot(a, b).clamp(-1.0, 1.0).acos().to_degrees()
}

/// 從邊 c 的中點垂直走進它的面，一路貼著表面直走。回傳 (走到多遠, 那裡的法線)。
fn trace(m: &Mesh, c: usize, reach: f64) -> Vec<(f64, V3)> {
    let at = |c: usize| m.p[m.v[c] as usize];
    let unit = |v: V3| { let l = len(v).max(1e-300); v.map(|k| k / l) };
    let mut c = c;
    let mut f = m.face[c] as usize;
    let along = unit(sub(at(m.next[c] as usize), at(c)));
    let mut d = cross(m.normal[f], along);
    let mut p = { let (a, b) = (at(c), at(m.next[c] as usize)); [0, 1, 2].map(|k| 0.5 * (a[k] + b[k])) };
    let mut out = vec![(0.0, m.normal[f])];
    let mut gone = 0.0;
    for _ in 0..64 {
        // 從哪一條邊出去
        let n = m.normal[f];
        let side = cross(n, d);
        let mut best = (f64::INFINITY, NONE);
        for k in m.corners(f as u32) {
            if k == c {
                continue;
            }
            let (a, b) = (sub(at(k), p), sub(at(m.next[k] as usize), p));
            let (sa, sb) = (dot(a, side), dot(b, side));
            if (sa > 0.0) == (sb > 0.0) {
                continue;
            }
            let t = sa / (sa - sb);
            let s = dot(a, d) * (1.0 - t) + dot(b, d) * t;
            if s > 1e-12 && s < best.0 {
                best = (s, k as u32);
            }
        }
        if best.1 == NONE {
            break;
        }
        gone += best.0;
        let t = m.twin[best.1 as usize];
        if gone >= reach || t == NONE {
            break;
        }
        (0..3).for_each(|k| p[k] += d[k] * best.0);
        // 轉過這條邊，繼續直走
        c = t as usize;
        f = m.face[c] as usize;
        let e = unit(sub(at(m.next[c] as usize), at(c)));
        let a = dot(d, e);
        let w = (1.0 - a * a).max(0.0).sqrt();
        let inward = cross(m.normal[f], e);
        d = unit([0, 1, 2].map(|k| a * e[k] + w * inward[k]));
        out.push((gone, m.normal[f]));
    }
    out
}

/// 走出去多遠之後開始是平順的面：回傳 (距離, 那裡的法線)。一路都在彎就是 None。
fn settle(path: &[(f64, V3)], narrow: f64, rest: f64) -> Option<(f64, V3)> {
    (0..path.len()).take_while(|&i| path[i].0 <= narrow).find_map(|i| {
        let (x, n) = path[i];
        path[i..].iter().take_while(|q| q.0 < x + rest).all(|q| angle(n, q.1) < 13.0).then_some((x, n))
    })
}

/// 這條邊兩側的面差幾度：倒角（幾排窄面做出來的圓邊）看的是倒角兩側的大面。
/// 一路都在彎（細圓棒、球）看不出來時是 None。size 是整個物件的大小。
fn fold(m: &Mesh, c: usize, size: f64) -> Option<f64> {
    let t = m.twin[c];
    let bend = angle(m.normal[m.face[c] as usize], m.normal[m.face[t as usize] as usize]);
    // 太尖的一定是邊；幾乎平的（四邊形的對角線）一定不是
    if bend >= 100.0 || bend < 2.0 {
        return Some(bend);
    }
    let (narrow, rest) = (0.06 * size, 0.025 * size);
    let a = settle(&trace(m, c, narrow + rest), narrow, rest)?;
    let b = settle(&trace(m, t as usize, narrow + rest), narrow, rest)?;
    // 淺淺的凹線、螺紋：兩邊走出去還是同一個方向，不算邊
    Some(if a.0 + b.0 <= 1.1 * narrow { angle(a.1, b.1) } else { bend })
}

/// 有多少比例的面積是平的。人和動物幾乎是 0，道具通常一成以上。
fn flatness(m: &Mesh, faces: &[u32], size: f64) -> f64 {
    let mut flat = 0.0;
    for &f in faces {
        let r = m.corners(f);
        let n = r.len() as f64;
        let turn: f64 = r.map(|c| {
            let path = trace(m, c, 0.06 * size);
            path.iter().map(|q| angle(q.1, path[0].1)).fold(0.0, f64::max)
        }).sum();
        if turn / n < 4.0 {
            flat += m.area[f as usize];
        }
    }
    flat / (size * size)
}

/// 杯子、鍋子、燈罩、瓶子：大部分的面都繞著同一根軸。
fn turned(m: &Mesh, faces: &[u32], area: f64) -> Option<usize> {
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

/// 是不是球（或半球）：每個面都背對同一個中心。眼球、頭、珠子不分蓋子和側面。
fn ball(m: &Mesh, faces: &[u32], area: f64) -> bool {
    let mid = |f: u32| {
        let c = m.corners(f);
        let n = c.len() as f64;
        c.fold([0.0; 3], |s, c| [0, 1, 2].map(|k| s[k] + m.p[m.v[c] as usize][k] / n))
    };
    let mean = |g: &dyn Fn(u32) -> V3| {
        faces.iter().fold([0.0; 3], |s, &f| [0, 1, 2].map(|k| s[k] + g(f)[k] * m.area[f as usize] / area))
    };
    // 找出最符合「位置 = 中心 + 半徑 × 法線」的球
    let (p, n) = (mean(&mid), mean(&|f| m.normal[f as usize]));
    let (mut a, mut b) = (0.0, 0.0);
    for &f in faces {
        let (d, e) = (sub(mid(f), p), sub(m.normal[f as usize], n));
        a += dot(d, e) * m.area[f as usize];
        b += dot(e, e) * m.area[f as usize];
    }
    let radius = a / b.max(1e-300);
    let center = [0, 1, 2].map(|k| p[k] - radius * n[k]);
    let away: f64 = faces.iter().filter(|&&f| {
        let d = sub(mid(f), center);
        dot(d, m.normal[f as usize]) > 0.9 * len(d)
    }).map(|&f| m.area[f as usize]).sum();
    b > 0.05 * area && radius > 0.0 && away > 0.75 * area
}

/// 沿相鄰的面分成一群群；same 決定兩個面算不算同一群。
fn flood(m: &Mesh, faces: &[u32], same: &dyn Fn(u32, u32) -> bool) -> Vec<Vec<u32>> {
    let mut left: HashSet<u32> = faces.iter().copied().collect();
    let mut out = Vec::new();
    for &s in faces {
        if !left.remove(&s) {
            continue;
        }
        let mut part = vec![s];
        let mut k = 0;
        while k < part.len() {
            for c in m.corners(part[k]) {
                let t = m.twin[c];
                if t != NONE && same(part[k], m.face[t as usize]) && left.remove(&m.face[t as usize]) {
                    part.push(m.face[t as usize]);
                }
            }
            k += 1;
        }
        out.push(part);
    }
    out
}

/// 杯底、鍋底、瓶蓋：轉出來的形狀裡，朝著軸方向的圓盤自己一片，側面才能攤成一條。
fn lids(m: &Mesh, faces: &[u32], area: f64) -> HashMap<u32, usize> {
    let mut out = HashMap::new();
    let axis = match turned(m, faces, area) {
        Some(k) if {
            // 要真的有側壁，蓋子才有意義；眼球那種淺淺的透鏡形不用分
            let wall: f64 = faces.iter().filter(|&&f| m.normal[f as usize][k].abs() < 0.4).map(|&f| m.area[f as usize]).sum();
            wall > 0.15 * area
        } => k,
        _ => return out,
    };
    // 圓滾滾的（頭、眼球、鍋身）只有真的平的底才算蓋子
    let round = ball(m, faces, area);
    let cap = |f: u32| m.normal[f as usize][axis];
    let kind = |f: u32| if cap(f) > 0.75 { 1 } else if cap(f) < -0.75 { -1 } else { 0 };
    let mut n = 0;
    for part in flood(m, faces, &|a, b| kind(a) == kind(b)) {
        let size: f64 = part.iter().map(|&f| m.area[f as usize]).sum();
        if kind(part[0]) == 0 || size < 0.01 * area || size > 0.7 * area {
            continue;
        }
        if round && part.iter().map(|&f| cap(f).abs() * m.area[f as usize]).sum::<f64>() < 0.97 * size {
            continue;
        }
        // 只有一圈邊界的才是圓盤；燈罩那種環狀的留在側面
        let inside: HashSet<u32> = part.iter().copied().collect();
        let mut next: HashMap<u32, u32> = HashMap::new();
        for c in part.iter().flat_map(|&f| m.corners(f)) {
            let t = m.twin[c];
            if t == NONE || !inside.contains(&m.face[t as usize]) {
                next.insert(m.v[c], m.v[m.next[c] as usize]);
            }
        }
        let total = next.len();
        let mut steps = 0;
        if let Some((&s, _)) = next.iter().min() {
            let mut v = s;
            while let Some(w) = next.remove(&v) {
                v = w;
                steps += 1;
            }
        }
        if steps == total {
            n += 1;
            part.iter().for_each(|&f| { out.insert(f, n); });
        }
    }
    out
}

/// 兩塊之間的界線：總長、看得出角度的長度、其中是硬邊的長度。
#[derive(Clone, Copy, Default)]
struct Border {
    all: f64,
    known: f64,
    hard: f64,
    /// 折超過 100 度的長度
    sharp: f64,
    /// 長度乘上實際折的角度
    bend: f64,
}

impl Border {
    fn add(&mut self, o: Border) {
        self.all += o.all;
        self.known += o.known;
        self.hard += o.hard;
        self.sharp += o.sharp;
        self.bend += o.bend;
    }

    /// 有多硬，0 到 1。看不出來的當成平順。
    fn hardness(&self) -> f64 {
        if self.known < 0.25 * self.all { self.hard / self.all.max(1e-300) } else { self.hard / self.known }
    }
}

/// 每個面屬於哪一塊板件。
pub fn label(m: &Mesh, faces: &[u32], out: &mut [u32], next: &mut u32) {
    let area: f64 = faces.iter().map(|&f| m.area[f as usize]).sum();
    let size = area.sqrt();
    let lid = lids(m, faces, area);
    // 先分成一小塊一小塊方向相近的面
    let mut parts: Vec<Vec<u32>> = Vec::new();
    for group in flood(m, faces, &|a, b| lid.get(&a) == lid.get(&b)) {
        parts.extend(crate::unwrap::cluster(m, &group, 0.045));
    }
    let mut home: HashMap<u32, usize> = HashMap::new();
    for (i, p) in parts.iter().enumerate() {
        p.iter().for_each(|&f| { home.insert(f, i); });
    }
    let mut near: Vec<BTreeMap<usize, Border>> = vec![BTreeMap::new(); parts.len()];
    for &f in faces {
        for c in m.corners(f) {
            let t = m.twin[c];
            if t == NONE || (c as u32) > t {
                continue;
            }
            let g = m.face[t as usize];
            let (i, j) = (home[&f], home[&g]);
            if i == j {
                continue;
            }
            let l = m.elen[c];
            let bend = angle(m.normal[f as usize], m.normal[g as usize]);
            let sharp = if bend >= 100.0 { l } else { 0.0 };
            let b = if lid.get(&f) != lid.get(&g) {
                Border { all: l, known: l, hard: l, sharp: l, bend: 180.0 * l }
            } else {
                match fold(m, c, size) {
                    Some(a) => Border { all: l, known: l, hard: if a >= HARD { l } else { 0.0 }, sharp, bend: bend * l },
                    None => Border { all: l, known: 0.0, hard: 0.0, sharp, bend: bend * l },
                }
            };
            near[i].entry(j).or_default().add(b);
            near[j].entry(i).or_default().add(b);
        }
    }
    let mut weight: Vec<f64> = parts.iter().map(|p| p.iter().map(|&f| m.area[f as usize]).sum()).collect();
    let join = |parts: &mut Vec<Vec<u32>>, near: &mut Vec<BTreeMap<usize, Border>>, weight: &mut Vec<f64>, i: usize, j: usize| {
        // j 併進 i
        let p = std::mem::take(&mut parts[j]);
        parts[i].extend(p);
        weight[i] += std::mem::take(&mut weight[j]);
        for (k, b) in std::mem::take(&mut near[j]) {
            near[k].remove(&j);
            if k != i {
                near[i].entry(k).or_default().add(b);
                near[k].entry(i).or_default().add(b);
            }
        }
    };
    let mut open: Vec<f64> = parts.iter()
        .map(|p| p.iter().flat_map(|&f| m.corners(f)).filter(|&c| m.twin[c] == NONE).map(|c| m.elen[c]).sum())
        .collect();
    let around = |near: &BTreeMap<usize, Border>| near.values().map(|b| b.all).sum::<f64>();
    let width = |near: &BTreeMap<usize, Border>, open: f64, w: f64| 2.0 * w / (around(near) + open).max(1e-300);
    let mut thin: Vec<bool> = (0..parts.len()).map(|i| width(&near[i], open[i], weight[i]) < 0.035 * size).collect();
    // 從最平順、最長的界線開始接。界線是兩整塊之間的，一個小缺口不會讓兩塊黏在一起。
    // 窄條（倒角、滾邊）分開處理，免得兩邊的大面從這裡連起來
    let soft = |b: &Border| b.all * (1.0 - b.hardness());
    // 一圈細邊被分成好幾段的，先頭接頭接回一圈，才不會一段跟上面、一段跟下面
    loop {
        let mut best: Option<(f64, usize, usize)> = None;
        for i in (0..parts.len()).filter(|&i| !parts[i].is_empty()) {
            for (&j, b) in near[i].range(i + 1..).filter(|q| thin[*q.0] == thin[i]) {
                let short = (around(&near[i]) + open[i]).min(around(&near[j]) + open[j]);
                let bend = b.bend / b.all.max(1e-300);
                let full = thin[i] || b.all > 0.6 * width(&near[i], open[i], weight[i]).max(width(&near[j], open[j], weight[j]));
                if b.all < 0.25 * short && bend < (if thin[i] { 32.0 } else { 12.0 }) && full && best.map_or(true, |x| bend < x.0) {
                    best = Some((bend, i, j));
                }
            }
        }
        let Some((_, i, j)) = best else { break };
        open[i] += open[j];
        join(&mut parts, &mut near, &mut weight, i, j);
    }
    for narrow in [false, true] {
        if narrow {
            // 倒角跟著旁邊比較大的那一塊；一排接一排，從大面往外收
            loop {
                let mut best: Option<(f64, usize, usize)> = None;
                for i in (0..parts.len()).filter(|&i| thin[i] && !parts[i].is_empty()) {
                    let total = around(&near[i]);
                    for (&j, b) in near[i].iter().filter(|q| !thin[*q.0]) {
                        let k = soft(b) * (1.0 + (weight[j] / area).sqrt());
                        if b.hardness() <= 0.5 && soft(b) > 0.2 * total && best.map_or(true, |x| k > x.0) {
                            best = Some((k, j, i));
                        }
                    }
                }
                let Some((_, i, j)) = best else { break };
                open[i] += open[j];
                join(&mut parts, &mut near, &mut weight, i, j);
            }
        }
        loop {
            let mut best: Option<(f64, usize, usize)> = None;
            for i in (0..parts.len()).filter(|&i| thin[i] == narrow && !parts[i].is_empty()) {
                for (&j, b) in near[i].range(i + 1..) {
                    // 只碰到一個角的不算
                    let slim = width(&near[i], open[i], weight[i]).min(width(&near[j], open[j], weight[j]));
                    if thin[j] == narrow && b.hardness() <= 0.3 && b.all > 0.3 * slim && best.map_or(true, |x| soft(b) > x.0) {
                        best = Some((soft(b), i, j));
                    }
                }
            }
            let Some((_, i, j)) = best else { break };
            open[i] += open[j];
            join(&mut parts, &mut near, &mut weight, i, j);
        }
    }
    // 一圈細邊裡漏掉的幾段：頭尾平順地接著的那一塊已經收了整圈，就跟著它
    loop {
        let mut best: Option<(f64, usize, usize)> = None;
        for i in (0..parts.len()).filter(|&i| !parts[i].is_empty() && weight[i] < 0.1 * area && !lid.contains_key(&parts[i][0])) {
            let w = width(&near[i], open[i], weight[i]);
            // 寬一點的（鍋子內壁的一段）要是長條，而且是頭尾相接，不是整個長邊貼著
            let slender = w < 0.075 * (around(&near[i]) + open[i]);
            let enough = if thin[i] && weight[i] < 0.01 * area { 0.7..f64::INFINITY } else if slender { 1.2..3.0 } else { continue };
            // 同時貼著好幾面的一整圈框，跟誰都不對，自己留一片
            let total: f64 = near[i].values().map(soft).sum();
            for (&j, b) in near[i].iter().filter(|q| weight[*q.0] > weight[i] && !lid.contains_key(&parts[*q.0][0])) {
                let k = (b.known - b.hard) / w.max(1e-300);
                if enough.contains(&k) && soft(b) > 0.35 * total && best.map_or(true, |x| k > x.0) {
                    best = Some((k, j, i));
                }
            }
        }
        let Some((_, i, j)) = best else { break };
        open[i] += open[j];
        join(&mut parts, &mut near, &mut weight, i, j);
    }
    // 折彎的長條（彎折的帶子、板子四周的側面）：頭接頭的地方不用切開，攤開就是一條
    loop {
        let mut best: Option<(f64, usize, usize)> = None;
        for i in (0..parts.len()).filter(|&i| !parts[i].is_empty() && !lid.contains_key(&parts[i][0])) {
            for (&j, b) in near[i].range(i + 1..) {
                let short = (around(&near[i]) + open[i]).min(around(&near[j]) + open[j]);
                // 要整個寬度都接著才是長條；只碰到一小段的是兩塊不相干的面
                let (wi, wj) = (width(&near[i], open[i], weight[i]), width(&near[j], open[j], weight[j]));
                let (wide, slim) = (wi.max(wj), wi.min(wj));
                if b.all < 0.2 * short && b.all > 0.6 * wide && b.all < 1.7 * slim && weight[i].min(weight[j]) < 0.16 * area && !lid.contains_key(&parts[j][0]) && b.sharp < 0.3 * b.all && best.map_or(true, |x| b.all > x.0) {
                    best = Some((b.all, i, j));
                }
            }
        }
        let Some((_, i, j)) = best else { break };
        open[i] += open[j];
        thin[i] &= thin[j];
        join(&mut parts, &mut near, &mut weight, i, j);
    }
    // 剩下的碎屑：併進最平順、最長的鄰居。圓盤和板子的側面再細也自己留一片
    loop {
        let crumb = (0..parts.len())
            .filter(|&i| !parts[i].is_empty() && !near[i].is_empty() && !lid.contains_key(&parts[i][0]))
            .filter(|&i| weight[i] < 0.0015 * area || width(&near[i], open[i], weight[i]) < 0.008 * size
                || weight[i] < 0.006 * area && near[i].values().any(|b| b.hardness() < 0.5 && b.all > 0.3 * around(&near[i])))
            .min_by(|&a, &b| weight[a].total_cmp(&weight[b]).then(a.cmp(&b)));
        let Some(i) = crumb else { break };
        let score = |q: &(&usize, &Border)| q.1.all * (1.15 - q.1.hardness()) * (1.0 + (weight[*q.0] / area).sqrt());
        let j = near[i].iter().max_by(|x, y| score(x).total_cmp(&score(y)).then(y.0.cmp(x.0))).map(|q| *q.0).unwrap();
        open[j] += open[i];
        thin[j] &= thin[i];
        join(&mut parts, &mut near, &mut weight, j, i);
    }
    // 髮束、葉子這種只分得出正反兩面、邊又不利的，整個攤成一片就好
    let left: Vec<usize> = (0..parts.len()).filter(|&i| !parts[i].is_empty()).collect();
    if let [i, j] = left[..] {
        if lid.is_empty() && near[i].get(&j).is_some_and(|b| b.bend < 75.0 * b.all) {
            join(&mut parts, &mut near, &mut weight, i, j);
        }
    }
    for p in parts.iter().filter(|p| !p.is_empty()) {
        *next += 1;
        p.iter().for_each(|&f| out[f as usize] = *next);
    }
}
