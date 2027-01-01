//! 自動拆 UV：決定接縫、攤平、檢查，全部一次做完。
//!
//! 1. 依曲面方向分成幾乎是平的小塊。
//! 2. 兩兩試著接起來：真的攤平一次，拉伸太大、翻面或重疊就不接。
//! 3. 把鋸齒狀的接縫拉直，盡量走在凹處、背面。
//! 每一步都量過才算數，所以結果一定沒有翻面，每一塊自己也不會重疊。

use crate::flatten::{flatten, flatten_apart, flips, tip, Effort, Patch, Quality, V2};
use crate::geom::{cross, dot, len, sub, V3};
use std::cmp::Ordering;
use crate::geom::{HashMap, HashSet};
use std::collections::{BTreeMap, BinaryHeap};
use std::time::{Duration, Instant};

pub(crate) const NONE: u32 = u32::MAX;

/// 研究時可以用環境變數改的數字；正式版就是後面那個。
#[cfg(feature = "study")]
pub(crate) fn knob(name: &str, value: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(value)
}
#[cfg(not(feature = "study"))]
#[inline(always)]
pub(crate) fn knob(_: &str, value: f64) -> f64 {
    value
}

pub struct Options {
    /// 允許的平均拉伸（1.1 = 平均拉長一成）
    pub stretch: f64,
    /// 左右對稱的模型要不要左右一起切
    pub symmetric: bool,
    /// 怎麼分組
    pub kind: Kind,
    pub seconds: f64,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    /// 不分組，整個一起拆
    Whole,
    /// 每個相連的部分自己判斷是生物還是道具
    Auto,
    Creature,
    Prop,
}

pub struct Output {
    /// 每個面角的 UV，同一塊裡共用的點座標完全一樣
    pub uv: Vec<V2>,
    /// 每個面屬於哪一塊
    pub chart: Vec<i32>,
    /// 每個面屬於哪個部位
    pub part: Vec<i32>,
    pub charts: usize,
    /// 平均拉伸
    pub mean: f64,
}

pub(crate) struct Mesh {
    pub p: Vec<V3>,
    pub off: Vec<usize>,
    pub v: Vec<u32>,
    pub face: Vec<u32>,
    pub next: Vec<u32>,
    pub prev: Vec<u32>,
    pub twin: Vec<u32>,
    pub normal: Vec<V3>,
    pub area: Vec<f64>,
    /// 每個面的三角形，用面角表示
    pub tris: Vec<Vec<[u32; 3]>>,
    pub elen: Vec<f64>,
    /// 在這條邊切開的代價：越短、越凹、越銳利、越靠背面越便宜
    pub cost: Vec<f64>,
    /// 評分用：這條邊當接縫有多顯眼（正面很扣分）
    pub seen: Vec<f64>,
    /// 0 是平的，1 是折 90 度以上
    pub sharp: Vec<f64>,
    /// 美術師會不會在這裡下刀，0 是一半一半
    pub like: Vec<f64>,
    /// 手、腳的面：寧可指尖小一點，也要整片攤開
    pub keep: Vec<bool>,
    /// 眉毛、髮束這種細長條的面
    pub slim: Vec<bool>,
    /// 眼睛的正面：整個圓攤成一片，不從旁邊切進去
    pub disc: Vec<bool>,
    /// 花瓶、燈泡的前後兩半：拉得不多的話也整片攤開
    pub half: Vec<bool>,
    pub unit: f64,
}

impl Mesh {
    fn new(points: &[V3], counts: &[i32], ids: &[i32]) -> Option<Mesh> {
        let mut off = vec![0];
        for &c in counts {
            if c < 3 {
                return None;
            }
            off.push(off.last().unwrap() + c as usize);
        }
        if *off.last().unwrap() != ids.len() || ids.iter().any(|&i| i < 0 || i as usize >= points.len()) {
            return None;
        }
        // 縮到固定大小，太大或太小的模型才不會有誤差問題
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for &i in ids {
            for k in 0..3 {
                lo[k] = lo[k].min(points[i as usize][k]);
                hi[k] = hi[k].max(points[i as usize][k]);
            }
        }
        let size = (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f64::max);
        if !(size > 0.0) || !size.is_finite() {
            return None;
        }
        let p: Vec<V3> = points.iter().map(|q| [0, 1, 2].map(|k| (q[k] - lo[k]) / size)).collect();
        let v: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        let (nf, nc) = (counts.len(), ids.len());
        let (mut face, mut next, mut prev) = (vec![0; nc], vec![0; nc], vec![0; nc]);
        let (mut normal, mut area, mut tris) = (Vec::with_capacity(nf), Vec::with_capacity(nf), Vec::with_capacity(nf));
        let pair = |a: u32, b: u32| (a.min(b), a.max(b));
        let mut taken: HashSet<(u32, u32)> = HashSet::with_capacity_and_hasher(nc, Default::default());
        for f in 0..nf {
            let l = &v[off[f]..off[f + 1]];
            taken.extend((0..l.len()).map(|i| pair(l[i], l[(i + 1) % l.len()])));
        }
        for f in 0..nf {
            let (a, b) = (off[f], off[f + 1]);
            for c in a..b {
                face[c] = f as u32;
                next[c] = if c + 1 == b { a } else { c + 1 } as u32;
                prev[c] = if c == a { b - 1 } else { c - 1 } as u32;
            }
            let mut t = triangulate(&p, &v[a..b]);
            if b - a == 4 {
                // 對角線的兩端如果別處已經連著，夾在中間的點會被擠成一條線，換另一條對角線
                let [x, y] = [pair(v[a], v[a + 2]), pair(v[a + 1], v[a + 3])];
                let (now, other, swap) = if t[0] == [0, 1, 2] { (x, y, [[1, 2, 3], [1, 3, 0]]) } else { (y, x, [[0, 1, 2], [0, 2, 3]]) };
                if taken.contains(&now) && !taken.contains(&other) {
                    t = swap.to_vec();
                }
                taken.insert(if t[0] == [0, 1, 2] { x } else { y });
            }
            let mut n = [0.0; 3];
            let mut s = 0.0;
            for q in &t {
                let [i, j, k] = q.map(|k| p[v[a + k] as usize]);
                let m = cross(sub(j, i), sub(k, i));
                s += 0.5 * len(m);
                (0..3).for_each(|k| n[k] += m[k]);
            }
            let l = len(n).max(1e-300);
            normal.push(n.map(|k| k / l));
            area.push(s);
            tris.push(t.iter().map(|q| q.map(|k| (a + k) as u32)).collect());
        }
        // 方向相反的兩個面才算接在一起；三個面以上共用一條邊時，只接最平順的兩個
        let mut edge: HashMap<(u32, u32), Vec<u32>> = HashMap::with_capacity_and_hasher(nc, Default::default());
        for c in 0..nc {
            let (a, b) = (v[c], v[next[c] as usize]);
            edge.entry((a.min(b), a.max(b))).or_default().push(c as u32);
        }
        let mut twin = vec![NONE; nc];
        for l in edge.values() {
            let mut best = (f64::NEG_INFINITY, NONE, NONE);
            for (i, &a) in l.iter().enumerate() {
                for &b in &l[i + 1..] {
                    let (f, g) = (face[a as usize] as usize, face[b as usize] as usize);
                    let flat = dot(normal[f], normal[g]);
                    if v[a as usize] != v[b as usize] && f != g && flat > best.0 {
                        best = (flat, a, b);
                    }
                }
            }
            if best.1 != NONE {
                twin[best.1 as usize] = best.2;
                twin[best.2 as usize] = best.1;
            }
        }
        let mut m = Mesh {
            elen: (0..nc).map(|c| len(sub(p[v[next[c] as usize] as usize], p[v[c] as usize]))).collect(),
            cost: vec![0.0; nc],
            seen: vec![0.0; nc],
            sharp: vec![0.0; nc],
            like: vec![-9.0; nc],
            keep: vec![false; nf],
            slim: vec![false; nf],
            disc: vec![false; nf],
            half: vec![false; nf],
            unit: 0.0,
            p, off, v, face, next, prev, twin, normal, area, tris,
        };
        m.unit = (m.area.iter().sum::<f64>()).sqrt();
        for c in 0..nc {
            let t = m.twin[c];
            if t == NONE {
                continue;
            }
            let (f, g) = (m.face[c] as usize, m.face[t as usize] as usize);
            let (n0, n1) = (m.normal[f], m.normal[g]);
            let bend = dot(n0, n1).clamp(-1.0, 1.0).acos();
            let along = sub(m.p[m.v[m.next[c] as usize] as usize], m.p[m.v[c] as usize]);
            let concave = dot(cross(n0, n1), along) < 0.0;
            m.sharp[c] = (bend / std::f64::consts::FRAC_PI_2).min(1.0);
            // 正面（+Z）最容易被看到，背面和底下比較不明顯
            let front = 0.5 * (n0[2] + n1[2]);
            let see = 1.0 + 0.8 * front.max(-0.4);
            let fold = 1.0 - if concave { 0.6 } else { 0.35 } * m.sharp[c];
            m.cost[c] = m.elen[c] * see * fold;
            m.seen[c] = m.elen[c] * (1.0 + 3.0 * front.max(0.0).powi(2)) * (1.0 - 0.75 * m.sharp[c].powi(2));
        }
        Some(m)
    }

    /// 只留這些面（要照順序排好）。大小的基準還是原本整個模型。
    fn part(&self, faces: &[u32]) -> Mesh {
        let mut off = vec![0];
        let mut at: HashMap<u32, u32> = HashMap::default(); // 原本的點 -> 新的點
        let mut p = Vec::new();
        let old: Vec<usize> = faces.iter().flat_map(|&f| self.corners(f)).collect();
        let mut new = HashMap::with_capacity_and_hasher(old.len(), Default::default());
        for (i, &c) in old.iter().enumerate() {
            new.insert(c as u32, i as u32);
        }
        for &f in faces {
            off.push(off.last().unwrap() + self.corners(f).len());
        }
        let v = old.iter().map(|&c| *at.entry(self.v[c]).or_insert_with(|| { p.push(self.p[self.v[c] as usize]); p.len() as u32 - 1 })).collect();
        let to = |c: u32| new.get(&c).copied().unwrap_or(NONE);
        let pick = |l: &[f64]| old.iter().map(|&c| l[c]).collect::<Vec<f64>>();
        Mesh {
            p,
            off,
            v,
            face: faces.iter().enumerate().flat_map(|(i, &f)| self.corners(f).map(move |_| i as u32)).collect(),
            next: old.iter().map(|&c| to(self.next[c])).collect(),
            prev: old.iter().map(|&c| to(self.prev[c])).collect(),
            twin: old.iter().map(|&c| if self.twin[c] == NONE { NONE } else { to(self.twin[c]) }).collect(),
            normal: faces.iter().map(|&f| self.normal[f as usize]).collect(),
            area: faces.iter().map(|&f| self.area[f as usize]).collect(),
            tris: faces.iter().map(|&f| self.tris[f as usize].iter().map(|t| t.map(to)).collect()).collect(),
            elen: pick(&self.elen),
            cost: pick(&self.cost),
            seen: pick(&self.seen),
            sharp: pick(&self.sharp),
            like: pick(&self.like),
            keep: faces.iter().map(|&f| self.keep[f as usize]).collect(),
            slim: faces.iter().map(|&f| self.slim[f as usize]).collect(),
            disc: faces.iter().map(|&f| self.disc[f as usize]).collect(),
            half: faces.iter().map(|&f| self.half[f as usize]).collect(),
            unit: self.unit,
        }
    }

    pub fn corners(&self, f: u32) -> std::ops::Range<usize> {
        self.off[f as usize]..self.off[f as usize + 1]
    }
}

/// 多邊形切成三角形。四邊形切短的對角線，五邊以上用耳切法。
fn triangulate(p: &[V3], f: &[u32]) -> Vec<[usize; 3]> {
    let q = |i: usize| p[f[i] as usize];
    if f.len() == 3 {
        return vec![[0, 1, 2]];
    }
    let mut n = [0.0; 3];
    for i in 1..f.len() - 1 {
        let m = cross(sub(q(i), q(0)), sub(q(i + 1), q(0)));
        (0..3).for_each(|k| n[k] += m[k]);
    }
    let up = |a: usize, b: usize, c: usize| dot(cross(sub(q(b), q(a)), sub(q(c), q(a))), n);
    if f.len() == 4 {
        let a = up(0, 1, 2).min(up(0, 2, 3));
        let b = up(1, 2, 3).min(up(1, 3, 0));
        let short = len(sub(q(2), q(0))) <= len(sub(q(3), q(1)));
        let first = if (a > 0.0) != (b > 0.0) { a > 0.0 } else { short };
        return if first { vec![[0, 1, 2], [0, 2, 3]] } else { vec![[1, 2, 3], [1, 3, 0]] };
    }
    let mut left: Vec<usize> = (0..f.len()).collect();
    let mut out = Vec::new();
    while left.len() > 3 {
        let m = left.len();
        let ear = (0..m)
            .filter(|&i| {
                let (a, b, c) = (left[(i + m - 1) % m], left[i], left[(i + 1) % m]);
                up(a, b, c) > 0.0
                    && left.iter().all(|&d| {
                        d == a || d == b || d == c || !(up(a, b, d) > 0.0 && up(b, c, d) > 0.0 && up(c, a, d) > 0.0)
                    })
            })
            .min_by(|&i, &j| {
                let l = |i: usize| len(sub(q(left[(i + m - 1) % m]), q(left[(i + 1) % m])));
                l(i).total_cmp(&l(j))
            })
            .unwrap_or(1);
        out.push([left[(ear + m - 1) % m], left[ear], left[(ear + 1) % m]]);
        left.remove(ear);
    }
    out.push([left[0], left[1], left[2]]);
    out
}

#[derive(Clone)]
struct Chart {
    faces: Vec<u32>,
    q: Quality,
    area: f64,
}

struct Work<'a> {
    m: &'a Mesh,
    o: &'a Options,
    /// 這個面角開始的邊，在 UV 上有沒有接起來
    sewn: Vec<bool>,
    chart_of: Vec<u32>,
    charts: Vec<Option<Chart>>,
    uv: Vec<V2>,
    id: Vec<u32>,
    end: Instant,
    /// 試過接不起來的組合，記下當時的分數；情況沒變好就不重試
    failed: HashMap<(u32, u32), f64>,
    mirror: Option<std::sync::Arc<Mirror>>,
    /// 兩片本來就朝同一邊，像切線的地方也可以接
    loose: bool,
}

impl<'a> Work<'a> {
    fn new(m: &'a Mesh, o: &'a Options, end: Instant) -> Work<'a> {
        let (nf, nc) = (m.area.len(), m.v.len());
        Work {
            m,
            o,
            sewn: vec![false; nc],
            chart_of: vec![NONE; nf],
            charts: Vec::new(),
            uv: vec![[0.0; 2]; nc],
            id: vec![NONE; nc],
            failed: HashMap::default(),
            mirror: None,
            loose: false,
            end,
        }
    }

    /// 這些面切得好不好，越小越好：接縫短而隱密、片數少、變形小。沒切成功就是 None。
    fn rate(&self, faces: &[u32]) -> Option<f64> {
        let mut slots = HashSet::default();
        let (mut seam, mut area, mut mean) = (0.0, 0.0, 0.0);
        for &f in faces {
            let x = self.chart_of[f as usize];
            if x == NONE {
                return None;
            }
            slots.insert(x);
            let a = self.m.area[f as usize];
            area += a;
            mean += a * self.charts[x as usize].as_ref()?.q.mean;
            seam += self.m.corners(f).filter(|&c| !self.sewn[c] && self.m.twin[c] != NONE).map(|c| self.m.seen[c]).sum::<f64>();
        }
        let area = area.max(1e-300);
        // 網子怎麼切接縫都很長，太長之後就不要再照長度扣分
        let seam = 0.5 * seam / area.sqrt();
        let seam = if seam > 3.0 { 3.0 * (1.0 + (seam / 3.0).ln()) } else { seam };
        // 只靠一個小角連著的兩塊、繞來繞去的細帶，攤開後周圍都是空的，不如分開
        // （眉毛、髮束本來就細長，寧可稍微變形，也要整條一片）
        let slim = faces.iter().all(|&f| self.m.slim[f as usize]);
        let empty = if slim { 0.0 } else { slots.iter().map(|&x| self.empty(x)).sum::<f64>() / area };
        let each = if slim { 0.6 } else { 0.12 };
        // 只有一兩個面的碎屑，畫的時候很難找，省下的那一點拉伸不值得
        let bits = slots.iter().filter(|&&x| self.charts[x as usize].as_ref().is_some_and(|c| c.area < knob("BITA", 0.01) * area)).count();
        Some(seam + knob("EMPTY", 0.15) * empty.min(10.0) + each * slots.len() as f64 + knob("BIT", 0.1) * bits as f64 + knob("BEND", 4.0) * (mean / area - 1.0))
    }

    /// 有把手（像馬克杯的耳朵、整圈相通的管子）的形狀攤不平，要先沿著把手切開。
    /// 回傳最便宜的切口；沒有把手就是空的，太多把手回傳 None。
    fn handles(&mut self, faces: &[u32]) -> Option<Vec<u32>> {
        let m = self.m;
        let corners: Vec<u32> = faces.iter().flat_map(|&f| m.corners(f).map(|c| c as u32)).collect();
        let loops = self.loops_of(faces);
        let count = self.number(&corners);
        let at: HashMap<u32, u32> = corners.iter().map(|&c| (c, self.id[c as usize])).collect();
        corners.iter().for_each(|&c| self.id[c as usize] = NONE);
        let open: usize = loops.iter().map(|l| l.len()).sum();
        let euler = count as i64 - ((corners.len() - open) / 2 + open) as i64 + faces.len() as i64;
        let twice = 2 - loops.len() as i64 - euler;
        if twice <= 0 {
            return Some(Vec::new());
        }
        if twice > 24 {
            return None;
        }
        let index: HashMap<u32, usize> = faces.iter().enumerate().map(|(i, &f)| (f, i)).collect();
        let hole: HashMap<u32, usize> = loops.iter().enumerate().flat_map(|(i, l)| l.iter().map(move |&c| (c, faces.len() + i))).collect();
        // (起點, 終點, 代價, 兩邊的面, 面角)；已經切開的邊走過去不用錢
        let edges: Vec<(u32, u32, f64, usize, usize, u32)> = corners.iter().filter(|&&c| !self.sewn[c as usize] || c < m.twin[c as usize]).map(|&c| {
            let (a, b, f) = (at[&c], at[&m.next[c as usize]], index[&m.face[c as usize]]);
            match hole.get(&c) {
                Some(&h) => (a, b, 1e-6 * m.elen[c as usize], f, h, c),
                None => (a, b, m.cost[c as usize].max(1e-9), f, index[&m.face[m.twin[c as usize] as usize]], c),
            }
        }).collect();
        let mut star = vec![Vec::new(); count];
        for (i, e) in edges.iter().enumerate() {
            star[e.0 as usize].push(i as u32);
            star[e.1 as usize].push(i as u32);
        }
        let mut best: Option<(f64, Vec<u32>)> = None;
        let mut root = edges[0].0;
        for _ in 0..4 {
            // 從一個點走到每個點最便宜的路
            let mut dist = vec![f64::INFINITY; count];
            let mut via = vec![NONE; count];
            let mut heap = BinaryHeap::from([Near { d: 0.0, i: root as usize }]);
            dist[root as usize] = 0.0;
            while let Some(Near { d, i }) = heap.pop() {
                if d > dist[i] {
                    continue;
                }
                for &k in &star[i] {
                    let e = &edges[k as usize];
                    let w = if e.0 as usize == i { e.1 } else { e.0 } as usize;
                    if d + e.2 < dist[w] {
                        dist[w] = d + e.2;
                        via[w] = k;
                        heap.push(Near { d: d + e.2, i: w });
                    }
                }
            }
            let mut tree = vec![false; edges.len()];
            via.iter().filter(|&&k| k != NONE).for_each(|&k| tree[k as usize] = true);
            // 面和面從繞得最遠的邊開始接，最後接不起來的幾條就是把手
            let mut rest: Vec<(f64, u32)> = (0..edges.len()).filter(|&k| !tree[k]).map(|k| (dist[edges[k].0 as usize] + dist[edges[k].1 as usize] + edges[k].2, k as u32)).collect();
            rest.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut up: Vec<u32> = (0..(faces.len() + loops.len()) as u32).collect();
            let mut used = vec![false; edges.len()];
            for (_, k) in rest {
                let e = &edges[k as usize];
                let (a, b) = (crate::seams::root(&mut up, e.3 as u32), crate::seams::root(&mut up, e.4 as u32));
                if a != b {
                    up[a as usize] = b;
                    continue;
                }
                used[k as usize] = true;
                for v in [e.0, e.1] {
                    let mut v = v;
                    while via[v as usize] != NONE && !used[via[v as usize] as usize] {
                        let k = via[v as usize];
                        used[k as usize] = true;
                        v = if edges[k as usize].0 == v { edges[k as usize].1 } else { edges[k as usize].0 };
                    }
                }
            }
            // 沒有繞成圈的線頭剪掉
            let mut degree = vec![0; count];
            (0..edges.len()).filter(|&k| used[k]).for_each(|k| { degree[edges[k].0 as usize] += 1; degree[edges[k].1 as usize] += 1; });
            let mut ends: Vec<u32> = (0..count as u32).filter(|&v| degree[v as usize] == 1).collect();
            while let Some(v) = ends.pop() {
                if degree[v as usize] != 1 {
                    continue;
                }
                let k = *star[v as usize].iter().find(|&&k| used[k as usize]).unwrap() as usize;
                used[k] = false;
                for w in [edges[k].0, edges[k].1] {
                    degree[w as usize] -= 1;
                    if degree[w as usize] == 1 {
                        ends.push(w);
                    }
                }
            }
            let cost: f64 = (0..edges.len()).filter(|&k| used[k]).map(|k| edges[k].2).sum();
            if best.as_ref().is_some_and(|b| cost >= b.0 * 0.999) {
                break;
            }
            best = Some((cost, (0..edges.len()).filter(|&k| used[k] && self.sewn[edges[k].5 as usize]).map(|k| edges[k].5).collect()));
            // 換成從切口交會的地方出發，通常會更短
            root = (0..count as u32).max_by_key(|&v| (degree[v as usize], std::cmp::Reverse(v))).unwrap();
        }
        best.map(|b| b.1)
    }

    /// 這一片用最小的長方形框起來，框裡有多少是空的（面積）。圈圈中間的洞不算，那裡還能放別的。
    fn empty(&self, slot: u32) -> f64 {
        let Some(c) = &self.charts[slot as usize] else { return 0.0 };
        let rim: Vec<V2> = c.faces.iter().flat_map(|&f| self.m.corners(f)).filter(|&c| !self.sewn[c]).map(|c| self.uv[c]).collect();
        let least = (0..45).map(|k| {
            let (s, c) = (k as f64 * 2.0).to_radians().sin_cos();
            let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
            for u in &rim {
                let p = [c * u[0] - s * u[1], s * u[0] + c * u[1]];
                (0..2).for_each(|i| { lo[i] = lo[i].min(p[i]); hi[i] = hi[i].max(p[i]); });
            }
            (hi[0] - lo[0]) * (hi[1] - lo[1])
        }).fold(f64::INFINITY, f64::min);
        let inside = self.loops_of(&c.faces).iter().map(|l| {
            0.5 * (0..l.len()).map(|i| { let (a, b) = (self.uv[l[i] as usize], self.uv[l[(i + 1) % l.len()] as usize]); a[0] * b[1] - b[0] * a[1] }).sum::<f64>()
        }).fold(c.area, f64::max);
        if least.is_finite() { (least - inside).max(0.0) } else { 0.0 }
    }

    /// 手指、腳趾攤平後互相壓到時，推開到不重疊為止。
    fn apart(&mut self, faces: &[u32], effort: &Effort) -> Option<(Vec<(u32, V2)>, Quality)> {
        let b = self.build(faces)?;
        let (x, q) = flatten_apart(&b.patch, effort)?;
        let q = self.lenient(faces, q);
        Some((b.corners.iter().zip(&b.local).map(|(&c, &l)| (c, x[l as usize])).collect(), q))
    }

    /// 切法二的主體。成功時把這些面放成一片。
    fn open_up(&mut self, faces: &[u32]) -> bool {
        let m = self.m;
        let inside: HashSet<u32> = faces.iter().copied().collect();
        let all: Vec<u32> = faces.iter().flat_map(|&f| m.corners(f)).filter(|&c| m.twin[c] != NONE && inside.contains(&m.face[m.twin[c] as usize])).map(|c| c as u32).collect();
        self.set_sewn(&all, true);
        let area: f64 = faces.iter().map(|&f| m.area[f as usize]).sum();
        let slim = faces.iter().all(|&f| m.slim[f as usize]);
        let hand = faces.iter().all(|&f| m.keep[f as usize]);
        let keep = slim || hand;
        // 細長條自己就左右對稱時（正中間的一撮頭髮），開一條縫就夠，不用左右各一條
        let alone = slim && self.mirror.as_ref().is_some_and(|s| faces.contains(&s.face[faces[0] as usize]));
        let limit = if hand { self.limit(area).max(1.16) } else { self.limit(area) };
        // 面很多的一塊每補一刀都要算很久，差一點點就算了
        let goal = 1.0 + (limit - 1.0) * if faces.len() > 5000 && !keep { 1.35 } else { 1.1 };
        let accept = 1.0 + (limit - 1.0) * 1.5;
        // 半顆球攤成圓，再怎麼攤平均都會拉一成七
        let (goal, accept) = if faces.iter().all(|&f| m.disc[f as usize]) || faces.iter().all(|&f| m.half[f as usize]) { (1.3, 1.35) } else { (goal, accept) };
        // 細長條的正面：兩側都朝前的邊
        let plain = |c: u32| {
            let n = |c: usize| m.normal[m.face[c] as usize][2];
            slim && n(c as usize).min(n(m.twin[c as usize] as usize)) > 0.2
        };
        // 側壁太多的網子，試幾十秒也攤不平
        if faces.len() >= NET_FACES && !keep && crate::parts::lattice(m, faces) && facing(m, faces).1 < NET_FRONT {
            self.set_sewn(&all, false);
            return false;
        }
        match self.handles(faces) {
            Some(path) => self.set_sewn(&path, false),
            None => {
                self.set_sewn(&all, false);
                return false;
            }
        }
        if self.loops_of(faces).is_empty() {
            // 封閉的形狀：從最低的地方往最遠的地方開一刀
            let verts: HashSet<u32> = faces.iter().flat_map(|&f| m.corners(f)).map(|c| m.v[c]).collect();
            let low = *verts.iter().min_by(|&&a, &&b| m.p[a as usize][1].total_cmp(&m.p[b as usize][1]).then(a.cmp(&b))).unwrap();
            let far = *verts.iter().max_by(|&&a, &&b| {
                let d = |v: u32| crate::geom::dist2(m.p[v as usize], m.p[low as usize]);
                d(a).total_cmp(&d(b)).then(b.cmp(&a))
            }).unwrap();
            match self.cut_to(faces, &HashSet::from_iter([low]), far) {
                Some(path) => {
                    self.set_sewn(&path, false);
                    if slim {
                        self.open_ends(faces, &all, &verts, &path, low, far, &self.effort(goal));
                    }
                }
                None => {
                    self.set_sewn(&all, false);
                    return false;
                }
            }
        }
        // 開口比面積小太多的（半個箱子、幾乎封閉的殼）一定攤不平。面很多時試一次要好幾秒，先算算看
        if faces.len() > 3000 && !keep {
            let size = area.sqrt();
            let mut loops = self.loops_of(faces);
            let long = |w: &Self, l: &[Vec<u32>], k: f64| l.iter().filter(|l| w.length(l) > k * size).count();
            if long(self, &loops, 0.35) < 2 && long(self, &loops, 2.4) == 0 {
                // 只有很長的管子，從頭剪到尾就會變成一張紙
                loops.retain(|l| self.length(l) > 0.1 * size);
                let path = if loops.len() > 1 {
                    self.shortest_cut(faces, &loops)
                } else {
                    let from: HashSet<u32> = loops.iter().flatten().map(|&h| m.v[h as usize]).collect();
                    self.build(faces).and_then(|b| {
                        let t = tip(&b.patch)?;
                        let k = b.local.iter().position(|&l| l as usize == t)?;
                        self.cut_to(faces, &from, m.v[b.corners[k] as usize])
                    })
                };
                let path: Vec<u32> = path.unwrap_or_default().into_iter().filter(|&c| self.sewn[c as usize]).collect();
                let deep = self.length(&path) > knob("DEEP", 0.85) * size;
                self.set_sewn(&path, false);
                if !deep || self.pieces(faces).len() > 1 {
                    self.set_sewn(&all, false);
                    return false;
                }
            }
        }
        let mut best: Option<(Vec<(u32, V2)>, Quality)> = None;
        // 細長條多切的那幾刀不一定越切越好，記住最好的一次
        let mut champion: Option<(f64, Vec<u32>, Vec<(u32, V2)>, Quality)> = None;
        for round in 0..6 {
            if Instant::now() > self.end {
                break;
            }
            if round == 0 {
                if let Some(at) = spread(m, faces).filter(|_| !keep) {
                    best = self.solve(faces, Some(&|c: u32| at[&m.v[c as usize]]), &self.effort(goal));
                }
                if best.as_ref().map_or(true, |b| b.1.mean > goal) {
                    best = self.solve(faces, None, &self.effort(goal)).or(best);
                }
                if keep && best.is_none() && self.loops_of(faces).len() == 1 {
                    best = self.apart(faces, &self.effort(goal));
                }
                // 網子的側面放不進洞裡，寧可壓扁一點，也要整面一片
                if !keep && best.as_ref().map_or(true, |b| b.1.mean > accept) && self.loops_of(faces).len() > 8 {
                    if let Some(at) = spread(m, faces) {
                        let r = self.solve(faces, Some(&|c: u32| at[&m.v[c as usize]]), &Effort { net: true, ..self.effort(goal) });
                        // 擠得有點多，而且有大片側壁可以分出去的，就先分
                        if let Some((uv, q)) = r.filter(|r| r.1.mean <= accept || r.1.mean < knob("NET", 1.45) && layers(m, faces).is_none()) {
                            let slot = self.charts.len() as u32;
                            self.charts.push(None);
                            self.put(slot, faces.to_vec(), &uv, q);
                            return true;
                        }
                    }
                }
            }
            if slim {
                if let Some(b) = &best {
                    let open: Vec<u32> = all.iter().copied().filter(|&c| !self.sewn[c as usize]).collect();
                    let seam = open.iter().map(|&c| m.seen[c as usize] * if plain(c) { 3.0 } else { 0.5 }).sum::<f64>() / area.sqrt();
                    let score = 4.0 * (b.1.mean - 1.0) + 4.0 * b.1.bad + seam + if b.1.mean > accept || b.1.bad > (accept - 1.0) * 0.6 { 10.0 } else { 0.0 };
                    if champion.as_ref().map_or(true, |c| score < c.0) {
                        champion = Some((score, open, b.0.clone(), b.1));
                    }
                }
            }
            if best.as_ref().is_some_and(|b| b.1.mean <= goal) {
                break;
            }
            // 可以切到最凸出的地方，或是把兩圈邊界連起來；兩種都試，選比較好的
            let mut ways: Vec<Vec<u32>> = Vec::new();
            let mut loops = self.loops_of(faces);
            // 小洞不影響攤平，只有大的開口（管子的兩端）才需要連起來
            loops.retain(|l| keep || self.length(l) > knob("RING", 0.35) * area.sqrt());
            if loops.len() > 1 {
                ways.extend(self.shortest_cut(faces, &loops));
            }
            let hopeless = !keep && best.as_ref().map_or(true, |b| b.1.mean > knob("LOST", 2.0));
            // 差太多的補一刀也救不回來；只有很深的杯子，切到杯底就會好
            if hopeless && loops.len() < 2 && round > 0 {
                break;
            }
            if let Some(b) = if hopeless && loops.len() > 1 { None } else { self.build(faces) } {
                if let Some(t) = tip(&b.patch) {
                    let k = b.local.iter().position(|&l| l as usize == t).unwrap();
                    let v = m.v[b.corners[k] as usize];
                    let from: HashSet<u32> = loops.iter().flatten().map(|&h| m.v[h as usize]).collect();
                    ways.extend(self.cut_to(faces, &from, v));
                }
            }
            let mut pick: Option<(f64, Vec<u32>, Option<(Vec<(u32, V2)>, Quality)>)> = None;
            for mut path in ways {
                if let Some(s) = self.mirror.clone().filter(|_| !alone) {
                    // 不在中線上的切口，左右各切一條
                    let more: Vec<u32> = path.iter().map(|&c| s.corner[m.next[c as usize] as usize]).filter(|&d| d != NONE && m.twin[d as usize] != NONE).collect();
                    if more.len() == path.len() {
                        path.extend(more);
                    }
                }
                path.retain(|&c| self.sewn[c as usize]);
                // 切口走到正面就停，除非不切過去真的攤不平
                if best.as_ref().is_some_and(|b| b.1.mean <= accept && b.1.bad <= (accept - 1.0) * 0.6) {
                    if let Some(k) = path.iter().position(|&c| plain(c)) {
                        path.truncate(k);
                    }
                    if path.is_empty() {
                        continue;
                    }
                }
                self.set_sewn(&path, false);
                let whole = self.pieces(faces).len() == 1;
                let mut r = if !whole {
                    None
                } else {
                    // 只多了一刀，從剛剛的樣子繼續；圈圈剪開之後樣子完全不同，要重新攤
                    let near = best.as_ref().filter(|_| !keep && !hopeless && loops.len() < 2).and_then(|b| {
                        for &(c, u) in &b.0 {
                            self.uv[c as usize] = u;
                        }
                        let old = self.uv.clone();
                        let start = |c: u32| old[c as usize];
                        self.solve(faces, Some(&start), &self.effort(goal))
                    });
                    near.or_else(|| self.solve(faces, None, &self.effort(goal)))
                };
                if whole && keep && r.is_none() {
                    r = self.apart(faces, &self.effort(goal));
                }
                self.set_sewn(&path, true);
                if !whole {
                    continue;
                }
                let seam = path.iter().map(|&c| m.seen[c as usize]).sum::<f64>() / area.sqrt();
                let score = r.as_ref().map_or(50.0, |r| knob("BEND", 4.0) * (r.1.mean - 1.0)) + seam;
                if pick.as_ref().map_or(true, |p| score < p.0) {
                    pick = Some((score, path, r));
                }
            }
            match pick {
                Some((_, path, r)) => {
                    self.set_sewn(&path, false);
                    best = r;
                }
                None => break,
            }
        }
        if let Some((_, open, uv, q)) = champion {
            self.set_sewn(&all, true);
            self.set_sewn(&open, false);
            best = Some((uv, q));
        }
        match best {
            Some((uv, q)) if q.mean <= accept && q.bad <= (accept - 1.0) * 0.6 => {
                let slot = self.charts.len() as u32;
                self.charts.push(None);
                self.put(slot, faces.to_vec(), &uv, q);
                true
            }
            _ => {
                self.set_sewn(&all, false);
                false
            }
        }
    }

    /// 細長條的兩頭（眉頭那條邊、蓋子的邊緣）沿著邊緣往兩側打開，留最顯眼的一段當鉸鏈。
    /// 哪一頭要打開都試過，挑變形和接縫加起來最少的。
    #[allow(clippy::too_many_arguments)]
    fn open_ends(&mut self, faces: &[u32], all: &[u32], verts: &HashSet<u32>, path: &[u32], low: u32, far: u32, effort: &Effort) {
        let m = self.m;
        let area: f64 = faces.iter().map(|&f| m.area[f as usize]).sum();
        let grow = |from: u32, to: u32| -> Vec<u32> {
            let d = |v: u32| crate::geom::dist2(m.p[v as usize], m.p[from as usize]).sqrt();
            let end: HashSet<u32> = verts.iter().copied().filter(|&v| d(v) >= 0.88 * d(to)).collect();
            let ends = |c: u32| [m.v[c as usize], m.v[m.next[c as usize] as usize]];
            let mut cut: HashSet<u32> = path.iter().flat_map(|&c| ends(c)).collect();
            let mut left: Vec<u32> = all.iter().copied().filter(|&c| {
                let t = m.twin[c as usize];
                let front = m.normal[m.face[c as usize] as usize][2].min(m.normal[m.face[t as usize] as usize][2]);
                c < t && front <= 0.2 && ends(c).iter().all(|v| end.contains(v))
            }).collect();
            left.sort_unstable_by(|&a, &b| m.seen[a as usize].total_cmp(&m.seen[b as usize]).then(a.cmp(&b)));
            let mut out = Vec::new();
            // 每次只接一條剛好一端碰到切口的邊，這樣永遠不會切成兩塊
            while let Some(k) = left.iter().position(|&c| ends(c).iter().filter(|v| cut.contains(v)).count() == 1) {
                let c = left.remove(k);
                cut.extend(ends(c));
                out.push(c);
            }
            out
        };
        let (a, b) = (grow(low, far), grow(far, low));
        let both: Vec<u32> = a.iter().chain(&b).copied().collect();
        let mut pick: (f64, Vec<u32>) = (f64::INFINITY, Vec::new());
        for extra in [Vec::new(), a, b, both] {
            self.set_sewn(&extra, false);
            let r = self.solve(faces, None, effort);
            self.set_sewn(&extra, true);
            let seam = extra.iter().map(|&c| m.seen[c as usize]).sum::<f64>() / area.sqrt();
            let score = r.map_or(50.0, |r| 4.0 * (r.1.mean - 1.0) + 4.0 * r.1.bad) + 0.5 * seam;
            if score < pick.0 - 1e-9 {
                pick = (score, extra);
            }
        }
        self.set_sewn(&pick.1, false);
    }

    /// 從 from 裡任何一點切到 to，走最隱密、最直的路；左右對稱時優先走中線。
    fn cut_to(&self, faces: &[u32], from: &HashSet<u32>, to: u32) -> Option<Vec<u32>> {
        let m = self.m;
        if from.contains(&to) {
            return None;
        }
        let mut out: HashMap<u32, Vec<u32>> = HashMap::default();
        for c in faces.iter().flat_map(|&f| m.corners(f)).filter(|&c| self.sewn[c]) {
            if !from.contains(&m.v[m.next[c] as usize]) {
                out.entry(m.v[c]).or_default().push(c as u32);
            }
        }
        // 對稱的模型：凸出點就在中線旁邊的話，改切到中線上
        if let Some(s) = &self.mirror {
            let mid: HashSet<u32> = faces.iter().flat_map(|&f| m.corners(f)).filter(|&c| s.corner[c] != NONE && m.v[s.corner[c] as usize] == m.v[c]).map(|c| m.v[c]).collect();
            let near = mid.iter().copied().filter(|v| !from.contains(v)).min_by(|&a, &b| {
                let d = |v: u32| crate::geom::dist2(m.p[v as usize], m.p[to as usize]);
                d(a).total_cmp(&d(b)).then(a.cmp(&b))
            });
            if let Some(v) = near {
                let step = 2.5 * m.unit / (faces.len() as f64).sqrt();
                if crate::geom::dist2(m.p[v as usize], m.p[to as usize]).sqrt() < step {
                    let line: HashMap<u32, Vec<u32>> = out.iter().filter(|(a, _)| mid.contains(a) || from.contains(a))
                        .map(|(&a, l)| (a, l.iter().copied().filter(|&c| mid.contains(&m.v[m.next[c as usize] as usize])).collect())).collect();
                    let start: HashSet<u32> = from.iter().copied().filter(|a| mid.contains(a)).collect();
                    if let Some(p) = self.route(&line, &start, &HashSet::from_iter([v])) {
                        return Some(p);
                    }
                }
            }
        }
        self.route(&out, from, &HashSet::from_iter([to]))
    }
}

/// 接縫拆開後的一塊，加上每個面角對應到哪個頂點。
struct Built {
    patch: Patch,
    corners: Vec<u32>,
    local: Vec<u32>,
}

impl<'a> Work<'a> {
    fn border_next(&self, h: u32) -> u32 {
        let mut c = self.m.next[h as usize];
        while self.sewn[c as usize] {
            c = self.m.next[self.m.twin[c as usize] as usize];
        }
        c
    }

    fn loops_of(&self, faces: &[u32]) -> Vec<Vec<u32>> {
        let mut seen = HashSet::default();
        let mut out = Vec::new();
        for &f in faces {
            for c in self.m.corners(f) {
                let c = c as u32;
                if self.sewn[c as usize] || !seen.insert(c) {
                    continue;
                }
                let mut l = vec![c];
                let mut h = self.border_next(c);
                while h != c {
                    seen.insert(h);
                    l.push(h);
                    h = self.border_next(h);
                }
                out.push(l);
            }
        }
        out
    }

    /// 接在一起的面角編成同一個號碼，寫在 id 裡。回傳有幾個點。
    fn number(&mut self, corners: &[u32]) -> usize {
        let m = self.m;
        let mut count = 0;
        for &c in corners {
            if self.id[c as usize] != NONE {
                continue;
            }
            let k = count as u32;
            count += 1;
            self.id[c as usize] = k;
            // 繞著頂點往兩邊走，直到碰到接縫
            let mut a = c;
            loop {
                let e = m.prev[a as usize];
                if !self.sewn[e as usize] {
                    break;
                }
                a = m.twin[e as usize];
                if self.id[a as usize] == k {
                    break;
                }
                self.id[a as usize] = k;
            }
            let mut a = c;
            while self.sewn[a as usize] {
                a = m.next[m.twin[a as usize] as usize];
                if self.id[a as usize] == k {
                    break;
                }
                self.id[a as usize] = k;
            }
        }
        count
    }

    /// 依目前的接縫建出一塊。不能攤平（封閉、有把手）時回傳 None。
    fn build(&mut self, faces: &[u32]) -> Option<Built> {
        let m = self.m;
        let corners: Vec<u32> = faces.iter().flat_map(|&f| m.corners(f).map(|c| c as u32)).collect();
        let mut pos = vec![[0.0; 3]; self.number(&corners)];
        corners.iter().for_each(|&c| pos[self.id[c as usize] as usize] = m.p[m.v[c as usize] as usize]);
        let local: Vec<u32> = corners.iter().map(|&c| self.id[c as usize]).collect();
        let tris = faces
            .iter()
            .flat_map(|&f| m.tris[f as usize].iter().map(|t| t.map(|c| self.id[c as usize])))
            .collect();
        let borders = self.loops_of(faces);
        let loops: Vec<Vec<u32>> = borders.iter().map(|l| l.iter().map(|&c| self.id[c as usize]).collect()).collect();
        for &c in &corners {
            self.id[c as usize] = NONE;
        }
        let open: usize = borders.iter().map(|l| l.len()).sum();
        let edges = (corners.len() - open) / 2 + open;
        let euler = pos.len() as i64 - edges as i64 + faces.len() as i64;
        if borders.is_empty() || euler != 2 - borders.len() as i64 {
            return None;
        }
        Some(Built { patch: Patch { pos, tris, loops }, corners, local })
    }

    /// 攤平並記下 UV。start 是每個面角的起點位置。
    fn solve(&mut self, faces: &[u32], start: Option<&dyn Fn(u32) -> V2>, effort: &Effort) -> Option<(Vec<(u32, V2)>, Quality)> {
        let b = self.build(faces)?;
        let n = b.patch.pos.len();
        let init = start.map(|f| {
            let mut s = vec![[0.0; 2]; n];
            let mut w = vec![0.0; n];
            for (&c, &l) in b.corners.iter().zip(&b.local) {
                let u = f(c);
                s[l as usize][0] += u[0];
                s[l as usize][1] += u[1];
                w[l as usize] += 1.0;
            }
            s.iter().zip(&w).map(|(u, w)| [u[0] / w, u[1] / w]).collect::<Vec<V2>>()
        });
        let (x, q) = flatten(&b.patch, init, effort)?;
        let q = self.lenient(faces, q);
        debug_assert_eq!(flips(&b.patch, &x), 0);
        Some((b.corners.iter().zip(&b.local).map(|(&c, &l)| (c, x[l as usize])).collect(), q))
    }

    /// 手和腳寧可指尖小一點，也要整片攤開，所以只看平均。
    fn lenient(&self, faces: &[u32], q: Quality) -> Quality {
        let half = q.bad < 0.05 && faces.iter().all(|&f| self.m.half[f as usize]);
        if half || faces.iter().all(|&f| self.m.keep[f as usize] || self.m.disc[f as usize]) { Quality { mean: q.flat, ..q } } else { q }
    }

    /// 界線換位置之後重新攤平：大部分的點都還在原來的地方，換邊的先轉過來對齊，再從那裡開始。
    fn again(&mut self, faces: &[u32], effort: &Effort) -> Option<(Vec<(u32, V2)>, Quality)> {
        let m = self.m;
        let mut size: BTreeMap<u32, f64> = BTreeMap::new();
        faces.iter().for_each(|&f| *size.entry(self.chart_of[f as usize]).or_default() += m.area[f as usize]);
        let home = size.iter().max_by(|a, b| a.1.total_cmp(b.1)).map(|x| *x.0)?;
        let inside: HashSet<u32> = faces.iter().copied().collect();
        let mut turn: HashMap<u32, (V2, V2)> = HashMap::default();
        for &x in size.keys().filter(|&&x| x != home) {
            let edges: Vec<u32> = faces.iter().filter(|&&f| self.chart_of[f as usize] == x).flat_map(|&f| m.corners(f)).filter(|&c| {
                self.sewn[c] && { let g = m.face[m.twin[c] as usize]; self.chart_of[g as usize] == home && inside.contains(&g) }
            }).map(|c| c as u32).collect();
            if !edges.is_empty() {
                turn.insert(x, self.align(&edges));
            }
        }
        if home != NONE && turn.len() + 1 == size.len() {
            let (old, of) = (self.uv.clone(), self.chart_of.clone());
            let start = |c: u32| {
                let u = old[c as usize];
                match turn.get(&of[m.face[c as usize] as usize]) {
                    Some((r, t)) => [r[0] * u[0] - r[1] * u[1] + t[0], r[1] * u[0] + r[0] * u[1] + t[1]],
                    None => u,
                }
            };
            let r = self.solve(faces, Some(&start), effort);
            if r.is_some() || faces.len() > 2000 {
                return r;
            }
        }
        self.solve(faces, None, effort)
    }

    fn effort(&self, limit: f64) -> Effort {
        Effort { iterations: 20, tol: 1e-3, solve: 2e-2, target: limit * 1.005, until: self.end, net: false }
    }

    /// 這個大小的一塊可以接受多少平均拉伸；很小的碎片放寬一點，免得留下一堆碎屑。
    fn limit(&self, area: f64) -> f64 {
        let part = area / (self.m.unit * self.m.unit);
        let slack = if part < 0.002 { 3.5 } else if part < 0.01 { 1.8 } else if part < 0.03 { 1.3 } else { 1.0 };
        1.0 + (self.o.stretch - 1.0) * slack
    }

    fn good(&self, q: &Quality, area: f64) -> bool {
        let l = self.limit(area);
        q.mean <= l && q.bad <= (l - 1.0) * 0.6
    }

    fn put(&mut self, slot: u32, faces: Vec<u32>, uv: &[(u32, V2)], q: Quality) {
        for &(c, u) in uv {
            self.uv[c as usize] = u;
        }
        for &f in &faces {
            self.chart_of[f as usize] = slot;
        }
        let area = faces.iter().map(|&f| self.m.area[f as usize]).sum();
        self.charts[slot as usize] = Some(Chart { faces, q, area });
    }

    fn set_sewn(&mut self, edges: &[u32], value: bool) {
        for &c in edges {
            self.sewn[c as usize] = value;
            self.sewn[self.m.twin[c as usize] as usize] = value;
        }
    }

    /// 把這些面當成新的一塊加進來；攤不平就對半分。
    fn seed(&mut self, faces: Vec<u32>, depth: usize) {
        let inside: HashSet<u32> = faces.iter().copied().collect();
        let mut edges = Vec::new();
        for &f in &faces {
            for c in self.m.corners(f) {
                let t = self.m.twin[c];
                if t != NONE && !self.sewn[c] && (c as u32) < t && inside.contains(&self.m.face[t as usize]) {
                    edges.push(c as u32);
                }
            }
        }
        self.set_sewn(&edges, true);
        // 沿平均法線投影當起點
        let mut n = [0.0; 3];
        for &f in &faces {
            (0..3).for_each(|k| n[k] += self.m.normal[f as usize][k] * self.m.area[f as usize]);
        }
        let l = len(n).max(1e-300);
        let n = n.map(|k| k / l);
        let (a, b) = basis(n);
        let m = self.m;
        let project = |c: u32| { let p = m.p[m.v[c as usize] as usize]; [dot(p, a), dot(p, b)] };
        let e = Effort { iterations: 30, tol: 1e-3, solve: 1e-3, target: 0.0, until: self.end, net: false };
        let done = self.solve(&faces, Some(&project), &e);
        let fine = |q: &Quality| q.mean < 1.35;
        match done {
            Some((uv, q)) if fine(&q) || faces.len() == 1 || depth > 14 => {
                let slot = self.charts.len() as u32;
                self.charts.push(None);
                self.put(slot, faces, &uv, q);
            }
            other if faces.len() == 1 => {
                // 單一個面都攤不平，只會是形狀壞掉的面：直接投影
                let uv: Vec<(u32, V2)> = m.corners(faces[0]).map(|c| (c as u32, project(c as u32))).collect();
                let q = other.map(|o| o.1).unwrap_or(Quality { mean: 1.0, flat: 1.0, bad: 0.0 });
                let slot = self.charts.len() as u32;
                self.charts.push(None);
                self.put(slot, faces, &uv, q);
            }
            _ => {
                self.set_sewn(&edges, false);
                for part in self.halve(&faces, &inside) {
                    self.seed(part, depth + 1);
                }
            }
        }
    }

    /// 從最遠的兩個面往中間長，分成兩半。
    fn halve(&self, faces: &[u32], inside: &HashSet<u32>) -> Vec<Vec<u32>> {
        let far = |s: u32| {
            let mut seen: HashSet<u32> = HashSet::from_iter([s]);
            let mut q = std::collections::VecDeque::from([s]);
            let mut last = s;
            while let Some(f) = q.pop_front() {
                last = f;
                for c in self.m.corners(f) {
                    let t = self.m.twin[c];
                    if t != NONE && inside.contains(&self.m.face[t as usize]) && seen.insert(self.m.face[t as usize]) {
                        q.push_back(self.m.face[t as usize]);
                    }
                }
            }
            last
        };
        let a = far(faces[0]);
        let b = far(a);
        let mut side: HashMap<u32, usize> = HashMap::from_iter([(a, 0), (b, 1)]);
        let mut q = std::collections::VecDeque::from([a, b]);
        while let Some(f) = q.pop_front() {
            for c in self.m.corners(f) {
                let t = self.m.twin[c];
                if t != NONE && inside.contains(&self.m.face[t as usize]) && !side.contains_key(&self.m.face[t as usize]) {
                    side.insert(self.m.face[t as usize], side[&f]);
                    q.push_back(self.m.face[t as usize]);
                }
            }
        }
        // 不相連的部分各自成一塊
        let mut out = Vec::new();
        for k in 0..2 {
            let part: Vec<u32> = faces.iter().copied().filter(|f| side.get(f) == Some(&k)).collect();
            if !part.is_empty() {
                out.push(part);
            }
        }
        let rest: Vec<u32> = faces.iter().copied().filter(|f| !side.contains_key(f)).collect();
        out.extend(rest.into_iter().map(|f| vec![f]));
        out
    }

    /// a 的邊界上和 b 相鄰的連續段。closed 表示整圈都相鄰。
    fn chains(&self, a: u32, b: u32) -> Vec<(Vec<u32>, bool)> {
        let faces = &self.charts[a as usize].as_ref().unwrap().faces;
        let mut out = Vec::new();
        for l in self.loops_of(faces) {
            let hit: Vec<bool> = l
                .iter()
                .map(|&h| { let t = self.m.twin[h as usize]; t != NONE && self.chart_of[self.m.face[t as usize] as usize] == b })
                .collect();
            let n = l.len();
            // 第 i 段和第 i+1 段在對面也要連著，接起來後中間的點才會在內部
            let joined = |i: usize| {
                let j = (i + 1) % n;
                n > 1 && hit[i] && hit[j] && self.border_next(self.m.twin[l[j] as usize]) == self.m.twin[l[i] as usize]
            };
            match (0..n).find(|&i| !joined(i)) {
                None if n > 0 && hit[0] => out.push((l.clone(), true)),
                None => {}
                Some(s) => {
                    let mut cur = Vec::new();
                    for k in 1..=n {
                        let i = (s + k) % n;
                        if hit[i] {
                            cur.push(l[i]);
                        }
                        if !joined(i) && !cur.is_empty() {
                            out.push((std::mem::take(&mut cur), false));
                        }
                    }
                }
            }
        }
        out
    }

    fn wedge(&self, h: u32) -> f64 {
        // 邊界上 h 起點在這一塊裡的總角度
        let m = self.m;
        let mut c = h;
        let mut s = 0.0;
        loop {
            let p = m.p[m.v[c as usize] as usize];
            let a = sub(m.p[m.v[m.next[c as usize] as usize] as usize], p);
            let b = sub(m.p[m.v[m.prev[c as usize] as usize] as usize], p);
            s += len(cross(a, b)).atan2(dot(a, b));
            let e = m.prev[c as usize];
            if !self.sewn[e as usize] {
                return s;
            }
            c = m.twin[e as usize];
            if c == h {
                return s;
            }
        }
    }

    /// 在攤平後對不起來的轉角把一段切開。
    fn straight_parts(&self, chain: &[u32], closed: bool) -> Vec<Vec<u32>> {
        let n = chain.len();
        let ok = |i: usize| {
            // chain[i] 的起點，兩邊角度加起來接近 360 度才攤得平
            let a = self.wedge(chain[i]);
            let t = self.m.twin[chain[(i + n - 1) % n] as usize];
            let b = self.wedge(t);
            (a + b - std::f64::consts::TAU).abs() < 1.2
        };
        let first = if closed { (0..n).find(|&i| !ok(i)).unwrap_or(0) } else { 0 };
        let mut out: Vec<Vec<u32>> = vec![Vec::new()];
        for k in 0..n {
            let i = (first + k) % n;
            if k > 0 && !ok(i) {
                out.push(Vec::new());
            }
            out.last_mut().unwrap().push(chain[i]);
        }
        out
    }

    /// 一段裡最顯眼的連續部分，長度是整段的 keep 倍。
    fn window(&self, chain: &[u32], closed: bool, keep: f64) -> Option<Vec<u32>> {
        let n = chain.len();
        let goal = self.length(chain) * keep;
        let mut best: Option<(f64, Vec<u32>)> = None;
        for s in 0..n {
            let (mut l, mut c, mut w) = (0.0, 0.0, Vec::new());
            for k in 0..n {
                if l >= goal || (!closed && s + k >= n) {
                    break;
                }
                let e = chain[(s + k) % n];
                l += self.m.elen[e as usize];
                c += self.m.cost[e as usize];
                w.push(e);
            }
            if l >= goal * 0.95 && w.len() < n && best.as_ref().map_or(true, |b| c / l > b.0) {
                best = Some((c / l, w));
            }
        }
        best.map(|b| b.1)
    }

    fn length(&self, e: &[u32]) -> f64 {
        e.iter().map(|&c| self.m.elen[c as usize]).sum()
    }

    fn border_length(&self, faces: &[u32]) -> f64 {
        faces.iter().flat_map(|&f| self.m.corners(f)).filter(|&c| !self.sewn[c]).map(|c| self.m.elen[c]).sum()
    }

    /// 接起來的好處：共用的邊越長、越平越優先。
    fn score(&self, a: u32, b: u32) -> f64 {
        // 正面的接縫最該先縫掉，所以用 cost 而不是長度
        let (ca, cb) = (self.charts[a as usize].as_ref().unwrap(), self.charts[b as usize].as_ref().unwrap());
        let small = if ca.faces.len() <= cb.faces.len() { ca } else { cb };
        let other = if std::ptr::eq(small, ca) { b } else { a };
        let mut s = 0.0;
        for &f in &small.faces {
            for c in self.m.corners(f) {
                let t = self.m.twin[c];
                if t != NONE && self.chart_of[self.m.face[t as usize] as usize] == other {
                    s += self.m.cost[c];
                }
            }
        }
        let p = self.border_length(&ca.faces).min(self.border_length(&cb.faces));
        s / p.max(1e-300)
    }

    /// 試著把 b 接到 a。
    fn try_merge(&mut self, a: u32, b: u32, across: bool) -> Option<u32> {
        let (na, nb) = (self.charts[a as usize].as_ref().unwrap().faces.len(), self.charts[b as usize].as_ref().unwrap().faces.len());
        let (a, b) = if na <= nb { (a, b) } else { (b, a) }; // a 是小的
        let chains = self.chains(a, b);
        if chains.is_empty() {
            return None;
        }
        let (fa, fb) = (self.charts[a as usize].clone().unwrap(), self.charts[b as usize].clone().unwrap());
        let mut faces = fb.faces.clone();
        faces.extend_from_slice(&fa.faces);
        let area = fa.area + fb.area;
        let small = self.border_length(&fa.faces).min(self.border_length(&fb.faces));
        let longest = chains.iter().max_by(|x, y| self.length(&x.0).total_cmp(&self.length(&y.0))).unwrap();
        // (要縫的邊, 縫完要不要補一刀)
        let mut options: Vec<(Vec<u32>, bool)> = Vec::new();
        let parts: Vec<Vec<Vec<u32>>> = chains.iter().map(|c| self.straight_parts(&c.0, c.1)).collect();
        // 像方塊角那樣攤不平的轉角，硬縫只會拉彎，改接最長的直線段
        let soft = parts.iter().all(|p| p.len() == 1);
        if soft {
            let all: Vec<u32> = chains.iter().flat_map(|c| c.0.iter().copied()).collect();
            options.push((all.clone(), false));
            options.push((all, true));
            if chains.len() > 1 && !longest.1 {
                options.push((longest.0.clone(), false));
            }
        }
        if let Some(part) = parts.into_iter().flatten().max_by(|x, y| self.length(x).total_cmp(&self.length(y))) {
            if !options.iter().any(|o| o.0 == part) {
                options.push((part, false));
            }
        }
        if across && soft {
            for keep in [0.7, 0.5, 0.35] {
                if let Some(w) = self.window(&longest.0, longest.1, keep) {
                    options.push((w, false));
                }
            }
        }
        let m = self.m;
        // 原本就比較鬆的一塊，接上去沒有變差就可以
        let was = (fa.q.mean * fa.area + fb.q.mean * fb.area) / area.max(1e-300) * 1.01;
        // 零星的碎片寧可多一點變形也要接上去
        let crumb = fa.area.min(fb.area) < 0.003 * m.unit * m.unit;
        let was = if crumb { was.max(1.0 + (self.limit(area) - 1.0) * 1.3) } else { was };
        let dense = fb.faces.len() > PROBE && 4 * fa.faces.len() < fb.faces.len();
        for (edges, slit) in options {
            if self.length(&edges) < 0.18 * small {
                continue;
            }
            // 本來就適合當接縫的地方，要幾乎不變形才值得接
            let like = edges.iter().map(|&c| m.like[c as usize] * m.elen[c as usize]).sum::<f64>() / self.length(&edges).max(1e-300);
            let tight = if self.loose { knob("SST", 0.5) } else { 1.0 - 0.92 * (like - knob("TL", -0.5)).clamp(0.0, 1.0) };
            // 很密的一大片接一小塊，試一次要很久：大片自己就已經太鬆的、要再補一刀的都不用試
            if dense {
                let need = 1.0 + (self.limit(area) - 1.0) * tight;
                let need = if tight > 0.99 && (crumb || was > self.limit(area)) { need.max(was) } else { need };
                if slit || (fb.q.mean * fb.area + fa.area) / area > 1.0 + (need - 1.0) * 1.02 {
                    continue;
                }
            }
            // 把 a 轉到貼著 b 的位置當起點
            let (r, t) = self.align(&edges);
            let old = std::mem::take(&mut self.uv);
            let of = &self.chart_of.clone();
            let start = |c: u32| {
                let u = old[c as usize];
                if of[m.face[c as usize] as usize] == a {
                    [r[0] * u[0] - r[1] * u[1] + t[0], r[1] * u[0] + r[0] * u[1] + t[1]]
                } else {
                    u
                }
            };
            self.set_sewn(&edges, true);
            // 接到很大的一片：先只攤接縫附近那一小圈，那裡就擠不下的話不用整片重算
            if dense && (self.clash(&fa.faces, &fb.faces, &edges, &start) || !self.probe(&fa.faces, b, &edges, &start)) {
                self.uv = old;
                self.set_sewn(&edges, false);
                continue;
            }
            let mut cut = Vec::new();
            if slit {
                // 縫完變成環狀攤不平時，沿最便宜的路補一刀，例如把後腦的縫延伸到脖子
                let loops = self.loops_of(&faces);
                cut = if loops.len() > 1 { self.shortest_cut(&faces, &loops).unwrap_or_default() } else { Vec::new() };
                if cut.is_empty() || self.length(&cut) > 0.7 * self.length(&edges) {
                    self.uv = old;
                    self.set_sewn(&edges, false);
                    continue;
                }
                self.set_sewn(&cut, false);
            }
            let e = self.effort(self.limit(area).max(was));
            let got = self.solve(&faces, if slit { None } else { Some(&start) }, &e);
            self.uv = old;
            match got {
                Some((uv, q)) if (self.good(&q, area) && q.mean <= 1.0 + (self.limit(area) - 1.0) * tight) || q.mean <= was && tight > 0.99 && (crumb || was > self.limit(area)) => {
                    self.charts[a as usize] = None;
                    self.put(b, faces, &uv, q);
                    return Some(b);
                }
                _ => {
                    self.set_sewn(&cut, true);
                    self.set_sewn(&edges, false);
                }
            }
        }
        None
    }

    /// 小塊直接擺過去會不會壓到大塊的其他地方，例如洞的側壁往洞裡翻，碰到對面。
    fn clash(&self, small: &[u32], big: &[u32], edges: &[u32], at: &dyn Fn(u32) -> V2) -> bool {
        let m = self.m;
        let own: HashSet<u32> = edges.iter().flat_map(|&c| [c, m.twin[c as usize]]).collect();
        let rim = |faces: &[u32]| faces.iter().flat_map(|&f| m.corners(f)).filter(|&c| !self.sewn[c] && !own.contains(&(c as u32))).map(|c| [at(c as u32), at(m.next[c])]).collect::<Vec<[V2; 2]>>();
        let mut a = rim(small);
        let n = 2.0 * a.len().max(1) as f64;
        let mid = a.iter().flatten().fold([0.0; 2], |s, p| [s[0] + p[0] / n, s[1] + p[1] / n]);
        // 縮小一點再比，剛好碰到的不算
        a.iter_mut().flatten().for_each(|p| (0..2).for_each(|k| p[k] = mid[k] + 0.85 * (p[k] - mid[k])));
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        a.iter().flatten().for_each(|p| (0..2).for_each(|k| { lo[k] = lo[k].min(p[k]); hi[k] = hi[k].max(p[k]); }));
        let b: Vec<[V2; 2]> = rim(big).into_iter().filter(|s| (0..2).all(|k| s[0][k].max(s[1][k]) >= lo[k] && s[0][k].min(s[1][k]) <= hi[k])).collect();
        a.iter().any(|s| b.iter().any(|t| crate::flatten::cross_segments(s[0], s[1], t[0], t[1])))
    }

    /// 小塊加上大塊靠近接縫的一圈面，攤起來變形夠不夠小。
    fn probe(&mut self, small: &[u32], b: u32, edges: &[u32], start: &dyn Fn(u32) -> V2) -> bool {
        let m = self.m;
        let mut near: Vec<u32> = Vec::new();
        let mut inside: HashSet<u32> = small.iter().copied().collect();
        for &c in edges {
            for c in [c, m.twin[c as usize]] {
                let f = m.face[c as usize];
                if inside.insert(f) {
                    near.push(f);
                }
            }
        }
        let most = (2 * small.len()).clamp(120, 1500) + near.len();
        let mut k = 0;
        while k < near.len() && near.len() < most {
            for c in m.corners(near[k]).filter(|&c| self.sewn[c]) {
                let f = m.face[m.twin[c] as usize];
                if self.chart_of[f as usize] == b && inside.insert(f) {
                    near.push(f);
                }
            }
            k += 1;
        }
        let faces: Vec<u32> = near.into_iter().chain(small.iter().copied()).collect();
        // 暫時和其他的面分開
        let rim: Vec<u32> = faces.iter().flat_map(|&f| m.corners(f)).filter(|&c| self.sewn[c] && !inside.contains(&m.face[m.twin[c] as usize])).map(|c| c as u32).collect();
        self.set_sewn(&rim, false);
        let area: f64 = faces.iter().map(|&f| m.area[f as usize]).sum();
        let limit = 1.0 + (self.limit(area) - 1.0) * knob("PRB", 1.3);
        let got = self.solve(&faces, Some(start), &self.effort(limit));
        self.set_sewn(&rim, true);
        got.is_some_and(|r| r.1.mean <= limit)
    }

    /// 讓 edges 這些邊兩側的 UV 盡量對上的旋轉和位移（小塊 → 大塊）。
    fn align(&self, edges: &[u32]) -> (V2, V2) {
        let m = self.m;
        let mut pairs = Vec::new();
        for &c in edges {
            let t = m.twin[c as usize] as usize;
            pairs.push((self.uv[c as usize], self.uv[m.next[t] as usize]));
            pairs.push((self.uv[m.next[c as usize] as usize], self.uv[t]));
        }
        let n = pairs.len() as f64;
        let mid = |f: &dyn Fn(&(V2, V2)) -> V2| {
            let s = pairs.iter().map(f).fold([0.0; 2], |s, p| [s[0] + p[0], s[1] + p[1]]);
            [s[0] / n, s[1] / n]
        };
        let (p, q) = (mid(&|x| x.0), mid(&|x| x.1));
        let (mut c, mut s) = (0.0, 0.0);
        for (a, b) in &pairs {
            let (a, b) = ([a[0] - p[0], a[1] - p[1]], [b[0] - q[0], b[1] - q[1]]);
            c += a[0] * b[0] + a[1] * b[1];
            s += a[0] * b[1] - a[1] * b[0];
        }
        let l = c.hypot(s);
        let r = if l > 1e-300 { [c / l, s / l] } else { [1.0, 0.0] };
        (r, [q[0] - r[0] * p[0] + r[1] * p[1], q[1] - r[1] * p[0] - r[0] * p[1]])
    }

    fn neighbors(&self, a: u32) -> Vec<u32> {
        let mut out: Vec<u32> = self.charts[a as usize]
            .as_ref()
            .unwrap()
            .faces
            .iter()
            .flat_map(|&f| self.m.corners(f))
            .filter_map(|c| { let t = self.m.twin[c]; (t != NONE).then(|| self.chart_of[self.m.face[t as usize] as usize]) })
            .filter(|&b| b != a && b != NONE)
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// 從最值得接的開始，一直接到沒有東西能接。
    fn merge_all(&mut self) {
        let mut stamp: HashMap<u32, u32> = HashMap::default();
        let mut heap = BinaryHeap::new();
        let mut fresh = self.alive();
        loop {
            fresh.sort_unstable();
            fresh.dedup();
            for &a in &fresh {
                for b in self.neighbors(a) {
                    if a < b || fresh.binary_search(&b).is_err() {
                        let of = |x: u32| *stamp.get(&x).unwrap_or(&0);
                        heap.push(Item { key: self.score(a, b), a, b, sa: of(a), sb: of(b) });
                    }
                }
            }
            fresh.clear();
            while let Some(i) = heap.pop() {
                if Instant::now() > self.end {
                    return;
                }
                let (a, b) = (i.a, i.b);
                if *stamp.get(&a).unwrap_or(&0) != i.sa || *stamp.get(&b).unwrap_or(&0) != i.sb
                    || self.charts[a as usize].is_none() || self.charts[b as usize].is_none() {
                    continue;
                }
                let pair = (a.min(b), a.max(b));
                if self.failed.get(&pair).is_some_and(|&k| i.key < k * 1.15) {
                    continue;
                }
                let across = self.across(a, b);
                let done = self.step(1.0, &mut |w: &mut Self| {
                    let keep = w.try_merge(a, b, across)?;
                    w.zip(keep);
                    Some(vec![keep])
                });
                match done {
                    Some(new) => {
                        for x in [a, b].iter().chain(&new) {
                            *stamp.entry(*x).or_insert(0) += 1;
                        }
                        fresh = new;
                        break;
                    }
                    None => {
                        self.failed.insert(pair, i.key);
                    }
                }
            }
            if fresh.is_empty() {
                return;
            }
        }
    }

    /// a 和 b 是不是互為左右（中間隔著中線）。
    fn across(&self, a: u32, b: u32) -> bool {
        let s = match &self.mirror {
            Some(s) => s,
            None => return false,
        };
        let f = |x: u32| self.charts[x as usize].as_ref().unwrap().faces[0];
        let mate = |x: u32| s.face[f(x) as usize];
        let of = |g: u32| if g == NONE { NONE } else { self.chart_of[g as usize] };
        of(mate(a)) == b || (of(mate(a)) == a && of(mate(b)) == b)
    }

    /// 做一個動作；左右對稱的模型會把同樣的改變也套到另一邊，兩邊都成功才算數。
    /// 回傳哪些塊變了。
    fn step(&mut self, loose: f64, op: &mut dyn FnMut(&mut Self) -> Option<Vec<u32>>) -> Option<Vec<u32>> {
        let s = match self.mirror.clone() {
            Some(s) => s,
            None => return op(self),
        };
        let m = self.m;
        let save = (self.sewn.clone(), self.chart_of.clone(), self.uv.clone(), self.charts.clone());
        let mut new = op(self)?;
        let other = |c: u32| s.corner[m.next[c as usize] as usize];
        let changed: Vec<u32> = (0..self.sewn.len()).filter(|&c| self.sewn[c] != save.0[c]).map(|c| c as u32).collect();
        let mut edit = false;
        for &c in &changed {
            let d = other(c);
            if d != NONE && m.twin[d as usize] != NONE && self.sewn[d as usize] != self.sewn[c as usize] {
                let v = self.sewn[c as usize];
                self.set_sewn(&[d], v);
                edit = true;
            }
        }
        let same = changed.iter().all(|&c| { let d = other(c); d == NONE || m.twin[d as usize] == NONE || self.sewn[d as usize] == self.sewn[c as usize] });
        if !edit && same {
            return Some(new);
        }
        let mut slots: Vec<u32> = new.clone();
        for &c in &changed {
            let d = other(c);
            for e in [c, d] {
                if e != NONE {
                    slots.push(self.chart_of[m.face[e as usize] as usize]);
                    if m.twin[e as usize] != NONE {
                        slots.push(self.chart_of[m.face[m.twin[e as usize] as usize] as usize]);
                    }
                }
            }
        }
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&x| x != NONE && self.charts[x as usize].is_some());
        let mut ok = same;
        if ok {
            let faces: Vec<u32> = slots.iter().flat_map(|&x| self.charts[x as usize].as_ref().unwrap().faces.iter().copied()).collect();
            let was = slots.iter().map(|&x| self.charts[x as usize].as_ref().unwrap().q.mean).fold(1.0, f64::max);
            let mirrored: HashSet<u32> = changed.iter().map(|&c| other(c)).filter(|&d| d != NONE).flat_map(|d| {
                let t = m.twin[d as usize];
                [Some(d), (t != NONE).then_some(t)]
            }).flatten().map(|c| m.face[c as usize]).collect();
            let parts = self.pieces(&faces);
            // 沒被另一邊的改變碰到的，就是剛剛已經攤好的
            let ready: Vec<bool> = parts.iter().map(|p| {
                let x = self.chart_of[p[0] as usize];
                p.len() == self.charts[x as usize].as_ref().unwrap().faces.len()
                    && p.iter().all(|&f| self.chart_of[f as usize] == x)
                    && !p.iter().any(|f| mirrored.contains(f))
            }).collect();
            let mut home: HashMap<u32, usize> = HashMap::default();
            for (i, p) in parts.iter().enumerate() {
                p.iter().for_each(|&f| { home.insert(f, i); });
            }
            let mut fresh = Vec::new();
            for (i, p) in parts.iter().enumerate() {
                if ready[i] {
                    continue;
                }
                let mate = p.iter().map(|&f| s.face[f as usize]).map(|g| home.get(&g).copied()).collect::<HashSet<_>>();
                let twin = match (mate.len(), mate.iter().next()) {
                    (1, Some(Some(j))) if ready[*j] && parts[*j].len() == p.len() => Some(*j),
                    _ => None,
                };
                if let Some(j) = twin {
                    let q = self.charts[self.chart_of[parts[j][0] as usize] as usize].as_ref().unwrap().q;
                    let uv = p.iter().flat_map(|&f| m.corners(f)).map(|c| { let u = self.uv[s.corner[c] as usize]; (c as u32, [-u[0], u[1]]) }).collect::<Vec<_>>();
                    fresh.push((p.clone(), uv, q));
                    continue;
                }
                let area = p.iter().map(|&f| m.area[f as usize]).sum();
                let e = self.effort((1.0 + (self.limit(area) - 1.0) * loose).max(was));
                match self.again(p, &e) {
                    Some((uv, q)) if self.good(&q, area) || q.mean <= (was * 1.01).max(1.0 + (self.limit(area) - 1.0) * loose) && loose > 1.0 || q.mean <= was * 1.01 => fresh.push((p.clone(), uv, q)),
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                let keep: HashSet<u32> = parts.iter().zip(&ready).filter(|(_, r)| **r).map(|(p, _)| self.chart_of[p[0] as usize]).collect();
                for &x in &slots {
                    if !keep.contains(&x) {
                        self.charts[x as usize] = None;
                    }
                }
                new.extend(keep);
                for (p, uv, q) in fresh {
                    let slot = self.charts.len() as u32;
                    self.charts.push(None);
                    self.put(slot, p, &uv, q);
                    new.push(slot);
                }
                new.sort_unstable();
                new.dedup();
                new.retain(|&x| self.charts[x as usize].is_some());
                return Some(new);
            }
        }
        (self.sewn, self.chart_of, self.uv, self.charts) = save;
        None
    }

    /// 一塊自己和自己相鄰的切口，能縫回去就縫。
    fn zip(&mut self, a: u32) {
        let c = self.charts[a as usize].clone().unwrap();
        let mut tips = Vec::new();
        for l in self.loops_of(&c.faces) {
            for &h in &l {
                let t = self.m.twin[h as usize];
                if t != NONE && self.border_next(h) == t {
                    tips.push(h);
                }
            }
        }
        for h in tips {
            if self.sewn[h as usize] {
                continue;
            }
            // 從切口末端往外走
            let mut dart = vec![h];
            let (mut x, mut y) = (h, self.m.twin[h as usize]);
            loop {
                let prev = self.border_prev(x);
                let next = self.border_next(y);
                if prev == y || next == x || self.m.twin[prev as usize] != next || dart.len() > 4000 {
                    break;
                }
                dart.push(prev);
                (x, y) = (prev, next);
            }
            // 切口末端本來就是尖角（例如方塊的角）時，縫了會拉彎
            if (self.wedge(self.m.twin[h as usize]) - std::f64::consts::TAU).abs() > 1.2 {
                continue;
            }
            let mut n = dart.len();
            while n > 0 && Instant::now() <= self.end {
                let edges = dart[..n].to_vec();
                self.set_sewn(&edges, true);
                let old = self.uv.clone();
                let start = |c: u32| old[c as usize];
                let e = self.effort(self.limit(c.area));
                match self.solve(&c.faces, Some(&start), &e) {
                    Some((uv, q)) if self.good(&q, c.area) => {
                        self.put(a, c.faces.clone(), &uv, q);
                        break;
                    }
                    _ => self.set_sewn(&edges, false),
                }
                n /= 2;
                if n < dart.len() / 4 {
                    break;
                }
            }
        }
    }

    fn border_prev(&self, h: u32) -> u32 {
        let mut c = self.m.prev[h as usize];
        while self.sewn[c as usize] {
            c = self.m.prev[self.m.twin[c as usize] as usize];
        }
        c
    }

    /// 重新決定兩塊之間的界線：在附近一帶找最便宜的切法，鋸齒會被拉直。
    fn straighten(&mut self, a: u32, b: u32) -> bool {
        let (ca, cb) = match (&self.charts[a as usize], &self.charts[b as usize]) {
            (Some(x), Some(y)) => (x.clone(), y.clone()),
            _ => return false,
        };
        let m = self.m;
        let mut index: HashMap<u32, usize> = HashMap::default();
        let faces: Vec<u32> = ca.faces.iter().chain(&cb.faces).copied().collect();
        for (i, &f) in faces.iter().enumerate() {
            index.insert(f, i);
        }
        let side = |f: u32| if self.chart_of[f as usize] == a { 0 } else { 1 };
        // 到界線的距離
        let mut dist = vec![f64::INFINITY; faces.len()];
        let mut heap = BinaryHeap::new();
        let mid = |f: u32| {
            let r = m.corners(f);
            let n = r.len() as f64;
            let s = r.map(|c| m.p[m.v[c] as usize]).fold([0.0; 3], |s, p| [s[0] + p[0], s[1] + p[1], s[2] + p[2]]);
            s.map(|k| k / n)
        };
        for (i, &f) in faces.iter().enumerate() {
            for c in m.corners(f) {
                let t = m.twin[c];
                if t != NONE && index.contains_key(&m.face[t as usize]) && side(m.face[t as usize]) != side(f) && dist[i] > 0.0 {
                    dist[i] = 0.0;
                    heap.push(Near { d: 0.0, i });
                }
            }
        }
        while let Some(Near { d, i }) = heap.pop() {
            if d > dist[i] {
                continue;
            }
            let f = faces[i];
            for c in m.corners(f) {
                let t = m.twin[c];
                if t == NONE {
                    continue;
                }
                let g = m.face[t as usize];
                if let Some(&j) = index.get(&g) {
                    if side(g) != side(f) {
                        continue;
                    }
                    let e = d + len(sub(mid(f), mid(g)));
                    if e < dist[j] {
                        dist[j] = e;
                        heap.push(Near { d: e, i: j });
                    }
                }
            }
        }
        let mut core = [0.0f64; 2];
        for (i, &f) in faces.iter().enumerate() {
            if dist[i].is_finite() {
                core[side(f)] = core[side(f)].max(dist[i]);
            }
        }
        let width = [0, 1].map(|k| (0.55 * core[k]).min(0.35 * [&ca, &cb][k].area.sqrt()));
        let mut flow = Flow::new(faces.len() + 2);
        let (src, dst) = (faces.len(), faces.len() + 1);
        let before = self.seam_cost(&faces);
        for (i, &f) in faces.iter().enumerate() {
            let s = side(f);
            if !(dist[i] <= width[s]) {
                flow.link(if s == 0 { src } else { i }, if s == 0 { i } else { dst }, f64::INFINITY, 0.0);
            }
            for c in m.corners(f) {
                let t = m.twin[c];
                if t == NONE || (c as u32) > t {
                    continue;
                }
                if let Some(&j) = index.get(&m.face[t as usize]) {
                    // 本來就切開的地方（同一塊自己的切口）再切不用錢
                    let own = !self.sewn[c] && side(m.face[t as usize]) == s;
                    let w = if own { 1e-6 * m.elen[c] } else { m.cost[c].max(1e-9) };
                    flow.link(i, j, w, w);
                }
            }
        }
        let left = flow.cut(src, dst);
        let changed: Vec<u32> = faces.iter().enumerate().filter(|(i, &f)| left[*i] != (side(f) == 0)).map(|(_, &f)| f).collect();
        if changed.is_empty() {
            return false;
        }
        let mut undo = Vec::new();
        for (i, &f) in faces.iter().enumerate() {
            for c in m.corners(f) {
                let t = m.twin[c];
                if t == NONE || (c as u32) > t {
                    continue;
                }
                if let Some(&j) = index.get(&m.face[t as usize]) {
                    let was = side(f) == side(m.face[t as usize]);
                    let now = left[i] == left[j];
                    let v = if !now { false } else if !was { true } else { self.sewn[c] };
                    if v != self.sewn[c] {
                        undo.push((c as u32, self.sewn[c]));
                    }
                }
            }
        }
        let undo: Vec<(u32, bool)> = undo;
        for &(c, v) in &undo {
            self.set_sewn(&[c], !v);
        }
        let parts = [true, false].map(|k| faces.iter().enumerate().filter(|(i, _)| left[*i] == k).map(|(_, &f)| f).collect::<Vec<u32>>());
        let mut ok = parts.iter().all(|p| !p.is_empty() && self.connected(p)) && self.seam_cost(&faces) < before * 0.995;
        let mut got = Vec::new();
        if ok {
            for (p, old) in parts.iter().zip([&ca, &cb]) {
                let area = p.iter().map(|&f| m.area[f as usize]).sum();
                let e = self.effort(self.limit(area).max(old.q.mean));
                let r = self.again(p, &e);
                match r {
                    Some(r) if self.good(&r.1, area) || r.1.mean <= old.q.mean * 1.01 => got.push(r),
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
        }
        if !ok {
            for &(c, v) in &undo {
                self.set_sewn(&[c], v);
            }
            return false;
        }
        let [pa, pb] = parts;
        let (ub, qb) = got.pop().unwrap();
        let (ua, qa) = got.pop().unwrap();
        self.put(a, pa, &ua, qa);
        self.put(b, pb, &ub, qb);
        true
    }

    fn connected(&self, faces: &[u32]) -> bool {
        let inside: HashSet<u32> = faces.iter().copied().collect();
        let mut seen = HashSet::from_iter([faces[0]]);
        let mut stack = vec![faces[0]];
        while let Some(f) = stack.pop() {
            for c in self.m.corners(f) {
                if self.sewn[c] {
                    let g = self.m.face[self.m.twin[c] as usize];
                    if inside.contains(&g) && seen.insert(g) {
                        stack.push(g);
                    }
                }
            }
        }
        seen.len() == faces.len()
    }

    fn seam_cost(&self, faces: &[u32]) -> f64 {
        faces.iter().flat_map(|&f| self.m.corners(f)).filter(|&c| !self.sewn[c] && self.m.twin[c] != NONE).map(|c| self.m.cost[c]).sum()
    }

    /// 管狀的一塊，把那條直切線換到更短、更隱密的位置。
    fn reroute(&mut self, a: u32) -> bool {
        let c = self.charts[a as usize].clone().unwrap();
        let m = self.m;
        let own: Vec<u32> = c.faces.iter().flat_map(|&f| m.corners(f)).filter(|&h| {
            let t = m.twin[h];
            t != NONE && !self.sewn[h] && (h as u32) < t && self.chart_of[m.face[t as usize] as usize] == a
        }).map(|h| h as u32).collect();
        if own.is_empty() {
            return false;
        }
        let before = self.seam_cost(&c.faces);
        self.set_sewn(&own, true);
        let mut new: Vec<u32> = Vec::new();
        // 一次切一條，直到切成一片
        let goal = 1;
        let mut ok = true;
        loop {
            let loops = self.loops_of(&c.faces);
            if loops.len() <= goal {
                break;
            }
            match self.shortest_cut(&c.faces, &loops) {
                Some(path) if new.len() < 5000 => {
                    self.set_sewn(&path, false);
                    new.extend(path);
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && !new.is_empty() && self.seam_cost(&c.faces) < before * 0.98 {
            let e = self.effort(self.limit(c.area).max(c.q.mean));
            if let Some((uv, q)) = self.solve(&c.faces, None, &e) {
                if self.good(&q, c.area) || q.mean <= c.q.mean * 1.01 {
                    self.put(a, c.faces, &uv, q);
                    return true;
                }
            }
        }
        self.set_sewn(&new, false);
        for &h in &new {
            self.set_sewn(&[h], true);
        }
        self.set_sewn(&own, false);
        false
    }

    /// 兩圈邊界之間最便宜的一條路（沿著內部的邊）。
    fn shortest_cut(&self, faces: &[u32], loops: &[Vec<u32>]) -> Option<Vec<u32>> {
        let m = self.m;
        let from = (0..loops.len()).min_by_key(|&k| loops[k].len())?;
        let verts = |k: usize| loops[k].iter().map(|&h| m.v[h as usize]).collect::<HashSet<u32>>();
        let start = verts(from);
        let goal: HashSet<u32> = (0..loops.len()).filter(|&k| k != from).flat_map(verts).filter(|v| !start.contains(v)).collect();
        let mut out: HashMap<u32, Vec<u32>> = HashMap::default();
        for c in faces.iter().flat_map(|&f| m.corners(f)).filter(|&c| self.sewn[c]) {
            if !start.contains(&m.v[m.next[c] as usize]) {
                out.entry(m.v[c]).or_default().push(c as u32);
            }
        }
        // 左右對稱的，能沿著中線切就沿著中線，不然左右各切一刀會變成兩片
        if let Some(s) = &self.mirror {
            let mid = |c: u32| s.corner[c as usize] != NONE && m.v[s.corner[c as usize] as usize] == m.v[c as usize];
            let line: HashMap<u32, Vec<u32>> = out.iter().map(|(&v, l)| (v, l.iter().copied().filter(|&c| mid(c) && mid(m.next[c as usize])).collect::<Vec<u32>>())).filter(|x| !x.1.is_empty()).collect();
            if let Some(p) = self.route(&line, &start, &goal) {
                return Some(p);
            }
        }
        let path = self.route(&out, &start, &goal)?;
        // 最便宜的路有時會沿著螺紋一直繞，繞太遠就改走最短的
        let short = self.route_by(&out, &start, &goal, true);
        Some(match short {
            Some(s) if self.length(&path) > 2.5 * self.length(&s) => s,
            _ => path,
        })
    }

    /// 兩條相接的邊轉了多少彎的代價。順著走不用錢，轉直角最貴。
    fn turn(&self, a: u32, b: u32) -> f64 {
        let m = self.m;
        let dir = |c: u32| sub(m.p[m.v[m.next[c as usize] as usize] as usize], m.p[m.v[c as usize] as usize]);
        let (x, y) = (dir(a), dir(b));
        let angle = len(cross(x, y)).atan2(dot(x, y));
        let l = 0.5 * (m.elen[a as usize] + m.elen[b as usize]);
        2.0 * l * (angle - 0.45).max(0.0) / std::f64::consts::FRAC_PI_2
    }

    fn path_cost(&self, path: &[u32]) -> f64 {
        path.iter().map(|&c| self.m.cost[c as usize]).sum::<f64>() + path.windows(2).map(|w| self.turn(w[0], w[1])).sum::<f64>()
    }

    /// 從 start 走到 goal 最便宜的路，轉彎要加錢，所以走出來是直的。out 是每個點可以走的邊。
    fn route(&self, out: &HashMap<u32, Vec<u32>>, start: &HashSet<u32>, goal: &HashSet<u32>) -> Option<Vec<u32>> {
        self.route_by(out, start, goal, false)
    }

    /// plain 為真時只看長度，不管那裡適不適合下刀。
    fn route_by(&self, out: &HashMap<u32, Vec<u32>>, start: &HashSet<u32>, goal: &HashSet<u32>, plain: bool) -> Option<Vec<u32>> {
        let m = self.m;
        let cost = |c: u32| if plain { m.elen[c as usize] } else { m.cost[c as usize] }.max(1e-9);
        let turn = |a: u32, b: u32| self.turn(a, b) * if plain { 0.2 } else { 1.0 };
        let mut dist: HashMap<u32, f64> = HashMap::default();
        let mut via: HashMap<u32, u32> = HashMap::default();
        let mut heap = BinaryHeap::new();
        for v in start {
            for &c in out.get(v).map_or(&[][..], |l| l) {
                let d = cost(c);
                dist.insert(c, d);
                heap.push(Near { d, i: c as usize });
            }
        }
        while let Some(Near { d, i }) = heap.pop() {
            let c = i as u32;
            if d > dist[&c] {
                continue;
            }
            let v = m.v[m.next[i] as usize];
            if goal.contains(&v) {
                let mut path = vec![c];
                let mut x = c;
                while let Some(&p) = via.get(&x) {
                    path.push(p);
                    x = p;
                }
                path.reverse();
                // 不能走回同一個點
                let mut seen = HashSet::default();
                return path.iter().all(|&c| seen.insert(m.v[c as usize])).then_some(path);
            }
            for &n in out.get(&v).map_or(&[][..], |l| l) {
                if n == m.twin[i] {
                    continue;
                }
                let e = d + cost(n) + turn(c, n);
                if e < *dist.get(&n).unwrap_or(&f64::INFINITY) {
                    dist.insert(n, e);
                    via.insert(n, c);
                    heap.push(Near { d: e, i: n as usize });
                }
            }
        }
        None
    }

    fn apply(&mut self, change: &[(u32, bool)]) -> Vec<(u32, bool)> {
        let mut undo = Vec::new();
        for &(c, v) in change {
            undo.push((c, self.sewn[c as usize]));
            self.set_sewn(&[c], v);
        }
        undo.reverse();
        undo
    }

    /// 兩塊之間的接縫改走直線。
    fn smooth(&mut self, a: u32, b: u32) -> bool {
        if self.charts[a as usize].is_none() || self.charts[b as usize].is_none() {
            return false;
        }
        let mut any = false;
        let mut chains = self.chains(a, b);
        if chains.len() > 12 {
            // 先修長的，看得出差別的都在那裡
            chains.sort_by(|x, y| self.length(&y.0).total_cmp(&self.length(&x.0)));
        }
        for (chain, closed) in chains {
            // 網子有幾百圈小洞，每一圈都要重攤一次，時間到了就停
            if Instant::now() > self.end {
                break;
            }
            if self.smooth_mirrored(a, b, &chain, closed) {
                any = true;
                continue;
            }
            if closed {
                // 一圈的界線：在兩個本來就很直的地方固定住，兩半分開拉直
                let n = chain.len();
                if n < 8 {
                    continue;
                }
                let bend = |i: usize| (0..4).map(|k| self.turn(chain[(i + n + k - 2) % n], chain[(i + n + k - 1) % n])).sum::<f64>();
                let s = (0..n).min_by(|&i, &j| bend(i).total_cmp(&bend(j))).unwrap();
                let t = (n * 2 / 5..=n * 3 / 5).map(|k| (s + k) % n).min_by(|&i, &j| bend(i).total_cmp(&bend(j))).unwrap();
                let part = |x: usize, y: usize| (0..(y + n - x) % n).map(|k| chain[(x + k) % n]).collect::<Vec<u32>>();
                let (p, q) = (part(s, t), part(t, s));
                any |= self.smooth_part(a, b, &p);
                any |= self.smooth_part(a, b, &q);
            } else {
                any |= self.smooth_part(a, b, &chain);
            }
        }
        any
    }

    /// 兩塊都跨在中線上時：只找半邊的線，另一半照鏡子，中間接在中線上任何一點。
    fn smooth_mirrored(&mut self, a: u32, b: u32, chain: &[u32], closed: bool) -> bool {
        let s = match self.mirror.clone() {
            Some(s) => s,
            None => return false,
        };
        let m = self.m;
        let mid = |c: u32| { let d = s.corner[c as usize]; d != NONE && m.v[d as usize] == m.v[c as usize] };
        let other = |c: u32| s.corner[m.next[c as usize] as usize];
        let n = chain.len();
        // 界線要左右一樣
        let own: HashSet<u32> = chain.iter().flat_map(|&c| [c, m.twin[c as usize]]).collect();
        if n < 4 || !chain.iter().all(|&c| other(c) != NONE && own.contains(&other(c))) {
            return false;
        }
        let at: Vec<usize> = (0..n).filter(|&i| (closed || i > 0) && mid(chain[i])).collect();
        let half: Vec<u32> = match (closed, &at[..]) {
            (false, [k]) => chain[..*k].to_vec(),
            (true, [i, j]) => chain[*i..*j].to_vec(),
            _ => return false,
        };
        let center: HashSet<u32> = [a, b]
            .iter()
            .flat_map(|&x| self.charts[x as usize].as_ref().unwrap().faces.iter())
            .flat_map(|&f| m.corners(f))
            .filter(|&c| mid(c as u32))
            .map(|c| m.v[c])
            .collect();
        self.smooth_line(a, b, &half, chain, Some(&center), closed, &|c| other(c))
    }

    fn smooth_part(&mut self, a: u32, b: u32, chain: &[u32]) -> bool {
        self.smooth_line(a, b, chain, chain, None, false, &|_| NONE)
    }

    /// 把 chain 換成更直的線。whole 是要拿掉的整段；center 有東西時，另一半用 other 照鏡子補上。
    #[allow(clippy::too_many_arguments)]
    fn smooth_line(&mut self, a: u32, b: u32, chain: &[u32], whole: &[u32], center: Option<&HashSet<u32>>, free_start: bool,
                   other: &dyn Fn(u32) -> u32) -> bool {
        let m = self.m;
        if chain.len() < 3 || chain.iter().any(|&c| self.sewn[c as usize]) {
            return false;
        }
        let (ca, cb) = (self.charts[a as usize].clone().unwrap(), self.charts[b as usize].clone().unwrap());
        let faces: Vec<u32> = ca.faces.iter().chain(&cb.faces).copied().collect();
        let first = m.v[chain[0] as usize];
        let last = m.v[m.next[*chain.last().unwrap() as usize] as usize];
        if first == last {
            return false;
        }
        let own: HashSet<u32> = whole.iter().flat_map(|&c| [c, m.twin[c as usize]]).collect();
        // 其他接縫上的點不能碰
        let mut wall: HashSet<u32> = HashSet::default();
        for c in faces.iter().flat_map(|&f| m.corners(f)) {
            if !self.sewn[c] && !own.contains(&(c as u32)) {
                wall.insert(m.v[c]);
                wall.insert(m.v[m.next[c] as usize]);
            }
        }
        // 只在原本的線附近找
        let reach = 0.3 * self.length(chain);
        let mut dist: HashMap<u32, f64> = HashMap::default();
        let mut heap = BinaryHeap::new();
        for &c in chain {
            for v in [m.v[c as usize], m.v[m.next[c as usize] as usize]] {
                dist.insert(v, 0.0);
                heap.push(Near { d: 0.0, i: v as usize });
            }
        }
        let mut star: HashMap<u32, Vec<u32>> = HashMap::default();
        for c in faces.iter().flat_map(|&f| m.corners(f)) {
            if self.sewn[c] || own.contains(&(c as u32)) {
                star.entry(m.v[c]).or_default().push(c as u32);
            }
        }
        while let Some(Near { d, i }) = heap.pop() {
            if d > dist[&(i as u32)] {
                continue;
            }
            for &c in star.get(&(i as u32)).map_or(&[][..], |l| l) {
                let w = m.v[m.next[c as usize] as usize];
                let e = d + m.elen[c as usize];
                if e < reach && e < *dist.get(&w).unwrap_or(&f64::INFINITY) {
                    dist.insert(w, e);
                    heap.push(Near { d: e, i: w as usize });
                }
            }
        }
        let near = |v: &u32| dist.contains_key(v) && !wall.contains(v);
        let (start, goal): (HashSet<u32>, HashSet<u32>) = match center {
            // 一整圈的界線會碰到中線兩次，用離兩端比較近的分開
            Some(z) if free_start => {
                let p = |v: u32| m.p[v as usize];
                let (s, t) = (p(first), p(last));
                z.iter().copied().filter(near).partition(|&v| crate::geom::dist2(p(v), s) < crate::geom::dist2(p(v), t))
            }
            Some(z) => (HashSet::from_iter([first]), z.iter().copied().filter(near).collect()),
            None => (HashSet::from_iter([first]), HashSet::from_iter([last])),
        };
        let free = |v: u32| goal.contains(&v) || (near(&v) && !start.contains(&v));
        let out: HashMap<u32, Vec<u32>> = star.iter().map(|(&v, l)| (v, l.iter().copied().filter(|&c| free(m.v[m.next[c as usize] as usize])).collect())).collect();
        let path = match self.route(&out, &start, &goal) {
            Some(p) => p,
            None => return false,
        };
        if self.path_cost(&path) > 0.98 * self.path_cost(chain) {
            return false;
        }
        let mut change: Vec<(u32, bool)> = whole.iter().map(|&c| (c, true)).collect();
        change.extend(path.iter().map(|&c| (c, false)));
        if center.is_some() {
            if path.iter().any(|&c| other(c) == NONE || m.twin[other(c) as usize] == NONE) {
                return false;
            }
            change.extend(path.iter().map(|&c| (other(c), false)));
        }
        let undo = self.apply(&change);
        let parts = self.pieces(&faces);
        if parts.len() == 2 {
            let share = |p: &Vec<u32>| p.iter().map(|&f| m.area[f as usize] * if self.chart_of[f as usize] == a { 1.0 } else { -1.0 }).sum::<f64>();
            let (pa, pb) = if share(&parts[0]) >= share(&parts[1]) { (&parts[0], &parts[1]) } else { (&parts[1], &parts[0]) };
            let mut got = Vec::new();
            for (p, old) in [(pa, &ca), (pb, &cb)] {
                let area = p.iter().map(|&f| m.area[f as usize]).sum();
                let e = self.effort((self.limit(area) * 1.03).max(old.q.mean));
                match self.again(p, &e) {
                    // 線變直很值得，拉伸多一點點也換
                    Some(r) if r.1.mean <= (1.0 + (self.limit(area) - 1.0) * 1.3).max(old.q.mean * 1.01) => got.push(r),
                    _ => break,
                }
            }
            if got.len() == 2 {
                let (ub, qb) = got.pop().unwrap();
                let (ua, qa) = got.pop().unwrap();
                let (pa, pb) = (pa.clone(), pb.clone());
                self.put(a, pa, &ua, qa);
                self.put(b, pb, &ub, qb);
                return true;
            }
        }
        self.apply(&undo);
        false
    }

    /// 依目前的接縫分成幾塊相連的面。
    fn pieces(&self, faces: &[u32]) -> Vec<Vec<u32>> {
        let mut left: HashSet<u32> = faces.iter().copied().collect();
        let mut out = Vec::new();
        for &f in faces {
            if !left.remove(&f) {
                continue;
            }
            let mut part = vec![f];
            let mut k = 0;
            while k < part.len() {
                for c in self.m.corners(part[k]) {
                    if self.sewn[c] {
                        let g = self.m.face[self.m.twin[c] as usize];
                        if left.remove(&g) {
                            part.push(g);
                        }
                    }
                }
                k += 1;
            }
            out.push(part);
        }
        out
    }

    fn alive(&self) -> Vec<u32> {
        (0..self.charts.len() as u32).filter(|&i| self.charts[i as usize].is_some()).collect()
    }

    /// 接完之後把線拉直、換位置，再看看有沒有新的機會能接。
    fn polish(&mut self) {
        for _ in 0..2 {
            let mut any = false;
            for a in self.alive() {
                if Instant::now() > self.end {
                    return;
                }
                if self.charts[a as usize].is_none() {
                    continue;
                }
                for b in self.neighbors(a) {
                    if a < b && self.charts[a as usize].is_some() {
                        any |= self.step(1.7, &mut |w: &mut Self| {
                            let live = w.charts[a as usize].is_some() && w.charts[b as usize].is_some();
                            (live && (w.straighten(a, b) | w.smooth(a, b))).then(|| vec![a, b])
                        }).is_some();
                    }
                }
                if self.charts[a as usize].is_some() {
                    any |= self.step(1.7, &mut |w: &mut Self| w.reroute(a).then(|| vec![a])).is_some();
                }
            }
            if !any {
                return;
            }
            self.failed.clear();
            self.merge_all();
        }
    }

    /// 把右半邊的分塊照鏡子複製到左半邊。
    fn mirror(&mut self, s: &Mirror) {
        let m = self.m;
        for a in self.alive() {
            let c = self.charts[a as usize].clone().unwrap();
            let slot = self.charts.len() as u32;
            let mut uv = Vec::new();
            for c in c.faces.iter().flat_map(|&f| m.corners(f)) {
                uv.push((s.corner[c], [-self.uv[c][0], self.uv[c][1]]));
                if self.sewn[c] {
                    self.sewn[s.corner[m.next[c] as usize] as usize] = true;
                }
            }
            let faces = c.faces.iter().map(|&f| s.face[f as usize]).collect();
            self.charts.push(None);
            self.put(slot, faces, &uv, c.q);
        }
    }
}

/// 左右對稱的對應關係。
pub(crate) struct Mirror {
    pub face: Vec<u32>,
    corner: Vec<u32>,
    /// 右半邊、左右都對得上的面
    half: Vec<u32>,
    /// 對不上、或跨在中線上的面
    rest: Vec<u32>,
}

impl Mirror {
    /// 只留這些面；左右對不起來就不用照鏡子。
    fn part(&self, m: &Mesh, faces: &[u32]) -> Option<Mirror> {
        let at: HashMap<u32, u32> = faces.iter().enumerate().map(|(i, &f)| (f, i as u32)).collect();
        let to = |f: &u32| at.get(f).copied();
        let old: Vec<usize> = faces.iter().flat_map(|&f| m.corners(f)).collect();
        let new: HashMap<u32, u32> = old.iter().enumerate().map(|(i, &c)| (c as u32, i as u32)).collect();
        let face: Vec<u32> = faces.iter().map(|&f| to(&self.face[f as usize]).unwrap_or(NONE)).collect();
        let half: Vec<u32> = self.half.iter().filter_map(to).filter(|&f| face[f as usize] != NONE).collect();
        if half.is_empty() {
            return None;
        }
        let paired: HashSet<u32> = half.iter().flat_map(|&f| [f, face[f as usize]]).collect();
        Some(Mirror {
            corner: old.iter().map(|&c| new.get(&self.corner[c]).copied().unwrap_or(NONE)).collect(),
            rest: (0..faces.len() as u32).filter(|f| !paired.contains(f)).collect(),
            face,
            half,
        })
    }
}

fn mirror_of(m: &Mesh, zero: f64) -> Option<Mirror> {
    let used: HashSet<u32> = m.v.iter().copied().collect();
    let hi = used.iter().map(|&v| m.p[v as usize][0]).fold(0.0, f64::max);
    [zero, 0.5 * hi].into_iter().find_map(|mid| {
        let tol = 2e-3;
        let cell = |p: V3| p.map(|k| (k / tol).floor() as i64);
        let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::default();
        for &v in &used {
            grid.entry(cell(m.p[v as usize])).or_default().push(v);
        }
        let find = |v: u32| {
            let p = m.p[v as usize];
            let q = [2.0 * mid - p[0], p[1], p[2]];
            let c = cell(q);
            let mut best = (tol * tol, NONE);
            for x in -1..=1 {
                for y in -1..=1 {
                    for z in -1..=1 {
                        for &w in grid.get(&[c[0] + x, c[1] + y, c[2] + z]).map_or(&[][..], |l| l) {
                            let d = crate::geom::dist2(q, m.p[w as usize]);
                            if d < best.0 || (d == best.0 && w < best.1) {
                                best = (d, w);
                            }
                        }
                    }
                }
            }
            best.1
        };
        let mate: HashMap<u32, u32> = used.iter().map(|&v| (v, find(v))).collect();
        let nf = m.area.len();
        let key = |it: &mut dyn Iterator<Item = u32>| { let mut k: Vec<u32> = it.collect(); k.sort_unstable(); k };
        let index: HashMap<Vec<u32>, u32> = (0..nf as u32).map(|f| (key(&mut m.corners(f).map(|c| m.v[c])), f)).collect();
        let mut out = Mirror { face: vec![NONE; nf], corner: vec![NONE; m.v.len()], half: Vec::new(), rest: Vec::new() };
        let mut good = 0.0;
        for f in 0..nf as u32 {
            let g = index.get(&key(&mut m.corners(f).map(|c| mate[&m.v[c]]))).copied().unwrap_or(NONE);
            let mut ok = g != NONE;
            if ok {
                for c in m.corners(f) {
                    let v = mate[&m.v[c]];
                    match m.corners(g).find(|&d| m.v[d] == v) {
                        // 鏡像後繞的方向要相反
                        Some(d) if m.v[m.prev[d] as usize] == mate[&m.v[m.next[c] as usize]] => out.corner[c] = d as u32,
                        _ => ok = false,
                    }
                }
            }
            let x = m.corners(f).map(|c| m.p[m.v[c] as usize][0]).sum::<f64>() / m.corners(f).len() as f64;
            if ok {
                out.face[f as usize] = g;
                good += m.area[f as usize];
                if g == f {
                    out.rest.push(f);
                } else if x > mid {
                    out.half.push(f);
                }
            } else {
                m.corners(f).for_each(|c| out.corner[c] = NONE);
                out.rest.push(f);
            }
        }
        // 相鄰關係也要左右一樣（例如某一側多了一片），不一樣的面就不照鏡子
        let other = |out: &Mirror, c: usize| out.corner[m.next[c] as usize];
        let bad: HashSet<u32> = (0..m.v.len())
            .filter(|&c| {
                let d = other(&out, c);
                let (t, u) = (m.twin[c], if d == NONE { NONE } else { m.twin[d as usize] });
                d != NONE && ((t == NONE) != (u == NONE) || (t != NONE && other(&out, t as usize) != u))
            })
            .flat_map(|c| [m.face[c], out.face[m.face[c] as usize]])
            .collect();
        for &f in &bad {
            good -= m.area[f as usize];
            out.face[f as usize] = NONE;
            m.corners(f).for_each(|c| out.corner[c] = NONE);
        }
        out.half.retain(|f| !bad.contains(f));
        out.rest.retain(|f| !bad.contains(f));
        out.rest.extend(&bad);
        out.rest.sort_unstable();
        // 每一面都要互相對應，不然就當成對不上
        let pair = |f: u32| out.face[out.face[f as usize] as usize] == f;
        (good > 0.85 * m.area.iter().sum::<f64>() && out.half.iter().all(|&f| pair(f))
            && out.half.len() * 2 + out.rest.len() == nf).then_some(out)
    })
}

fn basis(n: V3) -> (V3, V3) {
    // 讓 v 軸盡量朝上，拆出來的圖是正的
    let up = if n[1].abs() < 0.95 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, -n[1].signum()] };
    let a = cross(up, n);
    let l = len(a).max(1e-300);
    let a = a.map(|k| k / l);
    (a, cross(n, a))
}

struct Item {
    key: f64,
    a: u32,
    b: u32,
    sa: u32,
    sb: u32,
}
impl PartialEq for Item {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Item {}
impl PartialOrd for Item {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Item {
    fn cmp(&self, o: &Self) -> Ordering {
        self.key.total_cmp(&o.key).then((o.a, o.b).cmp(&(self.a, self.b)))
    }
}

pub(crate) struct Near {
    pub d: f64,
    pub i: usize,
}
impl PartialEq for Near {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Near {}
impl PartialOrd for Near {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Near {
    fn cmp(&self, o: &Self) -> Ordering {
        o.d.total_cmp(&self.d).then(o.i.cmp(&self.i))
    }
}

/// 最大流（Dinic），拿來找最便宜的切法。
pub(crate) struct Flow {
    n: usize,
    /// 第 2k 條是 a→b，第 2k+1 條是 b→a
    to: Vec<u32>,
    cap: Vec<f64>,
}

impl Flow {
    pub fn new(n: usize) -> Flow {
        Flow { n, to: Vec::new(), cap: Vec::new() }
    }

    pub fn link(&mut self, a: usize, b: usize, ab: f64, ba: f64) {
        self.to.extend([b as u32, a as u32]);
        self.cap.extend([ab, ba]);
    }

    /// 回傳每個點在不在 s 那一側。
    pub fn cut(&mut self, s: usize, t: usize) -> Vec<bool> {
        // 每個點的邊排在一起，跑起來快很多
        let from = |e: usize, to: &[u32]| to[e ^ 1] as usize;
        let mut first = vec![0usize; self.n + 1];
        (0..self.to.len()).for_each(|e| first[from(e, &self.to) + 1] += 1);
        (0..self.n).for_each(|v| first[v + 1] += first[v]);
        let mut fill = first.clone();
        let mut list = vec![0u32; self.to.len()];
        for e in 0..self.to.len() {
            let v = from(e, &self.to);
            list[fill[v]] = e as u32;
            fill[v] += 1;
        }
        let mut level = vec![-1i32; self.n];
        let mut queue: Vec<u32> = Vec::with_capacity(self.n);
        let mut path: Vec<u32> = Vec::new();
        loop {
            level.iter_mut().for_each(|l| *l = -1);
            queue.clear();
            queue.push(s as u32);
            level[s] = 0;
            let mut k = 0;
            // 走到終點那一層就夠了
            while k < queue.len() && !(level[t] >= 0 && level[queue[k] as usize] >= level[t]) {
                let v = queue[k] as usize;
                k += 1;
                for &e in &list[first[v]..first[v + 1]] {
                    let w = self.to[e as usize] as usize;
                    if self.cap[e as usize] > 1e-12 && level[w] < 0 {
                        level[w] = level[v] + 1;
                        queue.push(w as u32);
                    }
                }
            }
            if level[t] < 0 {
                return level.iter().map(|&l| l >= 0).collect();
            }
            // 每個點的邊看到第幾條了
            fill.copy_from_slice(&first);
            path.clear();
            let mut v = s;
            loop {
                if v == t {
                    let f = path.iter().map(|&e| self.cap[e as usize]).fold(f64::INFINITY, f64::min);
                    if !f.is_finite() {
                        // 兩端直接連在一起，切不開：走得到的都算同一側
                        let mut k = queue.len().min(k);
                        while k < queue.len() {
                            let v = queue[k] as usize;
                            k += 1;
                            for &e in &list[first[v]..first[v + 1]] {
                                let w = self.to[e as usize] as usize;
                                if self.cap[e as usize] > 1e-12 && level[w] < 0 {
                                    level[w] = level[v] + 1;
                                    queue.push(w as u32);
                                }
                            }
                        }
                        return level.iter().map(|&l| l >= 0).collect();
                    }
                    for &e in &path {
                        self.cap[e as usize] -= f;
                        self.cap[e as usize ^ 1] += f;
                    }
                    // 退回第一條滿了的邊，不用從頭走
                    let k = path.iter().position(|&e| self.cap[e as usize] <= 1e-12).unwrap_or(0);
                    v = from(path[k] as usize, &self.to);
                    path.truncate(k);
                    continue;
                }
                if fill[v] < first[v + 1] {
                    let e = list[fill[v]] as usize;
                    if self.cap[e] > 1e-12 && level[self.to[e] as usize] == level[v] + 1 {
                        path.push(e as u32);
                        v = self.to[e] as usize;
                    } else {
                        fill[v] += 1;
                    }
                } else if let Some(e) = path.pop() {
                    v = from(e as usize, &self.to);
                    fill[v] += 1;
                } else {
                    break;
                }
            }
        }
    }
}

/// 依方向把相鄰的面併成一群，每群都接近平面。
pub(crate) fn cluster(m: &Mesh, faces: &[u32], limit: f64) -> Vec<Vec<u32>> {
    struct C {
        area: f64,
        n: V3,
        per: f64,
        nb: HashMap<u32, f64>,
        faces: Vec<u32>,
    }
    let index: HashMap<u32, u32> = faces.iter().enumerate().map(|(i, &f)| (f, i as u32)).collect();
    let mut cs: Vec<Option<C>> = faces
        .iter()
        .map(|&f| {
            let mut nb = HashMap::default();
            let mut per = 0.0;
            for c in m.corners(f) {
                per += m.elen[c];
                let t = m.twin[c];
                if t != NONE {
                    if let Some(&j) = index.get(&m.face[t as usize]) {
                        *nb.entry(j).or_insert(0.0) += m.elen[c];
                    }
                }
            }
            let a = m.area[f as usize].max(1e-14);
            Some(C { area: a, n: m.normal[f as usize].map(|k| k * a), per, nb, faces: vec![f] })
        })
        .collect();
    let err = |a: f64, n: V3| a - len(n);
    let cost = |x: &C, y: &C, shared: f64| {
        let a = x.area + y.area;
        let n = [0, 1, 2].map(|k| x.n[k] + y.n[k]);
        let e = err(a, n);
        if e / a > limit {
            return None;
        }
        let per = x.per + y.per - 2.0 * shared;
        let round = per * per / (4.0 * std::f64::consts::PI * a);
        Some(e - err(x.area, x.n) - err(y.area, y.n) + 0.01 * x.area.min(y.area) * round.min(50.0))
    };
    let mut stamp = vec![0u32; cs.len()];
    let mut heap = BinaryHeap::new();
    for i in 0..cs.len() {
        let c = cs[i].as_ref().unwrap();
        for (&j, &s) in &c.nb {
            if (i as u32) < j {
                if let Some(k) = cost(c, cs[j as usize].as_ref().unwrap(), s) {
                    heap.push(Item { key: -k, a: i as u32, b: j, sa: 0, sb: 0 });
                }
            }
        }
    }
    while let Some(it) = heap.pop() {
        let (a, b) = (it.a as usize, it.b as usize);
        if stamp[a] != it.sa || stamp[b] != it.sb || cs[a].is_none() || cs[b].is_none() {
            continue;
        }
        let (a, b) = if cs[a].as_ref().unwrap().faces.len() >= cs[b].as_ref().unwrap().faces.len() { (a, b) } else { (b, a) };
        let y = cs[b].take().unwrap();
        let mut x = cs[a].take().unwrap();
        let shared = x.nb.remove(&(b as u32)).unwrap_or(0.0);
        x.area += y.area;
        (0..3).for_each(|k| x.n[k] += y.n[k]);
        x.per += y.per - 2.0 * shared;
        x.faces.extend(y.faces);
        for (j, s) in y.nb {
            if j as usize != a {
                *x.nb.entry(j).or_insert(0.0) += s;
                if let Some(o) = cs[j as usize].as_mut() {
                    o.nb.remove(&(b as u32));
                    *o.nb.entry(a as u32).or_insert(0.0) = x.nb[&j];
                }
            }
        }
        stamp[a] += 1;
        let mut near: Vec<(u32, f64)> = x.nb.iter().map(|(&j, &s)| (j, s)).collect();
        near.sort_unstable_by_key(|n| n.0);
        for (j, s) in near {
            if let Some(o) = &cs[j as usize] {
                if let Some(k) = cost(&x, o, s) {
                    heap.push(Item { key: -k, a: a as u32, b: j, sa: stamp[a], sb: stamp[j as usize] });
                }
            }
        }
        cs[a] = Some(x);
    }
    cs.into_iter().flatten().map(|c| c.faces).collect()
}

/// 拆 UV。重複的面和翻過來的面會先整理好再拆，結果再對回原本的面。
pub fn unwrap(points: &[V3], counts: &[i32], ids: &[i32], o: &Options) -> Option<Output> {
    if counts.iter().any(|&c| c < 3) || counts.iter().map(|&c| c as usize).sum::<usize>() != ids.len() {
        return None;
    }
    let mut faces: Vec<Vec<usize>> = Vec::new(); // 每個面的面角（可能倒過來）
    let mut first: HashMap<Vec<i32>, usize> = HashMap::default();
    let mut source = Vec::new(); // 原本的面 -> faces 裡第幾個
    let mut k = 0;
    for &c in counts {
        let corners: Vec<usize> = (k..k + c as usize).collect();
        k += c as usize;
        let mut key: Vec<i32> = corners.iter().map(|&c| ids[c]).collect();
        key.sort_unstable();
        let n = faces.len();
        let at = *first.entry(key).or_insert(n);
        if at == n {
            faces.push(corners);
        }
        source.push(at);
    }
    let (real, ids) = (ids, &weld(points, &faces, ids, &[])[..]);
    let turned = orient(&mut faces, ids);
    let c2: Vec<i32> = faces.iter().map(|f| f.len() as i32).collect();
    let i2: Vec<i32> = faces.iter().flatten().map(|&c| ids[c]).collect();
    let mut r = unwrap_clean(points, &c2, &i2, o)?;
    face_up(points, &faces, ids, &turned, &mut r);
    let mut uv = vec![[0.0; 2]; ids.len()];
    let mut offsets = vec![0];
    for f in &faces {
        offsets.push(offsets.last().unwrap() + f.len());
    }
    let mut k = 0;
    for (&c, &s) in counts.iter().zip(&source) {
        for i in k..k + c as usize {
            // 同一個頂點在那個面裡的位置
            let j = (0..faces[s].len()).find(|&j| faces[s][j] == i).or_else(|| (0..faces[s].len()).find(|&j| real[faces[s][j]] == real[i]))?;
            uv[i] = r.uv[offsets[s] + j];
        }
        k += c as usize;
    }
    Some(Output { uv, chart: source.iter().map(|&s| r.chart[s]).collect(), part: source.iter().map(|&s| r.part[s]).collect(), charts: r.charts, mean: r.mean })
}

/// 看起來接在一起、其實點沒有合併的地方（兩條開口邊位置一樣、方向相反），當成接在一起。
/// 回傳每個面角新的點編號。owner 是每個面屬於哪個物件，不同物件不合；空的就是同一個。
pub(crate) fn weld(points: &[V3], faces: &[Vec<usize>], ids: &[i32], owner: &[i32]) -> Vec<i32> {
    let mut edge: HashMap<(i32, i32), (usize, usize, usize)> = HashMap::default();
    for (f, l) in faces.iter().enumerate() {
        for i in 0..l.len() {
            let (a, b) = (ids[l[i]], ids[l[(i + 1) % l.len()]]);
            edge.entry((a.min(b), a.max(b))).and_modify(|e| e.2 += 1).or_insert((f, i, 1));
        }
    }
    let used = || ids.iter().filter_map(|&i| points.get(i as usize));
    let size = (0..3).map(|k| used().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max) - used().map(|p| p[k]).fold(f64::INFINITY, f64::min)).fold(0.0, f64::max);
    if edge.values().all(|e| e.2 > 1) || ids.iter().any(|&i| i < 0 || i as usize >= points.len()) || !(size > 0.0) {
        return ids.to_vec();
    }
    let spot = |v: i32| points[v as usize].map(|x| (x / size * 1e6).round() as i64);
    type Spot = [i64; 3];
    let mut open: BTreeMap<(Spot, Spot), Vec<(i32, i32, usize)>> = BTreeMap::new();
    for &(f, i, _) in edge.values().filter(|e| e.2 == 1) {
        let l = &faces[f];
        let (a, b) = (ids[l[i]], ids[l[(i + 1) % l.len()]]);
        if spot(a) != spot(b) {
            open.entry((spot(a), spot(b))).or_default().push((a, b, f));
        }
    }
    let normal = |f: usize| {
        let p: Vec<V3> = faces[f].iter().map(|&c| points[ids[c] as usize]).collect();
        let n = (1..p.len() - 1).map(|i| cross(sub(p[i], p[0]), sub(p[i + 1], p[0]))).fold([0.0; 3], |s, n| [s[0] + n[0], s[1] + n[1], s[2] + n[2]]);
        let l = len(n).max(1e-300);
        n.map(|x| x / l)
    };
    let mut up: HashMap<i32, i32> = HashMap::default();
    fn top(up: &HashMap<i32, i32>, mut v: i32) -> i32 {
        while let Some(&u) = up.get(&v) {
            v = u;
        }
        v
    }
    for ((a, b), l) in &open {
        // 剛好一對才算；正反兩面疊在一起的葉子、紙片不算
        if let ([(p, q, f)], Some([(r, s, g)])) = (&l[..], open.get(&(*b, *a)).map(|l| &l[..])) {
            if a < b && owner.get(*f) == owner.get(*g) && dot(normal(*f), normal(*g)) > -0.9 {
                for (x, y) in [(*p, *s), (*q, *r)] {
                    let (x, y) = (top(&up, x), top(&up, y));
                    if x != y {
                        up.insert(x.max(y), x.min(y));
                    }
                }
            }
        }
    }
    let new: Vec<i32> = ids.iter().map(|&i| top(&up, i)).collect();
    // 同一個面的兩個點被合在一起，就維持原本的樣子
    let mut bad: HashSet<i32> = HashSet::default();
    for l in faces {
        for i in 0..l.len() {
            for j in 0..i {
                if new[l[i]] == new[l[j]] && ids[l[i]] != ids[l[j]] {
                    bad.insert(new[l[i]]);
                }
            }
        }
    }
    new.iter().zip(ids).map(|(&n, &i)| if bad.contains(&n) { i } else { n }).collect()
}

/// 模型裡有些面的法線是反的。整片大多是反的時候，把這一片 UV 左右翻過來，
/// 照原本的法線看才是正的，貼圖上的字不會左右相反。
fn face_up(points: &[V3], faces: &[Vec<usize>], ids: &[i32], turned: &[bool], r: &mut Output) {
    if !turned.contains(&true) {
        return;
    }
    let mut side = vec![0.0; r.charts];
    let mut span = vec![(f64::INFINITY, f64::NEG_INFINITY); r.charts];
    let mut k = 0;
    for ((f, &t), &c) in faces.iter().zip(turned).zip(&r.chart) {
        let c = c as usize;
        let p = |i: usize| points[ids[f[i]] as usize];
        let area: f64 = (1..f.len() - 1).map(|i| len(cross(sub(p(i), p(0)), sub(p(i + 1), p(0))))).sum();
        side[c] += if t { -area } else { area };
        for u in &r.uv[k..k + f.len()] {
            span[c] = (span[c].0.min(u[0]), span[c].1.max(u[0]));
        }
        k += f.len();
    }
    let mut k = 0;
    for (f, &c) in faces.iter().zip(&r.chart) {
        let c = c as usize;
        if side[c] < 0.0 {
            r.uv[k..k + f.len()].iter_mut().for_each(|u| u[0] = span[c].0 + span[c].1 - u[0]);
        }
        k += f.len();
    }
}

/// 法線翻過來的面先倒回來，和鄰居一致，不然會被當成沒接在一起。回傳哪些面倒過。
fn orient(faces: &mut [Vec<usize>], ids: &[i32]) -> Vec<bool> {
    let mut edge: HashMap<(i32, i32), Vec<(usize, bool)>> = HashMap::default();
    for (f, l) in faces.iter().enumerate() {
        for i in 0..l.len() {
            let (a, b) = (ids[l[i]], ids[l[(i + 1) % l.len()]]);
            if a != b {
                edge.entry((a.min(b), a.max(b))).or_default().push((f, a < b));
            }
        }
    }
    let mut near: Vec<Vec<(usize, bool)>> = vec![Vec::new(); faces.len()];
    for l in edge.values() {
        if let [(f, x), (g, y)] = l[..] {
            near[f].push((g, x == y));
            near[g].push((f, x == y));
        }
    }
    let mut turned = vec![false; faces.len()];
    let mut flip: Vec<Option<bool>> = vec![None; faces.len()];
    for s in 0..faces.len() {
        if flip[s].is_some() {
            continue;
        }
        flip[s] = Some(false);
        let mut part = vec![s];
        let mut k = 0;
        while k < part.len() {
            let f = part[k];
            for &(g, turn) in &near[f] {
                if flip[g].is_none() {
                    flip[g] = Some(flip[f].unwrap() != turn);
                    part.push(g);
                }
            }
            k += 1;
        }
        // 少數服從多數
        let most = part.iter().filter(|&&f| flip[f] == Some(true)).count() * 2 > part.len();
        for &f in &part {
            if flip[f] == Some(!most) {
                faces[f].reverse();
                turned[f] = true;
            }
        }
    }
    turned
}

fn unwrap_clean(points: &[V3], counts: &[i32], ids: &[i32], o: &Options) -> Option<Output> {
    let mut m = Mesh::new(points, counts, ids)?;
    let zero = {
        let used = ids.iter().map(|&i| points[i as usize][0]);
        let lo = used.fold(f64::INFINITY, f64::min);
        let size = (0..3)
            .map(|k| {
                let v = ids.iter().map(|&i| points[i as usize][k]);
                v.clone().fold(f64::NEG_INFINITY, f64::max) - v.fold(f64::INFINITY, f64::min)
            })
            .fold(0.0, f64::max);
        -lo / size
    };
    let mirror = if o.symmetric { mirror_of(&m, zero).map(std::sync::Arc::new) } else { None };
    // 不同部位（板件）之間當成沒有相連，後面自然會分開拆
    let (part, zone) = grouping(&mut m, mirror.as_deref(), o);
    let twin = m.twin.clone();
    for c in 0..m.v.len() {
        let t = m.twin[c];
        if t != NONE && part[m.face[c] as usize] != part[m.face[t as usize] as usize] {
            m.twin[c] = NONE;
            m.twin[t as usize] = NONE;
        }
    }
    let m = m;
    // 分組不一定左右完全一樣，重新確認哪些面還對得上
    let mirror = if mirror.is_some() { mirror_of(&m, zero) } else { None };
    let jobs = Job::split(&m, mirror.as_ref());
    // 決定在哪裡切的時間不算，都留給攤平
    let end = Instant::now() + Duration::from_secs_f64(o.seconds.clamp(0.1, 3600.0));
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    // 先每一塊都試著整塊攤開，不滿意的才分成小塊慢慢接
    let t0 = Instant::now();
    // 好幾塊很大的一起試，加起來也不能用掉太多時間，不然後面分片會來不及
    let early = t0 + end.saturating_duration_since(t0).mul_f64(knob("WHOLE", 0.35));
    let first = share(jobs.len(), threads, |i| {
        let now = Instant::now();
        jobs[i].whole(o, (now + end.saturating_duration_since(now).mul_f64(0.4)).min(early))
    });
    let size = |i: usize| (jobs[i].faces.len() as f64).powf(1.2);
    let todo: Vec<usize> = (0..jobs.len()).filter(|&i| !first[i].as_ref().is_some_and(|w| jobs[i].fine(w))).collect();
    let left = std::sync::Mutex::new(todo.iter().map(|&i| size(i)).sum::<f64>());
    let second = share(todo.len(), threads, |k| {
        let i = todo[k];
        // 剩下的時間照大小分，大的先算也不會讓後面的沒時間
        let mut left = left.lock().unwrap();
        let now = Instant::now();
        // 大多用不完，所以先多給一倍；真的用完了，後面的小塊本來就很快
        let part = (2.0 * size(i) * threads as f64 / left.max(1e-9)).min(1.0);
        *left -= size(i);
        drop(left);
        jobs[i].pieces(o, now + end.saturating_duration_since(now).mul_f64(part))
    });
    let mut tries: Vec<Vec<Work>> = first.into_iter().map(|w| w.into_iter().collect()).collect();
    for (&i, w) in todo.iter().zip(second) {
        tries[i].extend(w);
    }
    let tries: Vec<std::sync::Mutex<Vec<Work>>> = tries.into_iter().map(std::sync::Mutex::new).collect();
    let done = share(jobs.len(), threads, |i| jobs[i].best(o, end, std::mem::take(&mut *tries[i].lock().unwrap())).and_then(refine));
    let mut uv = vec![[0.0; 2]; m.v.len()];
    let mut chart = vec![0; m.area.len()];
    let mut count = 0;
    for (j, w) in jobs.iter().zip(done) {
        let w = w?;
        let corners: Vec<usize> = j.faces.iter().flat_map(|&f| m.corners(f)).collect();
        for flip in [false, true] {
            if flip && !j.twice {
                break;
            }
            let s = mirror.as_ref();
            for c in w.charts.iter().flatten() {
                for &f in &c.faces {
                    let f = j.faces[f as usize] as usize;
                    chart[if flip { s?.face[f] as usize } else { f }] = count;
                }
                for c in c.faces.iter().flat_map(|&f| j.m.corners(f)) {
                    let (u, d) = (w.uv[c], corners[c]);
                    let (u, d) = if flip { ([-u[0], u[1]], s?.corner[d] as usize) } else { (u, d) };
                    uv[d] = u;
                }
                count += 1;
            }
        }
    }
    // 倒角、薄邊、零星的小面貼回旁邊的大片
    let mut part = part;
    let m = Mesh { twin, ..m };
    if knob("ATT", 1.0) > 0.0 {
        let until = Instant::now() + Duration::from_secs_f64(0.15 * o.seconds.clamp(0.1, 60.0));
        (chart, count) = crate::attach::Attach::new(&m, &zone, &mut uv, &chart, until).run(&mut part);
        if knob("SAME", 1.0) > 0.0 && same_side(&m, o, &zone, &mut uv, &mut chart, &mut part, until) {
            (chart, count) = crate::attach::Attach::new(&m, &zone, &mut uv, &chart, until).run(&mut part);
        }
    }
    let mut boxes = vec![(Vec::new(), [f64::INFINITY; 2], [f64::NEG_INFINITY; 2]); count as usize];
    for (f, &c) in chart.iter().enumerate() {
        let (own, lo, hi) = &mut boxes[c as usize];
        for c in m.corners(f as u32) {
            own.push(c);
            (0..2).for_each(|k| { lo[k] = lo[k].min(uv[c][k]); hi[k] = hi[k].max(uv[c][k]); });
        }
    }
    boxes.iter_mut().for_each(|b| b.2 = [b.2[0] - b.1[0], b.2[1] - b.1[1]]);
    let mean = crate::attach::mean(&m, &uv, 0..m.area.len() as u32);
    pack(&mut uv, &boxes);
    Some(Output { uv, chart, part: part.iter().map(|&p| p as i32).collect(), charts: boxes.len(), mean })
}

/// 生物的區號從這裡開始。
const BODY: u32 = 1 << 31;

/// 朝同一個方向的相鄰兩片（一格一格的巧克力、門板上的浮雕），中間只隔著淺淺的溝或階梯，
/// 攤成一片幾乎不會扭的話就接起來。有接任何東西就回傳 true。
fn same_side(m: &Mesh, o: &Options, zone: &[u32], uv: &mut [V2], chart: &mut [i32], part: &mut [u32], until: Instant) -> bool {
    let mut w = Work::new(m, o, until);
    w.loose = true;
    let count = chart.iter().copied().max().map_or(0, |n| n + 1) as usize;
    let mut lists = vec![Vec::new(); count];
    chart.iter().enumerate().for_each(|(f, &c)| lists[c as usize].push(f as u32));
    w.uv.copy_from_slice(uv);
    for c in 0..m.v.len() {
        let t = m.twin[c];
        w.sewn[c] = t != NONE && chart[m.face[c] as usize] == chart[m.face[t as usize] as usize] && {
            let near = |a: V2, b: V2| (a[0] - b[0]).abs() + (a[1] - b[1]).abs() < 1e-9;
            near(uv[c], uv[m.next[t as usize] as usize]) && near(uv[m.next[c] as usize], uv[t as usize])
        };
    }
    // 每一片大致朝哪裡；繞一圈的沒有方向
    let mut side: Vec<V3> = Vec::new();
    for (i, l) in lists.into_iter().enumerate() {
        let mut n = [0.0; 3];
        let mut area = 0.0;
        for &f in &l {
            w.chart_of[f as usize] = i as u32;
            (0..3).for_each(|k| n[k] += m.normal[f as usize][k] * m.area[f as usize]);
            area += m.area[f as usize];
        }
        side.push(n.map(|x| x / area.max(1e-300)));
        let mean = crate::attach::mean(m, uv, l.iter().copied());
        w.charts.push(Some(Chart { faces: l, q: Quality { mean, flat: mean, bad: 0.0 }, area }));
    }
    let alike = |a: V3, b: V3| {
        let (x, y) = (len(a), len(b));
        x > knob("SSF", 0.75) && y > knob("SSF", 0.75) && dot(a, b) > knob("SSD", 0.9) * x * y
    };
    let mut any = false;
    let mut tried: HashSet<(u32, u32, usize, usize)> = HashSet::default();
    loop {
        let mut list: Vec<(f64, u32, u32)> = Vec::new();
        for a in w.alive() {
            let fa = w.charts[a as usize].as_ref().unwrap();
            let z = zone[fa.faces[0] as usize];
            if z == 0 || z >= BODY {
                continue;
            }
            for b in w.neighbors(a) {
                let fb = w.charts[b as usize].as_ref().unwrap();
                let size = fa.faces.len() + fb.faces.len();
                if a < b && zone[fa.faces[0] as usize] == zone[fb.faces[0] as usize] && size < 8000 && alike(side[a as usize], side[b as usize])
                    && !tried.contains(&(a, b, fa.faces.len(), fb.faces.len())) {
                    list.push((w.score(a, b), a, b));
                }
            }
        }
        list.sort_by(|x, y| y.0.total_cmp(&x.0).then((x.1, x.2).cmp(&(y.1, y.2))));
        let mut used: HashSet<u32> = HashSet::default();
        for (_, a, b) in list {
            if Instant::now() > until {
                break;
            }
            if used.contains(&a) || used.contains(&b) {
                continue;
            }
            let n = |w: &Work, x: u32| w.charts[x as usize].as_ref().unwrap().faces.len();
            tried.insert((a, b, n(&w, a), n(&w, b)));
            let (sa, sb) = (w.charts[a as usize].as_ref().unwrap().area, w.charts[b as usize].as_ref().unwrap().area);
            let home = if sa >= sb { a } else { b };
            let to = part[w.charts[home as usize].as_ref().unwrap().faces[0] as usize];
            if let Some(keep) = w.try_merge(a, b, false) {
                used.extend([a, b]);
                let (p, q) = (side[a as usize], side[b as usize]);
                side[keep as usize] = [0, 1, 2].map(|k| (p[k] * sa + q[k] * sb) / (sa + sb));
                w.charts[keep as usize].as_ref().unwrap().faces.iter().for_each(|&f| part[f as usize] = to);
                any = true;
            }
        }
        if used.is_empty() {
            break;
        }
    }
    if any {
        uv.copy_from_slice(&w.uv);
        let mut name: HashMap<u32, i32> = HashMap::default();
        for (f, c) in chart.iter_mut().enumerate() {
            let n = name.len() as i32;
            *c = *name.entry(w.chart_of[f]).or_insert(n);
        }
    }
    any
}

/// 把 0..n 分給幾條執行緒一起算，結果照原本的順序。
pub(crate) fn share<T: Send>(n: usize, threads: usize, run: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let at = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<(usize, T)> = std::thread::scope(|t| {
        let jobs: Vec<_> = (0..threads.min(n).max(1)).map(|_| t.spawn(|| {
            let mut own = Vec::new();
            loop {
                let i = at.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    return own;
                }
                own.push((i, run(i)));
            }
        })).collect();
        jobs.into_iter().flat_map(|j| j.join().unwrap()).collect()
    });
    out.sort_unstable_by_key(|x| x.0);
    out.into_iter().map(|x| x.1).collect()
}

/// 可以自己拆、不用管別人的一塊。
struct Job {
    /// 在整個模型裡是哪些面
    faces: Vec<u32>,
    m: Mesh,
    /// 跨在中線上的一塊，左右要一樣
    mirror: Option<std::sync::Arc<Mirror>>,
    /// 另一邊有一塊一模一樣的，照鏡子就好
    twice: bool,
}

impl Job {
    /// 大的排前面。
    fn split(m: &Mesh, mirror: Option<&Mirror>) -> Vec<Job> {
        let mut parts = components(m);
        parts.iter_mut().for_each(|p| p.sort_unstable());
        let mut home = vec![0; m.area.len()];
        parts.iter().enumerate().for_each(|(i, p)| p.iter().for_each(|&f| home[f as usize] = i));
        let mut out = Vec::new();
        let mut used = vec![false; parts.len()];
        for i in 0..parts.len() {
            if used[i] {
                continue;
            }
            used[i] = true;
            let (mut own, mut twice) = (None, false);
            if let Some(s) = mirror {
                let mates: HashSet<u32> = parts[i].iter().map(|&f| s.face[f as usize]).map(|g| if g == NONE { NONE } else { home[g as usize] as u32 }).collect();
                if mates.len() == 1 && !mates.contains(&NONE) {
                    let j = *mates.iter().next().unwrap() as usize;
                    twice = j != i && !used[j] && parts[j].len() == parts[i].len();
                    if twice {
                        used[j] = true;
                    }
                }
                if !twice {
                    own = s.part(m, &parts[i]).map(std::sync::Arc::new);
                }
            }
            out.push(Job { m: m.part(&parts[i]), faces: parts[i].clone(), mirror: own, twice });
        }
        out.sort_by_key(|j| std::cmp::Reverse(j.faces.len()));
        out
    }

    fn all(&self) -> Vec<u32> {
        (0..self.faces.len() as u32).collect()
    }

    fn whole<'a>(&'a self, o: &'a Options, end: Instant) -> Option<Work<'a>> {
        // 有很多直角硬邊的（罐子、箱子）本來就該分片，整個攤開只會拉彎
        let m = &self.m;
        let hard: f64 = (0..m.v.len()).filter(|&c| m.twin[c] != NONE && m.sharp[c] > 0.9).map(|c| 0.5 * m.elen[c]).sum();
        if self.faces.len() < 2 || o.kind == Kind::Whole && hard >= m.area.iter().sum::<f64>().sqrt() {
            return None;
        }
        let mut w = Work::new(m, o, end);
        w.mirror = self.mirror.clone();
        w.open_up(&self.all()).then_some(w)
    }

    /// 整塊攤開就很好，不用再試別的。
    fn fine(&self, w: &Work) -> bool {
        if w.alive().len() == 1 && (self.m.disc.iter().all(|&d| d) || self.m.half.iter().all(|&d| d)) {
            return true;
        }
        let one = self.faces.len() > 5000 && w.alive().len() == 1 && w.empty(w.alive()[0]) < self.m.area.iter().sum::<f64>();
        w.rate(&self.all()).is_some_and(|r| one || r < knob("FINE", 0.25))
    }

    fn pieces<'a>(&'a self, o: &'a Options, end: Instant) -> Vec<Work<'a>> {
        // 面多的先照學來的切線分；分成兩三片就夠好了，不用再從小塊慢慢接
        let n = self.faces.len();
        let mut out = Vec::new();
        // 網子從小塊慢慢接會接到天荒地老，照正面、背面、側壁分就好
        let net = n >= NET_FACES && crate::parts::lattice(&self.m, &self.all());
        if n > 6000 || net || two_sides(&self.m, &self.all()).is_some() {
            // 還可能要換另一種切法，先留時間給它
            let now = Instant::now();
            let part = if n > 20000 || net { end } else { now + end.saturating_duration_since(now).mul_f64(0.7) };
            out.push(learned(&self.m, o, &self.mirror, part));
            if n > 20000 || net || out[0].alive().len() < knob("LFEW", 6.0) as usize {
                return out;
            }
        }
        let sizes: &[f64] = if n > 6000 { &[0.12] } else { &[0.12, 0.22, 0.07] };
        let more = out.is_empty();
        out.extend(std::thread::scope(|t| {
            let mut jobs: Vec<_> = sizes.iter().map(|&k| t.spawn(move || pieced(&self.m, o, &self.mirror, k, end))).collect();
            if more {
                jobs.push(t.spawn(move || learned(&self.m, o, &self.mirror, end)));
            }
            jobs.into_iter().filter_map(|j| j.join().ok()).collect::<Vec<_>>()
        }));
        out
    }

    fn best<'a>(&'a self, o: &'a Options, end: Instant, mut tries: Vec<Work<'a>>) -> Option<Work<'a>> {
        let all = self.all();
        if !tries.iter().any(|w| w.rate(&all).is_some()) {
            tries.extend(self.pieces(o, end));
        }
        tries.into_iter().filter_map(|w| w.rate(&all).map(|r| (r, w))).min_by(|a, b| a.0.total_cmp(&b.0)).map(|x| x.1)
    }
}

/// 每個面的身體部位，和每個相連的部分：(面, 內部邊, 線索)。
#[allow(clippy::type_complexity)]
fn clues(m: &Mesh, mirror: Option<&Mirror>, quick: bool) -> (Vec<u32>, Vec<(Vec<u32>, Vec<u32>, Vec<[f32; crate::seams::N]>)>) {
    let groups = components(m);
    let limbs = crate::parts::label(m, &groups, mirror);
    let all = groups.into_iter().map(|g| {
        let count = g.iter().map(|&f| limbs[f as usize]).collect::<HashSet<u32>>().len();
        let prop = crate::panels::is_prop(m, &g, count);
        let (e, x) = crate::seams::features(m, &g, &limbs, prop, quick && prop);
        (g, e, x)
    }).collect();
    (limbs, all)
}

#[cfg(feature = "study")]
#[allow(clippy::type_complexity)]
pub fn study(points: &[V3], counts: &[i32], ids: &[i32]) -> Option<(Vec<[i32; 2]>, Vec<[f32; crate::seams::N]>, Vec<f64>)> {
    let m = Mesh::new(points, counts, ids)?;
    let (mut e, mut x) = (Vec::new(), Vec::new());
    for (_, c, f) in clues(&m, None, false).1 {
        e.extend(c.iter().map(|&c| [m.v[c as usize] as i32, m.v[m.next[c as usize] as usize] as i32]));
        x.extend(f);
    }
    let z = crate::seams::scores(&x);
    Some((e, x, z))
}

/// 每個面屬於哪一組，順便算好在每條邊下刀的代價。
/// 生物依身體部位，再加上美術師多半會切的地方；道具全看美術師多半會切哪裡。
fn grouping(m: &mut Mesh, mirror: Option<&Mirror>, o: &Options) -> (Vec<u32>, Vec<u32>) {
    let kind = o.kind;
    let mut out = vec![0; m.area.len()];
    // 拆完之後，同一區的細條可以貼回大片；0 是整片都安排好了，不要再動
    let mut zone = vec![0; m.area.len()];
    let mut next = 0;
    let (limbs, all) = clues(m, mirror, true);
    for (_, edges, x) in &all {
        for (&c, z) in edges.iter().zip(crate::seams::scores(x)) {
            for c in [c, m.twin[c as usize]] {
                let c = c as usize;
                m.like[c] = z;
            }
        }
        // 沒算的邊：照同一個面其他的邊平均
        let rest = &edges[x.len()..];
        let skip: HashSet<u32> = rest.iter().flat_map(|&c| [c, m.twin[c as usize]]).collect();
        let fill: Vec<f64> = rest.iter().map(|&c| {
            let near = [c, m.twin[c as usize]].into_iter().flat_map(|c| m.corners(m.face[c as usize])).filter(|&k| m.twin[k] != NONE && !skip.contains(&(k as u32))).map(|k| m.like[k]);
            let (n, sum) = near.fold((0.0, 0.0), |a, z| (a.0 + 1.0, a.1 + z));
            if n > 0.0 { sum / n } else { -3.0 }
        }).collect();
        rest.iter().zip(fill).for_each(|(&c, z)| [c, m.twin[c as usize]].iter().for_each(|&c| m.like[c as usize] = z));
    }
    // 左右對稱的模型，兩邊的判斷要一樣
    if let Some(s) = mirror {
        let other = |c: usize| s.corner[m.next[c] as usize];
        let even: Vec<(usize, f64)> = (0..m.v.len()).filter(|&c| m.twin[c] != NONE && other(c) != NONE && m.twin[other(c) as usize] != NONE)
            .map(|c| (c, 0.5 * (m.like[c] + m.like[other(c) as usize]))).collect();
        even.into_iter().for_each(|(c, z)| m.like[c] = z);
    }
    for (_, edges, _) in &all {
        for &c in edges {
            let z = m.like[c as usize].min(m.like[m.twin[c as usize] as usize]);
            let far = (1.0 + (-z).exp()).ln(); // 越不像切線越大
            for c in [c, m.twin[c as usize]] {
                let c = c as usize;
                m.like[c] = z;
                m.cost[c] = m.elen[c] * (knob("C0", 0.15) + knob("C1", 0.33) * far);
                m.seen[c] = m.elen[c] * (knob("S0", 0.1) + knob("S1", 0.4) * far);
            }
        }
    }
    let raw = if matches!(kind, Kind::Auto | Kind::Creature) && knob("LIMB", 1.0) > 0.0 { limbs } else { vec![0; m.area.len()] };
    let groups: Vec<Vec<u32>> = all.iter().map(|q| q.0.clone()).collect();
    let (dressed, roles) = crate::parts::dress(m, &groups, &raw, mirror);
    let balls: Vec<Ball> = if kind == Kind::Whole { Vec::new() } else { groups.iter().filter_map(|g| ball(m, g)).collect() };
    for (g, edges, _) in all {
        // 球：前後各半顆，不要從極點切成一瓣一瓣
        if let Some(b) = balls.iter().find(|b| b.first == g[0]) {
            next += 2;
            let eye = b.eye || balls.iter().any(|o| {
                let d = [0, 1, 2].map(|k| (o.mid[k] - b.mid[k]).abs() / b.size);
                (o.size / b.size - 1.0).abs() < 0.03 && d[0] > 1.2 && d[1] < 0.1 && d[2] < 0.1
            });
            for (&f, &back) in g.iter().zip(&b.back) {
                out[f as usize] = next - back as u32;
                // 眼睛的正面要畫虹膜，整個圓攤成一片，寧可邊緣拉一點也不要從旁邊切進去
                m.disc[f as usize] = eye && !back;
                m.half[f as usize] = b.rough && !m.disc[f as usize];
                for c in m.corners(f) {
                    m.cost[c] = m.elen[c];
                    m.seen[c] = m.elen[c];
                }
            }
            continue;
        }
        if let Some(ends) = if kind == Kind::Whole { None } else { pill(m, &g) } {
            next += 3;
            g.iter().for_each(|&f| out[f as usize] = next);
            for (i, l) in ends.iter().enumerate() {
                l.iter().for_each(|&f| out[f as usize] = next - 1 - i as u32);
            }
            for &f in &g {
                for c in m.corners(f) {
                    m.cost[c] = m.elen[c];
                    m.seen[c] = m.elen[c];
                }
            }
            continue;
        }
        if kind != Kind::Whole && crate::parts::strand(m, &g) {
            // 細長條整條一片，接縫藏在背面和底下
            next += 1;
            for &f in &g {
                out[f as usize] = next;
                m.slim[f as usize] = true;
                let n = m.normal[f as usize];
                for c in m.corners(f) {
                    let k = 0.2 + (1.0 + dot(n, [0.0, 0.35, 0.94])).powi(2);
                    m.cost[c] = m.elen[c] * k;
                    m.seen[c] = m.elen[c] * k;
                }
            }
            level(m, &g);
            continue;
        }
        let count = g.iter().map(|&f| raw[f as usize]).collect::<HashSet<u32>>().len();
        let body = kind == Kind::Creature || kind == Kind::Auto && count > 1 && !crate::panels::is_prop(m, &g, count);
        let limbs = if body { &dressed } else { &raw };
        let mut areas: HashMap<u32, u32> = HashMap::default();
        let first = g[0] + 1;
        for &f in &g {
            let n = areas.len() as u32;
            zone[f as usize] = first + if body { BODY + *areas.entry(limbs[f as usize]).or_insert(n) } else { 0 };
        }
        let whole = |f: u32| body && roles[f as usize] != crate::parts::Role::Other;
        if body {
            hide(m, &g, limbs, &roles);
            g.iter().for_each(|&f| m.keep[f as usize] = matches!(roles[f as usize], crate::parts::Role::Hand | crate::parts::Role::Foot));
        }
        // 身體部位之間一定分開
        let score: Vec<f64> = edges.iter().map(|&c| {
            let (f, h) = (m.face[c as usize], m.face[m.twin[c as usize] as usize]);
            if body && limbs[f as usize] != limbs[h as usize] {
                m.like[c as usize] + knob("LB", 1e6)
            } else if whole(f) && whole(h) {
                -20.0 // 整條手腳、手背、腳底：能攤成一片就不切
            } else {
                m.like[c as usize]
            }
        }).collect();
        let limit = match kind {
            Kind::Whole => f64::INFINITY,
            // 滑桿往「少切」拉，就要更像切線才切；生物已經依部位分開，其他地方少切一點
            _ => (if body { knob("BC", 0.3) } else { knob("BP", -0.5) }) + knob("SL", 1.0) * ((o.stretch - 1.0) / 0.12).clamp(0.1, 10.0).ln(),
        };
        let home = crate::seams::regions(m, &g, &edges, &score, limit, knob("LAM", 0.03), !body || knob("BB", 0.0) > 0.0);
        let mut names: HashMap<u32, u32> = HashMap::default();
        for (&f, h) in g.iter().zip(home) {
            out[f as usize] = *names.entry(h).or_insert_with(|| { next += 1; next });
        }
        if kind != Kind::Whole {
            crumbs(m, &g, &mut out, |a, b| !body || limbs[a as usize] == limbs[b as usize]);
        }
        if kind == Kind::Auto || kind == Kind::Prop {
            let plain = !body || g.iter().all(|&f| roles[f as usize] == crate::parts::Role::Other);
            if plain {
                rejoin(m, &g, &mut out, body);
                bellows(m, &g, &mut out);
                if !body {
                    fans(m, &g, &mut out);
                    rings(m, &g, &mut out, &mut next);
                    halves(m, &g, &mut out, &mut next).into_iter().for_each(|f| m.half[f as usize] = true);
                }
                ribbons(m, &g, &mut out);
            }
        }
    }
    (out, zone)
}

/// 圓滑的表面上零星幾個面被單獨切下來（常在圓頂的極點）：接回旁邊共用最長邊的那一片。
/// 隔著硬邊的小面本來就該分開，不動。
fn crumbs(m: &Mesh, faces: &[u32], out: &mut [u32], same: impl Fn(u32, u32) -> bool) {
    let total: f64 = faces.iter().map(|&f| m.area[f as usize]).sum();
    loop {
        let mut of: BTreeMap<u32, (f64, Vec<u32>)> = BTreeMap::new();
        for &f in faces {
            let e = of.entry(out[f as usize]).or_default();
            e.0 += m.area[f as usize];
            e.1.push(f);
        }
        let mut any = false;
        for (a, (_, fs)) in of.iter().filter(|x| x.1 .0 < knob("CRA", 0.003) * total) {
            let mut near: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
            for (f, c) in fs.iter().flat_map(|&f| m.corners(f).map(move |c| (f, c))) {
                let t = m.twin[c];
                if t != NONE && out[m.face[t as usize] as usize] != *a && same(f, m.face[t as usize]) {
                    let e = near.entry(out[m.face[t as usize] as usize]).or_default();
                    e.0 += m.elen[c];
                    e.1 += m.elen[c] * m.sharp[c];
                }
            }
            let to = near.into_iter().filter(|x| x.1 .1 < knob("CRS", 0.35) * x.1 .0).max_by(|x, y| x.1 .0.total_cmp(&y.1 .0).then(y.0.cmp(&x.0)));
            if let Some((b, _)) = to {
                fs.iter().for_each(|&f| out[f as usize] = b);
                any = true;
            }
        }
        if !any {
            return;
        }
    }
}

/// 圓頂的極點：一圈三角形圍著一個點，不要被切成兩半；整圈給外面圍著它最多的那一片。
fn fans(m: &Mesh, faces: &[u32], out: &mut [u32]) {
    let mut around: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    faces.iter().for_each(|&f| if m.corners(f).len() == 3 { m.corners(f).for_each(|c| around.entry(m.v[c]).or_default().push(c as u32)) });
    for l in around.values().filter(|l| l.len() >= 8) {
        let names: HashSet<u32> = l.iter().map(|&c| out[m.face[c as usize] as usize]).collect();
        // 整圈都是平滑的才算
        if names.len() < 2 || l.iter().any(|&c| m.twin[c as usize] == NONE || m.sharp[c as usize] > 0.35) {
            continue;
        }
        let own: HashSet<u32> = l.iter().map(|&c| m.face[c as usize]).collect();
        let mut near: BTreeMap<u32, f64> = BTreeMap::new();
        for &c in l {
            let far = m.next[c as usize] as usize;
            let t = m.twin[far];
            if t != NONE && !own.contains(&m.face[t as usize]) && m.sharp[far] < 0.5 {
                *near.entry(out[m.face[t as usize] as usize]).or_default() += m.elen[far];
            }
        }
        let all: f64 = l.iter().map(|&c| m.elen[m.next[c as usize] as usize]).sum();
        // 外圈大多是硬邊的（平的圓蓋），整圈自己一片
        let to = near.into_iter().max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0))).filter(|x| x.1 > 0.5 * all).map(|x| x.0)
            .unwrap_or_else(|| *names.iter().min().unwrap());
        own.into_iter().for_each(|f| out[f as usize] = to);
    }
}

/// 花瓶、燈泡這種繞著一根軸、肚子鼓起來的：只剪一刀攤不平，會變成心形。從兩側各剪一刀，前後各一片。
fn halves(m: &Mesh, faces: &[u32], out: &mut [u32], next: &mut u32) -> Vec<u32> {
    let mut whole = Vec::new();
    let mut of: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    faces.iter().for_each(|&f| of.entry(out[f as usize]).or_default().push(f));
    for (_, l) in of {
        if l.len() < 24 {
            continue;
        }
        let area: f64 = l.iter().map(|&f| m.area[f as usize]).sum();
        let own: HashSet<u32> = l.iter().copied().collect();
        // 每個內部的點：周圍的角度加起來和一圈差多少，就是有多彎
        let mut turn: HashMap<u32, f64> = HashMap::default();
        let mut rim: HashSet<u32> = HashSet::default();
        for &f in &l {
            for c in m.corners(f) {
                let p = m.p[m.v[c] as usize];
                let (a, b) = (sub(m.p[m.v[m.next[c] as usize] as usize], p), sub(m.p[m.v[m.prev[c] as usize] as usize], p));
                *turn.entry(m.v[c]).or_default() += (dot(a, b) / (len(a) * len(b)).max(1e-300)).clamp(-1.0, 1.0).acos();
                if m.twin[c] == NONE || !own.contains(&m.face[m.twin[c] as usize]) {
                    rim.extend([m.v[c], m.v[m.next[c] as usize]]);
                }
            }
        }
        let bend: f64 = turn.iter().filter(|x| !rim.contains(x.0)).map(|x| (2.0 * std::f64::consts::PI - x.1).abs()).sum();
        if bend < knob("HAK", 3.0) {
            continue;
        }
        let Some(k) = crate::panels::turned(m, &l, area) else { continue };
        // 大半是直筒的（瓶子、罐子）：繞一圈剪一刀就是長方形，標籤才不會被切開
        if l.iter().filter(|&&f| m.normal[f as usize][k].abs() < 0.12).map(|&f| m.area[f as usize]).sum::<f64>() > knob("CYL", 0.3) * area {
            continue;
        }
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        l.iter().flat_map(|&f| m.corners(f)).for_each(|c| (0..3).for_each(|i| { let x = m.p[m.v[c] as usize][i]; lo[i] = lo[i].min(x); hi[i] = hi[i].max(x); }));
        let (u, v) = ((k + 1) % 3, (k + 2) % 3);
        let mid = [0.5 * (lo[u] + hi[u]), 0.5 * (lo[v] + hi[v])];
        let (a, b) = (hi[u] - lo[u], hi[v] - lo[v]);
        // 要繞滿一圈，而且不能太扁
        let around = l.iter().map(|&f| { let (n, w) = (m.normal[f as usize], m.area[f as usize]); [n[u] * w, n[v] * w, (n[u].hypot(n[v])) * w] }).fold([0.0; 3], |s, x| [s[0] + x[0], s[1] + x[1], s[2] + x[2]]);
        if a.min(b) < 0.9 * a.max(b) || around[0].hypot(around[1]) > 0.1 * around[2] || hi[k] - lo[k] < knob("HAH", 0.6) * a {
            continue;
        }
        // 一邊開口的碗、半顆球，整個壓平就好
        let ends = loops_around(m, &l, &own);
        if ends == 1 && bend < 7.0 || ends > 2 || ends == 0 {
            continue;
        }
        // 開口要在軸的兩頭；開口在側面的（脖子開口的頭）不是瓶子
        if rim.iter().any(|&i| { let x = m.p[i as usize][k]; (x - lo[k]).min(hi[k] - x) > 0.1 * (hi[k] - lo[k]) }) {
            continue;
        }
        let at = |p: V3| (p[v] - mid[1]).atan2(p[u] - mid[0]);
        let center: Vec<f64> = l.iter().map(|&f| {
            let r = m.corners(f);
            let n = r.len() as f64;
            at(r.map(|c| m.p[m.v[c] as usize]).fold([0.0; 3], |s, p| [0, 1, 2].map(|i| s[i] + p[i] / n)))
        }).collect();
        // 前面（+Z）要完整；軸是前後方向的就分上下
        let front: f64 = { let d = if k == 2 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] }; f64::atan2(d[v], d[u]) };
        let index: HashMap<u32, usize> = l.iter().enumerate().map(|(i, &f)| (f, i)).collect();
        let side = |t: f64| -> Vec<bool> { center.iter().map(|&x| (x - t).cos() < 1e-4).collect() };
        // 轉一點點，讓切線剛好沿著模型的直線
        let mut best: Option<(f64, Vec<bool>)> = None;
        for i in -12..=12 {
            let back = side(front + i as f64 * 2f64.to_radians());
            let cut: f64 = l.iter().flat_map(|&f| m.corners(f)).filter(|&c| m.twin[c] != NONE)
                .filter(|&c| { let (x, y) = (index.get(&m.face[c]), index.get(&m.face[m.twin[c] as usize])); matches!((x, y), (Some(&x), Some(&y)) if back[x] && !back[y]) }).map(|c| m.elen[c]).sum();
            let cost = cut * (1.0 + 0.01 * (i as f64).abs());
            if best.as_ref().map_or(true, |b| cost < b.0) {
                best = Some((cost, back));
            }
        }
        *next += 1;
        l.iter().zip(best.unwrap().1).filter(|x| x.1).for_each(|(&f, _)| out[f as usize] = *next);
        // 兩片都要完整，寧可邊緣拉一點，也不要從中間剪進去
        if knob("HAD", 1.0) > 0.0 {
            l.iter().for_each(|&f| whole.push(f));
        }
    }
    whole
}

/// 筒子上一圈一圈的溝（彈簧、握把、瓶蓋的紋路）：每一圈都切開會變成幾十個細環。
/// 繞著同一根軸、粗細差不多的細環連成一條，攤開就是一張長方形。
fn bellows(m: &Mesh, faces: &[u32], out: &mut [u32]) {
    struct Ring {
        axis: usize,
        mid: V2,
        /// 離軸最近、最遠
        near: f64,
        far: f64,
    }
    let mut of: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    faces.iter().for_each(|&f| of.entry(out[f as usize]).or_default().push(f));
    if of.len() < 4 {
        return;
    }
    let mut rings: BTreeMap<u32, Ring> = BTreeMap::new();
    for (&id, l) in &of {
        if l.len() < 8 {
            continue;
        }
        let own: HashSet<u32> = l.iter().copied().collect();
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        l.iter().flat_map(|&f| m.corners(f)).for_each(|c| (0..3).for_each(|i| { let x = m.p[m.v[c] as usize][i]; lo[i] = lo[i].min(x); hi[i] = hi[i].max(x); }));
        let size = [0, 1, 2].map(|k| hi[k] - lo[k]);
        for axis in 0..3 {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            if size[u].min(size[v]) < 0.96 * size[u].max(size[v]) || size[axis] > 0.9 * size[u] {
                continue;
            }
            let mid = [0.5 * (lo[u] + hi[u]), 0.5 * (lo[v] + hi[v])];
            let r = l.iter().flat_map(|&f| m.corners(f)).map(|c| { let p = m.p[m.v[c] as usize]; (p[u] - mid[0]).hypot(p[v] - mid[1]) }).fold((f64::INFINITY, 0.0f64), |a, r| (a.0.min(r), a.1.max(r)));
            if r.0 < 0.75 * r.1 || loops_around(m, l, &own) != 2 {
                continue;
            }
            rings.insert(id, Ring { axis, mid, near: r.0, far: r.1 });
            break;
        }
    }
    let mut up: BTreeMap<u32, u32> = rings.keys().map(|&k| (k, k)).collect();
    fn top(up: &BTreeMap<u32, u32>, mut k: u32) -> u32 {
        while up[&k] != k {
            k = up[&k];
        }
        k
    }
    // 整圈都貼在一起的才接
    let mut share: BTreeMap<(u32, u32), f64> = BTreeMap::new();
    for &f in faces {
        for c in m.corners(f).filter(|&c| m.twin[c] != NONE) {
            let (a, b) = (out[f as usize], out[m.face[m.twin[c] as usize] as usize]);
            if a < b && rings.contains_key(&a) && rings.contains_key(&b) {
                *share.entry((a, b)).or_default() += m.elen[c];
            }
        }
    }
    let pairs: Vec<(u32, u32)> = share.iter().filter(|x| {
        let (a, b) = (&rings[&x.0 .0], &rings[&x.0 .1]);
        let off = (a.mid[0] - b.mid[0]).hypot(a.mid[1] - b.mid[1]);
        a.axis == b.axis && off < 0.05 * a.far && *x.1 > 0.9 * 2.0 * std::f64::consts::PI * a.near.max(b.near)
    }).map(|x| *x.0).collect();
    // 接起來之後最粗和最細不能差太多，不然攤成一條會拉
    let mut count: BTreeMap<u32, usize> = rings.keys().map(|&k| (k, 1)).collect();
    for (a, b) in pairs {
        let (a, b) = (top(&up, a), top(&up, b));
        if a == b {
            continue;
        }
        let (near, far) = (rings[&a].near.min(rings[&b].near), rings[&a].far.max(rings[&b].far));
        if near < knob("BEL", 0.8) * far {
            continue;
        }
        up.insert(b, a);
        let n = count[&b];
        *count.get_mut(&a).unwrap() += n;
        let r = rings.get_mut(&a).unwrap();
        (r.near, r.far) = (near, far);
    }
    // 兩三圈的本來就好畫，不動
    for &f in faces {
        let id = out[f as usize];
        if up.contains_key(&id) {
            let to = top(&up, id);
            if count[&to] >= knob("BELN", 4.0) as usize {
                out[f as usize] = to;
            }
        }
    }
}

/// 瓶子、罐子的底和瓶身之間是圓角，沒有硬邊，看起來像一整片：底切成一個圓，瓶身攤成長方形，肩膀、瓶頸各一圈。
fn rings(m: &Mesh, faces: &[u32], out: &mut [u32], next: &mut u32) {
    let mut of: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    faces.iter().for_each(|&f| of.entry(out[f as usize]).or_default().push(f));
    for (_, l) in of {
        if l.len() < 40 {
            continue;
        }
        let area: f64 = l.iter().map(|&f| m.area[f as usize]).sum();
        let Some(k) = crate::panels::turned(m, &l, area) else { continue };
        let (u, v) = ((k + 1) % 3, (k + 2) % 3);
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        l.iter().flat_map(|&f| m.corners(f)).for_each(|c| (0..3).for_each(|i| { let x = m.p[m.v[c] as usize][i]; lo[i] = lo[i].min(x); hi[i] = hi[i].max(x); }));
        let (a, b) = (hi[u] - lo[u], hi[v] - lo[v]);
        let around = l.iter().map(|&f| { let (n, w) = (m.normal[f as usize], m.area[f as usize]); [n[u] * w, n[v] * w, (n[u].hypot(n[v])) * w] }).fold([0.0; 3], |s, x| [s[0] + x[0], s[1] + x[1], s[2] + x[2]]);
        if a.min(b) < 0.9 * a.max(b) || around[0].hypot(around[1]) > 0.1 * around[2] || hi[k] - lo[k] < 0.3 * a {
            continue;
        }
        let sum = |t: &dyn Fn(f64) -> bool| l.iter().filter(|&&f| t(m.normal[f as usize][k])).map(|&f| m.area[f as usize]).sum::<f64>();
        // 開了很多洞的塔樓、燈罩不是瓶子；面很多的（貼標籤的瓶子）洞邊很乾淨，照樣分
        let own: HashSet<u32> = l.iter().copied().collect();
        if l.len() < 1000 && loops_around(m, &l, &own) > 2 {
            continue;
        }
        let straight = sum(&|t| t.abs() < 0.12) > knob("CYL", 0.3) * area;
        // 底是平的才切；圓頂的尖端留在瓶身上
        let flat = [-1.0, 1.0].map(|s| { let cap = sum(&|t| s * t > 0.7); cap > 0.02 * area && (straight || sum(&|t| s * t > 0.97) > 0.4 * cap) });
        // 瓶子的肩膀也可能很平，要靠近兩頭的才是底或蓋
        let tall = hi[k] - lo[k];
        let class = |f: u32| -> i8 {
            let t = m.normal[f as usize][k];
            let x = m.p[m.v[m.off[f as usize]] as usize][k];
            if t > 0.7 && flat[1] && hi[k] - x < 0.25 * tall { 2 } else if t < -0.7 && flat[0] && x - lo[k] < 0.25 * tall { -2 } else if !straight || t.abs() < 0.25 { 0 } else if t > 0.0 { 1 } else { -1 }
        };
        let index: HashMap<u32, usize> = l.iter().enumerate().map(|(i, &f)| (f, i)).collect();
        let mut kind: Vec<i8> = l.iter().map(|&f| class(f)).collect();
        // 一圈三角形裡忽高忽低的，跟著旁邊多數的走，線才會直
        for _ in 0..4 {
            for (i, &f) in l.iter().enumerate() {
                let mut near: BTreeMap<i8, f64> = BTreeMap::new();
                let mut all = 0.0;
                for c in m.corners(f).filter(|&c| m.twin[c] != NONE) {
                    if let Some(&j) = index.get(&m.face[m.twin[c] as usize]) {
                        *near.entry(kind[j]).or_default() += m.elen[c];
                    }
                    all += m.elen[c];
                }
                if let Some((&k, _)) = near.iter().find(|x| *x.1 > 0.55 * all) {
                    kind[i] = k;
                }
            }
        }
        // 相連又同一種的是一圈
        let mut ring = vec![usize::MAX; l.len()];
        let mut list: Vec<(i8, f64)> = Vec::new();
        for i in 0..l.len() {
            if ring[i] != usize::MAX {
                continue;
            }
            let n = list.len();
            list.push((kind[i], 0.0));
            ring[i] = n;
            let mut walk = vec![i];
            while let Some(i) = walk.pop() {
                list[n].1 += m.area[l[i] as usize];
                for c in m.corners(l[i]).filter(|&c| m.twin[c] != NONE) {
                    if let Some(&j) = index.get(&m.face[m.twin[c] as usize]) {
                        if ring[j] == usize::MAX && kind[j] == kind[i] {
                            ring[j] = n;
                            walk.push(j);
                        }
                    }
                }
            }
        }
        // 窄的圓角併到旁邊，先選直筒的
        let thin = (0.2 * 2.0 * std::f64::consts::PI * 0.25 * a * b).min(0.3 * area);
        loop {
            let Some(s) = (0..list.len()).filter(|&i| list[i].1 > 0.0 && (list[i].1 < 0.02 * area || list[i].0.abs() < 2 && list[i].1 < thin)).min_by(|&x, &y| list[x].1.total_cmp(&list[y].1)) else { break };
            let mut near: BTreeMap<usize, f64> = BTreeMap::new();
            for (_, &f) in l.iter().enumerate().filter(|x| ring[x.0] == s) {
                for c in m.corners(f).filter(|&c| m.twin[c] != NONE) {
                    if let Some(&j) = index.get(&m.face[m.twin[c] as usize]) {
                        if ring[j] != s {
                            *near.entry(ring[j]).or_default() += m.elen[c];
                        }
                    }
                }
            }
            let Some((to, _)) = near.into_iter().map(|(r, e)| (r, e * if list[r].0 == 0 { 2.0 } else { 1.0 })).max_by(|x, y| x.1.total_cmp(&y.1).then(y.0.cmp(&x.0))) else {
                list[s].1 = f64::INFINITY; // 沒有鄰居，自己一片
                continue;
            };
            ring.iter_mut().filter(|r| **r == s).for_each(|r| *r = to);
            list[to].1 += list[s].1;
            list[s].1 = 0.0;
        }
        // 一圈一圈的溝不是瓶子，整條攤成一張
        if list.iter().filter(|x| x.1 > 0.0).count() > 6 {
            continue;
        }
        let keep = ring[0];
        let mut name: BTreeMap<usize, u32> = BTreeMap::new();
        for (i, &f) in l.iter().enumerate().filter(|x| ring[x.0] != keep) {
            out[f as usize] = *name.entry(ring[i]).or_insert_with(|| { *next += 1; *next });
        }
    }
}

/// 這些面有幾圈外框。
fn loops_around(m: &Mesh, faces: &[u32], own: &HashSet<u32>) -> usize {
    let inner = |c: usize| m.twin[c] != NONE && own.contains(&m.face[m.twin[c] as usize]);
    let mut seen = HashSet::default();
    let mut n = 0;
    for c in faces.iter().flat_map(|&f| m.corners(f)).filter(|&c| !inner(c)) {
        if !seen.insert(c) {
            continue;
        }
        n += 1;
        let mut h = c;
        loop {
            h = m.next[h] as usize;
            while inner(h) {
                h = m.next[m.twin[h] as usize] as usize;
            }
            if !seen.insert(h) {
                break;
            }
        }
    }
    n
}

/// 膠囊這種長長的、兩頭圓的封閉形狀，沒有明顯的地方可以切：兩個圓頭各一片，中間繞一圈一片。
/// 回傳兩個圓頭的面。
fn pill(m: &Mesh, faces: &[u32]) -> Option<[Vec<u32>; 2]> {
    if faces.len() < 40 || faces.iter().flat_map(|&f| m.corners(f)).any(|c| m.twin[c] == NONE) {
        return None;
    }
    // 有硬邊的（罐子、螺絲）照硬邊切就好
    if faces.iter().flat_map(|&f| m.corners(f)).any(|c| m.sharp[c] > 0.55) {
        return None;
    }
    let area: f64 = faces.iter().map(|&f| m.area[f as usize]).sum();
    let k = crate::panels::turned(m, faces, area)?;
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    faces.iter().flat_map(|&f| m.corners(f)).for_each(|c| (0..3).for_each(|i| { let x = m.p[m.v[c] as usize][i]; lo[i] = lo[i].min(x); hi[i] = hi[i].max(x); }));
    let wide = (hi[(k + 1) % 3] - lo[(k + 1) % 3]).max(hi[(k + 2) % 3] - lo[(k + 2) % 3]);
    if hi[k] - lo[k] < 1.3 * wide {
        return None;
    }
    let ends = [1.0, -1.0].map(|way| {
        let l: Vec<u32> = faces.iter().copied().filter(|&f| way * m.normal[f as usize][k] > 0.55).collect();
        // 只要最靠外面的那一群，中間的凹凸不算
        islands(m, &l).into_iter().find(|p| p.iter().flat_map(|&f| m.corners(f)).any(|c| { let x = m.p[m.v[c] as usize][k]; if way > 0.0 { x > hi[k] - 1e-6 * wide } else { x < lo[k] + 1e-6 * wide } }))
    });
    let [Some(a), Some(b)] = ends else { return None };
    for l in [&a, &b] {
        let own: HashSet<u32> = l.iter().copied().collect();
        let size: f64 = l.iter().map(|&f| m.area[f as usize]).sum();
        let rim: f64 = l.iter().flat_map(|&f| m.corners(f)).filter(|&c| !own.contains(&m.face[m.twin[c] as usize])).map(|c| m.elen[c]).sum();
        // 圓頭的邊要乾淨：周長和面積差不多是一個圓
        if size < 0.02 * area || size > 0.4 * area || rim * rim > 1.5 * 4.0 * std::f64::consts::PI * size {
            return None;
        }
    }
    Some([a, b])
}

struct Ball {
    first: u32,
    mid: V3,
    size: f64,
    /// 每個面在不在後半邊
    back: Vec<bool>,
    /// 極點朝前，多半是眼球
    eye: bool,
    /// 表面有縫線、小凹凸
    rough: bool,
}

/// 是不是一顆封閉的球（可以稍微壓扁）。
fn ball(m: &Mesh, faces: &[u32]) -> Option<Ball> {
    if faces.len() < 24 || faces.iter().flat_map(|&f| m.corners(f)).any(|c| m.twin[c] == NONE) {
        return None;
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let points = || faces.iter().flat_map(|&f| m.corners(f)).map(|c| m.p[m.v[c] as usize]);
    points().for_each(|p| (0..3).for_each(|k| { lo[k] = lo[k].min(p[k]); hi[k] = hi[k].max(p[k]); }));
    let mid = [0, 1, 2].map(|k| 0.5 * (lo[k] + hi[k]));
    let half = [0, 1, 2].map(|k| 0.5 * (hi[k] - lo[k]));
    let (small, large) = (half.iter().copied().fold(f64::INFINITY, f64::min), half.iter().copied().fold(0.0, f64::max));
    // 扁的、長的要很像標準的橢圓球才算；沒有細節的頭也差不多是蛋形，那種不要切成兩半
    let (least, most) = if small > 0.6 * large { (0.85, 1.12) } else { (0.95, 1.05) };
    if !(small > 0.3 * large) || points().any(|p| { let r = len([0, 1, 2].map(|k| (p[k] - mid[k]) / half[k])); !(least..most).contains(&r) }) {
        return None;
    }
    let center = |f: u32| {
        let r = m.corners(f);
        let n = r.len() as f64;
        r.map(|c| m.p[m.v[c] as usize]).fold([0.0; 3], |s, p| [0, 1, 2].map(|k| s[k] + p[k] / n))
    };
    // 每個面都要朝外，裡外兩層疊在一起的不算
    let way: f64 = faces.iter().map(|&f| m.area[f as usize] * dot(m.normal[f as usize], sub(center(f), mid))).sum::<f64>().signum();
    // 棒球的縫線、表面的小凹凸不算，佔的面積要很小
    let odd: f64 = faces.iter().filter(|&&f| way * dot(m.normal[f as usize], sub(center(f), mid)) < 0.5 * small).map(|&f| m.area[f as usize]).sum();
    let all: f64 = faces.iter().map(|&f| m.area[f as usize]).sum();
    if odd > if faces.len() > 2000 { knob("BODD", 0.06) * all } else { 0.0 } {
        return None;
    }
    // 沿著哪個方向切最直；差不多的話分前後，正面才會是完整的一片
    let mut best: Option<(f64, Vec<bool>)> = None;
    for (k, like) in [(2, 0.85), (1, 1.0), (0, 1.05)] {
        let back: Vec<bool> = faces.iter().map(|&f| center(f)[k] - mid[k] < -1e-3 * large).collect();
        let side: HashMap<u32, bool> = faces.iter().copied().zip(back.iter().copied()).collect();
        let cut: f64 = faces.iter().flat_map(|&f| m.corners(f)).filter(|&c| side[&m.face[c]] && !side[&m.face[m.twin[c] as usize]]).map(|c| m.elen[c]).sum();
        let (a, b) = (half[(k + 1) % 3], half[(k + 2) % 3]);
        // 扁的、長的：順著最短的方向分，兩半都比較平
        let bend = like * cut / (std::f64::consts::PI * (a + b)) * (half[k] / small).sqrt();
        if best.as_ref().map_or(true, |x| bend < x.0) {
            best = Some((bend, back));
        }
    }
    let mut many: HashMap<u32, usize> = HashMap::default();
    faces.iter().flat_map(|&f| m.corners(f)).for_each(|c| *many.entry(m.v[c]).or_default() += 1);
    let eye = many.iter().any(|(&v, &n)| n >= 8 && { let d = sub(m.p[v as usize], mid); d[2] > 0.94 * len(d) });
    best.map(|b| Ball { first: faces[0], mid, size: large, back: b.1, eye, rough: odd > 0.005 * all })
}

/// 有兩種地方看起來像切線，切了反而不好用，接回來：
/// 一、螺紋：兩條螺旋繞在一起，分開就變成兩條超長的細帶。
/// 二、彎管（提把、水管）：每個轉彎都切一圈，管子就變成一段一段。
/// 被當成生物的也可能只是一條彎管；真的生物，身體會連著頭和手腳好幾個部位，那種不動。
fn rejoin(m: &Mesh, faces: &[u32], out: &mut [u32], body: bool) {
    #[derive(Default, Clone, Copy)]
    struct Line {
        long: f64,
        convex: f64,
        concave: f64,
    }
    loop {
        let mut area: BTreeMap<u32, f64> = BTreeMap::new();
        let mut rim: BTreeMap<u32, f64> = BTreeMap::new();
        let mut near: BTreeMap<(u32, u32), Line> = BTreeMap::new();
        for &f in faces {
            let a = out[f as usize];
            *area.entry(a).or_default() += m.area[f as usize];
            for c in m.corners(f) {
                let t = m.twin[c];
                let b = if t == NONE { NONE } else { out[m.face[t as usize] as usize] };
                if a == b {
                    continue;
                }
                *rim.entry(a).or_default() += m.elen[c];
                if t != NONE && a < b {
                    let e = near.entry((a, b)).or_default();
                    e.long += m.elen[c];
                    let (n0, n1) = (m.normal[f as usize], m.normal[m.face[t as usize] as usize]);
                    let along = sub(m.p[m.v[m.next[c] as usize] as usize], m.p[m.v[c] as usize]);
                    if m.sharp[c] > 0.03 {
                        *if dot(cross(n0, n1), along) < 0.0 { &mut e.concave } else { &mut e.convex } += m.elen[c];
                    }
                }
            }
        }
        let mut beside: HashMap<u32, usize> = HashMap::default();
        near.keys().for_each(|&(a, b)| [a, b].iter().for_each(|&x| *beside.entry(x).or_default() += 1));
        if body && beside.values().any(|&n| n > 3) {
            return;
        }
        let mut to: HashMap<u32, u32> = HashMap::default();
        for (&(a, b), l) in &near {
            let (pa, pb, sa, sb) = (rim[&a], rim[&b], area[&a], area[&b]);
            // 兩邊都又細又長，而且幾乎整條邊都貼著對方
            let coil = l.long > 0.6 * pa && l.long > 0.6 * pb && pa * pa > 400.0 * sa && pb * pb > 400.0 * sb;
            // 兩段都是細長的管子，粗細一樣，接口一半往外折一半往內折就是轉彎
            let ring = l.long * l.long;
            let pipe = pa < 3.2 * l.long && pb < 3.2 * l.long && sa > 1.5 * ring && sb > 1.5 * ring && l.convex.min(l.concave) > 0.2 * l.long;
            if (coil || pipe) && !to.contains_key(&a) && !to.contains_key(&b) {
                to.insert(b, a);
                to.insert(a, a);
            }
        }
        if to.is_empty() {
            return;
        }
        faces.iter().for_each(|&f| if let Some(&t) = to.get(&out[f as usize]) { out[f as usize] = t });
    }
}

/// 一個面一個面沿著共用的邊攤平；每條內部的邊都還對得上，就是完全沒有拉伸，座標寫進 at。
fn unroll(m: &Mesh, faces: &[u32], out: &[u32], at: &mut HashMap<u32, V2>) -> bool {
    let own = |f: u32| {
        let (a, b) = basis(m.normal[f as usize]);
        m.corners(f).map(|c| { let p = m.p[m.v[c] as usize]; (c as u32, [dot(p, a), dot(p, b)]) }).collect::<Vec<_>>()
    };
    at.extend(own(faces[0]));
    let mut done: HashSet<u32> = HashSet::from_iter([faces[0]]);
    let mut walk = std::collections::VecDeque::from([faces[0]]);
    while let Some(f) = walk.pop_front() {
        for c in m.corners(f) {
            let t = m.twin[c];
            if t == NONE || out[m.face[t as usize] as usize] != out[f as usize] || !done.insert(m.face[t as usize]) {
                continue;
            }
            let g = m.face[t as usize];
            let flat: HashMap<u32, V2> = own(g).into_iter().collect();
            let (p, q) = (at[&(c as u32)], at[&m.next[c]]);
            let (u, w) = (flat[&m.next[t as usize]], flat[&t]);
            let r = turn_to(p, q, u, w);
            at.extend(flat.into_iter().map(|(c, x)| (c, r(x))));
            walk.push_back(g);
        }
    }
    done.len() == faces.len() && faces.iter().flat_map(|&f| m.corners(f)).all(|c| {
        let t = m.twin[c];
        t == NONE || out[m.face[t as usize] as usize] != out[m.face[c] as usize] || {
            let (x, y) = (at[&(c as u32)], at[&m.next[t as usize]]);
            (x[0] - y[0]).hypot(x[1] - y[1]) < 0.02 * m.elen[c]
        }
    })
}

/// 把 u→w 這條線轉到 p→q 上的移動。
fn turn_to(p: V2, q: V2, u: V2, w: V2) -> impl Fn(V2) -> V2 {
    let (d, e) = ([q[0] - p[0], q[1] - p[1]], [w[0] - u[0], w[1] - u[1]]);
    let k = (d[0].hypot(d[1]) * e[0].hypot(e[1])).max(1e-300);
    let (c, s) = ((d[0] * e[0] + d[1] * e[1]) / k, (e[0] * d[1] - e[1] * d[0]) / k);
    move |x| {
        let z = [x[0] - u[0], x[1] - u[1]];
        [c * z[0] - s * z[1] + p[0], s * z[0] + c * z[1] + p[1]]
    }
}

/// 齒輪的齒、散熱片、滾花、板子厚度的四個邊：一條一條的小面，沿著折線攤開完全不會拉伸，
/// 每一條都切開反而變成一堆碎片。左右寬度一樣的接成一條長帶。
/// 只接小的；大片的板子還是照硬邊分開，比較好畫也比較好烘焙。
fn ribbons(m: &Mesh, faces: &[u32], out: &mut [u32]) {
    struct Flat {
        faces: Vec<u32>,
        /// 外圈的邊
        rim: Vec<u32>,
    }
    let total: f64 = faces.iter().map(|&f| m.area[f as usize]).sum();
    // 整個物件裡的小零件（柱子、椅腳、小盒子）也一樣，四個側面包成一片
    let small = (knob("RIBA", 0.02) * total).max(knob("RIBO", 0.01) * m.area.iter().sum::<f64>());
    // 太長的帶子會讓整張 UV 都得縮小
    let reach = knob("RIBL", 1.2) * total.sqrt();
    let mut of: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    faces.iter().for_each(|&f| of.entry(out[f as usize]).or_default().push(f));
    // 小而且攤得平的才算
    let mut at: HashMap<u32, V2> = HashMap::default();
    let mut flats: BTreeMap<u32, Flat> = BTreeMap::new();
    for (id, fs) in of {
        let area: f64 = fs.iter().map(|&f| m.area[f as usize]).sum();
        if area > small || area <= 0.0 {
            continue;
        }
        if !unroll(m, &fs, out, &mut at) {
            continue;
        }
        let rim = fs.iter().flat_map(|&f| m.corners(f)).filter(|&c| m.twin[c] == NONE || out[m.face[m.twin[c] as usize] as usize] != id).map(|c| c as u32).collect();
        flats.insert(id, Flat { faces: fs, rim });
    }
    loop {
        // 兩塊之間共用的邊
        let mut near: BTreeMap<(u32, u32), Vec<u32>> = BTreeMap::new();
        for (&a, r) in &flats {
            for &c in &r.rim {
                let t = m.twin[c as usize];
                if t != NONE {
                    let b = out[m.face[t as usize] as usize];
                    if a < b && flats.contains_key(&b) {
                        near.entry((a, b)).or_default().push(c);
                    }
                }
            }
        }
        let mut list: Vec<(f64, u32, u32, V2, V2, V2, V2)> = Vec::new();
        for (&(a, b), edges) in &near {
            // 最長的一條直線
            let mut best: Option<(f64, V2, V2, V2, V2)> = None;
            for &c in edges {
                let (p, q) = (at[&c], at[&m.next[c as usize]]);
                let d = [q[0] - p[0], q[1] - p[1]];
                let l = d[0].hypot(d[1]);
                if l <= 0.0 {
                    continue;
                }
                let d = [d[0] / l, d[1] / l];
                let (mut sum, mut lo, mut hi) = (0.0, (f64::INFINITY, c), (f64::NEG_INFINITY, c));
                for &e in edges {
                    let (u, w) = (at[&e], at[&m.next[e as usize]]);
                    let side = |x: V2| (x[0] - p[0]) * d[1] - (x[1] - p[1]) * d[0];
                    let run = |x: V2| (x[0] - p[0]) * d[0] + (x[1] - p[1]) * d[1];
                    if side(u).abs().max(side(w).abs()) < 0.01 * l {
                        sum += run(w) - run(u);
                        lo = if run(u) < lo.0 { (run(u), e) } else { lo };
                        hi = if run(w) > hi.0 { (run(w), e) } else { hi };
                    }
                }
                if (sum - (hi.0 - lo.0)).abs() < 0.02 * sum && best.as_ref().map_or(true, |b| sum > b.0 * 1.001) {
                    // 頭尾在兩邊各自的位置
                    let (s, e) = (lo.1, hi.1);
                    let (ts, te) = (m.twin[s as usize], m.twin[e as usize]);
                    best = Some((sum, at[&s], at[&m.next[e as usize]], at[&m.next[ts as usize]], at[&te]));
                }
            }
            let Some((l, p, q, u, w)) = best else { continue };
            // 兩塊都要在折線的兩側，寬度也要差不多
            let box_of = |r: &Flat, p: V2, q: V2| {
                let k = (q[0] - p[0]).hypot(q[1] - p[1]).max(1e-300);
                let d = [(q[0] - p[0]) / k, (q[1] - p[1]) / k];
                let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
                for x in r.rim.iter().map(|c| at[c]) {
                    let y = [(x[0] - p[0]) * d[0] + (x[1] - p[1]) * d[1], (x[1] - p[1]) * d[0] - (x[0] - p[0]) * d[1]];
                    (0..2).for_each(|k| { lo[k] = lo[k].min(y[k]); hi[k] = hi[k].max(y[k]); });
                }
                (lo, hi)
            };
            let ((la, ha), (lb, hb)) = (box_of(&flats[&a], p, q), box_of(&flats[&b], u, w));
            let wide = (ha[0] - la[0]).max(hb[0] - lb[0]);
            let long = ha[1].max(-la[1]) + hb[1].max(-lb[1]);
            // a 在左邊（正），b 在右邊（負）
            let apart = la[1] > -0.02 * l && hb[1] < 0.02 * l;
            if apart && l > knob("RIBW", 0.75) * wide && long < reach {
                let around = |r: &Flat| r.rim.iter().map(|&c| m.elen[c as usize]).sum::<f64>();
                list.push((l / around(&flats[&a]).min(around(&flats[&b])), a, b, p, q, u, w));
            }
        }
        list.sort_by(|x, y| y.0.total_cmp(&x.0).then((x.1, x.2).cmp(&(y.1, y.2))));
        let mut used: HashSet<u32> = HashSet::default();
        for (_, a, b, p, q, u, w) in list {
            if used.contains(&a) || used.contains(&b) {
                continue;
            }
            used.extend([a, b]);
            // 把 b 轉到貼著 a
            let turn = turn_to(p, q, u, w);
            let r = flats.remove(&b).unwrap();
            for x in r.faces.iter().flat_map(|&f| m.corners(f)) {
                let y = at.get_mut(&(x as u32)).unwrap();
                *y = turn(*y);
            }
            r.faces.iter().for_each(|&f| out[f as usize] = a);
            let home = flats.get_mut(&a).unwrap();
            home.faces.extend(r.faces);
            home.rim.extend(r.rim);
            home.rim.retain(|&c| m.twin[c as usize] == NONE || {
                // 接起來的那條線不再是外圈；繞一圈回來碰到自己的還是外圈
                let t = m.twin[c as usize];
                out[m.face[t as usize] as usize] != a || {
                    let (x, y) = (at[&c], at[&m.next[t as usize]]);
                    (x[0] - y[0]).hypot(x[1] - y[1]) > 0.02 * m.elen[c as usize]
                }
            });
        }
        if used.is_empty() {
            return;
        }
    }
}

/// 這些面裡相連的分成一群一群。
fn islands(m: &Mesh, faces: &[u32]) -> Vec<Vec<u32>> {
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
                if t != NONE && left.remove(&m.face[t as usize]) {
                    part.push(m.face[t as usize]);
                }
            }
            k += 1;
        }
        out.push(part);
    }
    out
}

/// 手腳的接縫藏在內側、後面和底下：越往外、越往前的邊切起來越貴。
fn hide(m: &mut Mesh, faces: &[u32], part: &[u32], roles: &[crate::parts::Role]) {
    let mut limb: HashMap<u32, (V3, V3, V3)> = HashMap::default(); // 重心、最低、最高
    let mut area: HashMap<u32, f64> = HashMap::default();
    let (mut mid, mut total) = (0.0, 0.0);
    for &f in faces {
        let a = m.area[f as usize];
        let c = m.corners(f);
        let k = 1.0 / c.len() as f64;
        let o = c.map(|c| m.p[m.v[c] as usize]).fold([0.0; 3], |s, p| [0, 1, 2].map(|i| s[i] + k * p[i]));
        mid += a * o[0];
        total += a;
        if roles[f as usize] != crate::parts::Role::Other {
            let e = limb.entry(part[f as usize]).or_insert(([0.0; 3], [f64::INFINITY; 3], [f64::NEG_INFINITY; 3]));
            *area.entry(part[f as usize]).or_default() += a;
            (0..3).for_each(|i| {
                e.0[i] += a * o[i];
                e.1[i] = e.1[i].min(o[i]);
                e.2[i] = e.2[i].max(o[i]);
            });
        }
    }
    mid /= total.max(1e-300);
    for &f in faces.iter().filter(|&&f| !matches!(roles[f as usize], crate::parts::Role::Other | crate::parts::Role::Hand)) {
        let l = part[f as usize];
        let (c, lo, hi) = limb[&l];
        let inward = (mid - c[0] / area[&l]).signum();
        let upright = hi[1] - lo[1] > 1.2 * (hi[0] - lo[0]);
        // 腳背從腳跟後面切開，腿藏在內側偏後，手臂藏在底下偏後
        let best = if roles[f as usize] == crate::parts::Role::Foot { [0.15 * inward, 0.0, -1.0] } else if upright { [0.8 * inward, 0.0, -0.6] } else { [0.3 * inward, -0.75, -0.6] };
        for c in m.corners(f) {
            let n = m.normal[f as usize];
            let show = 0.5 * (1.0 - dot(n, best) / len(best));
            let k = 0.25 + 3.0 * show * show;
            m.cost[c] = m.elen[c] * k;
            m.seen[c] = m.elen[c] * 0.5 * k;
        }
    }
    level(m, faces);
}

/// 一條邊的兩側要算出一樣的代價。
fn level(m: &mut Mesh, faces: &[u32]) {
    for c in faces.iter().flat_map(|&f| m.corners(f)).collect::<Vec<usize>>() {
        let t = m.twin[c];
        if t != NONE && (c as u32) < t {
            let t = t as usize;
            let (a, b) = (0.5 * (m.cost[c] + m.cost[t]), 0.5 * (m.seen[c] + m.seen[t]));
            (m.cost[c], m.cost[t], m.seen[c], m.seen[t]) = (a, a, b, b);
        }
    }
}

/// 每一群相連的面。
fn components(m: &Mesh) -> Vec<Vec<u32>> {
    let mut seen = vec![false; m.area.len()];
    let mut out = Vec::new();
    for s in 0..m.area.len() {
        if seen[s] {
            continue;
        }
        seen[s] = true;
        let mut part = vec![s as u32];
        let mut k = 0;
        while k < part.len() {
            for c in m.corners(part[k]) {
                let t = m.twin[c];
                if t != NONE && !seen[m.face[t as usize] as usize] {
                    seen[m.face[t as usize] as usize] = true;
                    part.push(m.face[t as usize]);
                }
            }
            k += 1;
        }
        out.push(part);
    }
    out
}

/// 只朝著一面的形狀（鈑金、網子的正面）：直接壓平當起點，側面往外攤開一點。
fn spread(m: &Mesh, faces: &[u32]) -> Option<HashMap<u32, V2>> {
    let area: f64 = faces.iter().map(|&f| m.area[f as usize]).sum();
    let n = faces.iter().fold([0.0; 3], |s, &f| [0, 1, 2].map(|k| s[k] + m.normal[f as usize][k] * m.area[f as usize] / area));
    let l = len(n);
    if l < 0.25 {
        return None;
    }
    let n = n.map(|k| k / l);
    let back: f64 = faces.iter().filter(|&&f| dot(m.normal[f as usize], n) < -0.05).map(|&f| m.area[f as usize]).sum();
    if back > 0.01 * area {
        return None;
    }
    let (a, b) = basis(n);
    let mut side: HashMap<u32, V3> = HashMap::default();
    for &f in faces {
        for c in m.corners(f) {
            let q = side.entry(m.v[c]).or_insert([0.0; 3]);
            (0..3).for_each(|k| q[k] += m.normal[f as usize][k] * m.area[f as usize]);
        }
    }
    let top = side.keys().map(|&v| dot(m.p[v as usize], n)).fold(f64::NEG_INFINITY, f64::max);
    // 往外攤太多，窄的洞會塞不下；挑翻面最少的
    let lay = |out: f64| -> HashMap<u32, V2> {
        side.iter().map(|(&v, q)| {
            let p = m.p[v as usize];
            let (x, y) = (dot(*q, a), dot(*q, b));
            let k = out * (top - dot(p, n)) / x.hypot(y).max(1e-9);
            (v, [dot(p, a) + k * x, dot(p, b) + k * y])
        }).collect()
    };
    let bad = |at: &HashMap<u32, V2>| faces.iter().flat_map(|&f| &m.tris[f as usize]).filter(|t| {
        let [a, b, c] = t.map(|c| at[&m.v[c as usize]]);
        (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]) <= 0.0
    }).count();
    [0.7, 0.35, 0.15, 0.05].into_iter().map(|k| { let at = lay(k); (bad(&at), at) }).min_by_key(|x| x.0).map(|x| x.1)
}

/// 扁平、有很多洞的形狀（鏤空籃子、鐵網、沖孔板）：正面和背面各自一片。
fn two_sides(m: &Mesh, faces: &[u32]) -> Option<[Vec<u32>; 2]> {
    let verts: HashSet<u32> = faces.iter().flat_map(|&f| m.corners(f)).map(|c| m.v[c]).collect();
    let inside: HashSet<u32> = faces.iter().copied().collect();
    let sum: usize = faces.iter().map(|&f| m.corners(f).len()).sum();
    let shared = faces.iter().flat_map(|&f| m.corners(f)).filter(|&c| m.twin[c] != NONE && inside.contains(&m.face[m.twin[c] as usize])).count();
    // 洞和把手越多，這個數字越負
    let euler = verts.len() as i64 - (sum - shared / 2) as i64 + faces.len() as i64;
    if euler > -6 {
        return None;
    }
    let mut verts: Vec<u32> = verts.into_iter().collect();
    verts.sort_unstable();
    let n = verts.len() as f64;
    let mid = verts.iter().fold([0.0; 3], |s, &v| [0, 1, 2].map(|k| s[k] + m.p[v as usize][k] / n));
    let mut c = [[0.0; 3]; 3];
    for &v in &verts {
        let d = sub(m.p[v as usize], mid);
        (0..9).for_each(|k| c[k / 3][k % 3] += d[k / 3] * d[k % 3] / n);
    }
    // 最薄的方向：對 (總和 - c) 一直乘，會轉到變化最小的方向
    let total = c[0][0] + c[1][1] + c[2][2];
    let mut axis = [0.31, 0.77, 0.55];
    for _ in 0..200 {
        let q = [0, 1, 2].map(|i| total * axis[i] - dot(c[i], axis));
        let l = len(q).max(1e-300);
        axis = q.map(|k| k / l);
    }
    let thin = dot([0, 1, 2].map(|i| dot(c[i], axis)), axis);
    if thin > 0.01 * total {
        return None;
    }
    let level = |f: u32| m.corners(f).map(|c| dot(sub(m.p[m.v[c] as usize], mid), axis)).sum::<f64>() / m.corners(f).len() as f64;
    let size = |l: &[u32]| l.iter().map(|&f| m.area[f as usize]).sum::<f64>();
    let all = size(faces);
    let mut up: HashMap<u32, bool> = faces.iter().map(|&f| {
        let k = dot(m.normal[f as usize], axis);
        (f, if k.abs() > 0.05 { k > 0.0 } else { level(f) > -1e-4 })
    }).collect();
    // 凹凸造成的零星小塊跟著旁邊
    let mut sides = [Vec::new(), Vec::new()];
    for _ in 0..3 {
        let mut any = false;
        for way in [true, false] {
            let l: Vec<u32> = faces.iter().copied().filter(|f| up[f] == way).collect();
            for part in islands(m, &l) {
                if size(&part) < 0.02 * all {
                    part.iter().for_each(|f| { up.insert(*f, !way); });
                    any = true;
                }
            }
        }
        sides = [true, false].map(|way| faces.iter().copied().filter(|f| up[f] == way).collect::<Vec<u32>>());
        if !any {
            break;
        }
    }
    (sides.iter().all(|l| size(l) > 0.1 * all) && sides.iter().map(|l| islands(m, l).len()).sum::<usize>() < 8).then_some(sides)
}

/// 這些面從最不像切線的地方開始接，一直接到剩一塊，記下每次是哪兩塊接起來。
/// 0..面數 是每一個面，後面的號碼是接出來的；最後一個就是整塊。
fn tree(m: &Mesh, faces: &[u32]) -> Vec<(u32, u32)> {
    let n = faces.len();
    let limit = knob("BP", -0.5);
    let index: HashMap<u32, u32> = faces.iter().enumerate().map(|(i, &f)| (f, i as u32)).collect();
    let mut near: Vec<BTreeMap<u32, f64>> = vec![Default::default(); n];
    for (i, &f) in faces.iter().enumerate() {
        for c in m.corners(f).filter(|&c| m.twin[c] != NONE) {
            if let Some(&j) = index.get(&m.face[m.twin[c] as usize]) {
                *near[i].entry(j).or_default() += m.elen[c] * (limit - m.like[c]);
            }
        }
    }
    let mut node: Vec<u32> = (0..n as u32).collect();
    let mut out = Vec::new();
    let mut heap = BinaryHeap::new();
    for a in 0..n as u32 {
        heap.extend(near[a as usize].range(a + 1..).map(|(&b, &key)| crate::seams::Link { key, a, b }));
    }
    while let Some(x) = heap.pop() {
        if near[x.a as usize].get(&x.b) != Some(&x.key) {
            continue;
        }
        let (a, b) = if near[x.a as usize].len() >= near[x.b as usize].len() { (x.a, x.b) } else { (x.b, x.a) };
        near[a as usize].remove(&b);
        out.push((node[a as usize], node[b as usize]));
        node[a as usize] = (n + out.len() - 1) as u32;
        for (g, k) in std::mem::take(&mut near[b as usize]) {
            if g != a {
                near[g as usize].remove(&b);
                let e = near[a as usize].entry(g).or_default();
                *e += k;
                let key = *e;
                near[g as usize].insert(a, key);
                heap.push(crate::seams::Link { key, a, b: g });
            }
        }
    }
    out
}

/// 這些面大致朝哪個方向，和朝那邊的面積佔多少。
fn facing(m: &Mesh, faces: &[u32]) -> (V3, f64) {
    let (mut c, mut sum, mut area) = ([[0.0; 3]; 3], [0.0; 3], 0.0);
    for &f in faces {
        let (n, a) = (m.normal[f as usize], m.area[f as usize]);
        area += a;
        (0..9).for_each(|k| c[k / 3][k % 3] += a * n[k / 3] * n[k % 3]);
        (0..3).for_each(|k| sum[k] += a * n[k]);
    }
    let mut axis = [0.31, 0.77, 0.55];
    for _ in 0..100 {
        let q = [0, 1, 2].map(|i| dot(c[i], axis));
        let l = len(q).max(1e-300);
        axis = q.map(|k| k / l);
    }
    if dot(sum, axis) < 0.0 {
        axis = axis.map(|k| -k);
    }
    let front: f64 = faces.iter().filter(|&&f| dot(m.normal[f as usize], axis) > 0.3).map(|&f| m.area[f as usize]).sum();
    (axis, front / area.max(1e-300))
}

/// 網子（棧板、籃子、格柵）的側面佔很多時，整面攤開一定擠成一團：
/// 朝前的一整面、背面、和每個洞的側壁各自分開。不是這種形狀就是 None。
/// 側壁不多的時候，小洞的側壁跟著正面一起，只把大片的側壁（外框的裙邊）分出去。
fn layers(m: &Mesh, faces: &[u32]) -> Option<Vec<Vec<u32>>> {
    if faces.len() < NET_FACES {
        return None;
    }
    if !crate::parts::lattice(m, faces) {
        return None;
    }
    let (axis, front) = facing(m, faces);
    let deep = front < NET_FRONT;
    let total: f64 = faces.iter().map(|&f| m.area[f as usize]).sum();
    let mut kind: HashMap<u32, u8> = faces.iter().map(|&f| {
        let k = dot(m.normal[f as usize], axis);
        (f, if k > 0.5 { 0 } else if k < -0.5 { 1 } else { 2 })
    }).collect();
    let split = |kind: &HashMap<u32, u8>| (0..3).flat_map(|k| islands(m, &faces.iter().copied().filter(|f| kind[f] == k).collect::<Vec<u32>>())).collect::<Vec<_>>();
    // 零星幾個面跟著旁邊
    for _ in 0..2 {
        for part in split(&kind) {
            let own = kind[&part[0]];
            let area: f64 = part.iter().map(|&f| m.area[f as usize]).sum();
            if if deep || own != 2 { part.len() > 6 || area > 0.002 * total } else { area > 0.02 * total } {
                continue;
            }
            let mut near = [0.0; 3];
            for c in part.iter().flat_map(|&f| m.corners(f)).filter(|&c| m.twin[c] != NONE) {
                if let Some(&k) = kind.get(&m.face[m.twin[c] as usize]) {
                    near[k as usize] += m.elen[c];
                }
            }
            near[own as usize] = 0.0;
            if let Some(k) = (0..3).max_by(|&a, &b| near[a].total_cmp(&near[b])).filter(|&k| near[k] > 0.0) {
                part.iter().for_each(|&f| { kind.insert(f, k as u8); });
            }
        }
    }
    let out = split(&kind);
    (out.len() > 1).then_some(out)
}
/// 幾個面以上才當成網子處理；朝前的面積超過這個比例就整面攤開
const NET_FACES: usize = 1500;
const NET_FRONT: f64 = 0.6;
/// 大的那一片超過幾個面，接之前先試一小圈
const PROBE: usize = 1500;

/// 從最像切線的地方把一塊分成差不多大的兩塊。旁邊的小碎片先跟著比較靠近的那一塊；
/// 分不出兩大塊時，才把小碎片拿掉。
fn divide(m: &Mesh, faces: &[u32], many: usize) -> Vec<Vec<u32>> {
    if let Some(sides) = two_sides(m, faces) {
        return sides.iter().flat_map(|l| islands(m, l)).collect();
    }
    if let Some(parts) = layers(m, faces) {
        return parts;
    }
    let n = faces.len();
    let t = tree(m, faces);
    let mut area: Vec<f64> = faces.iter().map(|&f| m.area[f as usize]).collect();
    t.iter().for_each(|&(a, b)| area.push(area[a as usize] + area[b as usize]));
    let total = *area.last().unwrap();
    let below = |x: u32| {
        let (mut out, mut walk) = (Vec::new(), vec![x]);
        while let Some(y) = walk.pop() {
            if (y as usize) < n { out.push(y) } else { walk.extend([t[y as usize - n].0, t[y as usize - n].1]) }
        }
        out
    };
    // 沿著大的那一邊一直往下走，經過的小塊依序記下來
    let find = |least: f64| {
        let mut x = (n + t.len() - 1) as u32;
        let mut crumbs = Vec::new();
        while x as usize >= n {
            let (a, b) = t[x as usize - n];
            let (a, b) = if area[a as usize] >= area[b as usize] { (a, b) } else { (b, a) };
            if area[b as usize] >= least * total {
                return Some((a, b, crumbs));
            }
            crumbs.push(b);
            x = a;
        }
        None
    };
    let mut home = vec![NONE; n];
    match find(knob("HALF", 0.08)).or_else(|| find(0.02)) {
        Some((a, b, crumbs)) => {
            below(a).into_iter().for_each(|i| home[i as usize] = 0);
            below(b).into_iter().for_each(|i| home[i as usize] = 1);
            let index: HashMap<u32, usize> = faces.iter().enumerate().map(|(i, &f)| (f, i)).collect();
            for x in crumbs.into_iter().rev() {
                let own = below(x);
                let mut share = [0.0; 2];
                for &i in &own {
                    for c in m.corners(faces[i as usize]).filter(|&c| m.twin[c] != NONE) {
                        if let Some(&j) = index.get(&m.face[m.twin[c] as usize]) {
                            if home[j] < 2 {
                                share[home[j] as usize] += m.elen[c] * (3.0 - m.like[c]).max(0.1);
                            }
                        }
                    }
                }
                let k = if share[1] > share[0] { 1 } else { 0 };
                own.into_iter().for_each(|i| home[i as usize] = k);
            }
        }
        None => {
            let mut x = (n + t.len() - 1) as u32;
            let mut next = 1;
            for _ in 0..many {
                if (x as usize) < n {
                    break;
                }
                let (a, b) = t[x as usize - n];
                let (a, b) = if area[a as usize] >= area[b as usize] { (a, b) } else { (b, a) };
                below(b).into_iter().for_each(|i| home[i as usize] = next);
                next += 1;
                x = a;
            }
            below(x).into_iter().for_each(|i| home[i as usize] = 0);
        }
    }
    let mut out: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    faces.iter().zip(home).for_each(|(&f, h)| out.entry(h).or_default().push(f));
    out.into_values().collect()
}

/// 還沒試的一塊。key 是它在切開過程中的位置，用來排順序。
struct Todo {
    key: Vec<i32>,
    faces: Vec<u32>,
    many: usize,
}

/// 試著整塊攤開；攤不平就切開，回傳切出來的各塊。
fn divide_or_open(w: &mut Work, x: &Todo, stop: Instant) -> Vec<Todo> {
    let m = w.m;
    // 時間到了就照位置直接攤，不再細分
    if x.faces.len() < 3 {
        w.seed(x.faces.clone(), 0);
        return Vec::new();
    }
    if Instant::now() > stop {
        // 時間到了就不再試整塊：差不多平的面各自成一片，不會碎成一地
        cluster(m, &x.faces, knob("LATE", 0.22)).into_iter().for_each(|c| w.seed(c, 0));
        return Vec::new();
    }
    if w.open_up(&x.faces) {
        return Vec::new();
    }
    let parts = divide(m, &x.faces, x.many);
    // 碎片一次比一次拿掉更多
    let many = if parts.len() > 2 || parts.iter().any(|p| p.len() * 50 < x.faces.len()) { (x.many * 3).min(40) } else { x.many };
    parts.iter().flat_map(|p| islands(m, p)).enumerate().map(|(i, p)| {
        let mut key = x.key.clone();
        key.push(-(i as i32));
        Todo { key, faces: p, many }
    }).collect()
}

/// 切法三：整塊攤不平，就從最像切線的地方一分為二，兩半再各自試。最後把多切的接回來。
fn learned<'a>(m: &'a Mesh, o: &'a Options, mirror: &Option<std::sync::Arc<Mirror>>, end: Instant) -> Work<'a> {
    let mut w = Work::new(m, o, end);
    // 要留時間把多切的接回來
    let now = Instant::now();
    let stop = now + end.saturating_duration_since(now).mul_f64(0.65);
    w.end = stop;
    // 整塊已經試過了，直接分。分出來的各塊互不相干，幾條執行緒一起試
    let all: Vec<u32> = (0..m.area.len() as u32).collect();
    let first: Vec<Todo> = divide(m, &all, 2).into_iter().enumerate().map(|(i, p)| Todo { key: vec![-(i as i32)], faces: p, many: 2 }).collect();
    let threads = if all.len() > 2000 { std::thread::available_parallelism().map_or(1, |n| n.get()).min(8) } else { 1 };
    // (還沒試的, 正在試的有幾塊)
    let queue = std::sync::Mutex::new((first, 0usize));
    let done = std::thread::scope(|t| {
        let jobs: Vec<_> = (0..threads).map(|_| t.spawn(|| {
            let mut w = Work::new(m, o, stop);
            let mut keys: Vec<(Vec<i32>, u32)> = Vec::new();
            loop {
                let next = {
                    let mut q = queue.lock().unwrap();
                    let next = q.0.pop();
                    q.1 += next.is_some() as usize;
                    if next.is_none() && q.1 == 0 {
                        return (w, keys);
                    }
                    next
                };
                let Some(x) = next else {
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                };
                let from = w.charts.len();
                let more = divide_or_open(&mut w, &x, stop);
                keys.extend((from..w.charts.len()).map(|c| (x.key.clone(), c as u32)));
                let mut q = queue.lock().unwrap();
                q.0.extend(more);
                q.1 -= 1;
            }
        })).collect();
        jobs.into_iter().map(|j| j.join().unwrap()).collect::<Vec<_>>()
    });
    // 收在一起；照固定的順序放，跑幾條執行緒結果都一樣
    let mut list: Vec<(&Vec<i32>, u32, usize)> = done.iter().enumerate().flat_map(|(i, d)| d.1.iter().map(move |(k, c)| (k, *c, i))).collect();
    list.sort();
    for (_, c, i) in list {
        let from = &done[i].0;
        if let Some(chart) = &from.charts[c as usize] {
            let slot = w.charts.len() as u32;
            for &f in &chart.faces {
                w.chart_of[f as usize] = slot;
                for c in m.corners(f) {
                    w.uv[c] = from.uv[c];
                    w.sewn[c] = from.sewn[c];
                }
            }
            w.charts.push(Some(chart.clone()));
        }
    }
    w.end = end;
    w.mirror = mirror.clone();
    w.merge_all();
    // 面很多的一塊，每換一次線都要重攤好幾秒；修線的時間不要比前面加起來還久
    if m.area.len() > 1000 {
        w.end = end.min(Instant::now() + now.elapsed().mul_f64(knob("POL", 0.7)).max(Duration::from_secs_f64(knob("POLS", 0.5))));
    }
    w.polish();
    w
}

/// 切法一：分成小塊再慢慢接起來。身體、道具這種複雜的形狀適合。
fn pieced<'a>(m: &'a Mesh, o: &'a Options, mirror: &Option<std::sync::Arc<Mirror>>, flat: f64, end: Instant) -> Work<'a> {
    let mut w = Work::new(m, o, end);
    let all: Vec<u32> = match mirror {
        Some(s) => s.half.clone(),
        None => (0..m.area.len() as u32).collect(),
    };
    for c in cluster(m, &all, flat) {
        w.seed(c, 0);
    }
    if let Some(s) = mirror {
        w.mirror(s);
        for c in cluster(m, &s.rest, flat) {
            w.seed(c, 0);
        }
        w.mirror = Some(s.clone());
    }
    w.merge_all();
    w.polish();
    w
}

/// 最後把每一塊攤到最準、轉正。
fn refine(mut w: Work) -> Option<Work> {
    let m = w.m;
    // 時間用完的話，再多給一點點把每一塊攤準
    w.end = w.end.max(Instant::now() + Duration::from_secs(1));
    for a in w.alive() {
        let c = w.charts[a as usize].clone().unwrap();
        let old = w.uv.clone();
        let start = |c: u32| old[c as usize];
        let e = Effort { iterations: 60, tol: 1e-5, solve: 1e-3, target: 0.0, until: w.end, net: false };
        if let Some((uv, q)) = w.solve(&c.faces, Some(&start), &e) {
            if q.mean <= c.q.mean * 1.02 {
                w.put(a, c.faces.clone(), &uv, q);
            }
        }
        let corners: Vec<usize> = c.faces.iter().flat_map(|&f| m.corners(f)).collect();
        let tris: Vec<([V3; 3], [V2; 3])> = c.faces.iter().flat_map(|&f| &m.tris[f as usize]).map(|t| (t.map(|c| m.p[m.v[c as usize] as usize]), t.map(|c| w.uv[c as usize]))).collect();
        let border: Vec<[V2; 2]> = w.loops_of(&c.faces).iter().flat_map(|l| (0..l.len()).map(|i| [w.uv[l[i] as usize], w.uv[l[(i + 1) % l.len()] as usize]]).collect::<Vec<_>>()).collect();
        let r = crate::layout::upright(&tris, &border);
        for &c in &corners {
            let u = w.uv[c];
            w.uv[c] = [r[0] * u[0] - r[1] * u[1], r[1] * u[0] + r[0] * u[1]];
        }
        // 差不多直的邊拉直；多出來的變形要小到看不出來
        let q = w.charts[a as usize].as_ref().unwrap().q;
        let slim = c.faces.iter().all(|&f| m.slim[f as usize] || m.keep[f as usize] || m.disc[f as usize] || m.half[f as usize]);
        if knob("SQUARE", 1.0) > 0.0 && !slim && c.faces.len() < 30_000 {
            if let Some(b) = w.build(&c.faces) {
                let mut x = vec![[0.0; 2]; b.patch.pos.len()];
                b.corners.iter().zip(&b.local).for_each(|(&c, &l)| x[l as usize] = w.uv[c as usize]);
                let limit = (q.mean + knob("SQUARE", 1.5) * 0.02).max(1.03);
                let ring = crate::flatten::band(&b.patch, &x, limit + knob("BAND", 0.02), w.end);
                if let Some((x, q)) = ring.or_else(|| crate::flatten::squared(&b.patch, &x, limit, w.end)) {
                    let uv: Vec<(u32, V2)> = b.corners.iter().zip(&b.local).map(|(&c, &l)| (c, x[l as usize])).collect();
                    w.put(a, c.faces.clone(), &uv, q);
                }
            }
        }
    }
    Some(w)
}

/// 簡單的排版：高的先放，一層一層往上疊。Maya 之後會再排得更密。
fn pack(uv: &mut [V2], boxes: &[(Vec<usize>, V2, V2)]) {
    let area: f64 = boxes.iter().map(|b| b.2[0] * b.2[1]).sum();
    let gap = 0.01 * area.sqrt();
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| boxes[b].2[1].total_cmp(&boxes[a].2[1]).then(a.cmp(&b)));
    let widest = boxes.iter().map(|b| b.2[0]).fold(0.0, f64::max) + 2.0 * gap;
    let place = |width: f64| {
        let (mut x, mut y, mut row, mut used) = (gap, gap, 0.0f64, 0.0f64);
        let mut at = vec![[0.0; 2]; boxes.len()];
        for &i in &order {
            let s = boxes[i].2;
            if x > gap && x + s[0] + gap > width {
                x = gap;
                y += row + gap;
                row = 0.0;
            }
            at[i] = [x, y];
            x += s[0] + gap;
            row = row.max(s[1]);
            used = used.max(x);
        }
        (used.max(y + row + gap), at)
    };
    let (size, at) = (0..24)
        .map(|k| place(widest.max(area.sqrt() * (0.9 + 0.05 * k as f64))))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap();
    for ((corners, lo, _), p) in boxes.iter().zip(at) {
        for &c in corners {
            uv[c] = [(uv[c][0] - lo[0] + p[0]) / size, (uv[c][1] - lo[1] + p[1]) / size];
        }
    }
}
