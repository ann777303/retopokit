//! 拆完之後，把倒角、薄邊、洞的側壁、零星的小面貼回旁邊的大片。
//!
//! 大片完全不動，只有小塊沿著共用的邊攤在它旁邊，所以不管大片有多少面都很快。
//! 貼上去會太扭、翻面、或壓到別的地方就不貼。

use crate::flatten::cross_segments;
use crate::geom::{dot, len, sub, V3};
use crate::unwrap::{knob, Mesh, NONE};
use crate::geom::{HashMap, HashSet};
use std::collections::{BTreeMap, VecDeque};
use std::time::Instant;

type V2 = [f64; 2];

struct Piece {
    faces: Vec<u32>,
    area: f64,
    /// 外圈的邊（面角）
    rim: Vec<u32>,
    /// 外圈在 3D 裡多長
    round: f64,
}

/// 一個三角形攤在自己平面上的樣子，和三個角的 cot。
struct Flat {
    v: [usize; 3],
    x: [V2; 3],
    w: [f64; 3],
    area: f64,
}

pub struct Attach<'a> {
    m: &'a Mesh,
    /// 只有同一區的才能互相接；0 是不要動
    zone: &'a [u32],
    uv: &'a mut [V2],
    of: Vec<u32>,
    pieces: Vec<Option<Piece>>,
    /// 每一區的面積
    size: HashMap<u32, f64>,
    total: f64,
    until: Instant,
    /// 改過的大片原本的樣子：(哪一片, 幾個面, 外圈, 面積)，貼不成的時候還原
    log: Vec<(u32, usize, Vec<u32>, f64)>,
    /// 試過貼不上的：(小塊, 大片, 小塊幾個面, 第一條邊, 幾條邊, 上限)。大片只會越長越大，再試也一樣
    tried: HashSet<(u32, u32, u32, u32, u32, u64)>,
}

/// 貼上去之後小塊的樣子。
struct Fit {
    uv: Vec<(u32, V2)>,
    /// 新的外圈（面角）
    rim: Vec<u32>,
    mean: f64,
    worst: f64,
    /// 伸出去多遠，和貼著的長度比
    reach: f64,
}

impl<'a> Attach<'a> {
    pub fn new(m: &'a Mesh, zone: &'a [u32], uv: &'a mut [V2], chart: &[i32], until: Instant) -> Attach<'a> {
        let n = chart.iter().copied().max().map_or(0, |n| n + 1) as usize;
        let mut lists = vec![Vec::new(); n];
        chart.iter().enumerate().for_each(|(f, &c)| lists[c as usize].push(f as u32));
        let mut size: HashMap<u32, f64> = HashMap::default();
        zone.iter().zip(&m.area).for_each(|(&z, a)| *size.entry(z).or_default() += a);
        let mut a = Attach { m, zone, uv, of: chart.iter().map(|&c| c as u32).collect(), pieces: Vec::new(), size, total: m.area.iter().sum(), until, log: Vec::new(), tried: HashSet::default() };
        a.pieces = lists.into_iter().map(|l| a.piece(l)).collect();
        a
    }

    /// 這條邊的兩側在 UV 上有沒有接在一起。
    fn joined(&self, c: u32) -> bool {
        let t = self.m.twin[c as usize];
        t != NONE && self.of[self.m.face[c as usize] as usize] == self.of[self.m.face[t as usize] as usize] && {
            let (a, b) = (self.uv[c as usize], self.uv[self.m.next[t as usize] as usize]);
            let (p, q) = (self.uv[self.m.next[c as usize] as usize], self.uv[t as usize]);
            let near = |a: V2, b: V2| (a[0] - b[0]).abs() + (a[1] - b[1]).abs() < 1e-9;
            near(a, b) && near(p, q)
        }
    }

    fn piece(&self, faces: Vec<u32>) -> Option<Piece> {
        if faces.is_empty() {
            return None;
        }
        let rim: Vec<u32> = faces.iter().flat_map(|&f| self.m.corners(f)).map(|c| c as u32).filter(|&c| !self.joined(c)).collect();
        Some(Piece { area: faces.iter().map(|&f| self.m.area[f as usize]).sum(), round: self.length(&rim), rim, faces })
    }

    fn length(&self, l: &[u32]) -> f64 {
        l.iter().map(|&c| self.m.elen[c as usize]).sum()
    }

    /// 外圈上的下一條邊。
    fn after(&self, c: u32) -> u32 {
        let mut c = self.m.next[c as usize];
        while self.joined(c) {
            c = self.m.next[self.m.twin[c as usize] as usize];
        }
        c
    }

    /// a 和 b 共用的邊，兩側都連續的排成一條一條。第二個值：是不是整圈。
    fn chains(&self, a: &Piece, b: u32) -> Vec<(Vec<u32>, bool)> {
        let own: Vec<u32> = a.rim.iter().copied().filter(|&c| { let t = self.m.twin[c as usize]; t != NONE && self.of[self.m.face[t as usize] as usize] == b }).collect();
        let set: HashSet<u32> = own.iter().copied().collect();
        let mut next: HashMap<u32, u32> = HashMap::default();
        let mut has = HashSet::default();
        for &c in &own {
            let d = self.after(c);
            if set.contains(&d) && self.after(self.m.twin[d as usize]) == self.m.twin[c as usize] && d != c {
                next.insert(c, d);
                has.insert(d);
            }
        }
        let mut out = Vec::new();
        let mut used = HashSet::default();
        for &c in own.iter().filter(|c| !has.contains(c)) {
            let mut l = vec![c];
            used.insert(c);
            while let Some(&d) = next.get(l.last().unwrap()) {
                if !used.insert(d) {
                    break;
                }
                l.push(d);
            }
            out.push((l, false));
        }
        for &c in &own {
            if used.insert(c) {
                let mut l = vec![c];
                while let Some(&d) = next.get(l.last().unwrap()) {
                    if !used.insert(d) {
                        break;
                    }
                    l.push(d);
                }
                out.push((l, true));
            }
        }
        out
    }

    /// 接好的面角編成同一個點。sew 時把小塊自己裡面的縫也縫起來。
    fn number(&self, faces: &[u32], sew: bool) -> (Vec<u32>, HashMap<u32, usize>, usize) {
        let corners: Vec<u32> = faces.iter().flat_map(|&f| self.m.corners(f).map(|c| c as u32)).collect();
        let at: HashMap<u32, usize> = corners.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        let mut up: Vec<usize> = (0..corners.len()).collect();
        fn top(up: &mut [usize], mut i: usize) -> usize {
            while up[i] != i {
                up[i] = up[up[i]];
                i = up[i];
            }
            i
        }
        for &c in &corners {
            let t = self.m.twin[c as usize];
            if t == NONE || t < c || !at.contains_key(&t) || !(sew || self.joined(c)) {
                continue;
            }
            for (x, y) in [(c, self.m.next[t as usize]), (self.m.next[c as usize], t)] {
                let (x, y) = (top(&mut up, at[&x]), top(&mut up, at[&y]));
                up[x.max(y)] = x.min(y);
            }
        }
        let mut name: HashMap<usize, usize> = HashMap::default();
        let mut id = HashMap::default();
        for (i, &c) in corners.iter().enumerate() {
            let r = top(&mut up, i);
            let n = name.len();
            id.insert(c, *name.entry(r).or_insert(n));
        }
        (corners, id, name.len())
    }

    /// 小塊這些面，沿著 chain 貼到另一邊，其他的點自己找最不扭的位置。
    fn fit(&self, faces: &[u32], chain: &[u32], sew: bool, limit: f64) -> Option<Fit> {
        let m = self.m;
        let (corners, id, n) = self.number(faces, sew);
        let mut pin: Vec<Option<V2>> = vec![None; n];
        for &c in chain {
            let t = self.m.twin[c as usize];
            for (v, p) in [(id[&c], self.uv[m.next[t as usize] as usize]), (id[&m.next[c as usize]], self.uv[t as usize])] {
                match pin[v] {
                    Some(q) if (p[0] - q[0]).hypot(p[1] - q[1]) > 1e-7 => return None,
                    _ => pin[v] = Some(p),
                }
            }
        }
        let mut pos = vec![[0.0; 3]; n];
        corners.iter().for_each(|c| pos[id[c]] = m.p[m.v[*c as usize] as usize]);
        let tris: Vec<Flat> = faces.iter().flat_map(|&f| &m.tris[f as usize]).filter_map(|t| flat(t.map(|c| id[&c]), &pos)).collect();
        // 從貼著的那條線開始，一個三角形接一個三角形往外攤
        let mut x: Vec<Option<V2>> = pin.clone();
        let mut near: Vec<Vec<u32>> = vec![Vec::new(); n];
        tris.iter().enumerate().for_each(|(i, t)| t.v.iter().for_each(|&v| near[v].push(i as u32)));
        let mut done = vec![false; tris.len()];
        let mut walk: VecDeque<u32> = (0..tris.len() as u32).filter(|&i| tris[i as usize].v.iter().filter(|&&v| pin[v].is_some()).count() >= 2).collect();
        while let Some(i) = walk.pop_front() {
            let t = &tris[i as usize];
            if std::mem::replace(&mut done[i as usize], true) {
                continue;
            }
            if let Some(k) = (0..3).find(|&k| x[t.v[k]].is_none()) {
                let (a, b) = ((k + 1) % 3, (k + 2) % 3);
                let (Some(p), Some(q)) = (x[t.v[a]], x[t.v[b]]) else { done[i as usize] = false; continue };
                let (d, e) = ([t.x[b][0] - t.x[a][0], t.x[b][1] - t.x[a][1]], [q[0] - p[0], q[1] - p[1]]);
                let l = (d[0].hypot(d[1]) * e[0].hypot(e[1])).max(1e-300);
                let (c, s) = ((d[0] * e[0] + d[1] * e[1]) / l, (d[0] * e[1] - d[1] * e[0]) / l);
                let r = [t.x[k][0] - t.x[a][0], t.x[k][1] - t.x[a][1]];
                x[t.v[k]] = Some([p[0] + c * r[0] - s * r[1], p[1] + s * r[0] + c * r[1]]);
            }
            for &v in &t.v {
                for &j in &near[v] {
                    if !done[j as usize] && tris[j as usize].v.iter().filter(|&&v| x[v].is_some()).count() >= 2 {
                        walk.push_back(j);
                    }
                }
            }
        }
        // 有點沒接到（只碰到一個角）的不貼
        let mut x: Vec<V2> = x.into_iter().collect::<Option<_>>()?;
        // 只靠一小段連著、往外伸很長的，會變成蜘蛛腳
        let reach = |x: &[V2]| {
            let line: Vec<[V2; 2]> = chain.iter().map(|&c| [x[id[&c]], x[id[&m.next[c as usize]]]]).collect();
            let far = x.iter().zip(&pin).filter(|p| p.1.is_none()).map(|(p, _)| line.iter().map(|s| away(*p, s)).fold(f64::INFINITY, f64::min)).fold(0.0, f64::max);
            far / self.length(chain).max(1e-300)
        };
        if reach(&x) > 2.0 * knob("ATF", 1.2) || !settle(&tris, &pin, &mut x, limit) {
            return None;
        }
        let (mut mean, mut bad, mut area) = (0.0, 0.0, 0.0);
        for t in &tris {
            let (s1, s2) = stretch(t, &x)?;
            let s = s1.max(1.0 / s2).min(20.0);
            mean += t.area * s;
            bad += if s > 1.5 { t.area } else { 0.0 };
            area += t.area;
        }
        let reach = reach(&x);
        // 每個三角形都是正的，還是可能繞著一個點轉超過一圈：裡面的點要剛好一圈
        let mut round = vec![0.0; n];
        for t in &tris {
            for k in 0..3 {
                let (o, p, q) = (x[t.v[k]], x[t.v[(k + 1) % 3]], x[t.v[(k + 2) % 3]]);
                let (p, q) = ([p[0] - o[0], p[1] - o[1]], [q[0] - o[0], q[1] - o[1]]);
                round[t.v[k]] += (p[0] * q[1] - p[1] * q[0]).atan2(p[0] * q[0] + p[1] * q[1]);
            }
        }
        if round.iter().any(|a| *a > 2.0 * std::f64::consts::PI + 0.02) {
            return None;
        }
        let gone: HashSet<u32> = chain.iter().copied().collect();
        let rim = corners.iter().copied().filter(|&c| {
            let t = self.m.twin[c as usize];
            let inner = t != NONE && id.get(&m.next[t as usize]).is_some_and(|&k| k == id[&c]) && id.get(&t).is_some_and(|&k| k == id[&m.next[c as usize]]);
            !inner && !gone.contains(&c)
        }).collect();
        Some(Fit { uv: corners.iter().map(|c| (*c, x[id[c]])).collect(), rim, mean: mean / area.max(1e-300), worst: bad / area.max(1e-300), reach })
    }

    /// 貼上去有沒有壓到：新的外圈不能和自己、和大片的外圈交叉。
    fn clear(&self, fit: &Fit, b: &Piece, chain: &[u32]) -> bool {
        let at: HashMap<u32, V2> = fit.uv.iter().copied().collect();
        let own: Vec<[V2; 2]> = fit.rim.iter().map(|&c| [at[&c], at[&self.m.next[c as usize]]]).collect();
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        own.iter().flatten().for_each(|p| (0..2).for_each(|k| { lo[k] = lo[k].min(p[k]); hi[k] = hi[k].max(p[k]); }));
        // 貼著的那條線也要比：翻過線壓到大片裡面的時候，只會穿過這條線
        let rest: Vec<[V2; 2]> = b.rim.iter().map(|&c| [self.uv[c as usize], self.uv[self.m.next[c as usize] as usize]])
            .filter(|s| (0..2).all(|k| s[0][k].max(s[1][k]) >= lo[k] && s[0][k].min(s[1][k]) <= hi[k])).collect();
        let long = own.iter().map(|s| (s[0][0] - s[1][0]).hypot(s[0][1] - s[1][1])).fold(0.0, f64::max);
        let eps = 1e-6 * long;
        let same = |a: V2, b: V2| (a[0] - b[0]).abs() + (a[1] - b[1]).abs() < eps;
        let hit = |s: &[V2; 2], t: &[V2; 2]| {
            let touch = [(0, 0), (0, 1), (1, 0), (1, 1)].into_iter().find(|&(i, j)| same(s[i], t[j]));
            match touch {
                // 共用一個端點：另一端如果疊在同一條線上也算壓到
                Some((i, j)) => {
                    let (o, a, b) = (s[i], s[1 - i], t[1 - j]);
                    let (a, b) = ([a[0] - o[0], a[1] - o[1]], [b[0] - o[0], b[1] - o[1]]);
                    let (la, lb) = (a[0].hypot(a[1]), b[0].hypot(b[1]));
                    la > eps && lb > eps && a[0] * b[0] + a[1] * b[1] > 0.99999 * la * lb
                }
                None => cross_segments(s[0], s[1], t[0], t[1]) || [(s[0], t), (s[1], t), (t[0], s), (t[1], s)].iter().any(|(p, l)| on(*p, l, eps)),
            }
        };
        if own.len() > 4000 {
            return false;
        }
        if own.iter().any(|s| rest.iter().any(|t| hit(s, t))) || own.iter().enumerate().any(|(i, s)| own[i + 1..].iter().any(|t| hit(s, t))) {
            return false;
        }
        // 剛好從角上鑽進去的不會和任何線交叉，再看邊界內側一點點的地方有沒有在對方裡面
        let mut all = own.clone();
        all.extend(chain.iter().map(|&c| [at[&c], at[&self.m.next[c as usize]]]));
        // 很細的小塊，往內的距離要比它的寬度小很多，不然會穿到另一邊
        let size: f64 = all.iter().map(|s| 0.5 * (s[0][0] * s[1][1] - s[0][1] * s[1][0])).sum::<f64>().abs();
        let round: f64 = all.iter().map(|s| (s[0][0] - s[1][0]).hypot(s[0][1] - s[1][1])).sum();
        let deep = 0.05 * size / round.max(1e-300);
        let near = |s: &[V2; 2]| {
            let d = [s[1][0] - s[0][0], s[1][1] - s[0][1]];
            let l = d[0].hypot(d[1]).max(1e-300);
            let k = (1e-3 * l).min(deep) / l;
            [0.5 * (s[0][0] + s[1][0]) - k * d[1], 0.5 * (s[0][1] + s[1][1]) + k * d[0]]
        };
        let inside = |l: &[[V2; 2]], p: V2| l.iter().filter(|s| (s[0][1] > p[1]) != (s[1][1] > p[1]) && s[0][0] + (p[1] - s[0][1]) / (s[1][1] - s[0][1]) * (s[1][0] - s[0][0]) > p[0]).count() % 2 == 1;
        let band: Vec<[V2; 2]> = b.rim.iter().map(|&c| [self.uv[c as usize], self.uv[self.m.next[c as usize] as usize]]).filter(|s| s[0][1].max(s[1][1]) >= lo[1] && s[0][1].min(s[1][1]) <= hi[1]).collect();
        if own.iter().any(|s| inside(&band, near(s))) {
            return false;
        }
        !rest.iter().any(|s| inside(&all, near(s)))
    }

    /// 接縫上第 i 條邊的起點：大片那邊留的角度，比小塊自己的角度大多少。開頭（沒有前一條邊）是 0。
    fn gaps(&self, faces: &[u32], chain: &[u32], closed: bool, id: &HashMap<u32, usize>) -> Vec<f64> {
        let m = self.m;
        let mut angle: HashMap<usize, f64> = HashMap::default();
        for &f in faces {
            for c in m.corners(f) {
                let p = m.p[m.v[c] as usize];
                let (a, b) = (sub(m.p[m.v[m.next[c] as usize] as usize], p), sub(m.p[m.v[m.prev[c] as usize] as usize], p));
                *angle.entry(id[&(c as u32)]).or_default() += (dot(a, b) / (len(a) * len(b)).max(1e-300)).clamp(-1.0, 1.0).acos();
            }
        }
        let dir = |c: u32| {
            let t = self.m.twin[c as usize];
            let (a, b) = (self.uv[m.next[t as usize] as usize], self.uv[t as usize]);
            [b[0] - a[0], b[1] - a[1]]
        };
        (0..chain.len()).map(|j| {
            if j == 0 && !closed {
                return 0.0;
            }
            let (a, b) = (dir(chain[(j + chain.len() - 1) % chain.len()]), dir(chain[j]));
            let turn = (a[0] * b[1] - a[1] * b[0]).atan2(a[0] * b[0] + a[1] * b[1]);
            std::f64::consts::PI - turn - angle[&id[&chain[j]]]
        }).collect()
    }

    /// 在對不上的折角斷開，長的排前面。
    fn runs(&self, faces: &[u32], chain: &[u32], closed: bool, most: f64) -> Vec<Vec<u32>> {
        let (_, id, _) = self.number(faces, false);
        let gaps = self.gaps(faces, chain, closed, &id);
        let n = chain.len();
        let breaks: Vec<usize> = (0..n).filter(|&j| gaps[j].abs() > most).collect();
        if breaks.is_empty() {
            return Vec::new();
        }
        let from = if closed { breaks[0] } else { 0 };
        let mut out: Vec<Vec<u32>> = vec![Vec::new()];
        for k in 0..n {
            let j = (from + k) % n;
            if k > 0 && breaks.contains(&j) {
                out.push(Vec::new());
            }
            out.last_mut().unwrap().push(chain[j]);
        }
        out.sort_by(|x, y| self.length(y).total_cmp(&self.length(x)));
        out.truncate(3);
        out
    }

    /// 折角的地方剪開：沿著小塊裡最短的路，從接縫上的點剪到對面。
    fn snip(&self, faces: &[u32], chain: &[u32], closed: bool) -> Option<Vec<Vec<u32>>> {
        let m = self.m;
        let (_, id, _) = self.number(faces, false);
        let gaps = self.gaps(faces, chain, closed, &id);
        let wide = 2.0 * faces.iter().map(|&f| m.area[f as usize]).sum::<f64>() / self.length(chain).max(1e-300);
        let inside: HashSet<u32> = faces.iter().copied().collect();
        // 每個點接出去的內部邊
        let mut out: HashMap<usize, Vec<u32>> = HashMap::default();
        let mut edge: HashSet<usize> = HashSet::default();
        for &f in faces {
            for c in m.corners(f) {
                let c = c as u32;
                let t = self.m.twin[c as usize];
                if t != NONE && inside.contains(&m.face[t as usize]) && self.joined(c) {
                    out.entry(id[&c]).or_default().push(c);
                } else {
                    edge.insert(id[&c]);
                    edge.insert(id[&m.next[c as usize]]);
                }
            }
        }
        let on: HashSet<usize> = chain.iter().flat_map(|c| [id[c], id[&m.next[*c as usize]]]).collect();
        let mut cut: HashSet<u32> = HashSet::default();
        for i in 0..chain.len() {
            let j = (i + 1) % chain.len();
            if j == 0 && !closed {
                break;
            }
            let v = id[&chain[j]];
            // 要的角度比小塊本來的角度大很多，硬接會把外側撐開
            if gaps[j] < knob("SNIP", 0.35) {
                continue;
            }
            // 從 v 走到對面的邊
            let mut far: HashMap<usize, (f64, u32)> = HashMap::from_iter([(v, (0.0, NONE))]);
            let mut open = vec![v];
            let mut end = None;
            while let Some(k) = (0..open.len()).min_by(|&a, &b| far[&open[a]].0.total_cmp(&far[&open[b]].0)) {
                let u = open.swap_remove(k);
                let d = far[&u].0;
                if d > 4.0 * wide {
                    break;
                }
                if u != v && edge.contains(&u) {
                    if on.contains(&u) { continue }
                    end = Some(u);
                    break;
                }
                for &c in out.get(&u).into_iter().flatten() {
                    let w = id[&m.next[c as usize]];
                    let e = d + m.elen[c as usize];
                    if far.get(&w).map_or(true, |x| e < x.0) {
                        far.insert(w, (e, c));
                        if !open.contains(&w) { open.push(w) }
                    }
                }
            }
            let mut u = end?;
            while far[&u].1 != NONE {
                let c = far[&u].1;
                cut.insert(c);
                cut.insert(self.m.twin[c as usize]);
                u = id[&c];
            }
        }
        if cut.is_empty() {
            return None;
        }
        // 剪開後的各塊
        let mut seen = HashSet::default();
        let mut parts = Vec::new();
        for &f in faces {
            if !seen.insert(f) {
                continue;
            }
            let mut l = vec![f];
            let mut k = 0;
            while k < l.len() {
                for c in m.corners(l[k]).map(|c| c as u32).filter(|c| !cut.contains(c) && self.joined(*c)) {
                    let g = m.face[self.m.twin[c as usize] as usize];
                    if inside.contains(&g) && seen.insert(g) {
                        l.push(g);
                    }
                }
                k += 1;
            }
            parts.push(l);
        }
        (parts.len() > 1).then_some(parts)
    }

    /// 這塊小到可以多扭一點嗎？回傳可以接受的平均拉伸；None 是這塊不該貼。
    fn allow(&self, a: &Piece, b: &Piece, chain: &[u32]) -> Option<f64> {
        let long = self.length(chain);
        let share = long / a.round;
        // 美術師多半會在這裡切的，只接零星的碎片
        let like = chain.iter().map(|&c| self.m.like[c as usize] * self.m.elen[c as usize]).sum::<f64>() / long.max(1e-300);
        let z = self.zone[a.faces[0] as usize];
        let part = (a.area / self.size[&z]).max(0.3 * a.area / self.total);
        let thin = 2.0 * a.area / a.round.max(1e-300) / b.area.sqrt();
        let much = a.area > knob("ATB", 0.35) * b.area;
        // 很細的長條：倒角、板子的厚度、洞的邊
        let slim = thin < knob("ATW", 0.035) || 4.0 * a.area / (a.round * a.round) < knob("ATR", 0.08);
        let whole = a.area / self.total;
        let limit = if much && whole >= knob("ATS", 0.01) {
            return None;
        } else if !much && part < 0.3 * knob("AT0", 0.0005) && share > 0.15 {
            knob("ALT", 1.5)
        } else if !much && part < knob("AT0", 0.0005) && share > 0.15 {
            knob("AL0", 1.3)
        } else if !much && part < knob("AT1", 0.003) && share > 0.2 {
            knob("AL1", 1.15)
        } else if like > knob("ATL", 3.0) {
            return None;
        } else if !much && slim && share > 0.35 {
            knob("AL2", 1.06)
        } else if whole < knob("ATS", 0.01) && share > 0.2 {
            // 整個模型裡的小零件：完全不會扭的才接，例如小盒子的各面
            knob("AL3", 1.03)
        } else {
            return None;
        };
        Some(limit)
    }

    /// 試著把 a 貼到旁邊的某一片。
    fn attach(&mut self, a: u32) -> Option<u32> {
        let p = self.pieces[a as usize].take()?;
        let z = self.zone[p.faces[0] as usize];
        let mut near: BTreeMap<u32, f64> = BTreeMap::new();
        for &c in &p.rim {
            let t = self.m.twin[c as usize];
            if t != NONE {
                let g = self.m.face[t as usize] as usize;
                if self.zone[g] == z && self.of[g] != a {
                    *near.entry(self.of[g]).or_default() += self.m.elen[c as usize];
                }
            }
        }
        let mut list: Vec<(u32, f64)> = near.into_iter().collect();
        // 貼得越長越好；一樣長就貼大片的
        let key = |x: &(u32, f64)| x.1 * (1.0 + 0.1 * (self.pieces[x.0 as usize].as_ref().map_or(0.0, |b| b.area) / self.total).sqrt());
        list.sort_by(|x, y| key(y).total_cmp(&key(x)).then(x.0.cmp(&y.0)));
        for &(b, _) in list.iter().take(4) {
            let mut chains = self.chains(&p, b);
            chains.sort_by(|x, y| self.length(&y.0).total_cmp(&self.length(&x.0)));
            for (chain, closed) in chains.iter().take(2) {
                let share = self.length(chain) / p.round;
                let q = self.pieces[b as usize].as_ref().unwrap();
                let Some(limit) = self.allow(&p, q, chain) else {
                    self.say(&p, q, share, "不該貼");
                    continue;
                };
                if !self.tried.insert((a, b, p.faces.len() as u32, chain[0], chain.len() as u32, limit.to_bits())) {
                    continue;
                }
                let q = self.pieces[b as usize].as_ref().unwrap();
                // 大半條都對得上，只有兩端的小倒角轉彎：只貼對得上的那段，一點都不用扭
                if let Some(run) = self.runs(&p.faces, chain, *closed, 0.1).into_iter().next().filter(|r| self.length(r) > 0.6 * self.length(chain)) {
                    if let Some(fit) = self.fit(&p.faces, &run, false, limit).filter(|x| x.mean < 1.004 && x.reach <= knob("ATF", 1.2) && self.clear(x, q, &run)) {
                        self.join(p.faces.clone(), fit, b, &run);
                        return Some(b);
                    }
                }
                let inner = p.rim.iter().any(|&c| { let t = self.m.twin[c as usize]; t != NONE && self.of[self.m.face[t as usize] as usize] == a });
                for sew in if inner { &[true, false][..] } else { &[false][..] } {
                    if let Some(fit) = self.fit(&p.faces, chain, *sew, limit) {
                        if fit.mean > limit || fit.worst > (limit - 1.0) * 1.5 || fit.reach > knob("ATF", 1.2) {
                            self.say(&p, q, share, &format!("太扭 {:.2} {:.2} {:.1} {}", fit.mean, fit.worst, fit.reach, sew));
                        } else if self.clear(&fit, q, chain) {
                            self.join(p.faces.clone(), fit, b, chain);
                            return Some(b);
                        } else {
                            self.say(&p, q, share, "壓到");
                        }
                    } else {
                        self.say(&p, q, share, "翻面");
                    }
                }
                // 折角處剪開，一段一段貼
                if let Some(parts) = self.snip(&p.faces, chain, *closed).filter(|l| l.len() <= 24) {
                    if self.flaps(a, b, &p, parts, chain, *closed, limit) {
                        return Some(b);
                    }
                }
                // 只貼對得上的一段
                let list: Vec<(f64, Vec<u32>)> = [(0.1, 1.004), (knob("SNIP", 0.35), f64::INFINITY)].into_iter().flat_map(|(most, mean)| self.runs(&p.faces, chain, *closed, most).into_iter().map(move |r| (mean, r))).collect();
                for (mean, run) in list {
                    let q = self.pieces[b as usize].as_ref().unwrap();
                    let Some(limit) = self.allow(&p, q, &run) else { continue };
                    let Some(fit) = self.fit(&p.faces, &run, false, limit) else { continue };
                    if fit.mean <= limit.min(mean) && fit.worst <= (limit - 1.0) * 1.5 && fit.reach <= knob("ATF", 1.2) && self.clear(&fit, q, &run) {
                        self.join(p.faces.clone(), fit, b, &run);
                        return Some(b);
                    }
                }
            }
        }
        self.pieces[a as usize] = Some(p);
        None
    }

    /// 剪開的各段都貼到大片 b；有一段貼不上就全部還原。
    #[allow(clippy::too_many_arguments)]
    fn flaps(&mut self, a: u32, b: u32, p: &Piece, parts: Vec<Vec<u32>>, chain: &[u32], closed: bool, limit: f64) -> bool {
        let home: HashMap<u32, usize> = parts.iter().enumerate().flat_map(|(i, l)| l.iter().map(move |&f| (f, i))).collect();
        let mut each: Vec<Vec<u32>> = vec![Vec::new(); parts.len()];
        // 整圈的從折角開始排，同一段才會連在一起
        let n = chain.len();
        let of = |i: usize| home[&self.m.face[chain[i % n] as usize]];
        let from = if closed { (0..n).find(|&i| of(i) != of(i + n - 1)).unwrap_or(0) } else { 0 };
        (from..from + n).for_each(|i| each[of(i)].push(chain[i % n]));
        if each.iter().any(|l| l.is_empty()) {
            return false;
        }
        let before: Vec<(u32, V2)> = p.faces.iter().flat_map(|&f| self.m.corners(f)).map(|c| (c as u32, self.uv[c])).collect();
        let first = self.pieces.len() as u32;
        for (i, l) in parts.iter().enumerate() {
            l.iter().for_each(|&f| self.of[f as usize] = first + i as u32);
        }
        let mark = self.log.len();
        for (l, c) in parts.iter().zip(&each) {
            let fit = self.fit(l, c, false, limit).filter(|x| x.mean <= limit && x.worst <= (limit - 1.0) * 1.5 && x.reach <= knob("ATF", 1.2));
            let Some(fit) = fit.filter(|x| self.clear(x, self.pieces[b as usize].as_ref().unwrap(), c)) else {
                self.undo(mark);
                before.into_iter().for_each(|(c, u)| self.uv[c as usize] = u);
                p.faces.iter().for_each(|&f| self.of[f as usize] = a);
                return false;
            };
            self.join(l.clone(), fit, b, c);
        }
        true
    }

    #[cfg(feature = "study")]
    fn say(&self, a: &Piece, b: &Piece, share: f64, why: &str) {
        if knob("ATLOG", 0.0) > 0.0 {
            let size = self.size[&self.zone[a.faces[0] as usize]];
            eprintln!("面 {} 佔零件 {:.3}% 佔全部 {:.3}% 寬/大片 {:.3} 大片佔 {:.1}% 貼 {:.2}：{}", a.faces.len(), 100.0 * a.area / size, 100.0 * a.area / self.total, 2.0 * a.area / a.round.max(1e-300) / b.area.sqrt(), 100.0 * b.area / size, share, why);
        }
    }
    #[cfg(not(feature = "study"))]
    fn say(&self, _: &Piece, _: &Piece, _: f64, _: &str) {}

    /// 把大片還原到記錄裡第 mark 筆之前。
    fn undo(&mut self, mark: usize) {
        while self.log.len() > mark {
            let (b, n, rim, area) = self.log.pop().unwrap();
            let round = self.length(&rim);
            // 拆出來的細條又貼到別處去的，整條都會還原，不用管
            let Some(q) = self.pieces[b as usize].as_mut() else { continue };
            q.faces.truncate(n);
            q.rim = rim;
            q.area = area;
            q.round = round;
        }
    }

    /// 倒角連成的細網：攤開後大半是空的，又長又細，很難畫。拆成一條一條，各自貼到旁邊的大片。
    /// 貼不上的留在原本的位置；剩太多片就全部還原。
    fn shatter(&mut self, a: u32) -> bool {
        let p = self.pieces[a as usize].as_ref().unwrap();
        let z = self.zone[p.faces[0] as usize];
        if p.faces.len() < 3 || p.area > 0.06 * self.size[&z] || 4.0 * p.area / (p.round * p.round) > 0.03 {
            return false;
        }
        let points: Vec<V2> = p.rim.iter().map(|&c| self.uv[c as usize]).collect();
        if p.area > knob("WEB", 0.2) * hull(points) {
            return false;
        }
        let p = self.pieces[a as usize].take().unwrap();
        // 一條一條：差不多平的面連在一起
        let inside: HashSet<u32> = p.faces.iter().copied().collect();
        let mut seen = HashSet::default();
        let mut strips: Vec<Vec<u32>> = Vec::new();
        for &f in &p.faces {
            if !seen.insert(f) {
                continue;
            }
            let mut l = vec![f];
            let mut k = 0;
            while k < l.len() {
                for c in self.m.corners(l[k]).filter(|&c| self.m.sharp[c] < 0.12 && self.joined(c as u32)) {
                    let g = self.m.face[self.m.twin[c] as usize];
                    if inside.contains(&g) && seen.insert(g) {
                        l.push(g);
                    }
                }
                k += 1;
            }
            strips.push(l);
        }
        let before: Vec<(u32, V2)> = p.faces.iter().flat_map(|&f| self.m.corners(f)).map(|c| (c as u32, self.uv[c])).collect();
        let (mark, first) = (self.log.len(), self.pieces.len());
        for (i, l) in strips.iter().enumerate() {
            l.iter().for_each(|&f| self.of[f as usize] = (first + i) as u32);
        }
        for l in strips {
            let q = self.piece(l);
            self.pieces.push(q);
        }
        for _ in 0..3 {
            let mut list: Vec<(f64, usize)> = (first..self.pieces.len()).filter_map(|i| self.pieces[i].as_ref().map(|p| (p.area, i))).collect();
            list.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
            let n = list.iter().filter(|x| self.attach(x.1 as u32).is_some()).count();
            if n == 0 {
                break;
            }
        }
        let left: Vec<usize> = (first..self.pieces.len()).filter(|&i| self.pieces[i].is_some()).collect();
        let area: f64 = left.iter().map(|&i| self.pieces[i].as_ref().unwrap().area).sum();
        #[cfg(feature = "study")]
        if knob("WEBLOG", 0.0) > 0.0 {
            eprintln!("網 面 {} 佔 {:.3}% 拆 {} 條 剩 {} 條 剩面積 {:.0}%", p.faces.len(), 100.0 * p.area / self.size[&z], self.pieces.len() - first, left.len(), 100.0 * area / p.area);
            for &i in &left {
                let q = self.pieces[i].as_ref().unwrap();
                eprintln!("   面 {} 佔 {:.4}% 長寬 {:.3} 像切線 {:.1}", q.faces.len(), 100.0 * q.area / self.size[&z], 4.0 * q.area / (q.round * q.round), q.rim.iter().map(|&c| self.m.like[c as usize] * self.m.elen[c as usize]).sum::<f64>() / q.round);
            }
        }
        let ok = left.len() <= 1 || left.len() <= 5 && area < 0.4 * p.area;
        if !ok {
            self.undo(mark);
            self.pieces.truncate(first);
            before.into_iter().for_each(|(c, u)| self.uv[c as usize] = u);
            p.faces.iter().for_each(|&f| self.of[f as usize] = a);
            self.pieces[a as usize] = Some(p);
        }
        ok
    }

    fn join(&mut self, faces: Vec<u32>, fit: Fit, b: u32, chain: &[u32]) {
        fit.uv.iter().for_each(|&(c, u)| self.uv[c as usize] = u);
        faces.iter().for_each(|&f| self.of[f as usize] = b);
        #[cfg(feature = "study")]
        if knob("JLOG", 0.0) > 0.0 {
            let tri = |f: u32| self.m.tris[f as usize].iter().map(|t| t.map(|c| self.uv[c as usize])).collect::<Vec<_>>();
            let inside = |t: &[V2; 3], p: V2| (0..3).all(|k| { let (a, b) = (t[k], t[(k + 1) % 3]); (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 1e-9 * ((b[0] - a[0]).hypot(b[1] - a[1])) });
            let mid = |t: &[V2; 3]| [(t[0][0] + t[1][0] + t[2][0]) / 3.0, (t[0][1] + t[1][1] + t[2][1]) / 3.0];
            let old: Vec<[V2; 3]> = self.pieces[b as usize].as_ref().unwrap().faces.iter().flat_map(|&f| tri(f)).collect();
            let new: Vec<[V2; 3]> = faces.iter().flat_map(|&f| tri(f)).collect();
            if new.iter().any(|t| old.iter().any(|o| inside(o, mid(t)) || inside(t, mid(o)))) {
                eprintln!("疊到了 面 {} 接到 {} 條 {} 網 {}", faces.len(), old.len(), chain.len(), self.log.len());
                eprintln!("  新 {:?}", new.iter().take(6).collect::<Vec<_>>());
                eprintln!("  線 {:?}", chain.iter().map(|&c| [self.uv[c as usize], self.uv[self.m.next[c as usize] as usize]]).collect::<Vec<_>>());
                eprintln!("  外圈 {:?}", self.pieces[b as usize].as_ref().unwrap().rim.iter().map(|&c| [self.uv[c as usize], self.uv[self.m.next[c as usize] as usize]]).collect::<Vec<_>>());
            }
        }
        let gone: HashSet<u32> = chain.iter().map(|&c| self.m.twin[c as usize]).collect();
        let mut q = self.pieces[b as usize].take().unwrap();
        self.log.push((b, q.faces.len(), q.rim.clone(), q.area));
        q.rim.retain(|c| !gone.contains(c));
        q.rim.extend(fit.rim);
        q.area += faces.iter().map(|&f| self.m.area[f as usize]).sum::<f64>();
        q.faces.extend(faces);
        q.round = self.length(&q.rim);
        self.pieces[b as usize] = Some(q);
    }

    /// 從最小的開始，一直貼到沒有東西能貼。回傳每個面的新編號和總共幾片。
    /// 貼過去的面，部位也改成大片的。
    pub fn run(mut self, part: &mut [u32]) -> (Vec<i32>, i32) {
        let mut fresh: HashSet<u32> = (0..self.pieces.len() as u32).collect();
        for _ in 0..6 {
            let mut list: Vec<(f64, u32)> = self.pieces.iter().enumerate().filter_map(|(i, p)| p.as_ref().map(|p| (p.area, i as u32, p.faces[0])))
                .filter(|x| self.zone[x.2 as usize] != 0 && (x.0 < 0.3 * self.size[&self.zone[x.2 as usize]] || x.0 < knob("ATS", 0.01) * self.total)).map(|x| (x.0, x.1)).collect();
            list.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
            let mut now = HashSet::default();
            for (_, a) in list {
                if Instant::now() > self.until {
                    break;
                }
                // 旁邊都沒變過的，上次貼不上，這次也一樣
                let p = self.pieces[a as usize].as_ref().unwrap();
                let moved = fresh.contains(&a) || p.rim.iter().any(|&c| { let t = self.m.twin[c as usize]; t != NONE && { let b = self.of[self.m.face[t as usize] as usize]; fresh.contains(&b) || now.contains(&b) } });
                if moved {
                    if let Some(b) = self.attach(a) {
                        now.insert(b);
                    }
                }
            }
            if now.is_empty() {
                break;
            }
            fresh = now;
        }
        for a in 0..self.pieces.len() as u32 {
            if self.pieces[a as usize].as_ref().is_some_and(|p| self.zone[p.faces[0] as usize] != 0) && Instant::now() < self.until {
                self.shatter(a);
            }
        }
        for p in self.pieces.iter().flatten() {
            let to = part[p.faces[0] as usize];
            p.faces.iter().for_each(|&f| part[f as usize] = to);
        }
        let mut name = HashMap::default();
        let chart = self.of.iter().map(|&c| { let n = name.len() as i32; *name.entry(c).or_insert(n) }).collect();
        (chart, name.len() as i32)
    }
}

/// 這些面平均拉長多少。
pub fn mean(m: &Mesh, uv: &[V2], faces: impl Iterator<Item = u32>) -> f64 {
    let (mut sum, mut area) = (0.0, 0.0);
    for t in faces.flat_map(|f| &m.tris[f as usize]) {
        let Some(f) = flat([0, 1, 2], &t.map(|c| m.p[m.v[c as usize] as usize])) else { continue };
        let s = stretch(&f, &t.map(|c| uv[c as usize])).map_or(20.0, |(a, b)| a.max(1.0 / b).min(20.0));
        sum += f.area * s;
        area += f.area;
    }
    sum / area.max(1e-300)
}

/// 凸包的面積。
fn hull(mut p: Vec<V2>) -> f64 {
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let turn = |a: V2, b: V2, c: V2| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    let half = |l: &mut dyn Iterator<Item = V2>| {
        let mut o: Vec<V2> = Vec::new();
        for q in l {
            while o.len() > 1 && turn(o[o.len() - 2], o[o.len() - 1], q) <= 0.0 {
                o.pop();
            }
            o.push(q);
        }
        o.pop();
        o
    };
    let mut h = half(&mut p.iter().copied());
    h.extend(half(&mut p.iter().rev().copied()));
    (0..h.len()).map(|i| { let (a, b) = (h[i], h[(i + 1) % h.len()]); 0.5 * (a[0] * b[1] - a[1] * b[0]) }).sum::<f64>().abs()
}

/// 點到線段的距離。
fn away(p: V2, s: &[V2; 2]) -> f64 {
    let d = [s[1][0] - s[0][0], s[1][1] - s[0][1]];
    let t = (((p[0] - s[0][0]) * d[0] + (p[1] - s[0][1]) * d[1]) / (d[0] * d[0] + d[1] * d[1]).max(1e-300)).clamp(0.0, 1.0);
    (p[0] - s[0][0] - t * d[0]).hypot(p[1] - s[0][1] - t * d[1])
}

/// 點是不是落在線段中間（不含兩端）。
fn on(p: V2, s: &[V2; 2], eps: f64) -> bool {
    let d = [s[1][0] - s[0][0], s[1][1] - s[0][1]];
    let l = d[0].hypot(d[1]);
    if l <= eps {
        return false;
    }
    let r = [p[0] - s[0][0], p[1] - s[0][1]];
    let t = (r[0] * d[0] + r[1] * d[1]) / l;
    t > eps && t < l - eps && ((r[0] * d[1] - r[1] * d[0]) / l).abs() < eps
}

fn flat(v: [usize; 3], pos: &[V3]) -> Option<Flat> {
    let [a, b, c] = v.map(|i| pos[i]);
    let (ab, ac, bc) = (sub(b, a), sub(c, a), sub(c, b));
    let longest = len(ab).max(len(ac)).max(len(bc));
    if longest <= 0.0 {
        return None;
    }
    let l = len(ab).max(longest * 1e-5);
    let x = dot(ab, ac) / l;
    let y = (dot(ac, ac) - x * x).max(0.0).sqrt().max(longest * 1e-5);
    let area = 0.5 * l * y;
    let p = [[0.0, 0.0], [l, 0.0], [x, y]];
    let w = [0, 1, 2].map(|k| {
        let (o, q, r) = (p[k], p[(k + 1) % 3], p[(k + 2) % 3]);
        (((q[0] - o[0]) * (r[0] - o[0]) + (q[1] - o[1]) * (r[1] - o[1])) / (2.0 * area)).clamp(0.01, 100.0)
    });
    Some(Flat { v, x: p, w, area })
}

/// (大的奇異值, 小的奇異值)；翻面或幾乎壓扁是 None。
fn stretch(t: &Flat, x: &[V2]) -> Option<(f64, f64)> {
    let [a, b, c] = t.v.map(|i| x[i]);
    let (l, cx, cy) = (t.x[1][0], t.x[2][0], t.x[2][1]);
    let p = [(b[0] - a[0]) / l, (b[1] - a[1]) / l];
    let q = [(c[0] - a[0] - p[0] * cx) / cy, (c[1] - a[1] - p[1] * cx) / cy];
    let (u, w) = ((p[0] + q[1]).hypot(p[1] - q[0]), (p[0] - q[1]).hypot(p[1] + q[0]));
    let (s1, s2) = (0.5 * (u + w), 0.5 * (u - w));
    (s2 > 0.05).then_some((s1, s2))
}

/// 釘住的點不動，其他的點輪流：每個三角形轉到最合的角度，再一起找位置（ARAP）。
/// 走到一半還離上限很遠就放棄，回傳 false。
fn settle(tris: &[Flat], pin: &[Option<V2>], x: &mut [V2], limit: f64) -> bool {
    let n = x.len();
    let free: Vec<usize> = (0..n).filter(|&i| pin[i].is_none()).collect();
    if free.is_empty() {
        return true;
    }
    let mean = |x: &[V2]| {
        let (s, a) = tris.iter().fold((0.0, 0.0), |s, t| (s.0 + t.area * stretch(t, x).map_or(4.0, |(a, b)| a.max(1.0 / b).min(4.0)), s.1 + t.area));
        s / a.max(1e-300)
    };
    let mut near: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for t in tris {
        for k in 0..3 {
            let (i, j) = (t.v[(k + 1) % 3], t.v[(k + 2) % 3]);
            near[i].push((j, t.w[k]));
            near[j].push((i, t.w[k]));
        }
    }
    let diag: Vec<f64> = near.iter().map(|l| l.iter().map(|e| e.1).sum::<f64>().max(1e-12)).collect();
    for round in 0..25 {
        if round == 4 && mean(x) > 1.05 + 4.0 * (limit - 1.0) || round == 10 && mean(x) > 1.02 + 2.0 * (limit - 1.0) {
            return false;
        }
        let mut b = vec![[0.0; 2]; n];
        for t in tris {
            let p = t.v.map(|i| x[i]);
            let (mut c, mut s) = (0.0, 0.0);
            for k in 0..3 {
                let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                let (d, e) = ([t.x[j][0] - t.x[i][0], t.x[j][1] - t.x[i][1]], [p[j][0] - p[i][0], p[j][1] - p[i][1]]);
                c += t.w[k] * (d[0] * e[0] + d[1] * e[1]);
                s += t.w[k] * (d[0] * e[1] - d[1] * e[0]);
            }
            let l = c.hypot(s).max(1e-300);
            let (c, s) = (c / l, s / l);
            for k in 0..3 {
                let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                let d = [t.x[i][0] - t.x[j][0], t.x[i][1] - t.x[j][1]];
                let r = [t.w[k] * (c * d[0] - s * d[1]), t.w[k] * (s * d[0] + c * d[1])];
                (0..2).for_each(|q| { b[t.v[i]][q] += r[q]; b[t.v[j]][q] -= r[q]; });
            }
        }
        // 共軛梯度，兩個方向一起
        let apply = |v: &[V2]| -> Vec<V2> {
            let mut o = vec![[0.0; 2]; n];
            for &i in &free {
                let mut a = [diag[i] * v[i][0], diag[i] * v[i][1]];
                near[i].iter().for_each(|&(j, w)| { a[0] -= w * v[j][0]; a[1] -= w * v[j][1]; });
                o[i] = a;
            }
            o
        };
        let ax = apply(x);
        let mut r: Vec<V2> = (0..n).map(|i| if pin[i].is_some() { [0.0; 2] } else { [b[i][0] - ax[i][0], b[i][1] - ax[i][1]] }).collect();
        let mut z: Vec<V2> = (0..n).map(|i| [r[i][0] / diag[i], r[i][1] / diag[i]]).collect();
        let mut d = z.clone();
        let sum = |a: &[V2], b: &[V2], k: usize| a.iter().zip(b).map(|(a, b)| a[k] * b[k]).sum::<f64>();
        let mut rz = [sum(&r, &z, 0), sum(&r, &z, 1)];
        let first = rz[0] + rz[1];
        let mut moved = 0.0f64;
        for _ in 0..(2 * free.len()).min(200) {
            if rz[0] + rz[1] <= 1e-10 * first || first <= 0.0 {
                break;
            }
            let ad = apply(&d);
            for k in 0..2 {
                let q = sum(&d, &ad, k);
                if q <= 1e-300 {
                    continue;
                }
                let a = rz[k] / q;
                for &i in &free {
                    x[i][k] += a * d[i][k];
                    moved = moved.max((a * d[i][k]).abs());
                    r[i][k] -= a * ad[i][k];
                    z[i][k] = r[i][k] / diag[i];
                }
                let new = sum(&r, &z, k);
                let f = new / rz[k].max(1e-300);
                free.iter().for_each(|&i| d[i][k] = z[i][k] + f * d[i][k]);
                rz[k] = new;
            }
        }
        let scale = tris.iter().map(|t| t.area).sum::<f64>().sqrt();
        if moved < 3e-5 * scale {
            break;
        }
    }
    true
}
