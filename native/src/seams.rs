//! 每條邊「美術師會不會在這裡下刀」的線索。
//!
//! 全部用零件自己的大小當單位，放大縮小、轉方向（除了上下前後）都不影響。

use crate::geom::{cross, dot, len, sub, V3};
use crate::unwrap::{Mesh, NONE};
use std::cmp::Ordering;
use crate::geom::{HashMap};
use std::collections::{BTreeMap, BinaryHeap};

/// 線索的數量
pub const N: usize = 63;

fn angle(a: V3, b: V3) -> f64 {
    dot(a, b).clamp(-1.0, 1.0).acos().to_degrees()
}

fn unit(v: V3) -> V3 {
    let l = len(v).max(1e-300);
    v.map(|k| k / l)
}

/// 從邊 c 的中點垂直走進它的面，貼著表面直走。每一步是 (走了多遠, 走進哪個面, 跨過哪條邊)。
pub(crate) fn walk(m: &Mesh, c: usize, reach: f64, out: &mut Vec<(f64, u32, u32)>) {
    let at = |c: usize| m.p[m.v[c] as usize];
    let mut c = c;
    let mut f = m.face[c];
    let along = unit(sub(at(m.next[c] as usize), at(c)));
    let mut d = cross(m.normal[f as usize], along);
    let (a, b) = (at(c), at(m.next[c] as usize));
    let mut p = [0, 1, 2].map(|k| 0.5 * (a[k] + b[k]));
    out.clear();
    out.push((0.0, f, NONE));
    let mut gone = 0.0;
    for _ in 0..96 {
        let side = cross(m.normal[f as usize], d);
        let mut best = (f64::INFINITY, NONE);
        for k in m.corners(f) {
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
        if gone >= reach {
            break;
        }
        if t == NONE {
            out.push((gone, NONE, best.1)); // 走到開口
            break;
        }
        (0..3).for_each(|k| p[k] += d[k] * best.0);
        c = t as usize;
        f = m.face[c];
        let e = unit(sub(at(m.next[c] as usize), at(c)));
        let a = dot(d, e);
        let w = (1.0 - a * a).max(0.0).sqrt();
        let inward = cross(m.normal[f as usize], e);
        d = unit([0, 1, 2].map(|k| a * e[k] + w * inward[k]));
        out.push((gone, f, c as u32));
    }
}

/// 射線用的三角形樹。
struct Rays {
    t: Vec<[V3; 3]>,
    /// 範圍、左邊的孩子（葉子是第一個三角形）、三角形數
    n: Vec<([V3; 2], u32, u32)>,
}

impl Rays {
    fn new(mut t: Vec<[V3; 3]>) -> Rays {
        let mut n = vec![([[0.0; 3]; 2], 0, t.len() as u32)];
        let mut todo = vec![(0usize, 0usize, t.len())];
        while let Some((i, a, b)) = todo.pop() {
            let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for p in t[a..b].iter().flatten() {
                (0..3).for_each(|k| { lo[k] = lo[k].min(p[k]); hi[k] = hi[k].max(p[k]); });
            }
            n[i] = ([lo, hi], a as u32, (b - a) as u32);
            if b - a > 4 {
                let k = (0..3).max_by(|&x, &y| (hi[x] - lo[x]).total_cmp(&(hi[y] - lo[y]))).unwrap();
                let mid = (a + b) / 2;
                t[a..b].select_nth_unstable_by(mid - a, |x, y| (x[0][k] + x[1][k] + x[2][k]).total_cmp(&(y[0][k] + y[1][k] + y[2][k])));
                let l = n.len();
                n.push(([[0.0; 3]; 2], 0, 0));
                n.push(([[0.0; 3]; 2], 0, 0));
                n[i].1 = l as u32;
                n[i].2 = 0;
                todo.push((l, a, mid));
                todo.push((l + 1, mid, b));
            }
        }
        Rays { t, n }
    }

    /// 最近打到多遠；any 只問有沒有打到
    fn hit(&self, o: V3, d: V3, reach: f64, any: bool) -> f64 {
        let inv = d.map(|k| 1.0 / if k.abs() < 1e-12 { 1e-12 } else { k });
        let mut best = reach;
        let mut stack = [0u32; 64];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let (b, l, c) = &self.n[stack[top] as usize];
            let (mut x, mut y) = (0.0f64, best);
            for k in 0..3 {
                let (p, q) = ((b[0][k] - o[k]) * inv[k], (b[1][k] - o[k]) * inv[k]);
                x = x.max(p.min(q));
                y = y.min(p.max(q));
            }
            if x > y {
                continue;
            }
            if *c == 0 {
                stack[top] = *l;
                stack[top + 1] = *l + 1;
                top += 2;
                continue;
            }
            for t in &self.t[*l as usize..(*l + *c) as usize] {
                let (e, f) = (sub(t[1], t[0]), sub(t[2], t[0]));
                let h = cross(d, f);
                let a = dot(e, h);
                if a.abs() < 1e-18 {
                    continue;
                }
                let s = sub(o, t[0]);
                let u = dot(s, h) / a;
                let q = cross(s, e);
                let v = dot(d, q) / a;
                let w = dot(f, q) / a;
                if u >= 0.0 && v >= 0.0 && u + v <= 1.0 && w > 1e-9 && w < best {
                    best = w;
                    if any {
                        return best;
                    }
                }
            }
        }
        best
    }
}

pub(crate) fn root(up: &mut [u32], mut a: u32) -> u32 {
    while up[a as usize] != a {
        up[a as usize] = up[up[a as usize] as usize];
        a = up[a as usize];
    }
    a
}

/// 沿著 c 這條邊的方向，一條接一條往前走，每一步選最直、也夠折的邊。
/// 每個點接出去的邊，照順序串起來。
struct Star {
    /// 點 -> 第一個 item 的編號加一；0 是沒有
    head: Vec<u32>,
    tail: Vec<u32>,
    count: Vec<u32>,
    item: Vec<Ray>,
}

struct Ray {
    corner: u32,
    /// 另一端的點
    to: u32,
    next: u32,
    dir: V3,
}

impl Star {
    fn new(points: usize) -> Star {
        Star { head: vec![0; points], tail: vec![0; points], count: vec![0; points], item: Vec::new() }
    }

    fn add(&mut self, m: &Mesh, at: u32, to: u32, corner: u32) {
        self.item.push(Ray { corner, to, next: 0, dir: unit(sub(m.p[to as usize], m.p[at as usize])) });
        let (i, a) = (self.item.len() as u32, at as usize);
        if self.head[a] == 0 {
            self.head[a] = i;
        } else {
            self.item[self.tail[a] as usize - 1].next = i;
        }
        self.tail[a] = i;
        self.count[a] += 1;
    }

    fn of(&self, v: u32) -> impl Iterator<Item = &Ray> {
        let mut i = self.head[v as usize];
        std::iter::from_fn(move || {
            let r = self.item.get((i as usize).wrapping_sub(1))?;
            i = r.next;
            Some(r)
        })
    }
}

fn follow(m: &Mesh, star: &Star, fit: &dyn Fn(usize) -> bool, c: usize, forward: bool, reach: f64, seen: &mut dyn FnMut(u32, u32, f64)) -> bool {
    let ends = |c: usize| (m.v[c], m.v[m.next[c] as usize]);
    let same = |a: usize, b: usize| a == b || m.twin[a] == b as u32;
    let (a, b) = ends(c);
    let (from, mut at) = if forward { (a, b) } else { (b, a) };
    let (mut now, mut gone) = (c, 0.0);
    let mut d = unit(sub(m.p[at as usize], m.p[from as usize]));
    for _ in 0..256 {
        let mut best = (0.64, NONE, 0);
        let mut way = d;
        for r in star.of(at) {
            let s = dot(d, r.dir);
            if s > best.0 && !same(r.corner as usize, now) && fit(r.corner as usize) {
                best = (s, r.corner, r.to);
                way = r.dir;
            }
        }
        d = way;
        if best.1 == NONE {
            return false;
        }
        now = best.1 as usize;
        if same(now, c) {
            return true;
        }
        gone += m.elen[now];
        seen(now as u32, best.2, best.0.min(1.0).acos().to_degrees());
        if gone > reach {
            return false;
        }
        at = best.2;
    }
    false
}

/// 一個零件裡每條內部邊的線索。回傳 (面角, 線索)，面角取比較小的那一個。
/// limbs 是照規則分出來的身體部位，prop 是規則覺得像不像道具。
/// quick：面很多的時候，平順的地方隔一條才算一條。沒算的邊排在最後面，由呼叫的人照旁邊的補。
pub fn features(m: &Mesh, faces: &[u32], limbs: &[u32], prop: bool, quick: bool) -> (Vec<u32>, Vec<[f32; N]>) {
    let area: f64 = faces.iter().map(|&f| m.area[f as usize]).sum::<f64>().max(1e-300);
    let size = area.sqrt();
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let mut star = Star::new(m.p.len());
    let mut vn = vec![[0.0; 3]; m.p.len()];
    let mut edges = Vec::new();
    let mut bend = vec![0.0; m.v.len()];
    let (mut open, mut wire) = (0.0, 0.0);
    for &f in faces {
        for c in m.corners(f) {
            let p = m.p[m.v[c] as usize];
            (0..3).for_each(|k| { lo[k] = lo[k].min(p[k]); hi[k] = hi[k].max(p[k]); });
            let n = &mut vn[m.v[c] as usize];
            (0..3).for_each(|k| n[k] += m.normal[f as usize][k] * m.area[f as usize]);
            let t = m.twin[c];
            if t == NONE {
                open += m.elen[c];
            } else {
                bend[c] = angle(m.normal[f as usize], m.normal[m.face[t as usize] as usize]);
                if (c as u32) < t {
                    edges.push(c as u32);
                    wire += m.elen[c];
                }
            }
            if t == NONE || (c as u32) < t {
                let (a, b) = (m.v[c], m.v[m.next[c] as usize]);
                star.add(m, a, b, c as u32);
                star.add(m, b, a, c as u32);
            }
        }
    }
    let box_ = [0, 1, 2].map(|k| (hi[k] - lo[k]).max(1e-9));
    let mut order = box_;
    order.sort_unstable_by(f64::total_cmp);
    // 每條邊在這個零件裡算多折
    let mut rank = edges.clone();
    rank.sort_unstable_by(|&a, &b| bend[a as usize].total_cmp(&bend[b as usize]).then(a.cmp(&b)));
    let mut place = vec![0.0; m.v.len()];
    let mut run = 0.0;
    for &c in &rank {
        run += m.elen[c as usize];
        place[c as usize] = run / wire.max(1e-300);
    }
    let share = |t: f64| edges.iter().filter(|&&c| bend[c as usize] >= t).map(|&c| m.elen[c as usize]).sum::<f64>() / size;
    let hard = [20.0, 40.0, 70.0].map(share);
    // 從折超過某個角度的邊切開，兩邊各是多大一塊
    let mut index = vec![0u32; m.area.len()];
    faces.iter().enumerate().for_each(|(i, &f)| index[f as usize] = i as u32);
    let floods: Vec<(f64, Vec<f64>, Vec<u32>)> = [12.0, 25.0, 38.0, 52.0, 70.0].iter().map(|&t| {
        let mut up: Vec<u32> = (0..faces.len() as u32).collect();
        for &c in &edges {
            if bend[c as usize] < t {
                let (a, b) = (index[m.face[c as usize] as usize], index[m.face[m.twin[c as usize] as usize] as usize]);
                let (a, b) = (root(&mut up, a), root(&mut up, b));
                up[a.max(b) as usize] = a.min(b);
            }
        }
        let mut sum = vec![0.0; faces.len()];
        let home: Vec<u32> = (0..faces.len() as u32).map(|i| root(&mut up, i)).collect();
        faces.iter().enumerate().for_each(|(i, &f)| sum[home[i] as usize] += m.area[f as usize] / area);
        (t, sum, home)
    }).collect();
    // 每個點有多開闊（四周射線有多少打得出去）、裡面有多厚
    let tris = faces.iter().flat_map(|&f| &m.tris[f as usize]).map(|t| t.map(|c| m.p[m.v[c as usize] as usize])).collect();
    let rays = Rays::new(tris);
    let dirs: Vec<V3> = (0..36).map(|i| {
        let y = 1.0 - 2.0 * (i as f64 + 0.5) / 36.0;
        let (r, a) = ((1.0 - y * y).sqrt(), 2.399963229728653 * i as f64);
        [r * a.cos(), y, r * a.sin()]
    }).collect();
    let mut verts: Vec<u32> = faces.iter().flat_map(|&f| m.corners(f)).map(|c| m.v[c]).collect();
    verts.sort_unstable();
    verts.dedup();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    let look = |v: u32| {
        let n = unit(vn[v as usize]);
        let p = m.p[v as usize];
        let o = [0, 1, 2].map(|k| p[k] + 2e-3 * size * n[k]);
        let (mut free, mut all) = (0.0, 0.0);
        for &d in &dirs {
            let w = dot(d, n);
            if w > 0.1 {
                all += w;
                free += w * (rays.hit(o, d, 4.0 * size, true) / (4.0 * size)).min(1.0).floor();
            }
        }
        let q = [0, 1, 2].map(|k| p[k] - 2e-3 * size * n[k]);
        (free / f64::max(all, 1e-9), rays.hit(q, n.map(|k| -k), size, false) / size)
    };
    let (mut open_, mut thick) = (vec![0.0; m.p.len()], vec![0.0; m.p.len()]);
    std::thread::scope(|s| {
        let jobs: Vec<_> = verts.chunks(verts.len().div_ceil(threads).max(1)).map(|l| s.spawn(|| l.iter().map(|&v| (v, look(v))).collect::<Vec<_>>())).collect();
        for (v, (a, b)) in jobs.into_iter().flat_map(|j| j.join().unwrap()) {
            open_[v as usize] = a;
            thick[v as usize] = b;
        }
    });
    let seen = |v: u32| (open_[v as usize], thick[v as usize]);
    // 每個點缺多少角度（尖的地方是正的，馬鞍面是負的）、離整個形狀的中央多遠
    let mut lack = vec![0.0; m.p.len()];
    verts.iter().for_each(|&v| lack[v as usize] = 360.0);
    for &f in faces {
        for c in m.corners(f) {
            let q = |c: u32| m.p[m.v[c as usize] as usize];
            let (a, b) = (unit(sub(q(m.next[c]), q(c as u32))), unit(sub(q(m.prev[c]), q(c as u32))));
            lack[m.v[c] as usize] -= angle(a, b);
            if m.twin[c] == NONE {
                lack[m.v[c] as usize] -= 180.0;
            }
        }
    }
    let middle = centrality(m, &star, &verts, &m.elen, size);
    let ways = faces.iter().map(|&f| limbs[f as usize]).collect::<crate::geom::HashSet<u32>>().len() as f64;
    let one = |c: usize, path: &mut [Vec<(f64, u32, u32)>; 2]| {
        let t = m.twin[c] as usize;
        let (f, g) = (m.face[c] as usize, m.face[t] as usize);
        let (n0, n1) = (m.normal[f], m.normal[g]);
        let (a, b) = (m.p[m.v[c] as usize], m.p[m.v[m.next[c] as usize] as usize]);
        let along = sub(b, a);
        let sign = |x: V3, y: V3| if dot(cross(x, y), along) < 0.0 { -1.0 } else { 1.0 };
        let mid = [0, 1, 2].map(|k| (0.5 * (a[k] + b[k]) - lo[k]) / box_[k]);
        let n = unit([0, 1, 2].map(|k| n0[k] + n1[k]));
        let mut x = [0f32; N];
        let mut i = 0;
        let mut put = |v: f64| { x[i] = v as f32; i += 1; };
        put(bend[c]);
        put(bend[c] * sign(n0, n1));
        put(place[c]);
        put(m.elen[c] / size);
        // 往兩邊走出去一段距離後，兩邊的面差幾度
        walk(m, c, 0.5 * size, &mut path[0]);
        walk(m, t, 0.5 * size, &mut path[1]);
        let far = |p: &[(f64, u32, u32)], d: f64| p.iter().rev().find(|q| q.0 <= d && q.1 != NONE).map_or(n, |q| m.normal[q.1 as usize]);
        for d in [0.01, 0.02, 0.04, 0.08, 0.16, 0.32] {
            let (p, q) = (far(&path[0], d), far(&path[1], d));
            put(angle(p, q) * sign(p, q));
        }
        // 每一邊自己轉了多少
        for d in [0.04, 0.12] {
            let (p, q) = (angle(n0, far(&path[0], d)), angle(n1, far(&path[1], d)));
            put(p.min(q));
            put(p.max(q));
        }
        // 走多遠還是平的；走多遠碰到下一條差不多折的邊；走多遠碰到開口
        let flat = |p: &[(f64, u32, u32)], n: V3| p.iter().find(|q| q.1 == NONE || angle(n, m.normal[q.1 as usize]) > 10.0).map_or(0.5, |q| q.0 / size);
        let (p, q) = (flat(&path[0], n0), flat(&path[1], n1));
        put(p.min(q));
        put(p.max(q));
        let next = |p: &[(f64, u32, u32)]| p.iter().skip(1).find(|q| q.1 != NONE && bend[q.2 as usize] > (0.7 * bend[c]).max(15.0)).map_or(0.5, |q| q.0 / size);
        let (p, q) = (next(&path[0]), next(&path[1]));
        put(p.min(q));
        put(p.max(q));
        let edge = |p: &[(f64, u32, u32)]| p.last().filter(|q| q.1 == NONE).map_or(0.5, |q| q.0 / size);
        put(edge(&path[0]).min(edge(&path[1])));
        let top = |p: &[(f64, u32, u32)], d: f64| p.iter().skip(1).filter(|q| q.1 != NONE && q.0 <= d * size).map(|q| bend[q.2 as usize]).fold(0.0, f64::max);
        for d in [0.03, 0.1] {
            let (p, q) = (top(&path[0], d), top(&path[1], d));
            put(p.min(q));
            put(p.max(q));
        }
        // 這條折線有多長、有沒有繞一圈、彎了多少
        let (mut long, mut sum, mut low, mut turn) = (m.elen[c], bend[c] * m.elen[c], bend[c], 0.0);
        let mut round = false;
        for way in [true, false] {
            if !round {
                round = follow(m, &star, &|k| bend[k] >= 0.6 * bend[c], c, way, 4.0 * size, &mut |k, _, a| {
                    let k = k as usize;
                    long += m.elen[k];
                    sum += bend[k] * m.elen[k];
                    low = low.min(bend[k]);
                    turn += a;
                });
            }
        }
        put(long / size);
        put(round as i32 as f64);
        put(sum / long);
        put(low);
        put(turn);
        for (t, sum, home) in &floods {
            let (a, b) = (home[index[f] as usize], home[index[g] as usize]);
            put(if bend[c] < *t { -2.0 } else if a == b { -1.0 } else { sum[a as usize].min(sum[b as usize]) });
        }
        let (s, u) = (seen(m.v[c]), seen(m.v[m.next[c] as usize]));
        put(0.5 * (s.0 + u.0));
        put(s.0.min(u.0));
        put(0.5 * (s.1 + u.1));
        // 位置和方向：美術師會把縫藏在下面、後面、內側
        put(n[1]);
        put(n[2]);
        put(n[0].abs());
        put((mid[0] - 0.5).abs());
        put(mid[1]);
        put(mid[2]);
        let e = unit(along);
        put(e[1].abs());
        put(e[0].abs());
        // 整個零件是什麼樣子
        put((faces.len() as f64).log10());
        put(order[0] / order[2]);
        put(order[1] / order[2]);
        put(size / order[2]);
        put(open / size);
        hard.iter().for_each(|&h| put(h));
        let (va, vb) = (m.v[c], m.v[m.next[c] as usize]);
        let (k, l) = (lack[va as usize], lack[vb as usize]);
        put(k + l);
        put(k.abs().max(l.abs()));
        // 順著這條邊往前後走，表面自己彎多少
        for d in [0.06, 0.2] {
            let mut end = [va, vb];
            for (i, way) in [(0, false), (1, true)] {
                let mut gone = 0.0;
                follow(m, &star, &|_| true, c, way, d * size, &mut |k, v, _| {
                    gone += m.elen[k as usize];
                    if gone <= d * size {
                        end[i] = v;
                    }
                });
            }
            put(angle(unit(vn[end[0] as usize]), unit(vn[end[1] as usize])));
        }
        put((limbs[f] != limbs[g]) as i32 as f64);
        put(prop as i32 as f64);
        put(ways);
        let (k, l) = (middle[va as usize], middle[vb as usize]);
        put(0.5 * (k + l));
        put((k - l).abs() / (m.elen[c] / size).max(1e-6));
        put(m.p[va as usize].iter().zip(m.p[vb as usize]).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / m.elen[c].max(1e-300));
        put(star.count[va as usize].max(star.count[vb as usize]) as f64);
        x
    };
    let mut asked = edges.len();
    if quick && faces.len() > crate::unwrap::knob("QF", 20000.0) as usize {
        let (mut own, rest): (Vec<(usize, u32)>, Vec<(usize, u32)>) = edges.iter().copied().enumerate().partition(|&(i, c)| {
            // 旁邊有折邊的都要算，不然補出來的會把折邊的判斷帶到平順的地方
            i % 2 == 0 || [c, m.twin[c as usize]].iter().any(|&c| m.corners(m.face[c as usize]).any(|k| m.twin[k] == NONE || bend[k] > 5.0))
        });
        asked = own.len();
        own.extend(rest);
        edges = own.into_iter().map(|x| x.1).collect();
    }
    let todo = &edges[..asked];
    let out = std::thread::scope(|s| {
        let jobs: Vec<_> = todo.chunks(todo.len().div_ceil(threads).max(1)).map(|l| s.spawn(|| {
            let mut path = [Vec::new(), Vec::new()];
            l.iter().map(|&c| one(c as usize, &mut path)).collect::<Vec<_>>()
        })).collect();
        jobs.into_iter().flat_map(|j| j.join().unwrap()).collect()
    });
    (edges, out)
}

/// 每個點到其他地方平均多遠（最中央是 0，最末端是 1）。
fn centrality(m: &Mesh, star: &Star, verts: &[u32], elen: &[f64], size: f64) -> Vec<f64> {
    let from = |s: u32| {
        let mut d = vec![0.0; m.p.len()];
        let mut done = vec![false; m.p.len()];
        let mut heap = BinaryHeap::from([Link { key: 0.0, a: s, b: 0 }]);
        while let Some(x) = heap.pop() {
            if std::mem::replace(&mut done[x.a as usize], true) {
                continue;
            }
            d[x.a as usize] = -x.key;
            for r in star.of(x.a) {
                if !done[r.to as usize] {
                    heap.push(Link { key: x.key - elen[r.corner as usize], a: r.to, b: 0 });
                }
            }
        }
        (d, done)
    };
    // 挑幾個散得最開的點當代表
    let mut sum = vec![0.0; m.p.len()];
    let mut near = vec![0.0; m.p.len()];
    verts.iter().for_each(|&v| near[v as usize] = f64::INFINITY);
    let mut s = verts[0];
    for round in 0..9 {
        let (d, done) = from(s);
        let mut far = (-1.0, s);
        for &v in verts {
            let i = v as usize;
            let k = if done[i] { d[i] } else { 2.0 * size };
            if round > 0 {
                sum[i] += k;
                near[i] = f64::min(near[i], k);
            }
            let n = if round > 0 { near[i] } else { k };
            if n > far.0 {
                far = (n, v);
            }
        }
        s = far.1;
    }
    let (lo, hi) = verts.iter().fold((f64::INFINITY, 0.0f64), |a, &v| (a.0.min(sum[v as usize]), a.1.max(sum[v as usize])));
    verts.iter().for_each(|&v| sum[v as usize] = (sum[v as usize] - lo) / (hi - lo).max(1e-12));
    sum
}

#[derive(Clone, Copy)]
pub(crate) struct Link {
    pub key: f64,
    pub a: u32,
    pub b: u32,
}
impl PartialEq for Link {
    fn eq(&self, o: &Link) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Link {}
impl PartialOrd for Link {
    fn partial_cmp(&self, o: &Link) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Link {
    fn cmp(&self, o: &Link) -> Ordering {
        self.key.total_cmp(&o.key).then(o.a.cmp(&self.a)).then(o.b.cmp(&self.b))
    }
}

/// 從最不像切線的地方開始把面接起來，直到剩下的界線整條看起來都像切線。
/// score 是每條邊像切線的程度，超過 limit 才值得切。回傳每個面屬於第幾塊。
/// extra 是多分一塊的代價（和整體大小成比例），越大越不會為了一小段邊分開。
fn grow(m: &Mesh, faces: &[u32], edges: &[u32], score: &[f64], limit: f64, extra: f64) -> Vec<u32> {
    let extra = extra * faces.iter().map(|&f| m.area[f as usize]).sum::<f64>().sqrt();
    let index: HashMap<u32, u32> = faces.iter().enumerate().map(|(i, &f)| (f, i as u32)).collect();
    let ends = |c: u32| (index[&m.face[c as usize]], index[&m.face[m.twin[c as usize] as usize]]);
    let n = faces.len();
    // 兩塊之間的界線：長度 × (limit - 像切線的程度)，正的就值得接
    let mut near: Vec<BTreeMap<u32, f64>> = vec![BTreeMap::new(); n];
    for (&c, &z) in edges.iter().zip(score) {
        let (a, b) = ends(c);
        if a != b {
            let k = m.elen[c as usize] * (limit - z);
            *near[a as usize].entry(b).or_default() += k;
            *near[b as usize].entry(a).or_default() += k;
        }
    }
    let mut up: Vec<u32> = (0..n as u32).collect();
    let mut heap: BinaryHeap<Link> = BinaryHeap::new();
    for a in 0..n as u32 {
        heap.extend(near[a as usize].range(a + 1..).filter(|q| *q.1 + extra > 0.0).map(|(&b, &key)| Link { key, a, b }));
    }
    while let Some(x) = heap.pop() {
        // 界線後來變過的，會用新的分數再排一次，舊的跳過
        if near[x.a as usize].get(&x.b) != Some(&x.key) {
            continue;
        }
        let (a, b) = if near[x.a as usize].len() >= near[x.b as usize].len() { (x.a, x.b) } else { (x.b, x.a) };
        near[a as usize].remove(&b);
        up[b as usize] = a;
        // 只有原本和 b 相鄰的界線會變，大塊的其他鄰居不用重排
        for (g, k) in std::mem::take(&mut near[b as usize]) {
            if g != a {
                near[g as usize].remove(&b);
                let e = near[a as usize].entry(g).or_default();
                *e += k;
                let key = *e;
                near[g as usize].insert(a, key);
                if key + extra > 0.0 {
                    heap.push(Link { key, a, b: g });
                }
            }
        }
    }
    (0..n as u32).map(|i| root(&mut up, i)).collect()
}

/// 分塊：接起來，再把倒角和太不值得的切口收掉。參數和 grow 一樣，crisp 是有倒角的道具（不是身體）。
pub fn regions(m: &Mesh, faces: &[u32], edges: &[u32], score: &[f64], limit: f64, extra: f64, crisp: bool) -> Vec<u32> {
    let index: HashMap<u32, u32> = faces.iter().enumerate().map(|(i, &f)| (f, i as u32)).collect();
    let ends = |c: u32| (index[&m.face[c as usize]], index[&m.face[m.twin[c as usize] as usize]]);
    let n = faces.len();
    let mut score = score.to_vec();
    if crisp {
        bevels(m, faces, edges, &mut score);
    }
    let score = &score[..];
    let mut up = grow(m, faces, edges, score, limit, extra);
    strips(m, faces, edges, score, &index, &mut up);
    let mut home: Vec<u32> = (0..n as u32).map(|i| root(&mut up, i)).collect();
    // 只分成兩塊、中間又不太像切線的（髮束、葉子），整個攤成一片就好
    let left: Vec<u32> = (0..n as u32).filter(|&i| home[i as usize] == i).collect();
    if let [a, _] = left[..] {
        let split = edges.iter().zip(score).filter(|(&c, _)| { let (a, b) = ends(c); home[a as usize] != home[b as usize] });
        if split.map(|(&c, &z)| z * m.elen[c as usize]).sum::<f64>() < 0.0 {
            home.iter_mut().for_each(|h| *h = a);
        }
    }
    home
}

/// 倒角有兩條平行的長邊，美術師只會挑一條切，所以每一條單獨看都不太像。
/// 兩條加起來很像的話，算在比較像的那一條上。
fn bevels(m: &Mesh, faces: &[u32], edges: &[u32], score: &mut [f64]) {
    let wide = crate::unwrap::knob("BEVEL", 0.04) * faces.iter().map(|&f| m.area[f as usize]).sum::<f64>().sqrt();
    let index: HashMap<u32, u32> = faces.iter().enumerate().map(|(i, &f)| (f, i as u32)).collect();
    let home = grow(m, faces, edges, score, crate::unwrap::knob("EASY", -1.5), 0.0);
    let ends = |c: u32| (home[index[&m.face[c as usize]] as usize], home[index[&m.face[m.twin[c as usize] as usize]] as usize]);
    let mut area: HashMap<u32, f64> = HashMap::default();
    let mut rim: HashMap<u32, f64> = HashMap::default();
    let mut near: BTreeMap<u32, BTreeMap<u32, (f64, f64)>> = BTreeMap::new();
    for (i, &f) in faces.iter().enumerate() {
        *area.entry(home[i]).or_default() += m.area[f as usize];
        *rim.entry(home[i]).or_default() += m.corners(f).filter(|&c| m.twin[c] == NONE).map(|c| m.elen[c]).sum::<f64>();
    }
    for (&c, &z) in edges.iter().zip(score.iter()) {
        let (a, b) = ends(c);
        if a != b {
            let l = m.elen[c as usize];
            for (a, b) in [(a, b), (b, a)] {
                *rim.get_mut(&a).unwrap() += l;
                let e = near.entry(a).or_default().entry(b).or_default();
                *e = (e.0 + l, e.1 + l * z);
            }
        }
    }
    let mut change: HashMap<(u32, u32), f64> = HashMap::default();
    for (&a, l) in near.iter().filter(|q| 2.0 * area[q.0] < wide * rim[q.0]) {
        let mut side: Vec<(f64, u32)> = l.iter().filter(|q| q.1 .0 > 0.25 * rim[&a]).map(|(&b, e)| (e.1 / e.0, b)).collect();
        side.sort_unstable_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
        if let [(x, b), (y, d), ..] = side[..] {
            let p = 1.0 / (1.0 + (-x).exp()) + 1.0 / (1.0 + (-y).exp());
            if x < 0.5 && p > 0.5 {
                let p = p.min(0.95);
                change.insert((a.min(b), a.max(b)), (p / (1.0 - p)).ln() - x);
                change.insert((a.min(d), a.max(d)), -6.0);
            }
        }
    }
    for (&c, z) in edges.iter().zip(score.iter_mut()) {
        let (a, b) = ends(c);
        *z += change.get(&(a.min(b), a.max(b))).copied().unwrap_or(0.0);
    }
}

/// 倒角、滾邊這種細長條，除非兩條長邊都非常像切線，不然跟著比較平順的那一邊，不要自己一條。
fn strips(m: &Mesh, faces: &[u32], edges: &[u32], score: &[f64], index: &HashMap<u32, u32>, up: &mut [u32]) {
    let size = faces.iter().map(|&f| m.area[f as usize]).sum::<f64>().sqrt();
    let n = faces.len();
    let (mut area, mut rim) = (vec![0.0; n], vec![0.0; n]);
    let mut near: Vec<BTreeMap<u32, (f64, f64)>> = vec![BTreeMap::new(); n];
    for (i, &f) in faces.iter().enumerate() {
        let a = root(up, i as u32) as usize;
        area[a] += m.area[f as usize];
        rim[a] += m.corners(f).filter(|&c| m.twin[c] == NONE).map(|c| m.elen[c]).sum::<f64>();
    }
    for (&c, &z) in edges.iter().zip(score) {
        let [a, b] = [c, m.twin[c as usize]].map(|c| root(up, index[&m.face[c as usize]]));
        if a != b {
            for (a, b) in [(a, b), (b, a)] {
                rim[a as usize] += m.elen[c as usize];
                let e = near[a as usize].entry(b).or_default();
                *e = (e.0 + m.elen[c as usize], e.1 + z.min(6.0) * m.elen[c as usize]);
            }
        }
    }
    loop {
        // (多像切線, 長條, 接到哪)
        let mut best: Option<(f64, u32, u32)> = None;
        for a in (0..n as u32).filter(|&i| up[i as usize] == i && 2.0 * area[i as usize] < crate::unwrap::knob("THIN", 0.05) * size * rim[i as usize]) {
            for (&b, &(l, k)) in near[a as usize].iter().filter(|q| q.1 .0 > 0.25 * rim[a as usize]) {
                let z = k / l;
                if z < crate::unwrap::knob("STRIP", 0.25) && best.map_or(true, |x| z < x.0) {
                    best = Some((z, a, b));
                }
            }
        }
        let Some((_, a, b)) = best else { break };
        up[a as usize] = b;
        area[b as usize] += area[a as usize];
        let shared = near[b as usize].remove(&a).unwrap_or_default().0;
        rim[b as usize] += rim[a as usize] - 2.0 * shared;
        for (g, e) in std::mem::take(&mut near[a as usize]) {
            if g != b {
                near[g as usize].remove(&a);
                for (p, q) in [(b, g), (g, b)] {
                    let o = near[p as usize].entry(q).or_default();
                    *o = (o.0 + e.0, o.1 + e.1);
                }
            }
        }
    }
    // 整圈倒角連成一張網（箱子的每條邊都有倒角）：把網子拆開，每一段跟著旁邊的大面
    let limit = crate::unwrap::knob("STRIP", 0.25);
    let net: crate::geom::HashSet<u32> = (0..n as u32).filter(|&i| {
        let (l, k) = near[i as usize].values().fold((0.0, 0.0), |s, e| (s.0 + e.0, s.1 + e.1));
        up[i as usize] == i && near[i as usize].len() > 2 && k < limit * l && 2.0 * area[i as usize] < crate::unwrap::knob("THIN", 0.05) * size * rim[i as usize]
    }).collect();
    if net.is_empty() {
        return;
    }
    let home: Vec<u32> = (0..n as u32).map(|i| root(up, i)).collect();
    let mut to = home.clone();
    let mut done: Vec<bool> = home.iter().map(|h| !net.contains(h)).collect();
    let mut heap: BinaryHeap<Link> = BinaryHeap::new();
    let reach = |heap: &mut BinaryHeap<Link>, done: &[bool], i: u32, r: u32, key: f64| {
        for c in m.corners(faces[i as usize]).filter(|&c| m.twin[c] != NONE) {
            let j = index[&m.face[m.twin[c] as usize]];
            if !done[j as usize] {
                let e = near[home[j as usize] as usize].get(&r).copied().unwrap_or((1.0, 0.0));
                let key = if key == f64::INFINITY { -e.1 / e.0 } else { key - 0.3 };
                heap.push(Link { key, a: j, b: r });
            }
        }
    };
    for i in (0..n as u32).filter(|&i| done[i as usize]) {
        reach(&mut heap, &done, i, home[i as usize], f64::INFINITY);
    }
    while let Some(x) = heap.pop() {
        if !done[x.a as usize] {
            done[x.a as usize] = true;
            to[x.a as usize] = x.b;
            reach(&mut heap, &done, x.a, x.b, x.key);
        }
    }
    up.copy_from_slice(&to);
}

/// 從幾千個美術師拆好 UV 的模型學來的判斷：好幾棵決策樹加起來，越大越像會下刀的地方。
/// 0 是一半一半。檔案由 tools/uv_seams 產生。
struct Trees {
    /// 每棵樹：(線索, 門檻, 小於等於走哪, 大於走哪)，負的是葉子
    list: Vec<(Vec<(u8, f32, i16, i16)>, Vec<f32>)>,
}

impl Trees {
    fn get() -> &'static Trees {
        static ONE: std::sync::OnceLock<Trees> = std::sync::OnceLock::new();
        ONE.get_or_init(|| {
            let b: &[u8] = include_bytes!("seams.bin");
            let two = |i: usize| [b[i], b[i + 1]];
            let four = |i: usize| [b[i], b[i + 1], b[i + 2], b[i + 3]];
            let mut i = 4;
            let list = (0..u32::from_le_bytes(four(0))).map(|_| {
                let (n, l) = (u16::from_le_bytes(two(i)) as usize, u16::from_le_bytes(two(i + 2)) as usize);
                i += 4;
                let nodes = (0..n).map(|k| {
                    let j = i + 9 * k;
                    (b[j], f32::from_le_bytes(four(j + 1)), i16::from_le_bytes(two(j + 5)), i16::from_le_bytes(two(j + 7)))
                }).collect();
                i += 9 * n;
                let leaves = (0..l).map(|k| f32::from_le_bytes(four(i + 4 * k))).collect();
                i += 4 * l;
                (nodes, leaves)
            }).collect();
            Trees { list }
        })
    }

    /// 一棵樹一次看完一批邊，再換下一棵：樹留在快取裡，比一條邊跑完全部的樹快好幾倍。
    fn score(&self, x: &[[f32; N]], out: &mut [f64]) {
        for (x, out) in x.chunks(512).zip(out.chunks_mut(512)) {
            for (nodes, leaves) in &self.list {
                for (x, out) in x.iter().zip(out.iter_mut()) {
                    let mut i = if nodes.is_empty() { -1 } else { 0i16 };
                    while i >= 0 {
                        let n = nodes[i as usize];
                        i = if x[n.0 as usize] <= n.1 { n.2 } else { n.3 };
                    }
                    *out += leaves[(-i - 1) as usize] as f64;
                }
            }
        }
    }
}

/// 每條內部邊像不像美術師會下刀的地方。
pub fn scores(x: &[[f32; N]]) -> Vec<f64> {
    let t = Trees::get();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    let size = x.len().div_ceil(threads).max(1);
    let mut out = vec![0.0; x.len()];
    std::thread::scope(|s| {
        for (x, out) in x.chunks(size).zip(out.chunks_mut(size)) {
            s.spawn(move || t.score(x, out));
        }
    });
    out
}
