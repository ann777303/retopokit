//! 把一塊網格攤平成 2D，盡量不變形，而且保證沒有面翻過去。
//!
//! 做法是 SLIM（Rabinovich 等人，2017）：每一輪解一個加權最小平方，
//! 再沿著不會翻面的方向走，讓每個三角形的形狀和大小都盡量和 3D 一樣。

use crate::factor::Factor;
use crate::geom::{dot, len, sub, V3};

pub type V2 = [f64; 2];

/// 要攤平的一塊：頂點已經依 UV 接縫拆開，所以同一個 3D 點可能出現好幾次。
pub struct Patch {
    pub pos: Vec<V3>,
    pub tris: Vec<[u32; 3]>,
    /// 邊界，每一圈都是首尾相接的頂點
    pub loops: Vec<Vec<u32>>,
}

#[derive(Clone, Copy, Debug)]
pub struct Quality {
    /// 用來決定切不切的拉伸：平均，或是最糟的那一小塊換算過來的，取比較嚴重的
    pub mean: f64,
    /// 真正的平均拉伸，1 是完全沒變形
    pub flat: f64,
    /// 拉伸超過 1.5 倍的面積比例
    pub bad: f64,
}

struct Tri {
    v: [usize; 3],
    /// 三個頂點的線性函數在攤平座標裡的梯度
    g: [V2; 3],
    area: f64,
}

/// 每個三角形攤在自己平面上的形狀。太扁的三角形會稍微撐開，不然算不下去。
fn rest(patch: &Patch) -> Vec<Tri> {
    let total: f64 = patch.tris.iter().map(|t| area3(patch, t)).sum();
    let mean = (total / patch.tris.len().max(1) as f64).max(1e-300);
    patch
        .tris
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| patch.pos[i as usize]);
            let (ab, ac) = (sub(b, a), sub(c, a));
            let tiny = mean.sqrt() * 1e-3;
            let l = len(ab).max(tiny);
            let x = if len(ab) > tiny { dot(ab, ac) / l } else { 0.0 };
            let longest = l.max(len(ac)).max(len(sub(c, b)));
            let y = (dot(ac, ac) - x * x).max(0.0).sqrt().max(longest * 1e-5);
            let (l, x) = (l.max(longest * 1e-5), x);
            let d = l * y;
            // 頂點在 (0,0)、(l,0)、(x,y)
            let g = [[-y / d, (x - l) / d], [y / d, -x / d], [0.0, l / d]];
            Tri { v: t.map(|i| i as usize), g, area: (0.5 * d).max(mean * 1e-4) }
        })
        .collect()
}

fn area3(p: &Patch, t: &[u32; 3]) -> f64 {
    let [a, b, c] = t.map(|i| p.pos[i as usize]);
    0.5 * len(crate::geom::cross(sub(b, a), sub(c, a)))
}

fn jac(t: &Tri, x: &[V2]) -> [[f64; 2]; 2] {
    let mut j = [[0.0; 2]; 2];
    for (k, &v) in t.v.iter().enumerate() {
        for r in 0..2 {
            for c in 0..2 {
                j[r][c] += x[v][r] * t.g[k][c];
            }
        }
    }
    j
}

/// (最近的旋轉, 大的奇異值, 小的奇異值)。翻面時小的那個是負的。
fn polar(j: &[[f64; 2]; 2]) -> ([[f64; 2]; 2], f64, f64) {
    let (a, b) = (j[0][0] + j[1][1], j[1][0] - j[0][1]);
    let q = a.hypot(b);
    let p = (j[0][0] - j[1][1]).hypot(j[1][0] + j[0][1]);
    let (c, s) = if q > 1e-300 { (a / q, b / q) } else { (1.0, 0.0) };
    ([[c, -s], [s, c]], 0.5 * (q + p), 0.5 * (q - p))
}

pub fn flips(patch: &Patch, x: &[V2]) -> usize {
    patch.tris.iter().filter(|t| area2(t, x) <= 0.0).count()
}

fn area2(t: &[u32; 3], x: &[V2]) -> f64 {
    let [a, b, c] = t.map(|i| x[i as usize]);
    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
}

fn energy(tris: &[Tri], x: &[V2]) -> f64 {
    let (mut e, mut w) = (0.0, 0.0);
    for t in tris {
        let (_, s1, s2) = polar(&jac(t, x));
        if s2 <= 0.0 {
            return f64::INFINITY;
        }
        e += t.area * (s1 * s1 + s2 * s2 + 1.0 / (s1 * s1) + 1.0 / (s2 * s2));
        w += 4.0 * t.area;
    }
    e / w
}

fn quality(tris: &[Tri], x: &[V2]) -> Quality {
    let (mut m, mut bad, mut w) = (0.0, 0.0, 0.0);
    // 依拉伸大小分格累積面積，不用排序就找得到最糟的那 5%
    let mut bins = [(0.0, 0.0); 96];
    for t in tris {
        let (_, s1, s2) = polar(&jac(t, x));
        let s = if s2 > 0.0 { s1.max(1.0 / s2).min(20.0) } else { 20.0 };
        m += t.area * s;
        w += t.area;
        if s > 1.5 {
            bad += t.area;
        }
        let b = &mut bins[((s.max(1.0) - 1.0).sqrt() * 21.0) as usize];
        b.0 += t.area;
        b.1 += t.area * s;
    }
    let (mut left, mut top) = (0.05 * w, 0.0);
    for b in bins.iter().rev().filter(|b| b.0 > 0.0) {
        let k = (left / b.0).min(1.0);
        top += k * b.1;
        left -= k * b.0;
        if left <= 0.0 {
            break;
        }
    }
    let (flat, peak) = (m / w, top / (0.05 * w));
    Quality { mean: flat.max(1.0 + (peak - 1.0) * local()), flat, bad: bad / w }
}

/// 變形平均散開的時候，最糟的 5% 大約是平均的三倍多；超過就是集中在一小塊，要當成比較嚴重。
fn local() -> f64 {
    #[cfg(feature = "study")]
    {
        static ONE: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
        return *ONE.get_or_init(|| crate::unwrap::knob("LOCAL", 0.4));
    }
    #[cfg(not(feature = "study"))]
    0.4
}

/// 2×2 區塊的稀疏矩陣，結構固定、每輪重填。
struct System {
    off: Vec<usize>,
    col: Vec<usize>,
    val: Vec<[f64; 3]>,
    diag: Vec<usize>,
    /// 每個三角形 9 個 (i, j) 在 val 裡的位置
    slot: Vec<[usize; 9]>,
    rhs: Vec<V2>,
    /// 直接分解的結果；數字稍微舊一點也還能拿來加速
    factor: Option<Factor>,
}

/// 每一輪要往哪裡靠近。
#[derive(Clone, Copy)]
enum Shape<'a> {
    /// 每一片的長寬都盡量不變
    Even,
    /// 只求接近剛體（容許從翻面的狀態開始）
    Rigid,
    /// 每一片轉幾度已經決定好了
    Turned(&'a [f64]),
}

impl System {
    fn new(n: usize, tris: &[Tri]) -> System {
        let mut nb: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
        for t in tris {
            for &a in &t.v {
                for &b in &t.v {
                    if !nb[a].contains(&b) {
                        nb[a].push(b);
                    }
                }
            }
        }
        let mut off = vec![0];
        let mut col = Vec::new();
        let mut diag = Vec::with_capacity(n);
        for (i, l) in nb.iter_mut().enumerate() {
            l.sort_unstable();
            diag.push(col.len() + l.binary_search(&i).unwrap());
            col.extend_from_slice(l);
            off.push(col.len());
        }
        let find = |a: usize, b: usize| off[a] + col[off[a]..off[a + 1]].binary_search(&b).unwrap();
        let slot = tris
            .iter()
            .map(|t| {
                let mut s = [0; 9];
                for i in 0..3 {
                    for j in 0..3 {
                        s[i * 3 + j] = find(t.v[i], t.v[j]);
                    }
                }
                s
            })
            .collect();
        System { val: vec![[0.0; 3]; col.len()], rhs: vec![[0.0; 2]; n], off, col, diag, slot, factor: None }
    }

    fn fill(&mut self, tris: &[Tri], x: &[V2], shape: Shape, pin: &[bool]) {
        self.val.iter_mut().for_each(|v| *v = [0.0; 3]);
        self.rhs.iter_mut().for_each(|v| *v = [0.0; 2]);
        for (i, (t, slot)) in tris.iter().zip(&self.slot).enumerate() {
            let j = jac(t, x);
            let (mut r, s1, s2) = polar(&j);
            if let Shape::Turned(turn) = shape {
                let (s, c) = turn[i].sin_cos();
                r = [[c, -s], [s, c]];
            }
            let m = if !matches!(shape, Shape::Even) {
                [1.0, 0.0, 1.0]
            } else {
                // P = J Rᵀ 的特徵值就是 s1、s2，權重矩陣是它的一次式
                let f = |s: f64| {
                    let s = s.clamp(1e-4, 1e4);
                    if (s - 1.0).abs() < 1e-4 { 4.0 } else { (s - s.powi(-3)) / (s - 1.0) }
                };
                let (f1, f2) = (f(s1), f(s2));
                let k = if s1 - s2 > 1e-9 { (f1 - f2) / (s1 - s2) } else { 0.0 };
                let c = f1 - k * s1;
                let p = |a: usize, b: usize| j[a][0] * r[b][0] + j[a][1] * r[b][1];
                [k * p(0, 0) + c, k * 0.5 * (p(0, 1) + p(1, 0)), k * p(1, 1) + c]
            };
            for i in 0..3 {
                let gi = t.g[i];
                let b = [r[0][0] * gi[0] + r[0][1] * gi[1], r[1][0] * gi[0] + r[1][1] * gi[1]];
                let rhs = &mut self.rhs[t.v[i]];
                rhs[0] += t.area * (m[0] * b[0] + m[1] * b[1]);
                rhs[1] += t.area * (m[1] * b[0] + m[2] * b[1]);
                for k in 0..3 {
                    let w = t.area * (gi[0] * t.g[k][0] + gi[1] * t.g[k][1]);
                    let v = &mut self.val[slot[i * 3 + k]];
                    v[0] += w * m[0];
                    v[1] += w * m[1];
                    v[2] += w * m[2];
                }
            }
        }
        for i in 0..x.len() {
            let d = self.diag[i];
            let w = if pin.get(i) == Some(&true) { 1e8 } else { 1e-7 };
            let k = w * (self.val[d][0] + self.val[d][2]).max(1e-12);
            self.val[d][0] += k;
            self.val[d][2] += k;
            self.rhs[i][0] += k * x[i][0];
            self.rhs[i][1] += k * x[i][1];
        }
    }

    fn mul(&self, x: &[V2], y: &mut [V2]) {
        for i in 0..x.len() {
            let mut s = [0.0; 2];
            for k in self.off[i]..self.off[i + 1] {
                let (v, p) = (self.val[k], x[self.col[k]]);
                s[0] += v[0] * p[0] + v[1] * p[1];
                s[1] += v[1] * p[0] + v[2] * p[1];
            }
            y[i] = s;
        }
    }

    /// 從 x 開始找。先用簡單的共軛梯度法，走不快就分解一次，之後的每一輪都沿用。
    fn solve(&mut self, x: &mut [V2], at: &[V3], tol: f64) {
        let n = x.len();
        let limit = 60 + (n as f64).sqrt() as usize * 4;
        if self.factor.is_none() {
            if self.gradient(x, if n > 150_000 { limit } else { 24 }, tol) || n > 150_000 {
                return;
            }
            self.factor = Some(Factor::new(&self.off, &self.col, at, n));
        } else if self.gradient(x, 10, tol) {
            return;
        }
        let mut f = self.factor.take().unwrap();
        let ok = f.fill(&self.off, &self.col, &self.val);
        self.factor = ok.then_some(f);
        self.gradient(x, if ok { 30 } else { limit }, tol);
    }

    /// 共軛梯度法。回傳有沒有解到夠準。
    fn gradient(&self, x: &mut [V2], max_iter: usize, tol: f64) -> bool {
        let n = x.len();
        let inv: Vec<[f64; 3]> = if self.factor.is_some() { Vec::new() } else {
            self.diag.iter().map(|&d| {
                let v = self.val[d];
                let det = (v[0] * v[2] - v[1] * v[1]).max(1e-300);
                [v[2] / det, -v[1] / det, v[0] / det]
            }).collect()
        };
        let mut room = Vec::new();
        let mut pre = |r: &[V2], z: &mut [V2]| {
            if let Some(f) = &self.factor {
                f.solve(r, z, &mut room);
                return;
            }
            for i in 0..n {
                z[i] = [inv[i][0] * r[i][0] + inv[i][1] * r[i][1],
                        inv[i][1] * r[i][0] + inv[i][2] * r[i][1]];
            }
        };
        let ip = |a: &[V2], b: &[V2]| a.iter().zip(b).map(|(p, q)| p[0] * q[0] + p[1] * q[1]).sum::<f64>();
        let mut q = vec![[0.0; 2]; n];
        self.mul(x, &mut q);
        let mut r: Vec<V2> = (0..n).map(|i| [self.rhs[i][0] - q[i][0], self.rhs[i][1] - q[i][1]]).collect();
        let mut z = vec![[0.0; 2]; n];
        pre(&r, &mut z);
        let mut d = z.clone();
        let mut rz = ip(&r, &z);
        let stop = rz * tol * tol;
        for _ in 0..max_iter {
            if rz <= stop || rz < 1e-300 {
                return true;
            }
            self.mul(&d, &mut q);
            let dq = ip(&d, &q);
            if dq <= 0.0 || !dq.is_finite() {
                return true;
            }
            let a = rz / dq;
            for i in 0..n {
                for k in 0..2 {
                    x[i][k] += a * d[i][k];
                    r[i][k] -= a * q[i][k];
                }
            }
            pre(&r, &mut z);
            let next = ip(&r, &z);
            let b = next / rz;
            rz = next;
            for i in 0..n {
                for k in 0..2 {
                    d[i][k] = z[i][k] + b * d[i][k];
                }
            }
        }
        rz <= stop
    }
}

/// 從中間開始一片一片攤開，算出每一片要轉幾度才會和旁邊那片接得起來，再一次解出所有點的位置。
/// 只傳角度不傳位置，細溝、倒角的誤差才不會越傳越大。可能疊在一起或有翻面，只拿來當起點。
fn unfold(patch: &Patch, tris: &[Tri], sys: &mut System) -> Vec<V2> {
    let n = patch.pos.len();
    let mut edge: crate::geom::HashMap<(u32, u32), Vec<u32>> = crate::geom::HashMap::with_capacity_and_hasher(patch.tris.len() * 2, Default::default());
    for (i, t) in patch.tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            edge.entry((a.min(b), a.max(b))).or_default().push(i as u32);
        }
    }
    let mid = |i: usize| { let t = patch.tris[i].map(|v| patch.pos[v as usize]); [0, 1, 2].map(|k| (t[0][k] + t[1][k] + t[2][k]) / 3.0) };
    let middle: Vec<V3> = (0..patch.tris.len()).map(mid).collect();
    // 沿著表面走的距離和來的方向
    let walk = |s: usize| {
        let mut dist = vec![f64::INFINITY; patch.tris.len()];
        let mut from = vec![usize::MAX; patch.tris.len()];
        let mut heap = std::collections::BinaryHeap::from([crate::unwrap::Near { d: 0.0, i: s }]);
        dist[s] = 0.0;
        let mut list = Vec::new();
        while let Some(crate::unwrap::Near { d, i }) = heap.pop() {
            if d > dist[i] {
                continue;
            }
            list.push(i);
            let t = patch.tris[i];
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                for &j in &edge[&(a.min(b), a.max(b))] {
                    let j = j as usize;
                    let e = d + len(sub(middle[i], middle[j]));
                    if e < dist[j] {
                        dist[j] = e;
                        from[j] = i;
                        heap.push(crate::unwrap::Near { d: e, i: j });
                    }
                }
            }
        }
        (list, dist, from)
    };
    let a = *walk(0).0.last().unwrap();
    let (list, dist, from) = walk(a);
    let mut s = *list.last().unwrap();
    let half = 0.5 * dist[s];
    while from[s] != usize::MAX && dist[s] > half {
        s = from[s];
    }
    let (list, _, from) = walk(s);
    // 三角形自己的座標：第一點在原點，第一條邊朝右
    let flat = |i: usize| {
        let [a, b, c] = patch.tris[i].map(|v| patch.pos[v as usize]);
        let (e, f) = (sub(b, a), sub(c, a));
        let l = len(e).max(1e-300);
        let u = dot(e, f) / l;
        [[0.0, 0.0], [l, 0.0], [u, (dot(f, f) - u * u).max(0.0).sqrt()]]
    };
    let mut turn = vec![0.0f64; patch.tris.len()];
    for &i in list.iter().skip(1) {
        let j = from[i];
        let (t, o) = (patch.tris[i], patch.tris[j]);
        let k = (0..3).find(|&k| o.contains(&t[k]) && o.contains(&t[(k + 1) % 3])).unwrap_or(0);
        let (p, q) = (t[k], t[(k + 1) % 3]);
        let way = |i: usize, t: [u32; 3]| {
            let x = flat(i);
            let at = |v: u32| x[t.iter().position(|&w| w == v).unwrap()];
            let (a, b) = (at(p), at(q));
            (b[1] - a[1]).atan2(b[0] - a[0])
        };
        turn[i] = turn[j] + way(j, o) - way(i, t);
    }
    let mut x = vec![[0.0; 2]; n];
    sys.fill(tris, &x, Shape::Turned(&turn), &[]);
    sys.solve(&mut x, &patch.pos, 1e-6);
    x
}

/// 沿 d 最多走多遠才會有三角形翻面。
fn max_step(tris: &[Tri], x: &[V2], d: &[V2]) -> f64 {
    let mut best = f64::INFINITY;
    for t in tris {
        let [a, b, c] = t.v;
        let e = |p: &[V2], i: usize| [p[i][0] - p[a][0], p[i][1] - p[a][1]];
        let (p, q, dp, dq) = (e(x, b), e(x, c), e(d, b), e(d, c));
        let c0 = p[0] * q[1] - p[1] * q[0];
        let c1 = p[0] * dq[1] + dp[0] * q[1] - p[1] * dq[0] - dp[1] * q[0];
        let c2 = dp[0] * dq[1] - dp[1] * dq[0];
        let root = if c2.abs() < 1e-14 * (c0.abs() + c1.abs()) {
            if c1 < 0.0 { -c0 / c1 } else { f64::INFINITY }
        } else {
            let disc = c1 * c1 - 4.0 * c2 * c0;
            if disc < 0.0 {
                f64::INFINITY
            } else {
                let s = -0.5 * (c1 + disc.sqrt().copysign(c1));
                [s / c2, if s != 0.0 { c0 / s } else { f64::INFINITY }]
                    .into_iter()
                    .filter(|r| *r > 0.0)
                    .fold(f64::INFINITY, f64::min)
            }
        };
        best = best.min(root);
    }
    best
}

fn signed_volume(t: &[u32; 3], x: &[V2]) -> bool {
    area2(t, x) > 0.0
}

/// 邊界攤成圓形、裡面取平均：一定不會翻面，但變形很大，只拿來當起點。
fn tutte(patch: &Patch) -> Option<Vec<V2>> {
    convex(patch, |_, _| None)
}

/// 外圈（最長的那一圈）放在凸的形狀上，裡面每個點放在鄰居的平均。
/// shape 收 (外圈的點, 每一段 3D 長度)，回傳要放哪裡；None 就放成圓。
fn convex(patch: &Patch, shape: impl Fn(&[u32], &[f64]) -> Option<Vec<V2>>) -> Option<Vec<V2>> {
    let n = patch.pos.len();
    let length = |l: &Vec<u32>| -> f64 {
        (0..l.len()).map(|i| len(sub(patch.pos[l[(i + 1) % l.len()] as usize], patch.pos[l[i] as usize]))).sum()
    };
    let outer = (0..patch.loops.len()).max_by(|&a, &b| length(&patch.loops[a]).total_cmp(&length(&patch.loops[b])))?;
    let lp = &patch.loops[outer];
    if lp.len() < 3 {
        return None;
    }
    let holes: Vec<&Vec<u32>> = (0..patch.loops.len()).filter(|&i| i != outer).map(|i| &patch.loops[i]).collect();
    let total = n + holes.len();
    let mut x = vec![[0.0; 2]; total];
    let mut fixed = vec![false; total];
    let area: f64 = patch.tris.iter().map(|t| area3(patch, t)).sum();
    let radius = (area / std::f64::consts::PI).sqrt();
    let per = length(lp).max(1e-300);
    // 每段至少有平均的一成，重疊的點才不會黏在一起
    let seg: Vec<f64> = (0..lp.len())
        .map(|i| len(sub(patch.pos[lp[(i + 1) % lp.len()] as usize], patch.pos[lp[i] as usize])) + 0.1 * per / lp.len() as f64)
        .collect();
    let sum: f64 = seg.iter().sum();
    let mut acc = 0.0;
    let given = shape(lp, &seg);
    for (i, &v) in lp.iter().enumerate() {
        let a = std::f64::consts::TAU * acc / sum;
        x[v as usize] = given.as_ref().map_or([radius * a.cos(), radius * a.sin()], |g| g[i]);
        fixed[v as usize] = true;
        acc += seg[i];
    }
    let mut nb: Vec<Vec<usize>> = vec![Vec::new(); total];
    let mut link = |a: usize, b: usize| {
        if a != b && !nb[a].contains(&b) {
            nb[a].push(b);
            nb[b].push(a);
        }
    };
    for t in &patch.tris {
        for i in 0..3 {
            link(t[i] as usize, t[(i + 1) % 3] as usize);
        }
    }
    for (h, l) in holes.iter().enumerate() {
        for &v in l.iter() {
            link(n + h, v as usize);
        }
    }
    // 每個點都是鄰居的平均；外圈固定
    let free: Vec<usize> = (0..total).filter(|&i| !fixed[i]).collect();
    if !free.is_empty() {
        let mut at = vec![usize::MAX; total];
        free.iter().enumerate().for_each(|(k, &i)| at[i] = k);
        let (mut off, mut col, mut val, mut rhs) = (vec![0], Vec::new(), Vec::new(), Vec::new());
        for &i in &free {
            let mut b = [0.0; 2];
            col.push(at[i]);
            val.push([nb[i].len() as f64, 0.0, nb[i].len() as f64]);
            for &j in &nb[i] {
                if fixed[j] {
                    b = [b[0] + x[j][0], b[1] + x[j][1]];
                } else {
                    col.push(at[j]);
                    val.push([-1.0, 0.0, -1.0]);
                }
            }
            off.push(col.len());
            rhs.push(b);
        }
        let pos: Vec<V3> = free.iter().map(|&i| patch.pos.get(i).copied().unwrap_or([0.0; 3])).collect();
        let mut f = Factor::new(&off, &col, &pos, free.iter().filter(|&&i| i < n).count());
        if !f.fill(&off, &col, &val) {
            return None;
        }
        let mut y = vec![[0.0; 2]; free.len()];
        f.solve(&rhs, &mut y, &mut Vec::new());
        free.iter().zip(y).for_each(|(&i, u)| x[i] = u);
    }
    x.truncate(n);
    patch.tris.iter().all(|t| signed_volume(t, &x)).then_some(x)
}

/// 離邊界最遠、最凸出的頂點（頭頂、耳朵尖、手指尖），從邊界切到那裡最能減少變形。
pub fn tip(patch: &Patch) -> Option<usize> {
    if patch.tris.len() > dense() {
        let small = crate::shrink::Small::new(patch, dense());
        if small.patch.tris.len() < patch.tris.len() {
            return tip_of(&small.patch).map(|i| small.keep[i] as usize);
        }
    }
    tip_of(patch)
}

fn tip_of(patch: &Patch) -> Option<usize> {
    let x = tutte(patch)?;
    let mut s = vec![[0.0; 2]; x.len()];
    for t in &patch.tris {
        let (a, b) = (area3(patch, t), area2(t, &x).max(1e-300));
        for &v in t {
            s[v as usize][0] += a;
            s[v as usize][1] += b;
        }
    }
    let mut edge = vec![false; x.len()];
    patch.loops.iter().flatten().for_each(|&v| edge[v as usize] = true);
    (0..x.len()).filter(|&i| !edge[i] && s[i][1] > 0.0).max_by(|&a, &b| (s[a][0] / s[a][1]).total_cmp(&(s[b][0] / s[b][1])))
}

pub struct Effort {
    pub iterations: usize,
    pub tol: f64,
    /// 每一輪的方程式解到多準；只是要判斷行不行時可以粗一點
    pub solve: f64,
    /// 希望達到的平均拉伸；看進步的速度知道到不了時就提早放棄（0 = 不放棄）
    pub target: f64,
    /// 到這個時間就停：試接的算失敗，其他的有多少算多少
    pub until: std::time::Instant,
    /// 網子：洞很窄，側面往洞裡攤會撞在一起，要一邊攤一邊把洞撐著
    pub net: bool,
}

/// 攤平。start 是起點（可以有翻面，會先試著救）。沒給起點就先照原本的形狀展開，不行再從圓形開始。
/// 失敗、或自己疊在一起，回傳 None。
pub fn flatten(patch: &Patch, start: Option<Vec<V2>>, effort: &Effort) -> Option<(Vec<V2>, Quality)> {
    if patch.tris.len() > dense() && !effort.net && effort.target > 0.0 {
        let small = crate::shrink::Small::new(patch, (patch.tris.len() / 10).max(crate::unwrap::knob("GOAL", 2000.0) as usize));
        if small.patch.tris.len() * 2 < patch.tris.len() {
            let from = start.as_ref().filter(|s| s.len() == patch.pos.len()).map(|s| small.pick(s));
            let (x, q) = attempt(&small.patch, from, effort, true)?;
            let x = small.spread(&x);
            if q.mean > 1.0 + 2.0 * (effort.target - 1.0) {
                return Some((x, q));
            }
            let tris = rest(patch);
            let mut sys = System::new(patch.pos.len(), &tris);
            if let Some(x) = settle(patch, &tris, &mut sys, x, true) {
                return descend(patch, &tris, &mut sys, x, effort, 2).filter(|r| !overlaps(patch, &r.0));
            }
        }
    }
    attempt(patch, start, effort, false)
}

/// 超過幾個三角形就先在簡化的上面試
fn dense() -> usize {
    crate::unwrap::knob("DENSE", 6000.0) as usize
}

/// loose 時不檢查有沒有自己疊在一起：簡化過的邊界會稍微歪掉，剛好貼在一起的兩邊會誤判成重疊。
fn attempt(patch: &Patch, start: Option<Vec<V2>>, effort: &Effort, loose: bool) -> Option<(Vec<V2>, Quality)> {
    let apart = |x: &[V2]| loose || !overlaps(patch, x);
    let tris = rest(patch);
    let n = patch.pos.len();
    let mut sys = System::new(n, &tris);
    let mut spare = None;
    let given = start.filter(|s| s.len() == n && s.iter().flatten().all(|v| v.is_finite()));
    // 只是試接的話，擺好位置還是一直翻面就是接不起來
    if let Some(s) = given {
        if effort.net {
            let r = stretch_net(patch, tris, s, effort);
            return r.filter(|r| apart(&r.0));
        }
        if let Some(x) = settle(patch, &tris, &mut sys, s, effort.target > 0.0) {
            let r = descend(patch, &tris, &mut sys, x, effort, 2);
            return r.filter(|r| apart(&r.0));
        }
        if effort.target > 0.0 {
            return None;
        }
    } else {
        let u = unfold(patch, &tris, &mut sys);
        let s = settle(patch, &tris, &mut sys, u, true);
        if let Some(x) = s {
            if let Some(r) = descend(patch, &tris, &mut sys, x, effort, 2) {
                if apart(&r.0) {
                    if effort.target == 0.0 || r.1.mean < 1.0 + 2.0 * (effort.target - 1.0) {
                        return Some(r);
                    }
                    spare = Some(r);
                }
            }
        }
    }
    let x = tutte(patch);
    let r = x.and_then(|x| descend(patch, &tris, &mut sys, x, effort, 5));
    let r = r.filter(|r| apart(&r.0));
    match (r, spare) {
        (Some(a), Some(b)) => Some(if a.1.mean <= b.1.mean { a } else { b }),
        (a, b) => a.or(b),
    }
}

/// 多邊形（逆時針）切成三角形。
fn clip(l: &[u32], x: &[V2], out: &mut Vec<[usize; 3]>) {
    let p = |v: u32| x[v as usize];
    let turn = |a: V2, b: V2, c: V2| (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    let mut l = l.to_vec();
    let mut from = 0;
    while l.len() >= 3 {
        let n = l.len();
        let ear = |i: usize| {
            let (a, b, c) = (l[(i + n - 1) % n], l[i], l[(i + 1) % n]);
            let (pa, pb, pc) = (p(a), p(b), p(c));
            turn(pa, pb, pc) > 0.0 && l.iter().all(|&v| {
                let q = p(v);
                v == a || v == b || v == c || !(turn(pa, pb, q) >= 0.0 && turn(pb, pc, q) >= 0.0 && turn(pc, pa, q) >= 0.0)
            })
        };
        let wide = |i: usize| { let (a, c) = (p(l[(i + n - 1) % n]), p(l[(i + 1) % n])); (a[0] - c[0]).hypot(a[1] - c[1]) };
        let pick = if n < 120 {
            (0..n).filter(|&i| ear(i)).min_by(|&i, &j| wide(i).total_cmp(&wide(j)))
        } else {
            (0..n).map(|k| (from + k) % n).find(|&i| ear(i))
        };
        let Some(i) = pick else { return };
        out.push([l[(i + n - 1) % n] as usize, l[i] as usize, l[(i + 1) % n] as usize]);
        l.remove(i);
        from = i + 1;
    }
}

/// 洞的裡面、還有外圈凹進去的地方，都用三角形填起來。
fn padding(loops: &[Vec<u32>], x: &[V2]) -> Vec<[usize; 3]> {
    let twice = |l: &[u32]| (0..l.len()).map(|i| { let (a, b) = (x[l[i] as usize], x[l[(i + 1) % l.len()] as usize]); a[0] * b[1] - b[0] * a[1] }).sum::<f64>();
    let mut out = Vec::new();
    for l in loops {
        if twice(l) < 0.0 {
            let l: Vec<u32> = l.iter().rev().copied().collect();
            clip(&l, x, &mut out);
            continue;
        }
        // 外圈：先找最外面的凸包，凸包和外圈之間的空隙一格一格填
        let n = l.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by(|&i, &j| { let (a, b) = (x[l[i] as usize], x[l[j] as usize]); a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])) });
        let mut hull: Vec<usize> = Vec::new();
        for pass in 0..2 {
            let mut half: Vec<usize> = Vec::new();
            let mut add = |i: usize| {
                while half.len() > 1 {
                    let [a, b] = [half[half.len() - 2], half[half.len() - 1]].map(|i| x[l[i] as usize]);
                    let c = x[l[i] as usize];
                    if (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]) > 0.0 {
                        break;
                    }
                    half.pop();
                }
                half.push(i);
            };
            if pass == 0 { order.iter().for_each(|&i| add(i)) } else { order.iter().rev().for_each(|&i| add(i)) }
            half.pop();
            hull.extend(half);
        }
        hull.sort_unstable();
        for (k, &i) in hull.iter().enumerate() {
            let j = hull[(k + 1) % hull.len()];
            let gap = (j + n - i) % n;
            if gap > 1 {
                let l: Vec<u32> = (0..=gap).rev().map(|d| l[(i + d) % n]).collect();
                clip(&l, x, &mut out);
            }
        }
    }
    out
}

/// 把空的地方用很軟的三角形填起來再攤（Jiang 等人，2017 的做法）：
/// 填的三角形不能翻面，所以洞的兩邊、外圈的凹槽都不會撞在一起。
fn stretch_net(patch: &Patch, mut tris: Vec<Tri>, mut x: Vec<V2>, effort: &Effort) -> Option<(Vec<V2>, Quality)> {
    let real = tris.len();
    if flips(patch, &x) > 0 || overlaps(patch, &x) {
        x = tutte(patch)?;
    }
    let total = tris.iter().map(|t| t.area).sum::<f64>();
    // 面很多的不用每一輪都重填
    let every = if real > 6000 { 4 } else { 1 };
    let mut soft = Vec::new();
    let mut sys: Option<System> = None;
    for it in 0..80 {
        if std::time::Instant::now() > effort.until {
            break;
        }
        if it % every == 0 {
            soft = padding(&patch.loops, &x);
        }
        tris.truncate(real);
        // 太軟會一直卡在快翻過去的地方，太硬會把網子壓扁
        let weight = 1e-3 * total / real as f64;
        for &t in &soft {
            let [a, b, c] = t.map(|v| x[v]);
            let d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
            let g = [[(b[1] - c[1]) / d, (c[0] - b[0]) / d], [(c[1] - a[1]) / d, (a[0] - c[0]) / d], [(a[1] - b[1]) / d, (b[0] - a[0]) / d]];
            tris.push(Tri { v: t, g, area: weight });
        }
        if it % every == 0 {
            sys = None;
        }
        let sys = sys.get_or_insert_with(|| System::new(x.len(), &tris));
        let e = energy(&tris, &x);
        if !e.is_finite() {
            return None;
        }
        sys.fill(&tris, &x, Shape::Even, &[]);
        let mut y = x.clone();
        sys.solve(&mut y, &patch.pos, effort.solve);
        let d: Vec<V2> = y.iter().zip(&x).map(|(a, b)| [a[0] - b[0], a[1] - b[1]]).collect();
        let mut step = (0.8 * max_step(&tris, &x, &d)).min(1.0);
        let mut gain = 0.0;
        for _ in 0..30 {
            let t: Vec<V2> = x.iter().zip(&d).map(|(a, b)| [a[0] + step * b[0], a[1] + step * b[1]]).collect();
            let et = energy(&tris, &t);
            if et < e {
                gain = (e - et) / e;
                x = t;
                break;
            }
            step *= 0.5;
        }
        if gain < 1e-3 && it > 2 || gain == 0.0 {
            break;
        }
    }
    tris.truncate(real);
    (flips(patch, &x) == 0).then(|| { let q = quality(&tris, &x); (x, q) })
}

/// 每一片都盡量維持原本的形狀，看翻過去的面能不能自己翻回來。
fn settle(patch: &Patch, tris: &[Tri], sys: &mut System, mut x: Vec<V2>, hurry: bool) -> Option<Vec<V2>> {
    let mut left = flips(patch, &x);
    let mut stuck = 0;
    for _ in 0..12 {
        if left == 0 || (hurry && stuck >= 2) {
            break;
        }
        sys.fill(tris, &x, Shape::Rigid, &[]);
        sys.solve(&mut x, &patch.pos, 1e-2);
        let now = flips(patch, &x);
        stuck = if now < left { 0 } else { stuck + 1 };
        left = now;
    }
    (left == 0).then_some(x)
}

/// 從沒有翻面的起點開始，一輪一輪減少變形。patience 是至少走幾輪才判斷到不了目標。
fn descend(patch: &Patch, tris: &[Tri], sys: &mut System, mut x: Vec<V2>, effort: &Effort, patience: usize) -> Option<(Vec<V2>, Quality)> {
    let mut e = energy(tris, &x);
    if !e.is_finite() {
        return None;
    }
    let mut last = f64::INFINITY;
    // 離目標還很遠時多走幾輪
    let far = e > 3.0;
    let mut path = Vec::new();
    for it in 0..effort.iterations + if far { 15 } else { 0 } {
        if std::time::Instant::now() > effort.until {
            if effort.target > 0.0 {
                return None;
            }
            break;
        }
        let before = e;
        sys.fill(tris, &x, Shape::Even, &[]);
        let mut y = x.clone();
        sys.solve(&mut y, &patch.pos, effort.solve);
        let d: Vec<V2> = y.iter().zip(&x).map(|(a, b)| [a[0] - b[0], a[1] - b[1]]).collect();
        let mut step = (0.9 * max_step(tris, &x, &d)).min(1.0);
        let mut moved = false;
        for _ in 0..30 {
            let t: Vec<V2> = x.iter().zip(&d).map(|(a, b)| [a[0] + step * b[0], a[1] + step * b[1]]).collect();
            let et = energy(tris, &t);
            if et < e {
                moved = e - et > effort.tol * e;
                x = t;
                e = et;
                break;
            }
            step *= 0.5;
        }
        if !moved {
            break;
        }
        // 走了幾輪還差很遠、又進步得慢，就是攤不平
        path.push(e);
        if far && e > 2.5 && (it >= 6 && e > 0.75 * path[it - 4] || it >= 25) {
            return None;
        }
        if effort.target > 0.0 {
            let now = quality(tris, &x).mean;
            if it >= patience && now > effort.target && now - effort.target > 5.0 * (last - now) && e > 0.9 * before {
                break;
            }
            last = now;
        }
    }
    (flips(patch, &x) == 0).then(|| { let q = quality(tris, &x); (x, q) })
}

/// 邊界有沒有自己交叉。沒有面翻過去、邊界又不交叉，整塊就不會重疊。
pub fn overlaps(patch: &Patch, x: &[V2]) -> bool {
    // 每個三角形都是正的，還是可能繞著一個點轉超過一圈
    let mut round = vec![0.0; x.len()];
    for t in &patch.tris {
        for k in 0..3 {
            let [o, p, q] = [0, 1, 2].map(|i| x[t[(k + i) % 3] as usize]);
            let (p, q) = ([p[0] - o[0], p[1] - o[1]], [q[0] - o[0], q[1] - o[1]]);
            round[t[k] as usize] += (p[0] * q[1] - p[1] * q[0]).atan2(p[0] * q[0] + p[1] * q[1]);
        }
    }
    if round.iter().any(|a| *a > 2.0 * std::f64::consts::PI + 0.02) {
        return true;
    }
    crossings(patch, x, true).map_or(true, |l| !l.is_empty())
}

/// 邊界上互相穿過去的線段的端點。整片繞了兩圈疊在一起時回傳 None。
fn crossings(patch: &Patch, x: &[V2], first: bool) -> Option<Vec<u32>> {
    let mut hit = Vec::new();
    let segs: Vec<[u32; 2]> = patch.loops.iter().flat_map(|l| (0..l.len()).map(move |i| [l[i], l[(i + 1) % l.len()]])).collect();
    if segs.is_empty() {
        return Some(hit);
    }
    // 外圈要剛好一個，洞的方向要相反，不然整片可能繞了兩圈疊在一起
    let around = patch.loops.iter().filter(|l| {
        let o = x[l[0] as usize];
        (1..l.len()).map(|i| {
            let (a, b) = (x[l[i] as usize], x[l[(i + 1) % l.len()] as usize]);
            (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        }).sum::<f64>() > 0.0
    }).count();
    if around != 1 {
        return None;
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    let mut total = 0.0;
    for s in &segs {
        let (a, b) = (x[s[0] as usize], x[s[1] as usize]);
        total += (a[0] - b[0]).hypot(a[1] - b[1]);
        for k in 0..2 {
            lo[k] = lo[k].min(a[k]);
            hi[k] = hi[k].max(a[k]);
        }
    }
    let size = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1e-300);
    let cell = (total / segs.len() as f64).max(size / 1000.0);
    let at = |v: f64, k: usize| ((v - lo[k]) / cell) as i32;
    let mut grid: crate::geom::HashMap<(i32, i32), Vec<usize>> = crate::geom::HashMap::default();
    for (i, s) in segs.iter().enumerate() {
        let (a, b) = (x[s[0] as usize], x[s[1] as usize]);
        for gx in at(a[0].min(b[0]), 0)..=at(a[0].max(b[0]), 0) {
            for gy in at(a[1].min(b[1]), 1)..=at(a[1].max(b[1]), 1) {
                let l = grid.entry((gx, gy)).or_default();
                for &j in l.iter() {
                    let t = segs[j];
                    if s.iter().any(|v| t.contains(v)) {
                        continue;
                    }
                    if cross_segments(a, b, x[t[0] as usize], x[t[1] as usize]) {
                        hit.extend([s[0], s[1], t[0], t[1]]);
                        if first {
                            return Some(hit);
                        }
                    }
                }
                l.push(i);
            }
        }
    }
    hit.sort_unstable();
    hit.dedup();
    Some(hit)
}

/// 差不多直的邊拉成真的水平或垂直，畫材質、對齊花紋比較方便。x 要先轉正。
/// 只動偏一點點的邊；拉直後變形超過 limit、翻面或重疊就不要。
pub fn squared(patch: &Patch, x: &[V2], limit: f64, until: std::time::Instant) -> Option<(Vec<V2>, Quality)> {
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    x.iter().for_each(|p| (0..2).for_each(|k| { lo[k] = lo[k].min(p[k]); hi[k] = hi[k].max(p[k]); }));
    let size = (hi[0] - lo[0]).hypot(hi[1] - lo[1]);
    // 每一條要拉直的邊：(0 垂直、1 水平, 上面的點)
    let mut lines: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut bent = 0.0;
    for l in &patch.loops {
        let p: Vec<V2> = l.iter().map(|&v| x[v as usize]).collect();
        let n = p.len();
        if n < 4 {
            continue;
        }
        let around: f64 = (0..n).map(|i| (p[(i + 1) % n][0] - p[i][0]).hypot(p[(i + 1) % n][1] - p[i][1])).sum();
        let near = (0.03 * size).min(0.04 * around);
        // 從離中心最遠的點開始，把一圈簡化成幾條大邊
        let mid = p.iter().fold([0.0; 2], |s, q| [s[0] + q[0] / n as f64, s[1] + q[1] / n as f64]);
        let far = |o: V2| (0..n).max_by(|&a, &b| (p[a][0] - o[0]).hypot(p[a][1] - o[1]).total_cmp(&(p[b][0] - o[0]).hypot(p[b][1] - o[1])).then(b.cmp(&a))).unwrap();
        let a = far(mid);
        let b = far(p[a]);
        let at = |i: usize| p[(a + i) % n];
        let (mut keep, mut todo) = (vec![0, n], vec![(0, (b + n - a) % n), ((b + n - a) % n, n)]);
        keep.push((b + n - a) % n);
        while let Some((s, e)) = todo.pop() {
            if e < s + 2 {
                continue;
            }
            let (u, v) = (at(s), at(e));
            let d = [v[0] - u[0], v[1] - u[1]];
            let long = d[0].hypot(d[1]).max(1e-300);
            let off = |i: usize| { let q = at(i); ((q[0] - u[0]) * d[1] - (q[1] - u[1]) * d[0]).abs() / long };
            let k = (s + 1..e).max_by(|&a, &b| off(a).total_cmp(&off(b)).then(b.cmp(&a))).unwrap();
            if off(k) > near {
                keep.push(k);
                todo.push((s, k));
                todo.push((k, e));
            }
        }
        keep.sort_unstable();
        keep.dedup();
        // 圓弧簡化後每個轉折都很小；只有兩端都是明顯轉角的才是真的直邊
        let k = keep.len() - 1;
        let bend = |i: usize| {
            let (a, b, c) = (at(keep[(i + k - 1) % k]), at(keep[i % k]), at(keep[(i + 1) % k]));
            let (u, v) = ([b[0] - a[0], b[1] - a[1]], [c[0] - b[0], c[1] - b[1]]);
            (u[0] * v[1] - u[1] * v[0]).atan2(u[0] * v[0] + u[1] * v[1]).abs()
        };
        let mut sides: Vec<(usize, f64, Vec<usize>)> = Vec::new();
        for (i, w) in keep.windows(2).enumerate() {
            if bend(i) < 0.7 || bend(i + 1) < 0.7 {
                continue;
            }
            let (u, v) = (at(w[0]), at(w[1]));
            let (dx, dy) = ((v[0] - u[0]).abs(), (v[1] - u[1]).abs());
            let long = dx.hypot(dy);
            // 夠長、又在 12 度以內才算本來就想走直的
            let way = if dx < 0.21 * dy { 0 } else if dy < 0.21 * dx { 1 } else { continue };
            let bow = (w[0]..=w[1]).map(|i| { let q = at(i); ((q[0] - u[0]) * (v[1] - u[1]) - (q[1] - u[1]) * (v[0] - u[0])).abs() / long.max(1e-300) }).fold(0.0, f64::max);
            if long < 0.12 * size || bow > 0.035 * long {
                continue;
            }
            // 兩端如果是小圓角，圓角那幾段不要一起拉直
            let step = |i: usize| { let (p, q) = (at(i), at(i + 1)); ((q[0] - p[0]).abs(), (q[1] - p[1]).abs()) };
            let along = |i: usize| { let (dx, dy) = step(i); let (off, go) = if way == 0 { (dx, dy) } else { (dy, dx) }; off < 0.07 * go || go > 0.2 * long };
            let (mut s, mut e, mut left) = (w[0], w[1], [0.1 * long; 2]);
            while s < e && !along(s) && left[0] > 0.0 {
                left[0] -= step(s).0.hypot(step(s).1);
                s += 1;
            }
            while e > s && !along(e - 1) && left[1] > 0.0 {
                left[1] -= step(e - 1).0.hypot(step(e - 1).1);
                e -= 1;
            }
            let on: Vec<usize> = (s..=e).map(|i| l[(a + i) % n] as usize).collect();
            sides.push((way, long, on));
        }
        // 一個點同時在兩條同方向的邊上時，歸比較長的那條
        sides.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut used = [crate::geom::HashSet::default(), crate::geom::HashSet::default()];
        for (way, _, on) in sides {
            let on: Vec<usize> = on.into_iter().filter(|&v| used[way].insert(v)).collect();
            if on.len() < 2 {
                continue;
            }
            let c = on.iter().map(|&v| x[v][way]).sum::<f64>() / on.len() as f64;
            bent = f64::max(bent, on.iter().map(|&v| (x[v][way] - c).abs()).fold(0.0, f64::max));
            lines.push((way, on));
        }
    }
    if lines.is_empty() || bent < 1e-6 * size {
        return None;
    }
    // 只差一點點的直接對齊就好，不用重新攤
    align(patch, x.to_vec(), &lines, if bent < 0.002 * size { &[] } else { &[16.0, 256.0, 4096.0] }, limit, until)
}

/// 側面一圈攤開是扇形的（杯子、鍋子、膠帶），上下差不多寬就拉成長方形，花紋才能沿著圈走。
/// x 是現在的樣子；不是帶狀、太斜、或拉直後變形超過 limit 都回傳 None。
pub fn band(patch: &Patch, x: &[V2], limit: f64, until: std::time::Instant) -> Option<(Vec<V2>, Quality)> {
    if patch.loops.is_empty() {
        return None;
    }
    let long = |l: &[u32]| (0..l.len()).map(|i| { let (a, b) = (x[l[i] as usize], x[l[(i + 1) % l.len()] as usize]); (b[0] - a[0]).hypot(b[1] - a[1]) }).sum::<f64>();
    let l = patch.loops.iter().max_by(|a, b| long(a).total_cmp(&long(b)))?;
    let n = l.len();
    let p = |i: usize| x[l[i % n] as usize];
    let mut run = vec![0.0];
    (0..n).for_each(|i| run.push(run[i] + (p(i + 1)[0] - p(i)[0]).hypot(p(i + 1)[1] - p(i)[1])));
    let around = run[n];
    // 沿著邊走到 t 的位置
    let at = |t: f64| {
        let t = t.rem_euclid(around);
        let i = run.partition_point(|&r| r <= t).clamp(1, n) - 1;
        let k = (t - run[i]) / (run[i + 1] - run[i]).max(1e-300);
        [p(i)[0] + k * (p(i + 1)[0] - p(i)[0]), p(i)[1] + k * (p(i + 1)[1] - p(i)[1])]
    };
    let reach = 0.025 * around;
    let mut turn: Vec<(f64, usize)> = (0..n).map(|i| {
        let (a, b, c) = (at(run[i] - reach), p(i), at(run[i] + reach));
        let (u, v) = ([b[0] - a[0], b[1] - a[1]], [c[0] - b[0], c[1] - b[1]]);
        ((u[0] * v[1] - u[1] * v[0]).atan2(u[0] * v[0] + u[1] * v[1]), i)
    }).collect();
    // 剛好四個直角左右的轉角，其他地方都是平滑的
    turn.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()).then(a.1.cmp(&b.1)));
    let mut corner: Vec<usize> = Vec::new();
    for (a, i) in turn {
        let near = corner.iter().any(|&j| { let d = (run[i] - run[j]).abs(); d.min(around - d) < 2.0 * reach });
        if near {
            continue;
        }
        if corner.len() == 4 {
            if a.abs() > 0.6 {
                return None;
            }
            break;
        }
        if !(0.9..2.3).contains(&a) {
            return None;
        }
        corner.push(i);
    }
    if corner.len() != 4 {
        return None;
    }
    corner.sort_unstable();
    let side = |k: usize| { let (a, b) = (run[corner[k]], run[corner[(k + 1) % 4]]); if b > a { b - a } else { b - a + around } };
    let s = [0, 1, 2, 3].map(side);
    let even = |a: f64, b: f64| a.min(b) > 0.85 * a.max(b);
    if !even(s[0], s[2]) || !even(s[1], s[3]) {
        return None;
    }
    // 四邊本來就直的不用動；轉角是圓的也不要硬壓成直角
    let bow = |k: usize| {
        let (a, b) = (p(corner[k]), p(corner[(k + 1) % 4]));
        let d = [b[0] - a[0], b[1] - a[1]];
        let long = d[0].hypot(d[1]).max(1e-300);
        (1..16).map(|i| { let q = at(run[corner[k]] + s[k] * i as f64 / 16.0); ((q[0] - a[0]) * d[1] - (q[1] - a[1]) * d[0]).abs() / long }).fold(0.0, f64::max) / long
    };
    let sharp = |i: usize| {
        let (a, b, c) = (p(i + n - 1), p(i), p(i + 1));
        let (u, v) = ([b[0] - a[0], b[1] - a[1]], [c[0] - b[0], c[1] - b[1]]);
        (u[0] * v[1] - u[1] * v[0]).atan2(u[0] * v[0] + u[1] * v[1]) > 0.8
    };
    if (0..4).all(|k| bow(k) < 0.02) || !corner.iter().all(|&i| sharp(i)) {
        return None;
    }
    let (w, h) = (0.5 * (s[0] + s[2]), 0.5 * (s[1] + s[3]));
    let own = |k: usize| -> Vec<usize> { let (a, b) = (corner[k], corner[(k + 1) % 4]); (a..=if b > a { b } else { b + n }).map(|i| i % n).collect() };
    let place = |lp: &[u32], _: &[f64]| {
        // convex 挑的外圈要和這裡的是同一圈
        if lp != l.as_slice() {
            return None;
        }
        let mut out = vec![[0.0; 2]; n];
        for k in 0..4 {
            for i in own(k) {
                let d = run[i] - run[corner[k]];
                let t = ((if d < -1e-12 * around { d + around } else { d.max(0.0) }) / s[k]).clamp(0.0, 1.0);
                out[i] = [[t * w, 0.0], [w, t * h], [w - t * w, h], [0.0, h - t * h]][k];
            }
        }
        Some(out)
    };
    let start = convex(patch, place)?;
    if patch.tris.iter().any(|t| { let [a, b, c] = t.map(|i| start[i as usize]); (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) <= 0.0 }) {
        return None;
    }
    let lines: Vec<(usize, Vec<usize>)> = (0..4).map(|k| (if k % 2 == 0 { 1 } else { 0 }, own(k).into_iter().map(|i| l[i] as usize).collect())).collect();
    align(patch, start, &lines, &[256.0, 256.0, 1024.0, 4096.0], limit, until)
}

/// 讓每一條線上的點對齊（0 同一個 x、1 同一個 y），其他地方盡量不變形。
fn align(patch: &Patch, x: Vec<V2>, lines: &[(usize, Vec<usize>)], force: &[f64], limit: f64, until: std::time::Instant) -> Option<(Vec<V2>, Quality)> {
    let tris = rest(patch);
    let mut sys = System::new(x.len(), &tris);
    let whole = 2.0 * tris.iter().map(|t| t.area).sum::<f64>();
    let goal = |x: &[V2]| -> Vec<f64> { lines.iter().map(|(way, on)| on.iter().map(|&v| x[v][*way]).sum::<f64>() / on.len() as f64).collect() };
    let mut x = x;
    for &w in force {
        if std::time::Instant::now() > until {
            return None;
        }
        let c = goal(&x);
        let cost = |x: &[V2]| whole * energy(&tris, x) + 0.5 * w * lines.iter().zip(&c).map(|((way, on), c)| on.iter().map(|&v| (x[v][*way] - c).powi(2)).sum::<f64>()).sum::<f64>();
        let e = cost(&x);
        sys.fill(&tris, &x, Shape::Even, &[]);
        for ((way, on), c) in lines.iter().zip(&c) {
            for &v in on {
                let d = sys.diag[v];
                sys.val[d][2 * way] += w;
                sys.rhs[v][*way] += w * c;
            }
        }
        let mut y = x.clone();
        sys.solve(&mut y, &patch.pos, 1e-3);
        let dir: Vec<V2> = y.iter().zip(&x).map(|(a, b)| [a[0] - b[0], a[1] - b[1]]).collect();
        let mut step = (0.9 * max_step(&tris, &x, &dir)).min(1.0);
        for _ in 0..12 {
            let t: Vec<V2> = x.iter().zip(&dir).map(|(a, b)| [a[0] + step * b[0], a[1] + step * b[1]]).collect();
            if cost(&t) < e {
                x = t;
                break;
            }
            step *= 0.5;
        }
    }
    // 最後剩一點點誤差，直接放到線上
    let c = goal(&x);
    for ((way, on), c) in lines.iter().zip(&c) {
        on.iter().for_each(|&v| x[v][*way] = *c);
    }
    let q = quality(&tris, &x);
    (q.mean <= limit && q.bad < 0.01 && flips(patch, &x) == 0 && !overlaps(patch, &x)).then_some((x, q))
}

/// 攤平後如果有地方互相壓到（擠在一起的手指、腳趾），把壓進去的邊推出來，推到不重疊為止。
/// 附近會稍微變形，品質由呼叫端決定要不要。
pub fn flatten_apart(patch: &Patch, effort: &Effort) -> Option<(Vec<V2>, Quality)> {
    let tris = rest(patch);
    let n = patch.pos.len();
    let mut sys = System::new(n, &tris);
    let (mut x, _) = descend(patch, &tris, &mut sys, tutte(patch)?, &Effort { target: 0.0, ..*effort }, 5)?;
    let whole = 2.0 * tris.iter().map(|t| t.area).sum::<f64>();
    let segs: Vec<[usize; 2]> = patch.loops.iter().flat_map(|l| (0..l.len()).map(move |i| [l[i] as usize, l[(i + 1) % l.len()] as usize])).collect();
    let mut rim: Vec<usize> = segs.iter().map(|s| s[0]).collect();
    rim.sort_unstable();
    rim.dedup();
    let gap = 0.15 * segs.iter().map(|s| len(sub(patch.pos[s[0]], patch.pos[s[1]]))).sum::<f64>() / segs.len().max(1) as f64;
    // 每個被推的點：要去哪裡、多用力
    let mut pull: std::collections::BTreeMap<usize, (V2, f64)> = std::collections::BTreeMap::new();
    for _ in 0..40 {
        if crossings(patch, &x, true)?.is_empty() {
            let q = quality(&tris, &x);
            return Some((x, q));
        }
        for &v in &rim {
            let p = x[v];
            let inside = patch.tris.iter().any(|t| {
                if t.contains(&(v as u32)) {
                    return false;
                }
                let [a, b, c] = t.map(|i| x[i as usize]);
                if p[0] < a[0].min(b[0]).min(c[0]) || p[0] > a[0].max(b[0]).max(c[0]) || p[1] < a[1].min(b[1]).min(c[1]) || p[1] > a[1].max(b[1]).max(c[1]) {
                    return false;
                }
                let o = |p: V2, q: V2, r: V2| (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
                o(a, b, p) >= 0.0 && o(b, c, p) >= 0.0 && o(c, a, p) >= 0.0
            });
            if !inside {
                // 已經推出來的留在原地，不然會彈回去
                if let Some(t) = pull.get_mut(&v) {
                    t.0 = p;
                }
                continue;
            }
            let mut best = (f64::INFINITY, p);
            for s in segs.iter().filter(|s| !s.contains(&v)) {
                let (a, b) = (x[s[0]], x[s[1]]);
                let d = [b[0] - a[0], b[1] - a[1]];
                let k = (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / (d[0] * d[0] + d[1] * d[1]).max(1e-300)).clamp(0.0, 1.0);
                let q = [a[0] + k * d[0], a[1] + k * d[1]];
                let far = (q[0] - p[0]).hypot(q[1] - p[1]);
                if far < best.0 {
                    best = (far, q);
                }
            }
            if !best.0.is_finite() {
                continue;
            }
            // 兩邊各讓一半，再多留一點縫
            let k = 0.5 + gap / best.0.max(1e-3 * gap);
            let to = [0, 1].map(|i| p[i] + k.min(1e3) * (best.1[i] - p[i]));
            let w = pull.get(&v).map_or(4.0, |t| (1.4 * t.1).min(1e3));
            pull.insert(v, (to, w));
        }
        let cost = |x: &[V2]| whole * energy(&tris, x) + 0.5 * pull.iter().map(|(&v, (t, w))| w * ((x[v][0] - t[0]).powi(2) + (x[v][1] - t[1]).powi(2))).sum::<f64>();
        let mut e = cost(&x);
        for _ in 0..5 {
            sys.fill(&tris, &x, Shape::Even, &[]);
            for (&v, (t, w)) in &pull {
                let d = sys.diag[v];
                sys.val[d][0] += w;
                sys.val[d][2] += w;
                sys.rhs[v][0] += w * t[0];
                sys.rhs[v][1] += w * t[1];
            }
            let mut y = x.clone();
            sys.solve(&mut y, &patch.pos, 1e-2);
            let dir: Vec<V2> = y.iter().zip(&x).map(|(a, b)| [a[0] - b[0], a[1] - b[1]]).collect();
            let mut step = (0.9 * max_step(&tris, &x, &dir)).min(1.0);
            let mut moved = false;
            for _ in 0..20 {
                let t: Vec<V2> = x.iter().zip(&dir).map(|(a, b)| [a[0] + step * b[0], a[1] + step * b[1]]).collect();
                let et = cost(&t);
                if et < e {
                    moved = e - et > 1e-4 * e;
                    x = t;
                    e = et;
                    break;
                }
                step *= 0.5;
            }
            if !moved {
                break;
            }
        }
    }
    None
}

pub fn cross_segments(a: V2, b: V2, c: V2, d: V2) -> bool {
    let o = |p: V2, q: V2, r: V2| (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
    let (o1, o2, o3, o4) = (o(a, b, c), o(a, b, d), o(c, d, a), o(c, d, b));
    (o1 > 0.0) != (o2 > 0.0) && (o3 > 0.0) != (o4 > 0.0)
}
