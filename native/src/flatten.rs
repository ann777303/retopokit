//! 把一塊網格攤平成 2D，盡量不變形，而且保證沒有面翻過去。
//!
//! 做法是 SLIM（Rabinovich 等人，2017）：每一輪解一個加權最小平方，
//! 再沿著不會翻面的方向走，讓每個三角形的形狀和大小都盡量和 3D 一樣。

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
    /// 平均拉伸，1 是完全沒變形
    pub mean: f64,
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
            let y = (dot(ac, ac) - x * x).max(0.0).sqrt().max(longest * 2e-3);
            let (l, x) = (l.max(longest * 2e-3), x);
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
    for t in tris {
        let (_, s1, s2) = polar(&jac(t, x));
        let s = if s2 > 0.0 { s1.max(1.0 / s2).min(20.0) } else { 20.0 };
        m += t.area * s;
        w += t.area;
        if s > 1.5 {
            bad += t.area;
        }
    }
    Quality { mean: m / w, bad: bad / w }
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
        System { val: vec![[0.0; 3]; col.len()], rhs: vec![[0.0; 2]; n], off, col, diag, slot }
    }

    /// rigid 為真時只求接近剛體（容許從翻面的狀態開始）。
    fn fill(&mut self, tris: &[Tri], x: &[V2], rigid: bool, pin: &[bool]) {
        self.val.iter_mut().for_each(|v| *v = [0.0; 3]);
        self.rhs.iter_mut().for_each(|v| *v = [0.0; 2]);
        for (t, slot) in tris.iter().zip(&self.slot) {
            let j = jac(t, x);
            let (r, s1, s2) = polar(&j);
            let m = if rigid {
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

    /// 共軛梯度法，從 x 開始找。
    fn solve(&self, x: &mut [V2], max_iter: usize, tol: f64) {
        let n = x.len();
        let inv: Vec<[f64; 3]> = self
            .diag
            .iter()
            .map(|&d| {
                let v = self.val[d];
                let det = (v[0] * v[2] - v[1] * v[1]).max(1e-300);
                [v[2] / det, -v[1] / det, v[0] / det]
            })
            .collect();
        let pre = |r: &[V2], z: &mut [V2]| {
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
                break;
            }
            self.mul(&d, &mut q);
            let dq = ip(&d, &q);
            if dq <= 0.0 || !dq.is_finite() {
                break;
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
    }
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
    for (i, &v) in lp.iter().enumerate() {
        let a = std::f64::consts::TAU * acc / sum;
        x[v as usize] = [radius * a.cos(), radius * a.sin()];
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
    // 對稱正定，用共軛梯度法
    let free: Vec<usize> = (0..total).filter(|&i| !fixed[i]).collect();
    let apply = |p: &[V2], out: &mut [V2]| {
        for &i in &free {
            let mut s = [nb[i].len() as f64 * p[i][0], nb[i].len() as f64 * p[i][1]];
            for &j in &nb[i] {
                s[0] -= p[j][0];
                s[1] -= p[j][1];
            }
            out[i] = s;
        }
    };
    let mut r = vec![[0.0; 2]; total];
    apply(&x, &mut r);
    r.iter_mut().for_each(|v| *v = [-v[0], -v[1]]);
    let z0 = |r: &Vec<V2>| -> Vec<V2> {
        r.iter().zip(&nb).map(|(v, l)| { let k = 1.0 / l.len().max(1) as f64; [v[0] * k, v[1] * k] }).collect()
    };
    let ip = |a: &[V2], b: &[V2]| free.iter().map(|&i| a[i][0] * b[i][0] + a[i][1] * b[i][1]).sum::<f64>();
    let mut z = z0(&r);
    let mut d = vec![[0.0; 2]; total];
    free.iter().for_each(|&i| d[i] = z[i]);
    let mut q = vec![[0.0; 2]; total];
    let mut rz = ip(&r, &z);
    let stop = rz * 1e-24;
    for _ in 0..(4 * total + 50).min(6000) {
        if rz <= stop || rz < 1e-300 {
            break;
        }
        apply(&d, &mut q);
        let dq = ip(&d, &q);
        if dq <= 0.0 {
            break;
        }
        let a = rz / dq;
        for &i in &free {
            for k in 0..2 {
                x[i][k] += a * d[i][k];
                r[i][k] -= a * q[i][k];
            }
        }
        z = z0(&r);
        let next = ip(&r, &z);
        let b = next / rz;
        rz = next;
        for &i in &free {
            for k in 0..2 {
                d[i][k] = z[i][k] + b * d[i][k];
            }
        }
    }
    x.truncate(n);
    patch.tris.iter().all(|t| signed_volume(t, &x)).then_some(x)
}

/// 離邊界最遠、最凸出的頂點（頭頂、耳朵尖、手指尖），從邊界切到那裡最能減少變形。
pub fn tip(patch: &Patch) -> Option<usize> {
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
}

/// 攤平。start 是起點（可以有翻面，會先試著救）。失敗回傳 None。
pub fn flatten(patch: &Patch, start: Option<Vec<V2>>, effort: &Effort) -> Option<(Vec<V2>, Quality)> {
    let tris = rest(patch);
    let n = patch.pos.len();
    let mut sys = System::new(n, &tris);
    let cg = 60 + (n as f64).sqrt() as usize * 4;
    let mut x = match start {
        Some(s) if s.len() == n && s.iter().flatten().all(|v| v.is_finite()) => {
            let mut s = s;
            let mut left = flips(patch, &s);
            let mut stuck = 0;
            for _ in 0..12 {
                if left == 0 || (effort.target > 0.0 && stuck >= 2) {
                    break;
                }
                sys.fill(&tris, &s, true, &[]);
                sys.solve(&mut s, cg, 1e-2);
                let now = flips(patch, &s);
                stuck = if now < left { 0 } else { stuck + 1 };
                left = now;
            }
            match left {
                0 => s,
                // 只是試接的話，擺好位置還是一直翻面就是接不起來
                _ if effort.target > 0.0 => return None,
                _ => tutte(patch)?,
            }
        }
        _ => tutte(patch)?,
    };
    let mut e = energy(&tris, &x);
    if !e.is_finite() {
        return None;
    }
    let mut last = f64::INFINITY;
    for it in 0..effort.iterations {
        sys.fill(&tris, &x, false, &[]);
        let mut y = x.clone();
        sys.solve(&mut y, cg, effort.solve);
        let d: Vec<V2> = y.iter().zip(&x).map(|(a, b)| [a[0] - b[0], a[1] - b[1]]).collect();
        let mut step = (0.9 * max_step(&tris, &x, &d)).min(1.0);
        let mut moved = false;
        for _ in 0..30 {
            let t: Vec<V2> = x.iter().zip(&d).map(|(a, b)| [a[0] + step * b[0], a[1] + step * b[1]]).collect();
            let et = energy(&tris, &t);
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
        if effort.target > 0.0 {
            let now = quality(&tris, &x).mean;
            if it >= 2 && now > effort.target && now - effort.target > 5.0 * (last - now) {
                break;
            }
            last = now;
        }
    }
    (flips(patch, &x) == 0).then(|| { let q = quality(&tris, &x); (x, q) })
}

/// 邊界有沒有自己交叉。沒有面翻過去、邊界又不交叉，整塊就不會重疊。
pub fn overlaps(patch: &Patch, x: &[V2]) -> bool {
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
    let mut grid: std::collections::HashMap<(i32, i32), Vec<usize>> = std::collections::HashMap::new();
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

/// 攤平後如果有地方互相壓到（擠在一起的手指、腳趾），把壓進去的邊推出來，推到不重疊為止。
/// 附近會稍微變形，品質由呼叫端決定要不要。
pub fn flatten_apart(patch: &Patch, effort: &Effort) -> Option<(Vec<V2>, Quality)> {
    let (mut x, _) = flatten(patch, None, &Effort { target: 0.0, ..*effort })?;
    let tris = rest(patch);
    let n = patch.pos.len();
    let whole = 2.0 * tris.iter().map(|t| t.area).sum::<f64>();
    let segs: Vec<[usize; 2]> = patch.loops.iter().flat_map(|l| (0..l.len()).map(move |i| [l[i] as usize, l[(i + 1) % l.len()] as usize])).collect();
    let mut rim: Vec<usize> = segs.iter().map(|s| s[0]).collect();
    rim.sort_unstable();
    rim.dedup();
    let gap = 0.15 * segs.iter().map(|s| len(sub(patch.pos[s[0]], patch.pos[s[1]]))).sum::<f64>() / segs.len().max(1) as f64;
    let mut sys = System::new(n, &tris);
    let cg = 60 + (n as f64).sqrt() as usize * 4;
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
            sys.fill(&tris, &x, false, &[]);
            for (&v, (t, w)) in &pull {
                let d = sys.diag[v];
                sys.val[d][0] += w;
                sys.val[d][2] += w;
                sys.rhs[v][0] += w * t[0];
                sys.rhs[v][1] += w * t[1];
            }
            let mut y = x.clone();
            sys.solve(&mut y, cg, 1e-2);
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

fn cross_segments(a: V2, b: V2, c: V2, d: V2) -> bool {
    let o = |p: V2, q: V2, r: V2| (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
    let (o1, o2, o3, o4) = (o(a, b, c), o(a, b, d), o(c, d, a), o(c, d, b));
    (o1 > 0.0) != (o2 > 0.0) && (o3 > 0.0) != (o4 > 0.0)
}
