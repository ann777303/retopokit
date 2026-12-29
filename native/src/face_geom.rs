//! 自動做頭用的幾何工具：向量、三角形 BVH、位置加法線的配對格子、解方程式。
pub type V3 = [f64; 3];

#[inline] pub fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
#[inline] pub fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
#[inline] pub fn mul(a: V3, s: f64) -> V3 { [a[0] * s, a[1] * s, a[2] * s] }
#[inline] pub fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
#[inline] pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline] pub fn len(a: V3) -> f64 { dot(a, a).sqrt() }
#[inline] pub fn unit(a: V3) -> V3 { mul(a, 1.0 / (len(a) + 1e-12)) }

pub type M3 = [[f64; 3]; 3];
pub const EYE: M3 = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
#[inline] pub fn mv(m: &M3, v: V3) -> V3 { [dot(m[0], v), dot(m[1], v), dot(m[2], v)] }
/// m 的轉置乘 v
#[inline] pub fn mtv(m: &M3, v: V3) -> V3 {
    [m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
     m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
     m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2]]
}
pub fn mm(a: &M3, b: &M3) -> M3 {
    let mut o = [[0.; 3]; 3];
    for i in 0..3 { for j in 0..3 { for k in 0..3 { o[i][j] += a[i][k] * b[k][j]; } } }
    o
}
pub fn rodrigues(w: V3) -> M3 {
    let t = len(w);
    if t < 1e-12 { return EYE; }
    let k = mul(w, 1.0 / t);
    let (s, c) = t.sin_cos();
    let km: M3 = [[0., -k[2], k[1]], [k[2], 0., -k[0]], [-k[1], k[0], 0.]];
    let k2 = mm(&km, &km);
    let mut o = EYE;
    for i in 0..3 { for j in 0..3 { o[i][j] += s * km[i][j] + (1. - c) * k2[i][j]; } }
    o
}

/// 把工作分給各個 CPU 核心：`f(這一段的起點, 這一段)`。
pub fn par<T: Send, F: Fn(usize, &mut [T]) + Sync>(out: &mut [T], min: usize, f: F) {
    let n = out.len();
    let cores = std::thread::available_parallelism().map(|c| c.get()).unwrap_or(1);
    let parts = cores.min(n / min.max(1)).max(1);
    if parts == 1 { f(0, out); return; }
    let size = n.div_ceil(parts);
    std::thread::scope(|s| {
        for (i, c) in out.chunks_mut(size).enumerate() {
            let f = &f;
            s.spawn(move || f(i * size, c));
        }
    });
}

pub fn percentile(v: &[f64], p: f64) -> f64 {
    let mut a: Vec<f64> = v.to_vec();
    a.sort_unstable_by(|x, y| x.total_cmp(y));
    if a.is_empty() { return 0.; }
    let q = p / 100. * (a.len() - 1) as f64;
    let i = q.floor() as usize;
    let j = (i + 1).min(a.len() - 1);
    a[i] + (a[j] - a[i]) * (q - i as f64)
}

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03) }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn f(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
    /// 從 0 到 n-1 取 k 個不重複的索引
    pub fn choose(&mut self, n: usize, k: usize) -> Vec<usize> {
        let mut a: Vec<usize> = (0..n).collect();
        let k = k.min(n);
        for i in 0..k {
            let j = i + (self.next() % (n - i) as u64) as usize;
            a.swap(i, j);
        }
        a.truncate(k);
        a
    }
}

// -- BVH ---------------------------------------------------------------
struct Node { lo: V3, hi: V3, a: u32, b: u32 }   // 葉節點：a = 起點 | LEAF，b = 三角形數
const LEAF: u32 = 1 << 31;

pub struct Bvh { nodes: Vec<Node>, tri: Vec<[V3; 3]>, nrm: Vec<V3> }
#[derive(Clone, Copy)]
pub struct Hit { pub p: V3, pub n: V3, pub d: f64 }

impl Bvh {
    pub fn new(v: &[V3], t: &[[u32; 3]]) -> Self {
        let mid: Vec<V3> = t.iter().map(|t| {
            let (a, b, c) = (v[t[0] as usize], v[t[1] as usize], v[t[2] as usize]);
            mul(add(add(a, b), c), 1. / 3.)
        }).collect();
        let mut ids: Vec<u32> = (0..t.len() as u32).collect();
        let mut nodes = Vec::with_capacity(t.len() / 2 + 1);
        Self::build(v, t, &mid, &mut ids, 0, &mut nodes);
        let tri: Vec<[V3; 3]> = ids.iter().map(|&i| {
            let q = t[i as usize];
            [v[q[0] as usize], v[q[1] as usize], v[q[2] as usize]]
        }).collect();
        let nrm = tri.iter().map(|q| unit(cross(sub(q[1], q[0]), sub(q[2], q[0])))).collect();
        Bvh { nodes, tri, nrm }
    }
    fn build(v: &[V3], t: &[[u32; 3]], mid: &[V3], ids: &mut [u32], base: usize, out: &mut Vec<Node>) -> u32 {
        let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
        let (mut cl, mut ch) = (lo, hi);
        for &i in ids.iter() {
            for &k in &t[i as usize] {
                let p = v[k as usize];
                for a in 0..3 { lo[a] = lo[a].min(p[a]); hi[a] = hi[a].max(p[a]); }
            }
            let m = mid[i as usize];
            for a in 0..3 { cl[a] = cl[a].min(m[a]); ch[a] = ch[a].max(m[a]); }
        }
        let me = out.len() as u32;
        out.push(Node { lo, hi, a: base as u32 | LEAF, b: ids.len() as u32 });
        if ids.len() <= 6 { return me; }
        let e = sub(ch, cl);
        let ax = if e[0] >= e[1] && e[0] >= e[2] { 0 } else if e[1] >= e[2] { 1 } else { 2 };
        let h = ids.len() / 2;
        ids.select_nth_unstable_by(h, |&a, &b| mid[a as usize][ax].total_cmp(&mid[b as usize][ax]));
        let (l, r) = ids.split_at_mut(h);
        let a = Self::build(v, t, mid, l, base, out);
        let b = Self::build(v, t, mid, r, base + h, out);
        out[me as usize].a = a;
        out[me as usize].b = b;
        me
    }
    #[inline]
    fn box_d2(n: &Node, p: V3) -> f64 {
        let mut d = 0.;
        for a in 0..3 { let x = (n.lo[a] - p[a]).max(p[a] - n.hi[a]).max(0.); d += x * x; }
        d
    }
    pub fn closest(&self, p: V3, reach: f64) -> Option<Hit> {
        let mut best = reach * reach;
        let mut out = None;
        let mut st = vec![(0u32, Self::box_d2(&self.nodes[0], p))];
        while let Some((i, d)) = st.pop() {
            if d >= best { continue; }
            let n = &self.nodes[i as usize];
            if n.a & LEAF != 0 {
                let s = (n.a & !LEAF) as usize;
                for k in s..s + n.b as usize {
                    let q = tri_closest(p, &self.tri[k]);
                    let w = sub(q, p);
                    let d = dot(w, w);
                    if d < best { best = d; out = Some(Hit { p: q, n: self.nrm[k], d: d.sqrt() }); }
                }
            } else {
                let (da, db) = (Self::box_d2(&self.nodes[n.a as usize], p), Self::box_d2(&self.nodes[n.b as usize], p));
                if da < db { st.push((n.b, db)); st.push((n.a, da)); } else { st.push((n.a, da)); st.push((n.b, db)); }
            }
        }
        out
    }
    /// 射線最先打到的地方；`any` 打開時打到任何一個就回傳。
    pub fn ray(&self, o: V3, d: V3, reach: f64, any: bool) -> Option<Hit> {
        let inv = [1. / d[0], 1. / d[1], 1. / d[2]];
        let mut best = reach;
        let mut out = None;
        let mut st = vec![0u32];
        while let Some(i) = st.pop() {
            let n = &self.nodes[i as usize];
            let (mut a, mut b) = (0f64, best);
            for k in 0..3 {
                let (x, y) = ((n.lo[k] - o[k]) * inv[k], (n.hi[k] - o[k]) * inv[k]);
                a = a.max(x.min(y)); b = b.min(x.max(y));
            }
            if a > b { continue; }
            if n.a & LEAF != 0 {
                let s = (n.a & !LEAF) as usize;
                for k in s..s + n.b as usize {
                    let q = &self.tri[k];
                    let (e1, e2) = (sub(q[1], q[0]), sub(q[2], q[0]));
                    let h = cross(d, e2);
                    let det = dot(e1, h);
                    if det.abs() < 1e-300 { continue; }
                    let f = 1. / det;
                    let s0 = sub(o, q[0]);
                    let u = f * dot(s0, h);
                    if !(-1e-9..=1. + 1e-9).contains(&u) { continue; }
                    let c = cross(s0, e1);
                    let w = f * dot(d, c);
                    if w < -1e-9 || u + w > 1. + 1e-9 { continue; }
                    let t = f * dot(e2, c);
                    if t > 0. && t < best {
                        best = t;
                        out = Some(Hit { p: add(o, mul(d, t)), n: self.nrm[k], d: t });
                        if any { return out; }
                    }
                }
            } else { st.push(n.a); st.push(n.b); }
        }
        out
    }
}

fn tri_closest(p: V3, t: &[V3; 3]) -> V3 {
    let (a, b, c) = (t[0], t[1], t[2]);
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0. && d2 <= 0. { return a; }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0. && d4 <= d3 { return b; }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0. && d1 >= 0. && d3 <= 0. { return add(a, mul(ab, d1 / (d1 - d3))); }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0. && d5 <= d6 { return c; }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0. && d2 >= 0. && d6 <= 0. { return add(a, mul(ac, d2 / (d2 - d6))); }
    let va = d3 * d6 - d5 * d4;
    if va <= 0. && d4 - d3 >= 0. && d5 - d6 >= 0. {
        return add(b, mul(sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    }
    let k = 1. / (va + vb + vc);
    add(a, add(mul(ab, vb * k), mul(ac, vc * k)))
}

// -- 位置加法線的格子 ---------------------------------------------------------------
/// 在（位置, lambda * 法線）裡找最近的點，結果是精確的；依位置分格加速。
pub struct Grid { lo: V3, cell: f64, dim: [i64; 3], start: Vec<u32>, row: Vec<[f32; 6]>, id: Vec<u32> }

impl Grid {
    pub fn new(p: &[V3], n: &[V3], lam: f64, cell: f64) -> Self {
        let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
        for q in p { for a in 0..3 { lo[a] = lo[a].min(q[a]); hi[a] = hi[a].max(q[a]); } }
        let mut cell = cell;
        let mut dim;
        loop {
            dim = [0i64; 3];
            for a in 0..3 { dim[a] = ((hi[a] - lo[a]) / cell).floor() as i64 + 1; }
            if dim[0] * dim[1] * dim[2] <= 2_000_000 { break; }
            cell *= 1.5;
        }
        let at = |q: V3| -> usize {
            let c = |a: usize| (((q[a] - lo[a]) / cell) as i64).clamp(0, dim[a] - 1);
            ((c(0) * dim[1] + c(1)) * dim[2] + c(2)) as usize
        };
        let mut start = vec![0u32; (dim[0] * dim[1] * dim[2]) as usize + 1];
        for q in p { start[at(*q) + 1] += 1; }
        for i in 1..start.len() { start[i] += start[i - 1]; }
        let mut fill = start.clone();
        let mut row = vec![[0f32; 6]; p.len()];
        let mut id = vec![0u32; p.len()];
        for i in 0..p.len() {
            let c = at(p[i]);
            let k = fill[c] as usize;
            fill[c] += 1;
            row[k] = Self::pack(sub(p[i], lo), n[i], lam);
            id[k] = i as u32;
        }
        Grid { lo, cell, dim, start, row, id }
    }
    #[inline]
    fn pack(p: V3, n: V3, l: f64) -> [f32; 6] {
        [p[0] as f32, p[1] as f32, p[2] as f32, (n[0] * l) as f32, (n[1] * l) as f32, (n[2] * l) as f32]
    }
    pub fn nearest(&self, p: V3, n: V3, lam: f64) -> usize {
        let q0 = sub(p, self.lo);
        let q = Self::pack(q0, n, lam);
        let c = [0, 1, 2].map(|a| (q0[a] / self.cell).floor() as i64);
        let far = (0..3).map(|a| c[a].abs().max((c[a] - self.dim[a] + 1).abs())).max().unwrap();
        // 從第一圈碰得到格子的地方開始
        let first = (0..3).map(|a| (-c[a]).max(c[a] - self.dim[a] + 1).max(0)).max().unwrap();
        let (mut best, mut bi) = (f32::MAX, 0u32);
        let mut r = first;
        while r <= far {
            if r > 0 {
                let m = ((r - 1) as f64 * self.cell) as f32;
                if m * m > best { break; }
            }
            let (x0, x1) = ((c[0] - r).max(0), (c[0] + r).min(self.dim[0] - 1));
            let (y0, y1) = ((c[1] - r).max(0), (c[1] + r).min(self.dim[1] - 1));
            for x in x0..=x1 {
                for y in y0..=y1 {
                    let edge = (x - c[0]).abs() == r || (y - c[1]).abs() == r;
                    let b = (x * self.dim[1] + y) * self.dim[2];
                    if edge {
                        let (z0, z1) = ((c[2] - r).max(0), (c[2] + r).min(self.dim[2] - 1));
                        if z0 <= z1 { self.scan((b + z0) as usize, (b + z1) as usize, &q, &mut best, &mut bi); }
                    } else {
                        for z in [c[2] - r, c[2] + r] {
                            if z >= 0 && z < self.dim[2] { self.scan((b + z) as usize, (b + z) as usize, &q, &mut best, &mut bi); }
                        }
                    }
                }
            }
            r += 1;
        }
        bi as usize
    }
    #[inline]
    fn scan(&self, a: usize, b: usize, q: &[f32; 6], best: &mut f32, bi: &mut u32) {
        for k in self.start[a] as usize..self.start[b + 1] as usize {
            let w = &self.row[k];
            let mut d = 0f32;
            for j in 0..6 { let e = w[j] - q[j]; d += e * e; }
            if d < *best { *best = d; *bi = self.id[k]; }
        }
    }
    pub fn all(&self, p: &[V3], n: &[V3], lam: f64) -> Vec<usize> {
        let mut out = vec![0usize; p.len()];
        par(&mut out, 400, |s, c| for (i, o) in c.iter_mut().enumerate() { *o = self.nearest(p[s + i], n[s + i], lam); });
        out
    }
}

// -- 解方程式 ---------------------------------------------------------------
/// 部分選主元的高斯消去法；`b` 每一列放 `m` 組右邊的數字。
pub fn solve_dense(a: &mut [f64], b: &mut [f64], n: usize, m: usize) -> bool {
    for k in 0..n {
        let mut p = k;
        for i in k + 1..n { if a[i * n + k].abs() > a[p * n + k].abs() { p = i; } }
        if a[p * n + k].abs() < 1e-300 { return false; }
        if p != k {
            for j in 0..n { a.swap(k * n + j, p * n + j); }
            for j in 0..m { b.swap(k * m + j, p * m + j); }
        }
        let (top, bot) = a.split_at_mut((k + 1) * n);
        let row = &top[k * n..];
        let inv = 1. / row[k];
        for i in 0..n - k - 1 {
            let r = &mut bot[i * n..(i + 1) * n];
            let f = r[k] * inv;
            if f == 0. { continue; }
            for j in k + 1..n { r[j] -= f * row[j]; }
            for j in 0..m { b[(k + 1 + i) * m + j] -= f * b[k * m + j]; }
        }
    }
    for k in (0..n).rev() {
        for j in 0..m {
            let mut s = b[k * m + j];
            for i in k + 1..n { s -= a[k * n + i] * b[i * m + j]; }
            b[k * m + j] = s / a[k * n + k];
        }
    }
    b.iter().all(|x| x.is_finite())
}

/// 有權重的旋轉、縮放、平移對齊 a -> b（Horn 的四元數解法）。
pub fn similarity(a: &[V3], b: &[V3], w: &[f64]) -> (M3, f64, V3) {
    let sw: f64 = w.iter().sum::<f64>() + 1e-12;
    let (mut ma, mut mb) = ([0.; 3], [0.; 3]);
    for i in 0..a.len() { ma = add(ma, mul(a[i], w[i] / sw)); mb = add(mb, mul(b[i], w[i] / sw)); }
    let mut s = [[0.; 3]; 3];
    let mut va = 0.;
    for i in 0..a.len() {
        let (p, q, k) = (sub(a[i], ma), sub(b[i], mb), w[i] / sw);
        va += k * dot(p, p);
        for r in 0..3 { for c in 0..3 { s[r][c] += k * p[r] * q[c]; } }
    }
    let mut n = [
        [s[0][0] + s[1][1] + s[2][2], s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0]],
        [0., s[0][0] - s[1][1] - s[2][2], s[0][1] + s[1][0], s[2][0] + s[0][2]],
        [0., 0., -s[0][0] + s[1][1] - s[2][2], s[1][2] + s[2][1]],
        [0., 0., 0., -s[0][0] - s[1][1] + s[2][2]]];
    for i in 0..4 { for j in 0..i { n[i][j] = n[j][i]; } }
    let mut v = [[0.; 4]; 4];
    for i in 0..4 { v[i][i] = 1.; }
    for _ in 0..60 {
        let mut off = 0.;
        for p in 0..4 { for q in p + 1..4 {
            off += n[p][q] * n[p][q];
            if n[p][q].abs() < 1e-300 { continue; }
            let th = (n[q][q] - n[p][p]) / (2. * n[p][q]);
            let t = th.signum() / (th.abs() + (th * th + 1.).sqrt());
            let t = if th == 0. { 1. } else { t };
            let c = 1. / (t * t + 1.).sqrt();
            let z = t * c;
            for k in 0..4 { let (x, y) = (n[k][p], n[k][q]); n[k][p] = c * x - z * y; n[k][q] = z * x + c * y; }
            for k in 0..4 { let (x, y) = (n[p][k], n[q][k]); n[p][k] = c * x - z * y; n[q][k] = z * x + c * y; }
            for k in 0..4 { let (x, y) = (v[k][p], v[k][q]); v[k][p] = c * x - z * y; v[k][q] = z * x + c * y; }
        } }
        if off < 1e-30 * (va * va + 1e-300) { break; }
    }
    let mut m = 0;
    for i in 1..4 { if n[i][i] > n[m][m] { m = i; } }
    let (q0, x, y, z) = (v[0][m], v[1][m], v[2][m], v[3][m]);
    let r: M3 = [
        [q0 * q0 + x * x - y * y - z * z, 2. * (x * y - q0 * z), 2. * (x * z + q0 * y)],
        [2. * (x * y + q0 * z), q0 * q0 - x * x + y * y - z * z, 2. * (y * z - q0 * x)],
        [2. * (x * z - q0 * y), 2. * (y * z + q0 * x), q0 * q0 - x * x - y * y + z * z]];
    let mut tr = 0.;
    for i in 0..3 { for j in 0..3 { tr += r[i][j] * s[j][i]; } }
    let sc = tr / (va + 1e-12);
    (r, sc, sub(mb, mul(mv(&r, ma), sc)))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cloud(n: usize, s: u64) -> Vec<V3> { let mut r = Rng::new(s); (0..n).map(|_| [r.f(), r.f(), r.f()]).collect() }
    #[test] fn grid_is_exact() {
        let (p, n) = (cloud(3000, 1), cloud(3000, 2).into_iter().map(unit).collect::<Vec<_>>());
        let g = Grid::new(&p, &n, 0.16, 0.05);
        let mut q = cloud(500, 3); for (i, x) in q.iter_mut().enumerate() { if i % 5 == 0 { *x = mul(sub(*x, [0.5; 3]), 6.); } }
        let m: Vec<V3> = cloud(500, 4).into_iter().map(unit).collect();
        for i in 0..500 {
            let d = |j: usize| { let a = sub(p[j], q[i]); let b = mul(sub(n[j], m[i]), 0.16); dot(a, a) + dot(b, b) };
            let b = (0..3000).map(d).fold(f64::MAX, f64::min);
            assert!((d(g.nearest(q[i], m[i], 0.16)) - b).abs() < 1e-5 * (1. + b), "{i}");
        }
    }
    #[test] fn bvh_is_exact() {
        let v = cloud(900, 5); let t: Vec<[u32; 3]> = (0..300).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
        let b = Bvh::new(&v, &t);
        for (q, d) in cloud(300, 6).into_iter().zip(cloud(300, 7)) {
            let d = unit(sub(d, [0.5; 3]));
            let (mut c, mut r) = (f64::MAX, f64::MAX);
            for f in &t { let one = Bvh::new(&v, &[*f]);
                c = c.min(one.closest(q, 9.).unwrap().d); if let Some(h) = one.ray(q, d, 9., false) { r = r.min(h.d); } }
            assert!((b.closest(q, 9.).unwrap().d - c).abs() < 1e-12);
            assert_eq!(b.ray(q, d, 9., false).map(|h| h.d).unwrap_or(f64::MAX), r);
        }
    }
    #[test] fn similarity_recovers() {
        let a = cloud(50, 8); let r = rodrigues([0.3, -2.0, 0.9]); let w = vec![1.; 50];
        let b: Vec<V3> = a.iter().map(|p| add(mul(mv(&r, *p), 2.5), [1., 2., 3.])).collect();
        let (q, s, t) = similarity(&a, &b, &w);
        assert!((s - 2.5).abs() < 1e-9);
        for i in 0..50 { assert!(len(sub(add(mul(mv(&q, a[i]), s), t), b[i])) < 1e-9); }
    }
}
