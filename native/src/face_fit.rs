//! 自動做頭的核心：把布好線的頭（模板）貼到雕刻上。Z 朝上，臉朝哪邊都可以。
use crate::face_geom::*;
use std::f64::consts::PI;

const LAMBDA_N: f64 = 0.16; // 配對時法線相對於位置的比重
const ASYM: f64 = 2.0; // 越大越不容易長成左右不對稱的臉
const SAMPLES: usize = 16000;
const DENSE: usize = 8000; // 眼睛和嘴巴附近多取一些樣本
const UNSURE: f64 = 0.055; // 真的頭大約 .04～.05，一顆球是 .07
const NOT_A_HEAD: f64 = 0.12;

pub enum Stop { Cancelled, Error(&'static str) }
type Res<T> = Result<T, Stop>;

// -- 模板 ---------------------------------------------------------------
pub struct Lod { ids: Vec<[usize; 3]>, w: Vec<V3> }
pub struct Template {
    n: usize, k: usize, mean: Vec<V3>, modes: Vec<f32>, f: Vec<[u32; 4]>, mir: Vec<usize>,
    core: Vec<f64>, rim: Vec<f64>, neck: Vec<usize>, chin: usize, rings: [Vec<usize>; 3],
    pub lods: Vec<Lod>, asym: Vec<f64>,
}
struct Reader<'a>(&'a [u8]);
impl Reader<'_> {
    fn n(&mut self) -> usize { let v = i32::from_le_bytes(self.0[..4].try_into().unwrap()); self.0 = &self.0[4..]; v as usize }
    fn take<const W: usize, T>(&mut self, f: impl Fn([u8; W]) -> T) -> Vec<T> {
        let n = self.n();
        let v = self.0[..n * W].chunks_exact(W).map(|c| f(c.try_into().unwrap())).collect();
        self.0 = &self.0[n * W..];
        v
    }
    fn i(&mut self) -> Vec<usize> { self.take(|b| i32::from_le_bytes(b) as usize) }
    fn f(&mut self) -> Vec<f64> { self.take(|b| f32::from_le_bytes(b) as f64) }
}
fn v3s(a: Vec<f64>) -> Vec<V3> { a.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect() }

impl Template {
    pub fn size(&self) -> usize { self.n }
    pub fn get() -> &'static Template {
        static T: std::sync::OnceLock<Template> = std::sync::OnceLock::new();
        T.get_or_init(Self::load)
    }
    fn load() -> Template {
        let mut r = Reader(include_bytes!("face_model.bin"));
        let h = r.i();
        let (n, k) = (h[0], h[1]);
        let mean = v3s(r.f());
        let sc = r.f();
        let q: Vec<i16> = r.take(i16::from_le_bytes);
        let modes: Vec<f32> = q.iter().enumerate().map(|(i, &x)| (x as f64 * sc[i / (3 * n)]) as f32).collect();
        let f = r.i().chunks_exact(4).map(|c| [c[0] as u32, c[1] as u32, c[2] as u32, c[3] as u32]).collect();
        let mir = r.i();
        let (core, rim) = (r.f(), r.f());
        let neck = r.i();
        let chin = r.i()[0];
        let rings = [r.i(), r.i(), r.i()];
        let lods = (0..4).map(|_| Lod {
            ids: r.i().chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(), w: v3s(r.f()),
        }).collect();
        // 每個臉型參數會讓左右差多少
        let pick: Vec<usize> = (0..n).step_by(3).collect();
        let s = [-1f64, 1., 1.];
        let d: Vec<Vec<f64>> = (0..k).map(|m| pick.iter().flat_map(|&v| (0..3).map({
            let (modes, mir) = (&modes, &mir);
            move |a| (modes[(m * n + v) * 3 + a] as f64) - s[a] * modes[(m * n + mir[v]) * 3 + a] as f64
        })).collect()).collect();
        let mut asym = vec![0.; k * k];
        for i in 0..k { for j in 0..k {
            asym[i * k + j] = d[i].iter().zip(&d[j]).map(|(a, b)| a * b).sum::<f64>() / (pick.len() * 3) as f64 * 3.;
        } }
        Template { n, k, mean, modes, f, mir, core, rim, neck, chin, rings, lods, asym }
    }
    #[inline] fn mode(&self, m: usize, v: usize) -> V3 {
        let i = (m * self.n + v) * 3;
        [self.modes[i] as f64, self.modes[i + 1] as f64, self.modes[i + 2] as f64]
    }
}

pub fn quad_normals(v: &[V3], f: &[[u32; 4]]) -> Vec<V3> {
    let mut n = vec![[0.; 3]; v.len()];
    for q in f {
        let [a, b, c, d] = q.map(|i| v[i as usize]);
        let m = cross(sub(c, a), sub(d, b));
        for &i in q { n[i as usize] = add(n[i as usize], m); }
    }
    for x in n.iter_mut() { *x = unit(*x); }
    n
}

// -- 雕刻 ---------------------------------------------------------------
struct Sculpt { v: Vec<V3>, t: Vec<[u32; 3]>, vn: Vec<V3>, bvh: Bvh, size: f64, p: Vec<V3>, n: Vec<V3> }

impl Sculpt {
    fn new(v: Vec<V3>, t: Vec<[u32; 3]>) -> Res<Sculpt> {
        let mut t: Vec<[u32; 3]> = t.into_iter().filter(|q| {
            let [a, b, c] = q.map(|i| v[i as usize]);
            len(cross(sub(b, a), sub(c, a))) > 0.
        }).collect();
        if t.len() < 200 { return Err(Stop::Error("small")); }
        let mut vn = vec![[0.; 3]; v.len()];
        for q in &t {
            let [a, b, c] = q.map(|i| v[i as usize]);
            let m = cross(sub(b, a), sub(c, a));
            for &i in q { vn[i as usize] = add(vn[i as usize], m); }
        }
        for x in vn.iter_mut() { *x = unit(*x); }
        let bvh = Bvh::new(&v, &t);
        let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
        for q in &t { for &i in q { let p = v[i as usize]; for a in 0..3 { lo[a] = lo[a].min(p[a]); hi[a] = hi[a].max(p[a]); } } }
        let e = sub(hi, lo);
        let size = e[0].max(e[1]).max(e[2]);
        let mut s = Sculpt { v, t: vec![], vn, bvh, size, p: vec![], n: vec![] };
        let probe = s.sample(&t, f64::MIN, 500).0.len();
        if probe < 250 {
            // 也許是整個網格的法線反了
            let flip: Vec<[u32; 3]> = t.iter().map(|q| [q[2], q[1], q[0]]).collect();
            for x in s.vn.iter_mut() { *x = mul(*x, -1.); }
            if s.sample(&flip, f64::MIN, 500).0.len() > probe {
                s.bvh = Bvh::new(&s.v, &flip);
                t = flip;
            } else { for x in s.vn.iter_mut() { *x = mul(*x, -1.); } }
        }
        s.t = t;
        s.resample(f64::MIN)?;
        if s.p.len() < SAMPLES / 20 { return Err(Stop::Error("inside")); }
        Ok(s)
    }
    fn resample(&mut self, zmin: f64) -> Res<()> {
        let (p, n) = self.sample(&self.t, zmin, SAMPLES);
        if p.is_empty() { return Err(Stop::Error("inside")); }
        self.p = p; self.n = n;
        Ok(())
    }
    /// 眼睛和嘴巴附近的環線很密，多取一些樣本。
    fn densify(&mut self, spots: &[V3], radius: f64) {
        let near: Vec<[u32; 3]> = self.t.iter().filter(|q| {
            let [a, b, c] = q.map(|i| self.v[i as usize]);
            let m = mul(add(add(a, b), c), 1. / 3.);
            spots.iter().any(|s| len(sub(m, *s)) < radius)
        }).copied().collect();
        if near.len() < 50 { return; }
        let (p, n) = self.sample(&near, f64::MIN, DENSE);
        self.p.extend(p); self.n.extend(n);
    }
    /// 在 zmin 以上的外表面依面積取樣。
    fn sample(&self, t: &[[u32; 3]], zmin: f64, count: usize) -> (Vec<V3>, Vec<V3>) {
        let mut cum = Vec::with_capacity(t.len());
        let mut sum = 0.;
        for q in t {
            let [a, b, c] = q.map(|i| self.v[i as usize]);
            if a[2].max(b[2]).max(c[2]) > zmin { sum += len(cross(sub(b, a), sub(c, a))); }
            cum.push(sum);
        }
        if sum <= 0. { return (vec![], vec![]); }
        let mut rng = Rng::new(7);
        let raw: Vec<(V3, V3, V3)> = (0..count * 8 / 5).map(|_| {
            let x = rng.f() * sum;
            let q = t[cum.partition_point(|&c| c <= x).min(t.len() - 1)];
            let (r, u) = (rng.f().sqrt(), rng.f());
            let w = [1. - r, r * (1. - u), r * u];
            let [a, b, c] = q.map(|i| self.v[i as usize]);
            let [na, nb, nc] = q.map(|i| self.vn[i as usize]);
            let mix = |a, b, c| add(add(mul(a, w[0]), mul(b, w[1])), mul(c, w[2]));
            (mix(a, b, c), unit(mix(na, nb, nc)), unit(cross(sub(b, a), sub(c, a))))
        }).collect();
        // 只留看得到外面的點，口腔和眼窩裡面就不會算進來
        let eps = self.size * 1e-4;
        let mut ok = vec![false; raw.len()];
        par(&mut ok, 200, |s, c| for (i, o) in c.iter_mut().enumerate() {
            let (p, _, n) = raw[s + i];
            let side = unit(cross(n, if n[2].abs() < 0.9 { [0., 0., 1.] } else { [1., 0., 0.] }));
            let up = cross(n, side);
            let from = add(p, mul(n, eps));
            *o = [n, unit(add(n, side)), unit(sub(n, side)), unit(add(n, up)), unit(sub(n, up))]
                .iter().any(|d| self.bvh.ray(from, *d, f64::MAX, true).is_none());
        });
        let (mut p, mut n) = (vec![], vec![]);
        for (r, k) in raw.iter().zip(&ok) { if *k && p.len() < count { p.push(r.0); n.push(r.1); } }
        (p, n)
    }
    fn symmetric(&self) -> bool {
        let d: Vec<f64> = self.p.iter().step_by(12)
            .map(|p| self.bvh.closest([-p[0], p[1], p[2]], f64::MAX.sqrt()).map(|h| h.d).unwrap_or(0.)).collect();
        percentile(&d, 90.) < self.size * 0.002
    }
    /// 朝同一個方向、離得最近的表面點。
    fn snap(&self, x: V3, n: V3, reach: f64) -> Option<V3> {
        if let Some(h) = self.bvh.closest(x, reach) { if dot(h.n, n) > 0.25 { return Some(h.p); } }
        [n, mul(n, -1.)].iter().filter_map(|d| self.bvh.ray(x, *d, reach, false))
            .filter(|h| dot(h.n, n) > 0.25).min_by(|a, b| a.d.total_cmp(&b.d)).map(|h| h.p)
    }
}

// -- 配對 ---------------------------------------------------------------
#[derive(Clone)]
struct Pose { r: M3, s: f64, t: V3, c: Vec<f64> }

struct Fitter<'a> { d: &'a Template, s: Sculpt, q: Pose, marks: Vec<(usize, V3)> }

fn cost(p: V3, n: V3, x: V3, xn: V3, sc: f64) -> f64 {
    (len(sub(p, x)) / sc).min(0.2) + 0.08 * (1. - dot(n, xn))
}

impl Fitter<'_> {
    fn shape(&self) -> Vec<V3> {
        let d = self.d;
        let mut x = d.mean.clone();
        for (m, &c) in self.q.c.iter().enumerate() {
            if c == 0. { continue; }
            let q = &d.modes[m * d.n * 3..(m + 1) * d.n * 3];
            for (o, e) in x.iter_mut().zip(q.chunks_exact(3)) { for a in 0..3 { o[a] += c * e[a] as f64; } }
        }
        x
    }
    fn world(&self) -> Vec<V3> {
        self.shape().into_iter().map(|p| add(mul(mv(&self.q.r, p), self.q.s), self.q.t)).collect()
    }

    /// 從頭頂往下看寬度變化，猜幾個可能的頭部大小。
    fn guess(&self) -> (f64, Vec<f64>) {
        let p = &self.s.p;
        let top = p.iter().map(|q| q[2]).fold(f64::MIN, f64::max);
        let h = top - p.iter().map(|q| q[2]).fold(f64::MAX, f64::min);
        const N: usize = 48;
        let mut w: Vec<f64> = vec![];
        for i in 0..N {
            let (a, b) = (i as f64 / N as f64 * h, (i + 1) as f64 / N as f64 * h);
            let m: Vec<&V3> = p.iter().filter(|q| top - q[2] >= a && top - q[2] < b).collect();
            if m.len() < 8 { w.push(*w.last().unwrap_or(&0.)); continue; }
            let span = |k: usize| { let v: Vec<f64> = m.iter().map(|q| q[k]).collect(); percentile(&v, 97.) - percentile(&v, 3.) };
            w.push((span(0) * span(1)).max(0.).sqrt());
        }
        let g = |i: i64| w[i.clamp(0, N as i64 - 1) as usize];
        let w: Vec<f64> = (0..N as i64).map(|i| 0.25 * g(i - 1) + 0.5 * g(i) + 0.25 * g(i + 1)).collect();
        let (mut cand, mut peak) = (vec![], 0f64);
        for i in 1..N - 1 {
            peak = peak.max(w[i]);
            if w[i] <= w[i - 1] && w[i] < w[i + 1] && w[i] < 0.86 * peak && i > 3 {
                cand.push((i as f64 + 0.5) / N as f64 * h);
                if cand.len() == 2 { break; }
            }
        }
        cand.push(h);
        // 頭頂到脖子最細的地方大約是模板的 1.15 單位
        let first = cand[0];
        let mut out: Vec<f64> = cand.iter().map(|c| c / 1.15).collect();
        out.push(first / 1.4);
        out.push(h / 1.4);
        (top, out)
    }

    fn locate(&mut self, yaw: Option<f64>, tick: &mut dyn FnMut(f64) -> Res<()>) -> Res<()> {
        let (top, sizes) = self.guess();
        let d = self.d;
        let mut rng = Rng::new(1);
        let ids = rng.choose(d.n, 700);
        let nall = quad_normals(&d.mean, &d.f);
        let m: Vec<V3> = ids.iter().map(|&i| d.mean[i]).collect();
        let mn: Vec<V3> = ids.iter().map(|&i| nall[i]).collect();
        let crown = d.mean.iter().map(|p| p[2]).fold(f64::MIN, f64::max);
        let yaws: Vec<f64> = match yaw { Some(y) => vec![y], None => (0..8).map(|k| k as f64 * PI / 4.).collect() };
        let mut seen: Vec<f64> = vec![];
        struct Try { e: f64, r: M3, s: f64, t: V3 }
        let mut tries: Vec<Try> = vec![];
        for h in sizes {
            if seen.iter().any(|g| (h / g - 1.).abs() < 0.06) { continue; }
            seen.push(h);
            let sel: Vec<usize> = (0..self.s.p.len()).filter(|&i| self.s.p[i][2] > top - 1.35 * h).collect();
            if sel.len() < 200 { continue; }
            let k = rng.choose(sel.len(), 2500);
            let p: Vec<V3> = k.iter().map(|&i| self.s.p[sel[i]]).collect();
            let n: Vec<V3> = k.iter().map(|&i| self.s.n[sel[i]]).collect();
            let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
            for q in p.iter().filter(|q| q[2] > top - 0.75 * h) { for a in 0..3 { lo[a] = lo[a].min(q[a]); hi[a] = hi[a].max(q[a]); } }
            let mid = mul(add(lo, hi), 0.5);
            let mut out: Vec<Option<Try>> = yaws.iter().map(|_| None).collect();
            par(&mut out, 1, |start, c| for (o, y) in c.iter_mut().zip(&yaws[start..]) {
                let mut r = rodrigues([0., 0., *y]);
                let mut s = h;
                let mut t = [mid[0], mid[1], top - crown * s];
                let place = |r: &M3, s: f64, t: V3| -> (Vec<V3>, Vec<V3>) {
                    (m.iter().map(|q| add(mul(mv(r, *q), s), t)).collect(), mn.iter().map(|q| mv(r, *q)).collect())
                };
                // 法線的比重是 LAMBDA_N * s；s 小幅變動時共用同一份格子就夠準
                let mut g = Grid::new(&p, &n, LAMBDA_N * s, 0.08 * h);
                let mut gs = s;
                for _ in 0..22 {
                    let (x, xn) = place(&r, s, t);
                    if (s / gs - 1.).abs() > 0.03 { g = Grid::new(&p, &n, LAMBDA_N * s, 0.08 * h); gs = s; }
                    let j: Vec<usize> = (0..x.len()).map(|i| g.nearest(x[i], xn[i], LAMBDA_N * gs)).collect();
                    let e: Vec<f64> = (0..x.len()).map(|i| len(sub(p[j[i]], x[i]))).collect();
                    let cut = percentile(&e, 85.);
                    let w: Vec<f64> = (0..x.len()).map(|i| if e[i] <= cut { dot(n[j[i]], xn[i]).clamp(0., 1.) } else { 0. }).collect();
                    let to: Vec<V3> = j.iter().map(|&i| p[i]).collect();
                    (r, s, t) = similarity(&m, &to, &w);
                    s = s.clamp(0.75 * h, 1.3 * h);
                    if r[2][2] < 0.8 { break; }
                }
                let (x, xn) = place(&r, s, t);
                let lam = LAMBDA_N * s;
                let g = Grid::new(&p, &n, lam, 0.08 * h);
                let a = (0..x.len()).map(|i| { let j = g.nearest(x[i], xn[i], lam); cost(p[j], n[j], x[i], xn[i], s) }).sum::<f64>() / x.len() as f64;
                let g = Grid::new(&x, &xn, lam, 0.1 * h);
                let hd: Vec<usize> = (0..p.len()).filter(|&i| p[i][2] > top - 0.8 * s).collect();
                let b = hd.iter().map(|&i| { let j = g.nearest(p[i], n[i], lam); cost(p[i], n[i], x[j], xn[j], s) }).sum::<f64>() / hd.len().max(1) as f64;
                *o = Some(Try { e: a + b, r, s, t });
            });
            tries.extend(out.into_iter().flatten().filter(|t| t.e.is_finite()));
            tick(0.1 * seen.len() as f64)?;
        }
        tries.sort_by(|a, b| a.e.total_cmp(&b.e));
        let mut done: Vec<(M3, f64)> = vec![];
        let mut best: Option<(f64, Pose)> = None;
        for q in tries {
            let same = |r2: &M3| (0..3).map(|i| (0..3).map(|j| q.r[j][i] * r2[j][i]).sum::<f64>()).sum::<f64>();
            if done.iter().any(|(r2, s2)| same(r2) > 2.9 && (q.s / s2 - 1.).abs() < 0.05) { continue; }
            done.push((q.r, q.s));
            self.q = Pose { r: q.r, s: q.s, t: q.t, c: vec![0.; d.k] };
            for (k, ridge, it) in [(8, 3.0, 8), (20, 1.5, 8)] { for _ in 0..it { self.model_step(k, ridge, true)?; } }
            let e = self.score();
            if e.is_finite() && best.as_ref().is_none_or(|b| e < b.0) { best = Some((e, self.q.clone())); }
            tick(0.5 + 0.1 * done.len() as f64)?;
            if done.len() >= 5 { break; }
        }
        self.q = best.ok_or(Stop::Error("nohead"))?.1;
        Ok(())
    }

    fn score(&self) -> f64 {
        let x = self.world();
        let n = quad_normals(&x, &self.d.f);
        let (sc, lam) = (self.q.s, LAMBDA_N * self.q.s);
        let (p, pn) = (&self.s.p, &self.s.n);
        let g = Grid::new(p, pn, lam, 0.03 * sc);
        let i: Vec<usize> = (0..x.len()).step_by(3).collect();
        let a = i.iter().map(|&i| { let j = g.nearest(x[i], n[i], lam); cost(p[j], pn[j], x[i], n[i], sc) }).sum::<f64>() / i.len() as f64;
        let g = Grid::new(&x, &n, lam, 0.05 * sc);
        let chin = x[self.d.chin][2];
        let hd: Vec<usize> = (0..p.len()).filter(|&i| p[i][2] > chin).step_by(4).collect();
        let b = hd.iter().map(|&i| { let j = g.nearest(p[i], pn[i], lam); cost(p[i], pn[i], x[j], n[j], sc) }).sum::<f64>() / hd.len().max(1) as f64;
        a + b + 0.002 * self.q.c.iter().map(|c| c * c).sum::<f64>() / self.q.c.len() as f64
    }

    /// 姿勢和前 k 個臉型參數一起走一步 Gauss-Newton。
    fn model_step(&mut self, k: usize, ridge: f64, light: bool) -> Res<()> {
        let d = self.d;
        let (sc, lam) = (self.q.s, LAMBDA_N * self.q.s);
        let full = self.world();
        let fnr = quad_normals(&full, &d.f);
        let ids: Vec<usize> = if light { Rng::new(2).choose(d.n, 900) } else { (0..d.n).step_by(2).collect() };
        let step = if light { 3 } else { 1 };
        let p: Vec<V3> = self.s.p.iter().step_by(step).copied().collect();
        let pn: Vec<V3> = self.s.n.iter().step_by(step).copied().collect();
        let x: Vec<V3> = ids.iter().map(|&i| full[i]).collect();
        let xn: Vec<V3> = ids.iter().map(|&i| fnr[i]).collect();
        let j = Grid::new(&p, &pn, lam, 0.03 * sc).all(&x, &xn, lam);
        // 每一列：（模板頂點、方向、誤差、權重）
        let mut rows: Vec<(usize, V3, f64, f64)> = Vec::with_capacity(ids.len() * 6);
        let dist: Vec<f64> = (0..x.len()).map(|i| len(sub(p[j[i]], x[i])) / sc).collect();
        let cut = percentile(&dist, 90.).max(0.03);
        for i in 0..x.len() {
            let (q, n) = (p[j[i]], pn[j[i]]);
            let w = d.core[ids[i]] * dot(n, xn[i]).clamp(0., 1.).powi(2) / (1. + (dist[i] / cut).powi(4));
            let e = sub(q, x[i]);
            rows.push((ids[i], n, dot(e, n), w));
            // 加一點點三個方向的拉力，五官才不會沿著表面滑走
            for a in 0..3 { rows.push((ids[i], EYE[a], e[a], w * 0.06)); }
        }
        let chin = full[d.chin][2];
        let hd: Vec<usize> = (0..p.len()).filter(|&i| p[i][2] > chin).step_by(if light { 2 } else { 4 }).collect();
        if hd.is_empty() { return Err(Stop::Error("nohead")); }
        let hp: Vec<V3> = hd.iter().map(|&i| p[i]).collect();
        let hn: Vec<V3> = hd.iter().map(|&i| pn[i]).collect();
        let j = Grid::new(&full, &fnr, lam, 0.05 * sc).all(&hp, &hn, lam);
        let dist: Vec<f64> = (0..hp.len()).map(|i| len(sub(hp[i], full[j[i]])) / sc).collect();
        let cut = percentile(&dist, 90.).max(0.03);
        for i in 0..hp.len() {
            let w = dot(hn[i], fnr[j[i]]).clamp(0., 1.).powi(2) / (1. + (dist[i] / cut).powi(4)) * 0.6 * ids.len() as f64 / hp.len() as f64;
            rows.push((j[i], hn[i], dot(sub(hp[i], full[j[i]]), hn[i]), w));
        }
        for (v, q) in &self.marks {
            for a in 0..3 { rows.push((*v, EYE[a], q[a] - full[*v][a], ids.len() as f64 * 0.04)); }
        }
        // 組法方程式，分給各核心算
        let m = 7 + k;
        let cores = std::thread::available_parallelism().map(|c| c.get()).unwrap_or(1).min(16);
        let mut part: Vec<(Vec<f64>, Vec<f64>, f64)> = (0..cores).map(|_| (vec![0.; m * m], vec![0.; m], 0.)).collect();
        let size = rows.len().div_ceil(cores);
        let (r, t) = (self.q.r, self.q.t);
        par(&mut part, 1, |s, c| for (o, acc) in c.iter_mut().enumerate() {
            let a = ((s + o) * size).min(rows.len());
            let mut row = vec![0f64; m];
            for &(v, n, e, w) in &rows[a..(a + size).min(rows.len())] {
                if w <= 0. { continue; }
                let r0 = sub(full[v], t);
                let c = cross(r0, n);
                let nb = mtv(&r, n);
                for a in 0..3 { row[a] = c[a] / sc; row[3 + a] = n[a]; }
                row[6] = dot(r0, n) / sc;
                for q in 0..k { row[7 + q] = dot(d.mode(q, v), nb); }
                let e = e / sc;
                acc.2 += w;
                for i in 0..m {
                    let f = row[i] * w;
                    acc.1[i] += f * e;
                    for (o, x) in acc.0[i * m + i..(i + 1) * m].iter_mut().zip(&row[i..]) { *o += f * x; }
                }
            }
        });
        let (mut a, mut g, mut sw) = (vec![0.; m * m], vec![0.; m], 0.);
        for (pa, pg, w) in &part {
            for (x, y) in a.iter_mut().zip(pa) { *x += y; }
            for (x, y) in g.iter_mut().zip(pg) { *x += y; }
            sw += w;
        }
        for i in 0..m { for j in 0..i { a[i * m + j] = a[j * m + i]; } }
        let sig = ridge * 2e-6 * sw;
        for i in 0..k {
            a[(7 + i) * m + 7 + i] += sig;
            g[7 + i] -= sig * self.q.c[i];
            for j in 0..k {
                let q = d.asym[i * d.k + j] * ASYM * sw;
                a[(7 + i) * m + 7 + j] += q;
                g[7 + i] -= q * self.q.c[j];
            }
        }
        for i in 0..7 { a[i * m + i] += 1e-6 * sw; }
        if !solve_dense(&mut a, &mut g, m, 1) { return Err(Stop::Error("nohead")); }
        self.q.r = mm(&rodrigues([g[0], g[1], g[2]]), &r);
        self.q.t = add(t, mul([g[3], g[4], g[5]], sc));
        self.q.s *= g[6].clamp(-0.1, 0.1).exp();
        for i in 0..k { self.q.c[i] = (self.q.c[i] + g[7 + i]).clamp(-3.5, 3.5); }
        Ok(())
    }
}

// -- 自由變形 ---------------------------------------------------------------
struct Net { start: Vec<usize>, nb: Vec<usize>, open: Vec<bool> }
impl Net {
    fn new(n: usize, f: &[[u32; 4]]) -> Net {
        let mut e: Vec<(u32, u32)> = f.iter().flat_map(|q| (0..4).map(move |k| {
            let (a, b) = (q[k], q[(k + 1) % 4]);
            (a.min(b), a.max(b))
        })).collect();
        e.sort_unstable();
        let mut open = vec![false; n];
        let mut u: Vec<(u32, u32)> = vec![];
        let mut i = 0;
        while i < e.len() {
            let mut j = i + 1;
            while j < e.len() && e[j] == e[i] { j += 1; }
            if j - i == 1 { open[e[i].0 as usize] = true; open[e[i].1 as usize] = true; }
            u.push(e[i]);
            i = j;
        }
        let mut lists = vec![vec![]; n];
        for (a, b) in u { lists[a as usize].push(b as usize); lists[b as usize].push(a as usize); }
        let mut start = vec![0];
        let mut nb = vec![];
        for l in lists { nb.extend(l); start.push(nb.len()); }
        Net { start, nb, open }
    }
    #[inline] fn of(&self, i: usize) -> &[usize] { &self.nb[self.start[i]..self.start[i + 1]] }
    fn sum(&self, x: &[V3], i: usize) -> V3 { self.of(i).iter().fold([0.; 3], |s, &j| add(s, x[j])) }
    fn mean(&self, x: &[V3], i: usize) -> V3 { mul(self.sum(x, i), 1. / self.of(i).len() as f64) }
}

/// 薄板彎曲能量，依附近的邊長縮放，眼睛和嘴唇周圍很密的環線才會一起動。不用真的把矩陣建出來。
struct Bending<'a> { net: &'a Net, s: Vec<f64>, q: Vec<f64>, diag: Vec<f64> }
impl<'a> Bending<'a> {
    fn new(net: &'a Net, mean: &[V3]) -> Self {
        let n = mean.len();
        let h: Vec<f64> = (0..n).map(|i| net.of(i).iter().map(|&j| len(sub(mean[i], mean[j]))).sum::<f64>() / net.of(i).len() as f64).collect();
        let med = percentile(&h, 50.);
        let s: Vec<f64> = h.iter().map(|h| (med / h).clamp(0.6, 3.5)).collect();
        let q: Vec<f64> = (0..n).map(|i| s[i] / net.of(i).len() as f64).collect();
        let diag = (0..n).map(|i| s[i] * s[i] + net.of(i).iter().map(|&j| q[j] * q[j]).sum::<f64>()).collect();
        Bending { net, s, q, diag }
    }
    fn apply(&self, x: &[V3], y: &mut [V3], out: &mut [V3]) {
        for i in 0..x.len() { y[i] = sub(mul(x[i], self.s[i]), mul(self.net.sum(x, i), self.q[i])); }
        for i in 0..x.len() {
            let mut a = mul(y[i], self.s[i]);
            for &j in self.net.of(i) { a = sub(a, mul(y[j], self.q[j])); }
            out[i] = a;
        }
    }
    /// 用共軛梯度法解 (alpha * bending + w) x = rhs，從上一次的答案開始。
    fn solve(&self, alpha: f64, w: &[f64], rhs: &[V3], x: &mut [V3], tol: f64, limit: usize) {
        let n = x.len();
        let m: Vec<f64> = (0..n).map(|i| 1. / (alpha * self.diag[i] + w[i])).collect();
        let (mut tmp, mut ax) = (vec![[0.; 3]; n], vec![[0.; 3]; n]);
        self.apply(x, &mut tmp, &mut ax);
        let mut r: Vec<V3> = (0..n).map(|i| sub(sub(rhs[i], mul(ax[i], alpha)), mul(x[i], w[i]))).collect();
        let mut p: Vec<V3> = (0..n).map(|i| mul(r[i], m[i])).collect();
        let d3 = |a: &[V3], b: &dyn Fn(usize) -> V3| { let mut s = [0.; 3]; for i in 0..n { let q = b(i); for k in 0..3 { s[k] += a[i][k] * q[k]; } } s };
        let mut rz = d3(&r, &|i| mul(r[i], m[i]));
        let goal = d3(rhs, &|i| mul(rhs[i], m[i])).map(|g| tol * tol * g.max(1e-300));
        for _ in 0..limit {
            if (0..3).all(|k| rz[k] <= goal[k]) { break; }
            self.apply(&p, &mut tmp, &mut ax);
            for i in 0..n { ax[i] = add(mul(ax[i], alpha), mul(p[i], w[i])); }
            let pq = d3(&p, &|i| ax[i]);
            for i in 0..n { for k in 0..3 {
                let s = rz[k] / pq[k].max(1e-300);
                x[i][k] += s * p[i][k];
                r[i][k] -= s * ax[i][k];
            } }
            let new = d3(&r, &|i| mul(r[i], m[i]));
            for i in 0..n { for k in 0..3 { p[i][k] = r[i][k] * m[i] + new[k] / rz[k].max(1e-300) * p[i][k]; } }
            rz = new;
        }
    }
}

/// 把網格貼到雕刻上，每次貼完順便把間距拉平均。
/// 信任度低的點（眼皮、嘴唇、鼻孔內側）跟著鄰居走。
fn project(s: &Sculpt, mut x: Vec<V3>, f: &[[u32; 4]], net: &Net, size: f64, trust: &[f64], rounds: usize) -> Vec<V3> {
    let n = x.len();
    let orig = x.clone();
    for r in 0..rounds {
        let nr = quad_normals(&x, f);
        let mut hit: Vec<Option<V3>> = vec![None; n];
        par(&mut hit, 200, |a, c| for (i, o) in c.iter_mut().enumerate() {
            if trust[a + i] > 0.45 { *o = s.snap(x[a + i], nr[a + i], size * 0.05); }
        });
        let mut mvd: Vec<V3> = (0..n).map(|i| hit[i].map(|h| sub(h, x[i])).unwrap_or([0.; 3])).collect();
        let free: Vec<usize> = (0..n).filter(|&i| hit[i].is_none()).collect();
        for _ in 0..40 {
            let new: Vec<V3> = free.iter().map(|&i| net.mean(&mvd, i)).collect();
            for (&i, v) in free.iter().zip(new) { mvd[i] = v; }
        }
        for i in 0..n { x[i] = add(x[i], mvd[i]); }
        if r + 1 < rounds {
            let nr = quad_normals(&x, f);
            let dsp: Vec<V3> = (0..n).map(|i| sub(x[i], orig[i])).collect();
            for i in 0..n {
                let t = sub(net.mean(&dsp, i), dsp[i]);
                let t = sub(t, mul(nr[i], dot(t, nr[i])));
                x[i] = add(x[i], mul(t, 0.35 * if net.open[i] { 0.3 } else { 1. }));
            }
        }
    }
    x
}

/// 眼皮、嘴唇和鼻孔的內側照模板原本的彎度重畫，接在旁邊已經貼好的表面上。
fn rebuild_rims(x: &mut [V3], model: &[V3], net: &Net, trust: &[f64]) {
    let free: Vec<usize> = (0..x.len()).filter(|&i| trust[i] < 0.45).collect();
    let m = free.len();
    let mut at = vec![usize::MAX; x.len()];
    for (k, &i) in free.iter().enumerate() { at[i] = k; }
    let (mut a, mut b) = (vec![0.; m * m], vec![0.; m * 3]);
    for (k, &i) in free.iter().enumerate() {
        let deg = net.of(i).len() as f64;
        let mut want = sub(mul(model[i], deg), net.sum(model, i));
        a[k * m + k] = deg;
        for &j in net.of(i) {
            if at[j] != usize::MAX { a[k * m + at[j]] -= 1.; } else { want = add(want, x[j]); }
        }
        b[k * 3..k * 3 + 3].copy_from_slice(&want);
    }
    if solve_dense(&mut a, &mut b, m, 3) {
        for (k, &i) in free.iter().enumerate() { x[i] = [b[k * 3], b[k * 3 + 1], b[k * 3 + 2]]; }
    }
}

fn cage(l: &Lod, x: &[V3], o: V3) -> Vec<V3> {
    l.ids.iter().zip(&l.w).map(|(i, w)| add(o, add(add(mul(x[i[0]], w[0]), mul(x[i[1]], w[1])), mul(x[i[2]], w[2])))).collect()
}

fn mirrored(x: &[V3], mir: &[usize]) -> Vec<V3> {
    (0..x.len()).map(|i| { let m = x[mir[i]]; mul(add(x[i], [-m[0], m[1], m[2]]), 0.5) }).collect()
}

pub struct Out { pub cage: Vec<V3>, pub full: Vec<V3>, pub symmetric: bool, pub unsure: bool, pub scale: f64, pub yaw: f64 }

/// `report(完成比例, 第幾步, 預覽)` 回傳 false 就取消。
pub fn retopo(v: Vec<V3>, t: Vec<[u32; 3]>, level: usize, yaw: Option<f64>, marks: &[(usize, V3)], symmetry: i32,
              report: &dyn Fn(f64, i32, Option<Vec<V3>>) -> bool) -> Res<Out> {
    let d = Template::get();
    let say = |f: f64, s: i32, p: Option<Vec<V3>>| if report(f, s, p) { Ok(()) } else { Err(Stop::Cancelled) };
    let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
    for p in &v { for a in 0..3 { lo[a] = lo[a].min(p[a]); hi[a] = hi[a].max(p[a]); } }
    let mut o = mul(add(lo, hi), 0.5);
    o[0] = 0.; // X = 0 要留著當對稱中心
    say(0., 1, None)?;
    let s = Sculpt::new(v.into_iter().map(|p| sub(p, o)).collect(), t)?;
    say(0.05, 1, None)?;
    let lod = &d.lods[level.min(3)];
    let mut f = Fitter { d, s, q: Pose { r: EYE, s: 1., t: [0.; 3], c: vec![0.; d.k] }, marks: vec![] };
    if marks.is_empty() {
        f.locate(yaw, &mut |x| say(0.05 + 0.2 * x.min(1.), 1, None))?;
    } else {
        f.marks = marks.iter().map(|(i, p)| (*i, sub(*p, o))).collect();
        let a: Vec<V3> = f.marks.iter().map(|m| d.mean[m.0]).collect();
        let b: Vec<V3> = f.marks.iter().map(|m| m.1).collect();
        let (r, s, t) = similarity(&a, &b, &vec![1.; a.len()]);
        f.q = Pose { r, s, t, c: vec![0.; d.k] };
    }
    let x = f.world();
    say(0.25, 2, Some(cage(lod, &x, o)))?;
    let low = d.neck.iter().map(|&i| x[i][2]).fold(f64::MAX, f64::min) - 0.05 * f.q.s;
    f.s.resample(low)?;
    let mut n = 0;
    for (stage, (k, ridge, it)) in [(30, 1., 6), (60, 0.5, 8), (110, 0.3, 10)].into_iter().enumerate() {
        if stage == 2 {
            let x = f.world();
            let spots: Vec<V3> = d.rings.iter().map(|r| mul(r.iter().fold([0.; 3], |s, &i| add(s, x[i])), 1. / r.len() as f64)).collect();
            let rad = 0.11 * f.q.s;
            f.s.densify(&spots, rad);
        }
        for _ in 0..it {
            f.model_step(k, ridge, false)?;
            n += 1;
            say(0.25 + 0.25 * n as f64 / 24., 2, Some(cage(lod, &f.world(), o)))?;
        }
    }
    let score = f.score();
    if marks.is_empty() && !(score <= NOT_A_HEAD) { return Err(Stop::Error("nohead")); }

    // 有彈性的自由變形
    let net = Net::new(d.n, &d.f);
    let bend = Bending::new(&net, &d.mean);
    let model = f.world();
    let mut x0 = model.clone();
    if !f.marks.is_empty() {
        // 風格化的頭超出模板的範圍：先照標記點彎過去
        let mut w = vec![1e-7; d.n];
        let mut b = vec![[0.; 3]; d.n];
        for (i, p) in &f.marks { w[*i] = 1.; b[*i] = sub(*p, x0[*i]); }
        let mut off = vec![[0.; 3]; d.n];
        bend.solve(1e-3, &w, &b, &mut off, 1e-5, 6000);
        for i in 0..d.n { x0[i] = add(x0[i], off[i]); }
    }
    let mut off = vec![[0.; 3]; d.n];
    let mut x = x0.clone();
    let sc = f.q.s;
    let mut n = 0;
    for (alpha, slide, lamn, it) in [(60., 0.4, 0.16, 2), (20., 0.4, 0.14, 3), (8., 0.35, 0.12, 4), (3., 0.3, 0.10, 4)] {
        let lam = lamn * sc;
        let grid = Grid::new(&f.s.p, &f.s.n, lam, 0.03 * sc);
        for _ in 0..it {
            let nr = quad_normals(&x, &d.f);
            let j = grid.all(&x, &nr, lam);
            let mut w = vec![0.; d.n];
            let mut rhs = vec![[0.; 3]; d.n];
            for i in 0..d.n {
                let (p, pn) = (f.s.p[j[i]], f.s.n[j[i]]);
                let dv = sub(p, x[i]);
                w[i] = d.core[i] * dot(pn, nr[i]).clamp(0., 1.).powi(2) / (1. + (len(dv) / sc / 0.03).powi(4));
                let along = mul(pn, dot(dv, pn));
                let to = add(x[i], add(along, mul(sub(dv, along), slide)));
                rhs[i] = mul(sub(to, x0[i]), w[i]);
            }
            for (i, p) in &f.marks { w[*i] = 40.; rhs[*i] = mul(sub(*p, x0[*i]), 40.); }
            for q in w.iter_mut() { *q += 1e-5; }
            bend.solve(alpha, &w, &rhs, &mut off, 1e-4, 1500);
            for i in 0..d.n { x[i] = add(x0[i], off[i]); }
            n += 1;
            say(0.5 + 0.45 * n as f64 / 13., 3, Some(cage(lod, &x, o)))?;
        }
    }
    let symmetric = symmetry == 1 || (symmetry == 0 && f.s.symmetric());
    x = project(&f.s, x, &d.f, &net, sc, &d.core, 3);
    rebuild_rims(&mut x, &model, &net, &d.rim);
    if symmetric {
        x = mirrored(&x, &d.mir);
        x = project(&f.s, x, &d.f, &net, sc, &d.core, 1);
        x = mirrored(&x, &d.mir);
    }
    if x.iter().any(|p| p.iter().any(|c| !c.is_finite())) { return Err(Stop::Error("nohead")); }
    let c = cage(lod, &x, o);
    say(1., 4, Some(c.clone()))?;
    Ok(Out { cage: c, full: x.iter().map(|p| add(*p, o)).collect(), symmetric, scale: sc,
             unsure: marks.is_empty() && score > UNSURE, yaw: f.q.r[1][0].atan2(f.q.r[0][0]) })
}

// -- 細節模型 ---------------------------------------------------------------
/// Catmull-Clark 細分，任何多邊形都可以，每個點的權重一起帶過去。
fn subdivide(v: &[V3], w: &[f64], faces: &[Vec<u32>]) -> (Vec<V3>, Vec<f64>, Vec<Vec<u32>>) {
    let n = v.len();
    let mut e: Vec<(u32, u32, u32)> = vec![];
    for (i, f) in faces.iter().enumerate() {
        for k in 0..f.len() { let (a, b) = (f[k], f[(k + 1) % f.len()]); e.push((a.min(b), a.max(b), i as u32)); }
    }
    e.sort_unstable();
    let mut pts = v.to_vec();
    let mut wts = w.to_vec();
    let fp = pts.len() as u32;
    for f in faces {
        let k = 1. / f.len() as f64;
        pts.push(mul(f.iter().fold([0.; 3], |s, &i| add(s, v[i as usize])), k));
        wts.push(f.iter().map(|&i| w[i as usize]).sum::<f64>() * k);
    }
    let mut at = crate::geom::HashMap::with_capacity_and_hasher(e.len(), Default::default());
    let (mut fsum, mut fcnt) = (vec![[0.; 3]; n], vec![0f64; n]);
    let (mut msum, mut mcnt) = (vec![[0.; 3]; n], vec![0f64; n]);
    let (mut bsum, mut bcnt) = (vec![[0.; 3]; n], vec![0u32; n]);
    for (i, f) in faces.iter().enumerate() { for &a in f {
        fsum[a as usize] = add(fsum[a as usize], pts[fp as usize + i]); fcnt[a as usize] += 1.;
    } }
    let mut i = 0;
    while i < e.len() {
        let mut j = i + 1;
        while j < e.len() && (e[j].0, e[j].1) == (e[i].0, e[i].1) { j += 1; }
        let (a, b) = (e[i].0 as usize, e[i].1 as usize);
        let mid = mul(add(v[a], v[b]), 0.5);
        at.insert((e[i].0, e[i].1), pts.len() as u32);
        if j - i == 2 {
            let g = add(pts[fp as usize + e[i].2 as usize], pts[fp as usize + e[i + 1].2 as usize]);
            pts.push(add(mul(mid, 0.5), mul(g, 0.25)));
        } else {
            pts.push(mid);
            for (x, y) in [(a, b), (b, a)] { bsum[x] = add(bsum[x], v[y]); bcnt[x] += 1; }
        }
        wts.push((w[a] + w[b]) * 0.5);
        for x in [a, b] { msum[x] = add(msum[x], mid); mcnt[x] += 1.; }
        i = j;
    }
    for i in 0..n {
        if fcnt[i] == 0. { continue; }
        pts[i] = if bcnt[i] == 2 { add(mul(v[i], 0.75), mul(bsum[i], 0.125)) }
        else if bcnt[i] > 0 { v[i] }
        else {
            let k = mcnt[i];
            mul(add(add(mul(fsum[i], 1. / fcnt[i]), mul(msum[i], 2. / k)), mul(v[i], k - 3.)), 1. / k)
        };
    }
    let mut out = vec![];
    for (i, f) in faces.iter().enumerate() {
        for k in 0..f.len() {
            let (p, a, q) = (f[(k + f.len() - 1) % f.len()], f[k], f[(k + 1) % f.len()]);
            out.push(vec![a, at[&(a.min(q), a.max(q))], fp + i as u32, at[&(p.min(a), p.max(a))]]);
        }
    }
    (pts, wts, out)
}

/// 把細分後的網格貼到雕刻上。
/// 想去的地方和鄰居不一樣的點（薄薄的耳朵、眼皮邊緣）改成跟著鄰居走。
fn wrap(s: &Sculpt, mut x: Vec<V3>, f: &[[u32; 4]], net: &Net, size: f64, trust: &[f64]) -> Vec<V3> {
    let n = x.len();
    for round in 0..3 {
        let nr = quad_normals(&x, f);
        let edge: Vec<f64> = (0..n).map(|i| net.of(i).iter().map(|&j| len(sub(x[i], x[j]))).sum::<f64>() / net.of(i).len() as f64).collect();
        let mut hit: Vec<Option<V3>> = vec![None; n];
        par(&mut hit, 200, |a, c| for (k, o) in c.iter_mut().enumerate() {
            let i = a + k;
            if trust[i] < 0.75 { continue; }
            let reach = (edge[i] * 1.5).min(size * 0.03);
            *o = s.bvh.closest(x[i], reach).filter(|h| dot(h.n, nr[i]) > 0.35).map(|h| sub(h.p, x[i]));
        });
        let mut go: Vec<V3> = hit.iter().map(|h| h.unwrap_or([0.; 3])).collect();
        for _ in 0..3 {
            let free: Vec<usize> = (0..n).filter(|&i| hit[i].is_none()).collect();
            for _ in 0..30 {
                let new: Vec<V3> = free.iter().map(|&i| net.mean(&go, i)).collect();
                for (&i, v) in free.iter().zip(new) { go[i] = v; }
            }
            let odd: Vec<usize> = (0..n).filter(|&i| hit[i].is_some() && len(sub(go[i], net.mean(&go, i))) > edge[i] * 0.3).collect();
            for i in odd { hit[i] = None; }
        }
        for i in 0..n { x[i] = add(x[i], go[i]); }
        if round < 2 {
            // 沿著表面把間距拉平均
            let nr = quad_normals(&x, f);
            let old = x.clone();
            for i in 0..n {
                if net.open[i] || trust[i] < 0.75 { continue; }
                let t = sub(net.mean(&old, i), old[i]);
                x[i] = add(old[i], mul(sub(t, mul(nr[i], dot(t, nr[i]))), 0.25));
            }
        }
    }
    x
}

/// 細分低模再貼到雕刻上。
pub fn detail(v: Vec<V3>, t: Vec<[u32; 3]>, cage: Vec<V3>, faces: Vec<Vec<u32>>, trust: Vec<f64>, levels: i32,
              report: &dyn Fn(f64, i32, Option<Vec<V3>>) -> bool) -> Res<(Vec<V3>, Vec<[u32; 4]>)> {
    let o = mul(cage.iter().fold([0.; 3], |s, p| add(s, *p)), 1. / cage.len() as f64);
    let s = Sculpt::new(v.into_iter().map(|p| sub(p, o)).collect(), t)?;
    if !report(0.4, 1, None) { return Err(Stop::Cancelled); }
    let mut x: Vec<V3> = cage.iter().map(|p| sub(*p, o)).collect();
    let zs = x.iter().map(|p| p[2]);
    let size = zs.clone().fold(f64::MIN, f64::max) - zs.fold(f64::MAX, f64::min);
    let (mut w, mut f) = (trust, faces);
    let mut q: Vec<[u32; 4]> = vec![];
    let levels = levels.clamp(1, 3);
    for k in 0..levels {
        (x, w, f) = subdivide(&x, &w, &f);
        q = f.iter().map(|f| [f[0], f[1], f[2], f[3]]).collect();
        let net = Net::new(x.len(), &q);
        if (0..x.len()).any(|i| net.of(i).is_empty()) { return Err(Stop::Error("loosepoints")); }
        x = wrap(&s, x, &q, &net, size, &w);
        if !report(0.4 + 0.6 * (k + 1) as f64 / levels as f64, 4, None) { return Err(Stop::Cancelled); }
    }
    if !report(1., 4, None) { return Err(Stop::Cancelled); }
    Ok((x.iter().map(|p| add(*p, o)).collect(), q))
}
