//! 排版：每一片轉成好畫的方向，3D 上相連的片照攤開的位置排在旁邊，再盡量排密。
//! 位置用格子算：每一片畫成一格一格的形狀，所以可以塞進別片的洞和凹處。

use crate::geom::{cross, len, sub, V3};
use crate::geom::{HashMap};


pub type V2 = [f64; 2];

/// 格子的邊長。間距 8 px、貼圖 2048 時，間距剛好 4 格。
const N: usize = 1024;
/// 畫布比預計的大一半，放不下時才有地方長出去
const WORDS: usize = N * 3 / 2 / 64;
type Row = [u64; WORDS];

/// 這一片要轉幾度才好畫：3D 的上方朝上；平躺的面讓世界的左右對到 UV 的左右；再順著邊擺正。
/// 回傳 (cos, sin)。border 是外圈和洞的每一段。
pub fn upright(tris: &[([V3; 3], [V2; 3])], border: &[[V2; 2]]) -> V2 {
    let (mut gx, mut gy, mut s, mut solid) = ([0.0; 2], [0.0; 2], 0.0, 0.0);
    for (p, u) in tris {
        solid += 0.5 * len(cross(sub(p[1], p[0]), sub(p[2], p[0])));
        let (a, b) = ([u[1][0] - u[0][0], u[1][1] - u[0][1]], [u[2][0] - u[0][0], u[2][1] - u[0][1]]);
        let d = a[0] * b[1] - a[1] * b[0];
        let sign = d.signum();
        s += 0.5 * d.abs();
        // 面積 × 梯度，分母剛好約掉
        for (g, k) in [(&mut gx, 0), (&mut gy, 1)] {
            let (h1, h2) = (p[1][k] - p[0][k], p[2][k] - p[0][k]);
            g[0] += 0.5 * sign * (h1 * b[1] - h2 * a[1]);
            g[1] += 0.5 * sign * (h2 * a[0] - h1 * b[0]);
        }
    }
    use std::f64::consts::FRAC_PI_2;
    // 一格 UV 等於 3D 多長
    let size = (solid / s.max(1e-300)).sqrt();
    let strong = |g: V2| g[0].hypot(g[1]) > 0.25 * s * size;
    let base = if strong(gy) {
        Some(FRAC_PI_2 - gy[1].atan2(gy[0]))
    } else if strong(gx) {
        Some(-gx[1].atan2(gx[0]))
    } else {
        None
    };
    // 邊界最常走的方向（90 度算同一種），差不多正的就順著它擺正
    let total: f64 = border.iter().map(|e| (e[1][0] - e[0][0]).hypot(e[1][1] - e[0][1])).sum();
    let mut bins = [0.0; 90];
    let dirs: Vec<(f64, f64)> = border.iter().map(|e| {
        let (dx, dy) = (e[1][0] - e[0][0], e[1][1] - e[0][1]);
        (dy.atan2(dx).rem_euclid(FRAC_PI_2), dx.hypot(dy))
    }).collect();
    dirs.iter().for_each(|&(a, l)| bins[((a / FRAC_PI_2 * 90.0) as usize).min(89)] += l);
    let near = |a: f64, b: f64| { let d = (a - b).rem_euclid(FRAC_PI_2); if d > FRAC_PI_2 / 2.0 { d - FRAC_PI_2 } else { d } };
    let peak = |from: f64, reach: f64| {
        (0..90).filter(|&i| near((i as f64 + 0.5).to_radians(), -from).abs() <= reach).map(|i| {
            let w: f64 = (0..5).map(|k| bins[(i + 88 + k) % 90]).sum();
            (w, i)
        }).max_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1))).map(|(w, i)| {
            let mid = (i as f64 + 0.5).to_radians();
            let shift = dirs.iter().map(|&(a, l)| (near(a, mid), l)).filter(|d| d.0.abs() < 2.5f64.to_radians()).fold((0.0, 0.0), |s, (d, l)| (s.0 + d * l, s.1 + l));
            (w, mid + shift.0 / shift.1.max(1e-300))
        })
    };
    let angle = match base {
        Some(a) => match peak(a, 20f64.to_radians()) {
            Some((w, e)) if w > 0.4 * total => a - near(e, -a),
            _ => {
                // 斜斜的一長條：順著自己的長邊比較好畫，也不浪費位置
                let (t, z) = tight(border, a);
                if z < 0.9 * extent(border, a) { t } else { a }
            }
        },
        None => match peak(0.0, FRAC_PI_2) {
            Some((w, e)) if w > 0.4 * total => -near(e, 0.0),
            _ => tight(border, 0.0).0,
        },
    };
    [angle.cos(), angle.sin()]
}

fn extent(border: &[[V2; 2]], a: f64) -> f64 {
    let (c, s) = (a.cos(), a.sin());
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in border.iter().map(|e| e[0]) {
        let q = [c * p[0] - s * p[1], s * p[0] + c * p[1]];
        (0..2).for_each(|k| { lo[k] = lo[k].min(q[k]); hi[k] = hi[k].max(q[k]); });
    }
    (hi[0] - lo[0]) * (hi[1] - lo[1])
}

/// 外框最小的角度，選最接近 from 的那個 90 度。
fn tight(border: &[[V2; 2]], from: f64) -> (f64, f64) {
    (-45..45).map(|i| from + (i as f64).to_radians()).map(|a| (a, extent(border, a))).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap()
}

/// 畫成格子的一片。
struct Shape {
    w: usize,
    h: usize,
    /// 每一列有哪些連續的格子：(起點, 長度)
    runs: Vec<Vec<(usize, usize)>>,
}

fn raster(tris: &[[V2; 3]], lo: V2, hi: V2, k: f64, gap: usize) -> Shape {
    let (w, h) = ((((hi[0] - lo[0]) * k).floor() as usize + 1), (((hi[1] - lo[1]) * k).floor() as usize + 1));
    let mut rows = vec![vec![false; w]; h];
    for t in tris {
        let q = t.map(|p| [(p[0] - lo[0]) * k, (p[1] - lo[1]) * k]);
        let y0 = q.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
        let y1 = (q.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max).floor().max(0.0) as usize).min(h - 1);
        for y in y0..=y1 {
            // 三角形在這一列裡碰到的左右範圍
            let (b0, b1) = (y as f64, y as f64 + 1.0);
            let (mut l, mut r) = (f64::INFINITY, f64::NEG_INFINITY);
            for i in 0..3 {
                let (a, b) = (q[i], q[(i + 1) % 3]);
                let (a, b) = if a[1] <= b[1] { (a, b) } else { (b, a) };
                if b[1] < b0 || a[1] > b1 {
                    continue;
                }
                let at = |y: f64| if b[1] > a[1] { a[0] + (b[0] - a[0]) * ((y - a[1]) / (b[1] - a[1])).clamp(0.0, 1.0) } else { a[0] };
                for x in if b[1] > a[1] { [at(b0), at(b1)] } else { [a[0], b[0]] } {
                    l = l.min(x);
                    r = r.max(x);
                }
            }
            if l <= r {
                let (l, r) = (l.max(0.0) as usize, (r.max(0.0) as usize).min(w - 1));
                rows[y][l.min(w - 1)..=r].iter_mut().for_each(|c| *c = true);
            }
        }
    }
    let runs = rows.iter().map(|row| {
        let mut out: Vec<(usize, usize)> = Vec::new();
        let mut x = 0;
        while x < w {
            if row[x] {
                let s = x;
                while x < w && row[x] {
                    x += 1;
                }
                match out.last_mut() {
                    // 太窄的洞塞不進別的片，當成實心比較快
                    Some(l) if s - (l.0 + l.1) < 2 * gap + 6 => l.1 = x - l.0,
                    _ => out.push((s, x - s)),
                }
            }
            x += 1;
        }
        out
    }).collect();
    Shape { w, h, runs }
}

/// 整列往右（低位）移 n 格。
fn shift(r: &Row, n: usize) -> Row {
    let (q, b) = (n / 64, n % 64);
    let mut out = [0; WORDS];
    for i in 0..WORDS.saturating_sub(q) {
        out[i] = r[i + q] >> b;
        if b > 0 && i + q + 1 < WORDS {
            out[i] |= r[i + q + 1] << (64 - b);
        }
    }
    out
}

fn mark(r: &mut Row, from: usize, to: usize) {
    let to = to.min(WORDS * 64);
    let mut x = from;
    while x < to {
        let n = (64 - x % 64).min(to - x);
        r[x / 64] |= (!0 >> (64 - n)) << (x % 64);
        x += n;
    }
}

/// 一列畫布。第 j 層的第 x 格：從 x 開始往右 2^j 格裡有沒有被佔用。
/// 有了這個，不管多長的一段，看兩次就知道會不會撞到。
#[derive(Clone)]
struct Line {
    used: bool,
    wide: [Row; LEVELS],
}
const LEVELS: usize = 11;

impl Line {
    fn new() -> Line {
        Line { used: false, wide: [[0; WORDS]; LEVELS] }
    }
    fn refresh(&mut self) {
        self.used = true;
        for j in 1..LEVELS {
            let half = shift(&self.wide[j - 1], 1 << (j - 1));
            self.wide[j] = std::array::from_fn(|i| self.wide[j - 1][i] | half[i]);
        }
    }
    /// 把「放在 x 時，這一段會撞到」的 x 記進 bad，只算 lo..hi 這幾個字
    fn hit(&self, bad: &mut Row, from: usize, long: usize, lo: usize, hi: usize) {
        let j = (usize::BITS - 1 - long.leading_zeros()) as usize;
        let j = j.min(LEVELS - 1);
        let row = &self.wide[j];
        for n in [from, from + long - (1 << j)] {
            let (q, b) = (n / 64, n % 64);
            for i in lo..hi.min(WORDS.saturating_sub(q)) {
                bad[i] |= row[i + q] >> b;
                if b > 0 && i + q + 1 < WORDS {
                    bad[i] |= row[i + q + 1] << (64 - b);
                }
            }
        }
    }
}

/// 一片的資料，座標已經轉好、照 3D 面積縮放過。
struct Piece {
    tris: Vec<[V2; 3]>,
    lo: V2,
    hi: V2,
    area: f64,
    /// 相連的片：(第幾片, 多長, 自己這邊接縫的中心, 那邊接縫的中心)
    near: Vec<(usize, f64, V2, V2)>,
    /// 同一個零件、同一個物件
    part: usize,
    owner: i32,
}

/// 找最好的位置：(代價, x, y)。floor 是這個高度最少要付的代價，從最便宜的高度開始試，
/// 剩下的高度都不可能更好時就停。結果和每個高度都試一樣，只是快很多。
fn scan(occ: &[Line], s: &Shape, want: f64, top: usize, last: usize, floor: impl Fn(usize) -> f64, cost: impl Fn(usize, usize) -> f64) -> Option<(f64, usize, usize)> {
    let limit = WORDS * 64;
    // 放得下的 x 都在前面這幾格裡
    let words = (limit - s.w) / 64 + 1;
    // 先看隔得開的幾列：擠滿的地方很快就知道放不下
    let mut turn: Vec<usize> = Vec::with_capacity(s.h);
    let mut step = s.h.next_power_of_two();
    while step > 0 {
        turn.extend((0..s.h).step_by(step).filter(|r| step == s.h.next_power_of_two() || r / step % 2 == 1));
        step /= 2;
    }
    let blocked = |y: usize| {
        let mut bad = [0u64; WORDS];
        let (mut lo, mut hi) = (0, words);
        for &r in turn.iter().filter(|&&r| y + r <= top && occ[y + r].used) {
            for &(from, long) in &s.runs[r] {
                occ[y + r].hit(&mut bad, from, long, lo, hi);
            }
            while lo < hi && bad[lo] == !0 {
                lo += 1;
            }
            while lo < hi && bad[hi - 1] == !0 {
                hi -= 1;
            }
            if lo == hi {
                break;
            }
        }
        bad
    };
    let mut ys: Vec<(f64, usize)> = (0..=last).map(|y| (floor(y), y)).collect();
    ys.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut rows: Vec<Option<Row>> = vec![None; last + 1];
    let mut best: Option<(f64, usize, usize)> = None;
    for (least, y) in ys {
        if best.map_or(false, |b| least > b.0) {
            break;
        }
        let below = if y == 0 { [!0u64; WORDS] } else { *rows[y - 1].get_or_insert_with(|| blocked(y - 1)) };
        // 這一列高度上，哪些 x 會撞到
        let bad = *rows[y].get_or_insert_with(|| blocked(y));
        // 每一段可以放的地方：試兩端；下面剛好有東西擋著的，也試最靠近目標的位置
        let mut x = 0;
        while x + s.w <= limit {
            let w = !bad[x / 64] >> (x % 64);
            if w == 0 {
                x = (x / 64 + 1) * 64;
                continue;
            }
            x += w.trailing_zeros() as usize;
            if x + s.w > limit {
                break;
            }
            let a = x;
            while x + s.w <= limit {
                let run = (bad[x / 64] >> (x % 64)).trailing_zeros() as usize;
                let room = 64 - x % 64;
                x += run.min(room);
                if run < room {
                    break;
                }
            }
            let b = (x - 1).min(limit - s.w);
            let t = (want.max(0.0) as usize).clamp(a, b);
            let held = y == 0 || below[t / 64] >> (t % 64) & 1 == 1;
            for c in [a, b, if held { t } else { a }] {
                let z = cost(c, y);
                if best.map_or(true, |q| z < q.0 || z == q.0 && y < q.2) {
                    best = Some((z, c, y));
                }
            }
            x = x.max(b + 1);
        }
    }
    best
}

/// 放一輪。k 是一單位幾格。回傳每一片左下角在哪一格，和用到多大。
fn place(ps: &[Piece], order: &[usize], k: f64, gap: usize, pull: f64) -> Option<(Vec<[usize; 2]>, usize)> {
    let mut occ = vec![Line::new(); WORDS * 64 + 2 * gap + 2];
    let mut at: Vec<Option<[usize; 2]>> = vec![None; ps.len()];
    let (mut ext, mut top) = (0usize, 0usize);
    // 每個零件、每個物件目前放在哪
    let mut mid: HashMap<(i32, usize), (V2, f64)> = HashMap::default();
    for &i in order {
        let p = &ps[i];
        let s = raster(&p.tris, p.lo, p.hi, k, gap);
        let limit = WORDS * 64;
        if s.w > limit || s.h > limit {
            return None;
        }
        // 想靠近的地方：自己的哪一點，要靠近畫布上的哪一點，多想
        let mut goals: Vec<(V2, V2, f64)> = p.near.iter().filter_map(|&(j, w, a, b)| {
            let o = at[j]?;
            Some(([(a[0] - p.lo[0]) * k, (a[1] - p.lo[1]) * k], [(b[0] - ps[j].lo[0]) * k + o[0] as f64, (b[1] - ps[j].lo[1]) * k + o[1] as f64], w))
        }).collect();
        goals.sort_by(|a, b| b.2.total_cmp(&a.2));
        goals.truncate(4);
        if goals.is_empty() {
            let c = [0.5 * s.w as f64, 0.5 * s.h as f64];
            if let Some(m) = mid.get(&(p.owner, p.part)).or_else(|| mid.get(&(p.owner, usize::MAX))) {
                goals.push((c, m.0, 0.5));
            }
        }
        let sum: f64 = goals.iter().map(|g| g.2).sum::<f64>().max(1e-300);
        let weak = if goals.len() == 1 && goals[0].2 == 0.5 { 0.5 } else { 1.0 };
        let cost = |x: usize, y: usize| {
            let far: f64 = goals.iter().map(|(a, b, w)| w * (x as f64 + a[0] - b[0]).hypot(y as f64 + a[1] - b[1])).sum::<f64>() / sum;
            let reach = (x + s.w).max(y + s.h);
            4.0 * reach.saturating_sub(ext) as f64 + 0.15 * reach as f64 + pull * weak * far
        };
        let last = (top + gap + 1).min(limit - s.h);
        // 只看高度的話最少要付多少：左右剛好對準、寬度也不會再撐大
        let floor = |y: usize| {
            let far: f64 = goals.iter().map(|(a, b, w)| w * (y as f64 + a[1] - b[1]).abs()).sum::<f64>() / sum;
            let reach = s.w.max(y + s.h);
            4.0 * reach.saturating_sub(ext) as f64 + 0.15 * reach as f64 + pull * weak * far - 1e-9
        };
        let want = goals.iter().map(|(a, b, w)| w * (b[0] - a[0])).sum::<f64>() / sum;
        let best = scan(&occ, &s, want, top + gap, last, floor, cost);
        let (_, x, y) = best?;
        at[i] = Some([x, y]);
        ext = ext.max(x + s.w).max(y + s.h);
        top = top.max(y + s.h);
        // 佔用的格子往外多留一圈間距
        for (r, runs) in s.runs.iter().enumerate() {
            for q in (y + r).saturating_sub(gap)..=(y + r + gap).min(occ.len() - 1) {
                for &(from, long) in runs {
                    mark(&mut occ[q].wide[0], (x + from).saturating_sub(gap), x + from + long + gap);
                }
            }
        }
        (y.saturating_sub(gap)..=(y + s.h - 1 + gap).min(occ.len() - 1)).for_each(|q| occ[q].refresh());
        let c = [x as f64 + 0.5 * s.w as f64, y as f64 + 0.5 * s.h as f64];
        for key in [(p.owner, p.part), (p.owner, usize::MAX)] {
            let m = mid.entry(key).or_insert(([0.0; 2], 0.0));
            let t = m.1 + p.area;
            (0..2).for_each(|j| m.0[j] = (m.0[j] * m.1 + c[j] * p.area) / t.max(1e-300));
            m.1 = t;
        }
    }
    Some((at.into_iter().collect::<Option<Vec<_>>>()?, ext))
}

/// 把 UV 排進 0～1。owner 是每個面屬於哪個物件；gap 是片和片的間距（佔貼圖邊長的比例）。
/// turn 時順便把每一片轉正。片的形狀不變，大小照 3D 面積統一。回傳有幾片。
/// names 是每個面角用的 UV 編號，編號一樣才算連在一起；沒有給就看座標一不一樣。
#[allow(clippy::too_many_arguments)]
pub fn arrange(points: &[V3], counts: &[i32], ids: &[i32], owner: &[i32], names: Option<&[i32]>, gap: f64, turn: bool, uv: &mut [V2]) -> Option<usize> {
    let mut off = vec![0usize];
    counts.iter().for_each(|&c| off.push(off.last().unwrap() + c.max(0) as usize));
    if *off.last().unwrap() != ids.len() || uv.len() != ids.len() || uv.iter().flatten().any(|x| !x.is_finite()) || ids.is_empty() {
        return None;
    }
    let nf = counts.len();
    let next = |f: usize, c: usize| if c + 1 == off[f + 1] { off[f] } else { c + 1 };
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    uv.iter().for_each(|u| (0..2).for_each(|k| { lo[k] = lo[k].min(u[k]); hi[k] = hi[k].max(u[k]); }));
    let same = 1e-7 * (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1e-300);
    // 點沒有合併、但是位置接在一起的邊：拆的時候當成連著，排的時候也要一起動
    let real = ids;
    let corners: Vec<Vec<usize>> = (0..nf).map(|f| (off[f]..off[f + 1]).collect()).collect();
    let ids = &if counts.iter().all(|&c| c > 2) { crate::unwrap::weld(points, &corners, ids, owner) } else { ids.to_vec() }[..];
    let mut edges: HashMap<(i32, i32), Vec<(usize, usize)>> = HashMap::default();
    let mut list = Vec::new();
    for f in 0..nf {
        for c in off[f]..off[f + 1] {
            let (a, b) = (ids[c], ids[next(f, c)]);
            let e = edges.entry((a.min(b), a.max(b))).or_default();
            if e.is_empty() {
                list.push((a.min(b), a.max(b)));
            }
            e.push((f, c));
        }
    }
    // 兩端的 UV 都一樣才算同一片；3D 相連的算同一個零件
    let mut up: Vec<u32> = (0..nf as u32).collect();
    let mut solid = up.clone();
    let root = crate::seams::root;
    let ends = |f: usize, c: usize| { let d = next(f, c); if ids[c] <= ids[d] { [c, d] } else { [d, c] } };
    let close = |a: usize, b: usize| match names {
        Some(n) if real[a] == real[b] => n[a] == n[b],
        _ => (uv[a][0] - uv[b][0]).abs() <= same && (uv[a][1] - uv[b][1]).abs() <= same,
    };
    let mut rim = Vec::new();
    for e in &list {
        let l = &edges[e];
        for (i, &(f, c)) in l.iter().enumerate() {
            let mut joined = false;
            for (j, &(g, d)) in l.iter().enumerate().filter(|x| x.0 != i) {
                let (a, b) = (root(&mut solid, f as u32), root(&mut solid, g as u32));
                solid[a as usize] = b;
                let (p, q) = (ends(f, c), ends(g, d));
                if close(p[0], q[0]) && close(p[1], q[1]) {
                    joined = true;
                    if j > i {
                        let (a, b) = (root(&mut up, f as u32), root(&mut up, g as u32));
                        up[a as usize] = b;
                    }
                }
            }
            if !joined {
                rim.push((f, c));
            }
        }
    }
    // 只在一個點相連的也要一起動，不然那個 UV 不知道要跟誰
    if let Some(names) = names {
        let mut first: HashMap<i32, usize> = HashMap::default();
        for f in 0..nf {
            for c in off[f]..off[f + 1] {
                let g = *first.entry(names[c]).or_insert(f);
                let (a, b) = (root(&mut up, f as u32), root(&mut up, g as u32));
                up[a as usize] = b;
            }
        }
    }
    let mut number: HashMap<u32, usize> = HashMap::default();
    let of: Vec<usize> = (0..nf).map(|f| { let r = root(&mut up, f as u32); let n = number.len(); *number.entry(r).or_insert(n) }).collect();
    let n = number.len();
    let mut faces = vec![Vec::new(); n];
    (0..nf).for_each(|f| faces[of[f]].push(f));
    let mut border = vec![Vec::new(); n];
    rim.iter().for_each(|&(f, c)| border[of[f]].push([uv[c], uv[next(f, c)]]));
    // 轉正、照 3D 面積縮放
    let mut ps: Vec<Piece> = Vec::with_capacity(n);
    let mut spots: Vec<V3> = Vec::with_capacity(n);
    for i in 0..n {
        let tris: Vec<([V3; 3], [V2; 3])> = faces[i].iter().flat_map(|&f| { let a = off[f]; (a + 1..off[f + 1].max(1) - 1).map(move |c| [a, c, c + 1]) })
            .map(|t| (t.map(|c| points[ids[c] as usize]), t.map(|c| uv[c]))).collect();
        let a3: Vec<f64> = tris.iter().map(|(p, _)| 0.5 * len(cross(sub(p[1], p[0]), sub(p[2], p[0])))).collect();
        let area: f64 = a3.iter().sum();
        let flat: f64 = tris.iter().map(|(_, u)| 0.5 * ((u[1][0] - u[0][0]) * (u[2][1] - u[0][1]) - (u[1][1] - u[0][1]) * (u[2][0] - u[0][0]))).sum::<f64>().abs();
        let mut mid = [0.0; 3];
        tris.iter().zip(&a3).for_each(|((p, _), a)| (0..3).for_each(|k| mid[k] += a * (p[0][k] + p[1][k] + p[2][k]) / 3.0 / area.max(1e-300)));
        spots.push(mid);
        let size = if flat > 1e-300 && area > 0.0 { (area / flat).sqrt() } else { 1.0 };
        let r = if turn { upright(&tris, &border[i]) } else { [1.0, 0.0] };
        let to = |u: V2| [size * (r[0] * u[0] - r[1] * u[1]), size * (r[1] * u[0] + r[0] * u[1])];
        for c in faces[i].iter().flat_map(|&f| off[f]..off[f + 1]) {
            uv[c] = to(uv[c]);
        }
        let tris: Vec<[V2; 3]> = tris.iter().map(|t| t.1.map(to)).collect();
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        faces[i].iter().flat_map(|&f| off[f]..off[f + 1]).for_each(|c| (0..2).for_each(|k| { lo[k] = lo[k].min(uv[c][k]); hi[k] = hi[k].max(uv[c][k]); }));
        ps.push(Piece { tris, lo, hi, area, near: Vec::new(), part: root(&mut solid, faces[i][0] as u32) as usize, owner: owner.get(faces[i][0]).copied().unwrap_or(0) });
    }
    // 哪些片在 3D 上相連，接縫在各自的哪裡
    let mut link: HashMap<(usize, usize), (f64, V2, V2)> = HashMap::default();
    for e in &list {
        let l = &edges[e];
        let long = len(sub(points[e.0 as usize], points[e.1 as usize]));
        for (i, &(f, c)) in l.iter().enumerate() {
            for &(g, d) in &l[i + 1..] {
                if of[f] == of[g] {
                    continue;
                }
                let mid = |f: usize, c: usize| { let d = next(f, c); [0.5 * (uv[c][0] + uv[d][0]), 0.5 * (uv[c][1] + uv[d][1])] };
                let (a, b, p, q) = if of[f] < of[g] { (of[f], of[g], mid(f, c), mid(g, d)) } else { (of[g], of[f], mid(g, d), mid(f, c)) };
                let s = link.entry((a, b)).or_insert((0.0, [0.0; 2], [0.0; 2]));
                s.0 += long;
                (0..2).for_each(|k| { s.1[k] += long * p[k]; s.2[k] += long * q[k]; });
            }
        }
    }
    // 左右對稱的兩片也放在一起
    let mut twins: HashMap<(i32, i64, i64, i64), Vec<usize>> = HashMap::default();
    let mut span: HashMap<i32, (f64, f64)> = HashMap::default();
    for f in 0..nf {
        for c in off[f]..off[f + 1] {
            let x = points[ids[c] as usize][0];
            let s = span.entry(ps[of[f]].owner).or_insert((f64::INFINITY, f64::NEG_INFINITY));
            *s = (s.0.min(x), s.1.max(x));
        }
    }
    let total: f64 = ps.iter().map(|p| p.area).sum();
    let unit = total.sqrt().max(1e-300);
    for i in 0..n {
        let s = span[&ps[i].owner];
        let x = spots[i][0] - 0.5 * (s.0 + s.1);
        let q = |v: f64| (v / unit * 200.0).round() as i64;
        let key = (ps[i].owner, q(x.abs()), q(spots[i][1]), q(spots[i][2]));
        let l = twins.entry(key).or_default();
        if let Some(&j) = l.iter().find(|&&j| (ps[j].area - ps[i].area).abs() < 0.02 * ps[i].area && (spots[j][0] - 0.5 * (s.0 + s.1)) * x < 0.0) {
            let c = |p: &Piece| [0.5 * (p.lo[0] + p.hi[0]), 0.5 * (p.lo[1] + p.hi[1])];
            let w = 0.5 * ps[i].area.sqrt();
            link.entry((j, i)).or_insert((w, c(&ps[j]).map(|v| v * w), c(&ps[i]).map(|v| v * w)));
        }
        l.push(i);
    }
    let mut pairs: Vec<_> = link.into_iter().collect();
    pairs.sort_by_key(|p| p.0);
    for ((a, b), (w, p, q)) in pairs.into_iter().filter(|p| p.1 .0 > 0.0) {
        let (p, q) = (p.map(|v| v / w), q.map(|v| v / w));
        ps[a].near.push((b, w, p, q));
        ps[b].near.push((a, w, q, p));
    }
    let side = |p: &Piece| [p.hi[0] - p.lo[0], p.hi[1] - p.lo[1]];
    let mut order: Vec<usize> = (0..n).collect();
    let bulk = |p: &Piece| { let s = side(p); s[0].max(s[1]) + 0.5 * p.area.sqrt() };
    order.sort_by(|&a, &b| bulk(&ps[b]).total_cmp(&bulk(&ps[a])).then(a.cmp(&b)));
    let cells = ((gap * N as f64).ceil() as usize).clamp(1, 64);
    let longest = ps.iter().map(|p| { let s = side(p); s[0].max(s[1]) }).fold(1e-300, f64::max);
    let around: f64 = ps.iter().map(|p| { let s = side(p); 2.0 * (s[0] + s[1]) }).sum();
    let guess = |fill: f64| {
        // k² × 面積 + k × 周長 × 間距的一半 = 可以用的格子
        let (a, b, c) = (total.max(1e-300), 0.5 * around * cells as f64, fill * (N * N) as f64);
        ((-b + (b * b + 4.0 * a * c).sqrt()) / (2.0 * a)).min((N - 2 * cells) as f64 / longest)
    };
    let mut best: Option<(f64, Vec<[usize; 2]>, f64, usize)> = None;
    let mut k = guess(0.72);
    for _ in 0..4 {
        let Some((at, ext)) = place(&ps, &order, k, cells, crate::unwrap::knob("PULL", 1.0)) else {
            k *= 0.8;
            continue;
        };
        // 每一格最後代表多大
        let real = k / (ext + cells) as f64;
        if best.as_ref().map_or(true, |b| real > b.0) {
            best = Some((real, at, k, ext));
        }
        let fit = (N - cells) as f64 / ext as f64;
        if (0.97..1.03).contains(&fit) {
            break;
        }
        k *= fit;
    }
    let (_, at, k, ext) = best?;
    let whole = (ext + cells) as f64;
    for i in 0..n {
        let p = &ps[i];
        for c in faces[i].iter().flat_map(|&f| off[f]..off[f + 1]) {
            uv[c] = [0, 1].map(|j| ((uv[c][j] - p.lo[j]) * k + at[i][j] as f64 + 0.5 * cells as f64) / whole);
        }
    }
    Some(n)
}
