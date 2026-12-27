//! 2×2 區塊的稀疏對稱正定方程式：直接分解（Cholesky）。
//!
//! 先依位置一直對半切，兩半中間的點排最後（nested dissection），分解出來的東西才不會太多。
//! 順序和結構只算一次，數字每輪可以重填。

use crate::geom::V3;

pub type B = [f64; 4]; // 一列一列放

pub struct Factor {
    /// 新順序的第 k 個是原本的哪一個
    perm: Vec<u32>,
    /// 原本的 -> 新順序
    inv: Vec<u32>,
    off: Vec<usize>,
    row: Vec<u32>,
    val: Vec<B>,
    /// 對角線下三角 [a, b, c] = [[a, 0], [b, c]]
    diag: Vec<[f64; 3]>,
    parent: Vec<u32>,
}

const NONE: u32 = u32::MAX;

/// off/col 是每個點的鄰居（含自己）；at 是大概的位置，last 之後的點固定排最後。
fn order(off: &[usize], col: &[usize], at: &[V3], last: usize) -> Vec<u32> {
    let n = off.len() - 1;
    let mut out = Vec::with_capacity(n);
    let mut side = vec![0u32; n]; // 屬於哪一次切割的右半
    let mut tick = 0;
    // (要排的點, 是不是已經可以直接輸出)
    let mut stack: Vec<(Vec<u32>, bool)> = vec![((0..last as u32).collect(), false)];
    while let Some((mut l, ready)) = stack.pop() {
        if ready || l.len() <= 24 {
            out.extend(l);
            continue;
        }
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for &v in &l {
            for k in 0..3 {
                lo[k] = lo[k].min(at[v as usize][k]);
                hi[k] = hi[k].max(at[v as usize][k]);
            }
        }
        let k = (0..3).max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b]))).unwrap();
        let h = l.len() / 2;
        l.select_nth_unstable_by(h, |&a, &b| at[a as usize][k].total_cmp(&at[b as usize][k]).then(a.cmp(&b)));
        let right = l.split_off(h);
        tick += 1;
        right.iter().for_each(|&v| side[v as usize] = tick);
        let touch = |v: u32| col[off[v as usize]..off[v as usize + 1]].iter().any(|&w| side[w] == tick);
        let (mid, left): (Vec<u32>, Vec<u32>) = l.into_iter().partition(|&v| touch(v));
        // 後進先出：先排左右，中間的最後
        stack.push((mid, true));
        stack.push((right, false));
        stack.push((left, false));
    }
    out.extend(last as u32..n as u32);
    out
}

impl Factor {
    pub fn new(off: &[usize], col: &[usize], at: &[V3], last: usize) -> Factor {
        let n = off.len() - 1;
        let perm = order(off, col, at, last);
        let mut inv = vec![0; n];
        perm.iter().enumerate().for_each(|(k, &v)| inv[v as usize] = k as u32);
        let mut parent = vec![NONE; n];
        let mut up = vec![NONE; n];
        for k in 0..n as u32 {
            let v = perm[k as usize] as usize;
            for &w in &col[off[v]..off[v + 1]] {
                let mut i = inv[w];
                while i != NONE && i < k {
                    let next = up[i as usize];
                    up[i as usize] = k;
                    if next == NONE {
                        parent[i as usize] = k;
                    }
                    i = next;
                }
            }
        }
        // 每一欄有幾個
        let mut count = vec![0usize; n];
        let mut mark = vec![NONE; n];
        for k in 0..n as u32 {
            mark[k as usize] = k;
            let v = perm[k as usize] as usize;
            for &w in &col[off[v]..off[v + 1]] {
                let mut i = inv[w];
                while i < k && mark[i as usize] != k {
                    mark[i as usize] = k;
                    count[i as usize] += 1;
                    i = parent[i as usize];
                }
            }
        }
        let mut start = Vec::with_capacity(n + 1);
        start.push(0);
        count.iter().for_each(|c| start.push(start.last().unwrap() + c));
        let total = start[n];
        Factor { perm, inv, off: start, row: vec![0; total], val: vec![[0.0; 4]; total], diag: vec![[1.0, 0.0, 1.0]; n], parent }
    }

    /// 依新的數字重新分解。entry(k) 是第 k 個鄰居的 2×2（對稱的 [a, b, c]）。不是正定時回傳 false。
    pub fn fill(&mut self, off: &[usize], col: &[usize], val: &[[f64; 3]]) -> bool {
        let n = self.perm.len();
        let mut used = vec![0usize; n];
        let mut x = vec![[0.0f64; 4]; n];
        let mut mark = vec![NONE; n];
        let mut path = Vec::new();
        let mut list: Vec<u32> = Vec::new();
        for k in 0..n as u32 {
            mark[k as usize] = k;
            let v = self.perm[k as usize] as usize;
            list.clear();
            let mut d = [0.0; 3];
            for q in off[v]..off[v + 1] {
                let i = self.inv[col[q]];
                let a = val[q];
                if i == k {
                    d = a;
                } else if i < k {
                    x[i as usize] = [a[0], a[1], a[1], a[2]];
                    path.clear();
                    let mut i = i;
                    while mark[i as usize] != k {
                        mark[i as usize] = k;
                        path.push(i);
                        i = self.parent[i as usize];
                    }
                    list.extend(path.iter().rev());
                }
            }
            // 後面加進來的整段要先算
            for &i in list.iter().rev() {
                let i = i as usize;
                let b = std::mem::replace(&mut x[i], [0.0; 4]);
                let [p, q, r] = self.diag[i];
                // b * inv(L)ᵀ
                let l00 = b[0] / p;
                let l01 = (b[1] - l00 * q) / r;
                let l10 = b[2] / p;
                let l11 = (b[3] - l10 * q) / r;
                let (s, e) = (self.off[i], self.off[i] + used[i]);
                for (&w, m) in self.row[s..e].iter().zip(&self.val[s..e]) {
                    let y = &mut x[w as usize];
                    y[0] -= l00 * m[0] + l01 * m[1];
                    y[1] -= l00 * m[2] + l01 * m[3];
                    y[2] -= l10 * m[0] + l11 * m[1];
                    y[3] -= l10 * m[2] + l11 * m[3];
                }
                d[0] -= l00 * l00 + l01 * l01;
                d[1] -= l00 * l10 + l01 * l11;
                d[2] -= l10 * l10 + l11 * l11;
                self.row[e] = k;
                self.val[e] = [l00, l01, l10, l11];
                used[i] += 1;
            }
            if !(d[0] > 0.0) {
                return false;
            }
            let p = d[0].sqrt();
            let q = d[1] / p;
            let r = d[2] - q * q;
            if !(r > 0.0) {
                return false;
            }
            self.diag[k as usize] = [p, q, r.sqrt()];
        }
        true
    }

    pub fn solve(&self, b: &[[f64; 2]], out: &mut [[f64; 2]], y: &mut Vec<[f64; 2]>) {
        let n = self.perm.len();
        y.clear();
        y.extend(self.perm.iter().map(|&v| b[v as usize]));
        for i in 0..n {
            let [p, q, r] = self.diag[i];
            let a = y[i][0] / p;
            let c = (y[i][1] - q * a) / r;
            y[i] = [a, c];
            for e in self.off[i]..self.off[i + 1] {
                let m = self.val[e];
                let z = &mut y[self.row[e] as usize];
                z[0] -= m[0] * a + m[1] * c;
                z[1] -= m[2] * a + m[3] * c;
            }
        }
        for i in (0..n).rev() {
            let [mut a, mut c] = y[i];
            for e in self.off[i]..self.off[i + 1] {
                let (m, z) = (self.val[e], y[self.row[e] as usize]);
                a -= m[0] * z[0] + m[2] * z[1];
                c -= m[1] * z[0] + m[3] * z[1];
            }
            let [p, q, r] = self.diag[i];
            c /= r;
            a = (a - q * c) / p;
            y[i] = [a, c];
        }
        self.perm.iter().zip(y.iter()).for_each(|(&v, &z)| out[v as usize] = z);
    }
}
