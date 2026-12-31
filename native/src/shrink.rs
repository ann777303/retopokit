//! 把很密的一塊先簡化成一兩千個三角形，在簡化的上面試怎麼攤，成功了再把位置放回原本的點上修準。
//! 大部分的嘗試本來就會失敗，在簡化的上面試，失敗得快很多。
//!
//! 簡化：Garland 和 Heckbert（1997）的二次誤差，一次把一個點併到旁邊的點上，保留下來的點都在原位。
//! 放回去：照相反的順序，每個點放在當時一圈鄰居的加權平均。

use crate::flatten::{Patch, V2};
use crate::geom::{cross, dot, len, sub, V3};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

pub struct Small {
    pub patch: Patch,
    /// 簡化後的第幾點是原本的哪一點
    pub keep: Vec<u32>,
    steps: Vec<(u32, Vec<(u32, f64)>)>,
    n: usize,
}

const NONE: u32 = u32::MAX;

struct Item {
    cost: f64,
    v: u32,
    u: u32,
    stamp: u32,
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
        o.cost.total_cmp(&self.cost).then(o.v.cmp(&self.v)).then(o.u.cmp(&self.u))
    }
}

/// 對稱的 4×4，記著到好幾個平面的距離平方和
type Quad = [f64; 10];

fn plane(n: V3, p: V3, w: f64) -> Quad {
    let d = -dot(n, p);
    let q = [n[0], n[1], n[2], d];
    let mut out = [0.0; 10];
    let mut k = 0;
    for i in 0..4 {
        for j in i..4 {
            out[k] = w * q[i] * q[j];
            k += 1;
        }
    }
    out
}

fn away(q: &Quad, p: V3) -> f64 {
    let [x, y, z] = p;
    q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z + 2.0 * q[3] * x + q[4] * y * y + 2.0 * q[5] * y * z + 2.0 * q[6] * y + q[7] * z * z + 2.0 * q[8] * z + q[9]
}

impl Small {
    /// 簡化到大約 goal 個三角形。洞和邊界的圈數不變。
    pub fn new(p: &Patch, goal: usize) -> Small {
        let n = p.pos.len();
        let mut tris = p.tris.clone();
        let mut live = vec![true; tris.len()];
        let mut star: Vec<Vec<u32>> = vec![Vec::new(); n];
        tris.iter().enumerate().for_each(|(i, t)| t.iter().for_each(|&v| star[v as usize].push(i as u32)));
        let (mut next, mut prev) = (vec![NONE; n], vec![NONE; n]);
        let mut ring = vec![0usize; p.loops.len()];
        let mut home = vec![0usize; n];
        for (k, l) in p.loops.iter().enumerate() {
            ring[k] = l.len();
            for i in 0..l.len() {
                let (a, b) = (l[i], l[(i + 1) % l.len()]);
                next[a as usize] = b;
                prev[b as usize] = a;
                home[a as usize] = k;
            }
        }
        let normal = |t: &[u32; 3]| { let [a, b, c] = t.map(|v| p.pos[v as usize]); cross(sub(b, a), sub(c, a)) };
        let mut quad = vec![[0.0; 10]; n];
        let mut total = 0.0;
        for t in &tris {
            let c = normal(t);
            let l = len(c);
            total += 0.5 * l;
            if l > 0.0 {
                let q = plane(c.map(|k| k / l), p.pos[t[0] as usize], 0.5 * l);
                t.iter().for_each(|&v| (0..10).for_each(|k| quad[v as usize][k] += q[k]));
                // 邊界另外加一個立著的平面，外形才不會跑掉
                for i in 0..3 {
                    let (a, b) = (t[i], t[(i + 1) % 3]);
                    if next[a as usize] == b || next[b as usize] == a {
                        let e = sub(p.pos[b as usize], p.pos[a as usize]);
                        let w = cross(e, c.map(|k| k / l));
                        let s = len(w);
                        if s > 0.0 {
                            let q = plane(w.map(|k| k / s), p.pos[a as usize], 30.0 * s * s);
                            [a, b].iter().for_each(|&v| (0..10).for_each(|k| quad[v as usize][k] += q[k]));
                        }
                    }
                }
            }
        }
        let mean = total / tris.len().max(1) as f64;
        // 圓圈剩太少點就不圓了，會誤判成攤不平
        let least: Vec<usize> = p.loops.iter().map(|l| {
            let long: f64 = (0..l.len()).map(|i| len(sub(p.pos[l[(i + 1) % l.len()] as usize], p.pos[l[i] as usize]))).sum();
            if long > 0.5 * total.sqrt() { 32 } else { 10 }
        }).collect();
        let mut stamp = vec![0u32; n];
        let cost = |quad: &[Quad], v: u32, u: u32| {
            let (a, b) = (p.pos[v as usize], p.pos[u as usize]);
            let q: Quad = std::array::from_fn(|k| quad[v as usize][k] + quad[u as usize][k]);
            // 一樣平的時候先併短的
            away(&q, b).max(0.0) + 1e-4 * mean * dot(sub(a, b), sub(a, b))
        };
        // 內部的邊兩側的三角形各放一個方向，邊界要自己補另一個方向
        let mut list = Vec::with_capacity(3 * tris.len() + n);
        for t in &tris {
            for i in 0..3 {
                let (v, u) = (t[i], t[(i + 1) % 3]);
                list.push(Item { cost: cost(&quad, v, u), v, u, stamp: 0 });
                if next[v as usize] == u {
                    list.push(Item { cost: cost(&quad, u, v), v: u, u: v, stamp: 0 });
                }
            }
        }
        let mut heap = BinaryHeap::from(list);
        let mut count = tris.len();
        let mut steps = Vec::new();
        let mut gone = vec![false; n];
        let mut mark = vec![0u32; n];
        let mut tick = 0;
        while count > goal {
            let Some(x) = heap.pop() else { break };
            let (v, u) = (x.v as usize, x.u as usize);
            if gone[v] || gone[u] || stamp[v] + stamp[u] != x.stamp {
                continue;
            }
            let edge = next[v] == x.u || prev[v] == x.u;
            if next[v] != NONE && (!edge || ring[home[v]] <= least[home[v]]) {
                continue;
            }
            // 兩端共同的鄰居只能是這條邊兩側的那幾個，不然會黏成奇怪的形狀
            tick += 1;
            for t in star[v].iter().filter(|&&t| live[t as usize]) {
                tris[*t as usize].iter().for_each(|&w| mark[w as usize] = tick);
            }
            let mut both = 0;
            for t in star[u].iter().filter(|&&t| live[t as usize]) {
                for &w in &tris[*t as usize] {
                    if w != x.u && w != x.v && mark[w as usize] == tick {
                        mark[w as usize] = 0;
                        both += 1;
                    }
                }
            }
            if both != if edge { 1 } else { 2 } {
                continue;
            }
            // 併過去之後不能有面翻過來或變成一條線
            let fan: Vec<u32> = star[v].iter().copied().filter(|&t| live[t as usize]).collect();
            let ok = fan.iter().all(|&t| {
                let old = tris[t as usize];
                if old.contains(&x.u) {
                    return true;
                }
                let (a, b) = (normal(&old), normal(&old.map(|w| if w == x.v { x.u } else { w })));
                let (la, lb) = (len(a), len(b));
                let long = (0..3).map(|i| { let s = old.map(|w| if w == x.v { x.u } else { w }); let e = sub(p.pos[s[(i + 1) % 3] as usize], p.pos[s[i] as usize]); dot(e, e) }).fold(0.0, f64::max);
                lb > 0.02 * long && dot(a, b) > crate::unwrap::knob("BENT", 0.8) * la * lb
            });
            if !ok {
                continue;
            }
            let Some(weights) = around(p, &tris, &fan, x.v, next[v] != NONE) else { continue };
            steps.push((x.v, weights));
            gone[v] = true;
            for t in fan {
                let s = &mut tris[t as usize];
                if s.contains(&x.u) {
                    live[t as usize] = false;
                    count -= 1;
                } else {
                    s.iter_mut().for_each(|w| if *w == x.v { *w = x.u });
                    star[u].push(t);
                }
            }
            star[u].retain(|&t| live[t as usize]);
            if next[v] != NONE {
                let (a, b) = (prev[v], next[v]);
                next[a as usize] = b;
                prev[b as usize] = a;
                ring[home[v]] -= 1;
            }
            (0..10).for_each(|k| quad[u][k] += quad[v][k]);
            stamp[u] += 1;
            let mut near: Vec<u32> = star[u].iter().flat_map(|&t| tris[t as usize]).filter(|&w| w != x.u).collect();
            near.sort_unstable();
            near.dedup();
            for w in near {
                for (a, b) in [(x.u, w), (w, x.u)] {
                    heap.push(Item { cost: cost(&quad, a, b), v: a, u: b, stamp: stamp[a as usize] + stamp[b as usize] });
                }
            }
        }
        let keep: Vec<u32> = (0..n as u32).filter(|&v| !gone[v as usize]).collect();
        let mut at = vec![NONE; n];
        keep.iter().enumerate().for_each(|(i, &v)| at[v as usize] = i as u32);
        let loops = p.loops.iter().map(|l| {
            let first = *l.iter().find(|&&v| !gone[v as usize]).unwrap();
            let mut out = vec![at[first as usize]];
            let mut v = next[first as usize];
            while v != first {
                out.push(at[v as usize]);
                v = next[v as usize];
            }
            out
        }).collect();
        let patch = Patch {
            pos: keep.iter().map(|&v| p.pos[v as usize]).collect(),
            tris: tris.iter().zip(&live).filter(|x| *x.1).map(|(t, _)| t.map(|v| at[v as usize])).collect(),
            loops,
        };
        Small { patch, keep, steps, n }
    }

    /// 只留簡化後還在的點。
    pub fn pick(&self, x: &[V2]) -> Vec<V2> {
        self.keep.iter().map(|&v| x[v as usize]).collect()
    }

    /// 簡化後攤好的位置，放回原本的每一點。
    pub fn spread(&self, x: &[V2]) -> Vec<V2> {
        let mut out = vec![[0.0; 2]; self.n];
        self.keep.iter().zip(x).for_each(|(&v, &u)| out[v as usize] = u);
        for (v, w) in self.steps.iter().rev() {
            out[*v as usize] = w.iter().fold([0.0; 2], |s, &(i, k)| [s[0] + k * out[i as usize][0], s[1] + k * out[i as usize][1]]);
        }
        out
    }
}

/// v 的位置寫成一圈鄰居的加權和。edge 是 v 在邊界上，那一圈是缺口的。
fn around(p: &Patch, tris: &[[u32; 3]], fan: &[u32], v: u32, edge: bool) -> Option<Vec<(u32, f64)>> {
    // 照順序排好：每個三角形是 (v, a, b)，下一個從 b 開始
    let mut pairs: Vec<(u32, u32)> = fan.iter().map(|&t| { let t = tris[t as usize]; let k = t.iter().position(|&w| w == v).unwrap(); (t[(k + 1) % 3], t[(k + 2) % 3]) }).collect();
    let start = if edge { pairs.iter().position(|x| !pairs.iter().any(|y| y.1 == x.0))? } else { 0 };
    let first = pairs.swap_remove(start);
    let mut ring = vec![first.0, first.1];
    while let Some(k) = pairs.iter().position(|x| x.0 == *ring.last().unwrap()) {
        ring.push(pairs.swap_remove(k).1);
    }
    if !pairs.is_empty() || !edge && ring.pop()? != ring[0] {
        return None;
    }
    let o = p.pos[v as usize];
    let arm: Vec<V3> = ring.iter().map(|&w| sub(p.pos[w as usize], o)).collect();
    let r: Vec<f64> = arm.iter().map(|&a| len(a)).collect();
    if r.iter().any(|&r| !(r > 0.0)) {
        return None;
    }
    let k = ring.len();
    let angle = |i: usize, j: usize| (dot(arm[i], arm[j]) / (r[i] * r[j])).clamp(-1.0, 1.0).acos();
    let mut weights = if edge {
        // 攤開的扇形上，用最接近的平移旋轉縮放對過去
        let mut t = 0.0;
        let mut at = vec![[r[0], 0.0]];
        for i in 1..k {
            t += angle(i - 1, i);
            at.push([r[i] * t.cos(), r[i] * t.sin()]);
        }
        let line = |w: &mut Vec<f64>| { let s = r[0] + r[k - 1]; w.iter_mut().for_each(|x| *x = 0.0); w[0] = r[k - 1] / s; w[k - 1] = r[0] / s; };
        let mut w = vec![0.0; k];
        let scale = r.iter().sum::<f64>() / k as f64;
        let mut m = [[0.0; 3]; 3];
        let row = |a: &V2| [1.0, a[0] / scale, a[1] / scale];
        at.iter().for_each(|a| { let q = row(a); (0..9).for_each(|i| m[i / 3][i % 3] += q[i / 3] * q[i % 3]); });
        let c0 = cross(m[1], m[2]);
        let det = dot(m[0], c0);
        // 三個點以上、又不是排成一線才算得出來
        if k >= 3 && det > 1e-3 {
            at.iter().zip(&mut w).for_each(|(a, w)| *w = dot(c0, row(a)) / det);
            if w.iter().any(|x| x.abs() > 1.5) {
                line(&mut w);
            }
        } else {
            line(&mut w);
        }
        w
    } else {
        let mut a: Vec<f64> = (0..k).map(|i| angle(i, (i + 1) % k)).collect();
        let s = std::f64::consts::TAU / a.iter().sum::<f64>().max(1e-9);
        a.iter_mut().for_each(|x| *x = (*x * s).min(0.95 * std::f64::consts::PI));
        (0..k).map(|i| ((0.5 * a[(i + k - 1) % k]).tan() + (0.5 * a[i]).tan()) / r[i]).collect()
    };
    let s: f64 = weights.iter().sum();
    if !(s.is_finite() && s > 1e-12) {
        return None;
    }
    weights.iter_mut().for_each(|w| *w /= s);
    Some(ring.into_iter().zip(weights).collect())
}
