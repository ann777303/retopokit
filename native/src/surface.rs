//! 高模：找最近點（BVH）和用平面切三角網格。

use crate::geom::*;

const LEAF: usize = 4;

struct Node {
    lo: [f32; 3],
    hi: [f32; 3],
    /// 葉節點：第一個三角形在 order 的位置；內部節點：右子節點（左子節點緊接在自己後面）
    at: u32,
    /// 葉節點的三角形數；0 代表內部節點
    count: u32,
}

pub struct Surface {
    points: Vec<V3>,
    tris: Vec<[u32; 3]>,
    order: Vec<u32>,
    nodes: Vec<Node>,
}

/// 切出來的一小段：兩個端點各在哪條邊上（小索引在前）和座標。
pub struct Segment {
    pub keys: [[u32; 2]; 2],
    pub points: [V3; 2],
}

impl Surface {
    /// 索引超出範圍、或沒有任何可用的三角形時回傳 None。
    pub fn new(points: Vec<V3>, tris: Vec<[u32; 3]>) -> Option<Surface> {
        let n = points.len();
        if tris.iter().flatten().any(|&i| i as usize >= n) {
            return None;
        }
        let order: Vec<u32> = (0..tris.len() as u32)
            .filter(|&t| {
                tris[t as usize]
                    .iter()
                    .all(|&i| points[i as usize].iter().all(|c| c.is_finite()))
            })
            .collect();
        if order.is_empty() {
            return None;
        }
        let mut s = Surface { points, tris, order, nodes: Vec::new() };
        s.build();
        Some(s)
    }

    fn corners(&self, tri: u32) -> [V3; 3] {
        self.tris[tri as usize].map(|i| self.points[i as usize])
    }

    fn build(&mut self) {
        let centers: Vec<[f32; 3]> = (0..self.tris.len() as u32)
            .map(|t| {
                let [a, b, c] = self.corners(t);
                [0, 1, 2].map(|k| ((a[k] + b[k] + c[k]) / 3.0) as f32)
            })
            .collect();
        let mut order = std::mem::take(&mut self.order);
        self.nodes.reserve(order.len() / LEAF * 4 + 1);
        self.build_node(&mut order, 0, &centers);
        self.order = order;
    }

    /// 每次都對半分，所以深度最多 log2(三角形數)。
    fn build_node(&mut self, order: &mut [u32], start: usize, centers: &[[f32; 3]]) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &t in order.iter() {
            for p in self.corners(t) {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        let me = self.nodes.len();
        self.nodes.push(Node {
            // 存成 f32 省記憶體，往外多留一格避免捨入後包不住
            lo: lo.map(|v| (v as f32).next_down()),
            hi: hi.map(|v| (v as f32).next_up()),
            at: start as u32,
            count: order.len() as u32,
        });
        if order.len() <= LEAF {
            return;
        }
        let mut clo = [f32::INFINITY; 3];
        let mut chi = [f32::NEG_INFINITY; 3];
        for &t in order.iter() {
            for k in 0..3 {
                clo[k] = clo[k].min(centers[t as usize][k]);
                chi[k] = chi[k].max(centers[t as usize][k]);
            }
        }
        let axis = (0..3)
            .max_by(|&a, &b| (chi[a] - clo[a]).total_cmp(&(chi[b] - clo[b])))
            .unwrap();
        let mid = order.len() / 2;
        order.select_nth_unstable_by(mid, |&a, &b| {
            centers[a as usize][axis].total_cmp(&centers[b as usize][axis])
        });
        let (left, right) = order.split_at_mut(mid);
        self.build_node(left, start, centers);
        let right_node = self.nodes.len() as u32;
        self.build_node(right, start + mid, centers);
        self.nodes[me].at = right_node;
        self.nodes[me].count = 0;
    }

    fn box_dist2(&self, node: u32, p: V3) -> f64 {
        let n = &self.nodes[node as usize];
        let mut d = 0.0;
        for k in 0..3 {
            let gap = (n.lo[k] as f64 - p[k]).max(p[k] - n.hi[k] as f64).max(0.0);
            d += gap * gap;
        }
        d
    }

    /// 表面上離 p 最近的點。p 不是正常數字時原樣傳回。
    pub fn closest(&self, p: V3) -> V3 {
        self.search(p, None).0
    }

    fn normal(&self, tri: u32) -> V3 {
        let [a, b, c] = self.corners(tri);
        let n = cross(sub(b, a), sub(c, a));
        let l = len(n);
        if l > 0.0 { n.map(|k| k / l) } else { [0.0; 3] }
    }

    /// 離 p 最近的那個面朝哪邊。
    pub fn facing(&self, p: V3) -> V3 {
        self.search(p, None).1.map_or([0.0; 3], |t| self.normal(t))
    }

    /// 最近點，但不會跳到背對背的另一面（耳朵、衣服、髮片這種薄的地方）。
    /// side 是這個點所在那一面的方向，會跟著更新。
    pub fn closest_same_side(&self, p: V3, side: &mut V3) -> V3 {
        match self.search(p, Some(*side)) {
            (q, Some(t)) => {
                let n = self.normal(t);
                if n != [0.0; 3] {
                    *side = n;
                }
                q
            }
            _ => self.closest(p),
        }
    }

    fn search(&self, p: V3, side: Option<V3>) -> (V3, Option<u32>) {
        if !p.iter().all(|c| c.is_finite()) {
            return (p, None);
        }
        let mut hit = None;
        let mut best = p;
        let mut best_d = f64::INFINITY;
        let mut stack = [(0u32, 0.0f64); 64];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let (id, d) = stack[top];
            if d >= best_d {
                continue;
            }
            let n = &self.nodes[id as usize];
            if n.count > 0 {
                for &t in &self.order[n.at as usize..(n.at + n.count) as usize] {
                    let [a, b, c] = self.corners(t);
                    let q = closest_on_triangle(p, a, b, c);
                    let dq = dist2(p, q);
                    // 轉 90 度的硬邊可以走過去，只擋住反面
                    if dq < best_d && side.map_or(true, |s| dot(s, self.normal(t)) > -0.35) {
                        best_d = dq;
                        best = q;
                        hit = Some(t);
                    }
                }
                continue;
            }
            let mut near = (id + 1, self.box_dist2(id + 1, p));
            let mut far = (n.at, self.box_dist2(n.at, p));
            if far.1 < near.1 {
                std::mem::swap(&mut near, &mut far);
            }
            stack[top] = far; // 近的後放，先處理
            stack[top + 1] = near;
            top += 2;
        }
        (best, hit)
    }

    /// 用通過 center、法向 normal 的平面切，只看有頂點在半徑 radius 內的三角形。
    /// 判斷方式和順序都跟 retopokit.py 的 slice_mesh 一樣。
    pub fn slice(&self, center: V3, normal: V3, radius: f64) -> Vec<Segment> {
        let r2 = radius * radius;
        let side: Vec<(f64, bool)> = self
            .points
            .iter()
            .map(|&p| {
                let d = sub(p, center);
                (dot(d, normal), dot(d, d) < r2)
            })
            .collect();
        let mut out = Vec::new();
        for tri in &self.tris {
            let s = tri.map(|i| side[i as usize]);
            if !(s[0].1 || s[1].1 || s[2].1) {
                continue;
            }
            let up = s.map(|v| v.0 >= 0.0);
            if up[0] == up[1] && up[1] == up[2] {
                continue;
            }
            let mut seg = Segment { keys: [[0; 2]; 2], points: [[0.0; 3]; 2] };
            let mut k = 0;
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                if up[i] != up[j] && k < 2 {
                    let t = s[i].0 / (s[i].0 - s[j].0);
                    let (a, b) = (tri[i], tri[j]);
                    seg.keys[k] = [a.min(b), a.max(b)];
                    seg.points[k] = lerp(self.points[a as usize], self.points[b as usize], t);
                    k += 1;
                }
            }
            if k == 2 {
                out.push(seg);
            }
        }
        out
    }
}
