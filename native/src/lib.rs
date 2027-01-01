//! RetopoKit 的運算核心。retopokit.py 用 ctypes 呼叫，所以不綁 Python 版本，
//! 同一個檔案在各版本的 Maya 都能用。
//!
//! 每個函式出錯時都回傳 ERROR（或空指標），Python 那邊收到就改用自己的算法。

mod attach;
mod face;
mod face_fit;
mod face_geom;
mod factor;
mod flatten;
mod geom;
mod layout;
mod panels;
mod seams;
mod parts;
mod shrink;
mod smooth;
mod surface;
mod unwrap;

use geom::V3;
use smooth::Neighbors;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice::{from_raw_parts, from_raw_parts_mut};
use surface::Surface;

const ERROR: i64 = -1;

/// 內部出錯（panic）時回傳 ERROR，不讓錯誤跑進 Maya。
fn guard(f: impl FnOnce() -> Option<i64>) -> i64 {
    catch_unwind(AssertUnwindSafe(f)).ok().flatten().unwrap_or(ERROR)
}

unsafe fn input<'a, T>(p: *const T, n: usize) -> Option<&'a [T]> {
    match n {
        0 => Some(&[]),
        _ if p.is_null() => None,
        _ => Some(from_raw_parts(p, n)),
    }
}

unsafe fn output<'a, T>(p: *mut T, n: usize) -> Option<&'a mut [T]> {
    match n {
        0 => Some(&mut []),
        _ if p.is_null() => None,
        _ => Some(from_raw_parts_mut(p, n)),
    }
}

fn valid_ids(ids: &[i32], n: usize) -> bool {
    ids.iter().all(|&i| i >= 0 && (i as usize) < n)
}

/// 元件版號，和 retopokit.py 的 NATIVE_CORE 對得上才會使用。
#[no_mangle]
pub extern "C" fn rk_core_version() -> u32 {
    env!("CARGO_PKG_VERSION_MAJOR").parse().unwrap_or(0)
}

/// # Safety
/// points 要有 n_points * 3 個數字，tris 要有 n_tris * 3 個索引。
#[no_mangle]
pub unsafe extern "C" fn rk_surface_new(
    points: *const f64,
    n_points: usize,
    tris: *const i32,
    n_tris: usize,
) -> *mut Surface {
    catch_unwind(AssertUnwindSafe(|| {
        let points = input(points as *const V3, n_points)?.to_vec();
        let tris = input(tris as *const [i32; 3], n_tris)?;
        if tris.iter().flatten().any(|&i| i < 0) {
            return None;
        }
        let tris = tris.iter().map(|t| t.map(|i| i as u32)).collect();
        Surface::new(points, tris).map(|s| Box::into_raw(Box::new(s)))
    }))
    .ok()
    .flatten()
    .unwrap_or(std::ptr::null_mut())
}

/// # Safety
/// surface 要是 rk_surface_new 給的指標，而且只能釋放一次。
#[no_mangle]
pub unsafe extern "C" fn rk_surface_free(surface: *mut Surface) {
    if !surface.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(Box::from_raw(surface))));
    }
}

/// 把 n 個點原地換成表面上離它最近的點。
///
/// # Safety
/// points 要有 n * 3 個數字。
#[no_mangle]
pub unsafe extern "C" fn rk_surface_closest(
    surface: *const Surface,
    points: *mut f64,
    n: usize,
) -> i64 {
    guard(|| {
        let s = surface.as_ref()?;
        for p in output(points as *mut V3, n)? {
            *p = s.closest(*p);
        }
        Some(0)
    })
}

/// 用平面切網格，回傳切出幾段。段數超過 capacity 時只寫前 capacity 段，
/// 呼叫端要準備更大的空間再叫一次。
///
/// # Safety
/// center、normal 各 3 個數字；keys 要有 capacity * 4 個整數，points 要有 capacity * 6 個數字。
#[no_mangle]
pub unsafe extern "C" fn rk_surface_slice(
    surface: *const Surface,
    center: *const f64,
    normal: *const f64,
    radius: f64,
    keys: *mut i32,
    points: *mut f64,
    capacity: usize,
) -> i64 {
    guard(|| {
        let s = surface.as_ref()?;
        let center = *(center as *const V3).as_ref()?;
        let normal = *(normal as *const V3).as_ref()?;
        let keys = output(keys as *mut [[i32; 2]; 2], capacity)?;
        let points = output(points as *mut [V3; 2], capacity)?;
        let segments = s.slice(center, normal, radius);
        for ((seg, k), p) in segments.iter().zip(keys).zip(points) {
            *k = seg.keys.map(|e| e.map(|i| i as i32));
            *p = seg.points;
        }
        Some(segments.len() as i64)
    })
}

/// 把 ids 這些點移到鄰居的平均位置。dim 是 2（UV）或 3（網格點）。
/// surface 不是空指標時（只限 dim = 3），每 snap_every 輪貼回表面。回傳做了幾輪。
///
/// # Safety
/// pos 要有 n * dim 個數字，off 要有 n + 1 個，idx、ids 的長度要和 n_idx、n_ids 相符。
#[no_mangle]
pub unsafe extern "C" fn rk_average(
    surface: *const Surface,
    dim: usize,
    pos: *mut f64,
    n: usize,
    off: *const i32,
    idx: *const i32,
    n_idx: usize,
    ids: *const i32,
    n_ids: usize,
    iterations: usize,
    tol: f64,
    snap_every: usize,
) -> i64 {
    guard(|| {
        let nb = Neighbors::new(input(off, n + 1)?, input(idx, n_idx)?, n)?;
        let ids = input(ids, n_ids)?;
        if !valid_ids(ids, n) {
            return None;
        }
        let rounds = match (dim, surface.as_ref()) {
            (2, None) => {
                smooth::average(output(pos as *mut [f64; 2], n)?, &nb, ids, iterations, tol)
            }
            (3, None) => smooth::average(output(pos as *mut V3, n)?, &nb, ids, iterations, tol),
            (3, Some(s)) if snap_every > 0 => {
                let pos = output(pos as *mut V3, n)?;
                smooth::average_on_surface(pos, &nb, ids, iterations, snap_every, s);
                iterations
            }
            _ => return None,
        };
        Some(rounds as i64)
    })
}

/// 鬆弛 ids 這些點；surface 不是空指標時每一輪都貼回表面。
///
/// # Safety
/// 陣列長度的規則和 rk_average 一樣，pos 是 n * 3 個數字。
#[no_mangle]
pub unsafe extern "C" fn rk_relax(
    surface: *const Surface,
    pos: *mut f64,
    n: usize,
    off: *const i32,
    idx: *const i32,
    n_idx: usize,
    ids: *const i32,
    n_ids: usize,
    iterations: usize,
    strength: f64,
) -> i64 {
    guard(|| {
        let nb = Neighbors::new(input(off, n + 1)?, input(idx, n_idx)?, n)?;
        let ids = input(ids, n_ids)?;
        if !valid_ids(ids, n) {
            return None;
        }
        let pos = output(pos as *mut V3, n)?;
        smooth::relax(pos, &nb, ids, iterations, strength, surface.as_ref());
        Some(iterations as i64)
    })
}

/// 自動拆 UV。uv 收每個面角的 UV，chart 收每個面屬於哪一塊，part 收屬於哪個部位，mean 收平均拉伸。
/// kind：0 不分組、1 自動判斷、2 生物（依部位）、3 道具（依板件）。
/// 回傳有幾塊。
///
/// # Safety
/// points 要有 n_points * 3 個數字，counts 有 n_faces 個，ids 有 n_ids 個；
/// uv 要能放 n_ids * 2 個數字，chart、part 要能放 n_faces 個。
#[no_mangle]
pub unsafe extern "C" fn rk_unwrap(
    points: *const f64,
    n_points: usize,
    counts: *const i32,
    n_faces: usize,
    ids: *const i32,
    n_ids: usize,
    stretch: f64,
    symmetric: i32,
    kind: i32,
    seconds: f64,
    uv: *mut f64,
    chart: *mut i32,
    part: *mut i32,
    mean: *mut f64,
) -> i64 {
    guard(|| {
        let kind = match kind {
            0 => unwrap::Kind::Whole,
            1 => unwrap::Kind::Auto,
            2 => unwrap::Kind::Creature,
            3 => unwrap::Kind::Prop,
            _ => return None,
        };
        let o = unwrap::Options { stretch, symmetric: symmetric != 0, kind, seconds };
        let r = unwrap::unwrap(input(points as *const V3, n_points)?, input(counts, n_faces)?, input(ids, n_ids)?, &o)?;
        output(uv as *mut [f64; 2], n_ids)?.copy_from_slice(&r.uv);
        output(chart, n_faces)?.copy_from_slice(&r.chart);
        output(part, n_faces)?.copy_from_slice(&r.part);
        *mean.as_mut()? = r.mean;
        Some(r.charts as i64)
    })
}

/// 排版：轉正、相連的片排在旁邊、大小統一，排進 0～1。uv 是每個面角的座標，直接改寫。
/// owner 是每個面屬於哪個物件，gap 是間距佔貼圖邊長的比例。回傳有幾片。
///
/// # Safety
/// 陣列長度的規則和 rk_unwrap 一樣，owner 要有 n_faces 個；names 是空指標或 n_ids 個。
#[no_mangle]
pub unsafe extern "C" fn rk_layout(points: *const f64, n_points: usize, counts: *const i32, n_faces: usize, ids: *const i32, n_ids: usize, owner: *const i32, names: *const i32, gap: f64, turn: i32, uv: *mut f64) -> i64 {
    guard(|| {
        let ids = input(ids, n_ids)?;
        if !valid_ids(ids, n_points) {
            return None;
        }
        let names = if names.is_null() { None } else { Some(from_raw_parts(names, n_ids)) };
        let n = layout::arrange(input(points as *const V3, n_points)?, input(counts, n_faces)?, ids, input(owner, n_faces)?, names, gap, turn != 0, output(uv as *mut [f64; 2], n_ids)?)?;
        Some(n as i64)
    })
}

/// 研究用：每條內部邊的線索，拿來和美術師的切線對照。正式版不含這個。
/// edge 收 (點, 點)，feat 收 seams::N 個數字，score 收像不像切線；要能放 n_ids 條邊。回傳幾條。
///
/// # Safety
/// 陣列長度的規則和 rk_unwrap 一樣。
#[cfg(feature = "study")]
#[no_mangle]
pub unsafe extern "C" fn rk_study(points: *const f64, n_points: usize, counts: *const i32, n_faces: usize, ids: *const i32, n_ids: usize, edge: *mut i32, feat: *mut f32, score: *mut f64) -> i64 {
    guard(|| {
        let (e, x, z) = unwrap::study(input(points as *const V3, n_points)?, input(counts, n_faces)?, input(ids, n_ids)?)?;
        output(edge as *mut [i32; 2], n_ids)?[..e.len()].copy_from_slice(&e);
        output(feat as *mut [f32; seams::N], n_ids)?[..x.len()].copy_from_slice(&x);
        output(score, n_ids)?[..z.len()].copy_from_slice(&z);
        Some(e.len() as i64)
    })
}
