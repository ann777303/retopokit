//! 自動做頭的 C 介面。計算在自己的執行緒跑，Maya 不會卡住，Python 那邊定時來問進度。

use crate::face_fit::{self, Stop, Template};
use crate::face_geom::V3;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice::{from_raw_parts, from_raw_parts_mut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;

// 狀態的數字和 retopokit.py 的 FaceJob 一樣；0 是計算中（State 的預設值）
const DONE: i32 = 1;
const FAILED: i32 = 2;
const CANCELLED: i32 = 3;

/// 各密度的面、選取集、標記點，給 Python 用。和 face_model.bin 是同一次做出來的。
static TEMPLATE: &[u8] = include_bytes!("face_template.json");

#[derive(Default)]
struct State {
    progress: f64,
    step: i32,
    preview: Vec<V3>,
    /// 預覽換過幾次
    serial: i32,
    status: i32,
    error: &'static str,
    head: Option<face_fit::Out>,
    quads: Vec<[u32; 4]>,
}

pub struct Job {
    state: Arc<Mutex<State>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

enum Output {
    Head(face_fit::Out),
    Detail(Vec<V3>, Vec<[u32; 4]>),
}

type Report<'a> = &'a dyn Fn(f64, i32, Option<Vec<V3>>) -> bool;

fn lock(state: &Mutex<State>) -> MutexGuard<'_, State> {
    state.lock().unwrap_or_else(|e| e.into_inner())
}

fn launch(work: impl FnOnce(Report) -> Result<Output, Stop> + Send + 'static) -> Option<*mut Job> {
    let state = Arc::new(Mutex::new(State::default()));
    let stop = Arc::new(AtomicBool::new(false));
    let (shared, stopped) = (state.clone(), stop.clone());
    let thread = std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(move || {
            let report = |progress: f64, step: i32, preview: Option<Vec<V3>>| {
                let mut s = lock(&shared);
                s.progress = progress;
                s.step = step;
                if let Some(p) = preview {
                    s.preview = p;
                    s.serial += 1;
                }
                !stopped.load(Ordering::Relaxed)
            };
            let result = catch_unwind(AssertUnwindSafe(|| work(&report)));
            let mut s = lock(&shared);
            s.status = match result {
                Ok(Ok(Output::Head(head))) => {
                    s.head = Some(head);
                    DONE
                }
                Ok(Ok(Output::Detail(points, quads))) => {
                    s.preview = points;
                    s.quads = quads;
                    DONE
                }
                Ok(Err(Stop::Cancelled)) => CANCELLED,
                Ok(Err(Stop::Error(e))) => {
                    s.error = e;
                    FAILED
                }
                Err(_) => {
                    s.error = "crash";
                    FAILED
                }
            };
        })
        .ok()?;
    Some(Box::into_raw(Box::new(Job { state, stop, thread: Some(thread) })))
}

/// 開始一次計算；資料不能用時回傳空指標。
fn start(f: impl FnOnce() -> Option<*mut Job>) -> *mut Job {
    catch_unwind(AssertUnwindSafe(f)).ok().flatten().unwrap_or(std::ptr::null_mut())
}

unsafe fn list<'a, T>(p: *const T, n: i32) -> Option<&'a [T]> {
    (!p.is_null() && n > 0).then(|| from_raw_parts(p, n as usize))
}

unsafe fn read_points(p: *const f64, n: i32) -> Option<Vec<V3>> {
    let v = list(p as *const V3, n)?;
    v.iter().flatten().all(|c| c.is_finite()).then(|| v.to_vec())
}

unsafe fn read_mesh(points: *const f64, n_points: i32, tris: *const i32, n_tris: i32) -> Option<(Vec<V3>, Vec<[u32; 3]>)> {
    let v = read_points(points, n_points)?;
    let t = list(tris as *const [i32; 3], n_tris)?;
    if t.iter().flatten().any(|&i| i < 0 || i >= n_points) {
        return None;
    }
    Some((v, t.iter().map(|t| t.map(|i| i as u32)).collect()))
}

/// 模板的 JSON（ASCII），len 收長度。內容放在元件裡，不用釋放。
///
/// # Safety
/// len 要能寫入一個數字。
#[no_mangle]
pub unsafe extern "C" fn rk_face_template(len: *mut usize) -> *const u8 {
    *len = TEMPLATE.len();
    TEMPLATE.as_ptr()
}

/// 開始做頭。level 是密度 0～3；yaw 是臉朝哪邊，NaN 就自動找；
/// symmetry：0 自動判斷、1 強制對稱、2 保留左右差異。資料不能用時回傳空指標。
///
/// # Safety
/// points 要有 n_points * 3 個數字，tris 要有 n_tris * 3 個索引；
/// mark_ids 有 n_marks 個模板頂點，mark_points 有 n_marks * 3 個數字。
#[no_mangle]
pub unsafe extern "C" fn rk_face_start(
    points: *const f64,
    n_points: i32,
    tris: *const i32,
    n_tris: i32,
    level: i32,
    yaw: f64,
    mark_ids: *const i32,
    mark_points: *const f64,
    n_marks: i32,
    symmetry: i32,
) -> *mut Job {
    start(|| {
        let (v, t) = read_mesh(points, n_points, tris, n_tris)?;
        let mut marks = vec![];
        if n_marks > 0 {
            let ids = list(mark_ids, n_marks)?;
            if ids.iter().any(|&i| i < 0 || i as usize >= Template::get().size()) {
                return None;
            }
            marks = ids.iter().map(|&i| i as usize).zip(read_points(mark_points, n_marks)?).collect();
        }
        let yaw = yaw.is_finite().then_some(yaw);
        let level = level.clamp(0, 3) as usize;
        launch(move |report| face_fit::retopo(v, t, level, yaw, &marks, symmetry, report).map(Output::Head))
    })
}

/// 把低模細分 levels 次，再貼到雕刻上。trust 是 0 的點不貼，跟著鄰居走。
///
/// # Safety
/// points、tris 的規則和 rk_face_start 一樣；cage 有 n_cage * 3 個數字，counts 有 n_faces 個，
/// ids 有 n_ids 個，trust 有 n_cage 個。
#[no_mangle]
pub unsafe extern "C" fn rk_face_detail(
    points: *const f64,
    n_points: i32,
    tris: *const i32,
    n_tris: i32,
    cage: *const f64,
    n_cage: i32,
    counts: *const i32,
    n_faces: i32,
    ids: *const i32,
    n_ids: i32,
    trust: *const f64,
    levels: i32,
) -> *mut Job {
    start(|| {
        let (v, t) = read_mesh(points, n_points, tris, n_tris)?;
        let cage = read_points(cage, n_cage)?;
        let counts = list(counts, n_faces)?;
        let mut rest = list(ids, n_ids)?;
        let total: i64 = counts.iter().map(|&c| c as i64).sum();
        if counts.iter().any(|&c| c < 3) || total != n_ids as i64 || rest.iter().any(|&i| i < 0 || i >= n_cage) {
            return None;
        }
        let mut faces: Vec<Vec<u32>> = Vec::with_capacity(counts.len());
        for &c in counts {
            let (face, tail) = rest.split_at(c as usize);
            faces.push(face.iter().map(|&i| i as u32).collect());
            rest = tail;
        }
        let trust = list(trust, n_cage)?.to_vec();
        launch(move |report| {
            face_fit::detail(v, t, cage, faces, trust, levels, report).map(|(p, q)| Output::Detail(p, q))
        })
    })
}

/// 回傳 0 計算中、1 完成、2 失敗、3 已取消。
///
/// # Safety
/// job 要是 rk_face_start 或 rk_face_detail 給的，而且還沒釋放（下面的函式都一樣）。
#[no_mangle]
pub unsafe extern "C" fn rk_face_poll(job: *const Job, progress: *mut f64, step: *mut i32, serial: *mut i32) -> i32 {
    let s = lock(&(*job).state);
    *progress = s.progress;
    *step = s.step;
    *serial = s.serial;
    s.status
}

/// what：0 預覽（細節模型算完時是成品）、1 低模、2 模板全部的點、3 細節模型的面。還沒有就回傳 0。
///
/// # Safety
/// 見 rk_face_poll。
#[no_mangle]
pub unsafe extern "C" fn rk_face_count(job: *const Job, what: i32) -> i32 {
    let s = lock(&(*job).state);
    let n = match (what, &s.head) {
        (0, _) => s.preview.len(),
        (1, Some(h)) => h.cage.len(),
        (2, Some(h)) => h.full.len(),
        (3, _) => s.quads.len(),
        _ => 0,
    };
    n as i32
}

/// 最多寫 capacity 個，回傳寫了幾個。
unsafe fn copy<T: Copy>(src: &[T], out: *mut T, capacity: i32) -> i32 {
    let n = src.len().min(capacity.max(0) as usize);
    if n > 0 {
        from_raw_parts_mut(out, n).copy_from_slice(&src[..n]);
    }
    n as i32
}

/// what 和 rk_face_count 一樣（0～2）。回傳寫了幾個點。
///
/// # Safety
/// out 要能放 capacity * 3 個數字。
#[no_mangle]
pub unsafe extern "C" fn rk_face_points(job: *const Job, what: i32, out: *mut f64, capacity: i32) -> i32 {
    let s = lock(&(*job).state);
    let out = out as *mut V3;
    match (what, &s.head) {
        (0, _) => copy(&s.preview, out, capacity),
        (1, Some(h)) => copy(&h.cage, out, capacity),
        (2, Some(h)) => copy(&h.full, out, capacity),
        _ => 0,
    }
}

/// 細節模型的面，回傳寫了幾個。
///
/// # Safety
/// out 要能放 capacity * 4 個整數。
#[no_mangle]
pub unsafe extern "C" fn rk_face_quads(job: *const Job, out: *mut i32, capacity: i32) -> i32 {
    copy(&lock(&(*job).state).quads, out as *mut [u32; 4], capacity)
}

/// info 收四個數字：有沒有做成左右對稱、像不像一般的頭（1 = 沒把握）、縮放、臉朝哪邊。
///
/// # Safety
/// info 要能放 4 個數字。
#[no_mangle]
pub unsafe extern "C" fn rk_face_info(job: *const Job, info: *mut f64) -> i32 {
    let s = lock(&(*job).state);
    let Some(h) = &s.head else { return 0 };
    copy(&[f64::from(h.symmetric), f64::from(h.unsure), h.scale, h.yaw], info, 4)
}

/// 失敗原因的代號（ASCII），回傳長度。
///
/// # Safety
/// out 要能放 capacity 個位元組。
#[no_mangle]
pub unsafe extern "C" fn rk_face_error(job: *const Job, out: *mut u8, capacity: i32) -> i32 {
    copy(lock(&(*job).state).error.as_bytes(), out, capacity)
}

/// # Safety
/// 見 rk_face_poll。
#[no_mangle]
pub unsafe extern "C" fn rk_face_cancel(job: *const Job) {
    (*job).stop.store(true, Ordering::Relaxed);
}

/// 還在算就取消，等執行緒停下來再釋放。
///
/// # Safety
/// 釋放後不能再用這個 job。
#[no_mangle]
pub unsafe extern "C" fn rk_face_free(job: *mut Job) {
    if job.is_null() {
        return;
    }
    let mut job = Box::from_raw(job);
    job.stop.store(true, Ordering::Relaxed);
    if let Some(t) = job.thread.take() {
        let _ = t.join();
    }
}
