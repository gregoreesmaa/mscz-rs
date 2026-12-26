//! Unified Two-Gear resolution, effective staff-space, Band-Tiler (Mode-A / Mode-B),
//! and O(1)-RAM stem-tile geometry planner.
//!
//! Pure std + `serde` (`serde_json` gated on
//! `#[cfg(any(feature = "wasm", feature = "ffi", feature = "cli", test))]`),
//! deterministic and `wasm32-unknown-unknown` safe.
//!
//! Mirrors:
//! - `tmp-train/mvd/band_tiler.py` (`partition_systems_by_gutter`, `plan_two_mode_bands`)
//! - `tmp-train/mvd/prelaunch_gates.py` (`compute_effective_sp`)
//! - `web/src/two_gear.ts` (`computeEffectiveSp`, `planTwoGearBands`)
//! - `web/src/band_tiler.ts` (`partitionSystemsByGutter`, `planTwoModeBands`)
//! - `web/src/v2_o1_ram.ts` (`computeAreaBudgetDims`, `computeStemTilePlan`)

use serde::{Deserialize, Serialize};

pub const DEFAULT_MIN_EFFECTIVE_SP: f64 = 10.0;
pub const DEFAULT_TARGET_SP: f64 = 14.5;
pub const DEFAULT_CONF_THRESHOLD: f64 = 0.25;
pub const DEFAULT_MAX_GEAR1_DIM: u32 = 1536;
pub const DEFAULT_PATCH_MULT: u32 = 16;
pub const DEFAULT_MAX_BAND_W: u32 = 2048;
pub const DEFAULT_LANDSCAPE_MODE_A_MAX_BAND_W: u32 = 3840;
pub const DEFAULT_MAX_BAND_H: u32 = 1024;
pub const DEFAULT_B4P_WIDTH: u32 = 2496;
pub const DEFAULT_B4P_HEIGHT: u32 = 896;
pub const DEFAULT_B4L_WIDTH: u32 = 3072;
pub const DEFAULT_B4L_HEIGHT: u32 = 704;
pub const DEFAULT_MAX_GEAR1_STAVES: usize = 12;
pub const DEFAULT_TILE_SIZE: u32 = 256;
pub const DEFAULT_TILE_HALO: u32 = 16;
pub const DEFAULT_STEM_STRIDE: u32 = 8;

// ---------------------------------------------------------------------------
// 1. Two-Gear Resize & Effective Staff-Space Planner
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gear2TriggerReason {
    InvalidInput,
    LowConfidence,
    Gear1Ok,
    LowEffectiveSp,
    HighStaffCount,
    Forced,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Gear2TriggerOptions {
    pub max_dim: u32,
    pub patch_mult: u32,
    pub min_effective_sp: f64,
    pub max_gear1_staves: usize,
    pub max_sys_staves: Option<usize>,
    pub confidence: f64,
    pub conf_threshold: f64,
    pub g1_scale_threshold: f64,
    pub force_gear2: bool,
}

impl Default for Gear2TriggerOptions {
    fn default() -> Self {
        Self {
            max_dim: DEFAULT_MAX_GEAR1_DIM,
            patch_mult: DEFAULT_PATCH_MULT,
            min_effective_sp: DEFAULT_MIN_EFFECTIVE_SP,
            max_gear1_staves: DEFAULT_MAX_GEAR1_STAVES,
            max_sys_staves: None,
            confidence: 1.0,
            conf_threshold: DEFAULT_CONF_THRESHOLD,
            g1_scale_threshold: 0.95,
            force_gear2: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gear2TriggerDecision {
    pub needs_gear2: bool,
    pub reason: Gear2TriggerReason,
    pub gear1_w: u32,
    pub gear1_h: u32,
    pub scale: f64,
    pub effective_sp: f64,
    pub min_effective_sp: f64,
}

fn round_to_mult_clamped(val: f64, mult: u32, min_val: u32, max_val: u32) -> u32 {
    let m = mult.max(1);
    let max_v = max_val.max(1);
    if max_v < m {
        return (val.round().max(1.0) as u32).min(max_v);
    }
    let lo = min_val.max(m).div_ceil(m) * m;
    let hi = (max_v / m) * m;
    let hi = hi.max(lo);
    let rounded = ((val / m as f64).round() as u32).saturating_mul(m);
    rounded.clamp(lo, hi)
}

fn floor_mult(v: u32, mult: u32) -> u32 {
    let m = mult.max(1);
    ((v / m) * m).max(m)
}

fn ceil_mult(v: f64, mult: u32) -> u32 {
    let m = mult.max(1);
    (((v / m as f64).ceil() as u32).saturating_mul(m)).max(m)
}

fn round_mult(v: f64, mult: u32) -> u32 {
    let m = mult.max(1);
    (((v / m as f64).round() as u32).saturating_mul(m)).max(m)
}

fn clamp_mult(v: u32, lo: u32, hi: u32, mult: u32) -> u32 {
    let m = mult.max(1);
    let lo_m = ceil_mult(lo as f64, m);
    let hi_m = floor_mult(hi, m).max(lo_m);
    let r = round_mult(v as f64, m);
    r.clamp(lo_m, hi_m)
}

/// Compute aspect-preserving Gear-1 full-page resize dimensions aligned to `patch_mult`.
///
/// Never upscales beyond `1.0`; mirrors `prelaunch_gates.py:compute_effective_sp`
/// and `uni_omr.py:_resize_fullpage_pil`.
/// Returns `(resized_w, resized_h, scale)`.
pub fn compute_gear1_resize(
    img_w: u32,
    img_h: u32,
    max_dim: u32,
    patch_mult: u32,
) -> (u32, u32, f64) {
    if img_w == 0 || img_h == 0 || max_dim == 0 {
        return (0, 0, 0.0);
    }
    let mult = patch_mult.max(1);
    let max_side = img_w.max(img_h) as f64;
    let scale = (max_dim as f64 / max_side).min(1.0);
    let raw_w = img_w as f64 * scale;
    let raw_h = img_h as f64 * scale;
    let resized_w = round_to_mult_clamped(raw_w, mult, mult, max_dim);
    let resized_h = round_to_mult_clamped(raw_h, mult, mult, max_dim);
    (resized_w, resized_h, scale)
}

/// Compute effective staff-space in pixels (`sp_px * scale`).
///
/// Returns `0.0` for non-finite or non-positive inputs.
pub fn compute_effective_sp(sp_px: f64, scale: f64) -> f64 {
    if !sp_px.is_finite() || sp_px <= 0.0 || !scale.is_finite() || scale <= 0.0 {
        return 0.0;
    }
    sp_px * scale
}

/// Evaluate whether a page requires Gear-2 high-resolution band tiling (`effective_sp >= 10.0 px`).
pub fn evaluate_gear2_trigger(
    img_w: u32,
    img_h: u32,
    sp_px: f64,
    num_staves: usize,
    opts: &Gear2TriggerOptions,
) -> Gear2TriggerDecision {
    let min_eff = if opts.min_effective_sp.is_finite() && opts.min_effective_sp > 0.0 {
        opts.min_effective_sp
    } else {
        DEFAULT_MIN_EFFECTIVE_SP
    };
    let (gear1_w, gear1_h, scale) =
        compute_gear1_resize(img_w, img_h, opts.max_dim, opts.patch_mult);

    if img_w == 0 || img_h == 0 || !sp_px.is_finite() || sp_px <= 0.0 || opts.max_dim == 0 {
        return Gear2TriggerDecision {
            needs_gear2: opts.force_gear2,
            reason: if opts.force_gear2 {
                Gear2TriggerReason::Forced
            } else {
                Gear2TriggerReason::InvalidInput
            },
            gear1_w,
            gear1_h,
            scale,
            effective_sp: 0.0,
            min_effective_sp: min_eff,
        };
    }

    let effective_sp = compute_effective_sp(sp_px, scale);
    let max_sys = opts.max_sys_staves.unwrap_or(num_staves);

    if opts.force_gear2 {
        return Gear2TriggerDecision {
            needs_gear2: true,
            reason: Gear2TriggerReason::Forced,
            gear1_w,
            gear1_h,
            scale,
            effective_sp,
            min_effective_sp: min_eff,
        };
    }

    if !opts.confidence.is_finite() || opts.confidence < opts.conf_threshold {
        return Gear2TriggerDecision {
            needs_gear2: false,
            reason: Gear2TriggerReason::LowConfidence,
            gear1_w,
            gear1_h,
            scale,
            effective_sp,
            min_effective_sp: min_eff,
        };
    }

    if max_sys >= opts.max_gear1_staves || num_staves >= opts.max_gear1_staves {
        return Gear2TriggerDecision {
            needs_gear2: true,
            reason: Gear2TriggerReason::HighStaffCount,
            gear1_w,
            gear1_h,
            scale,
            effective_sp,
            min_effective_sp: min_eff,
        };
    }

    let g1_thr = if opts.g1_scale_threshold.is_finite() && opts.g1_scale_threshold > 0.0 {
        opts.g1_scale_threshold
    } else {
        0.95
    };
    if scale < g1_thr && effective_sp < min_eff {
        return Gear2TriggerDecision {
            needs_gear2: true,
            reason: Gear2TriggerReason::LowEffectiveSp,
            gear1_w,
            gear1_h,
            scale,
            effective_sp,
            min_effective_sp: min_eff,
        };
    }

    Gear2TriggerDecision {
        needs_gear2: false,
        reason: Gear2TriggerReason::Gear1Ok,
        gear1_w,
        gear1_h,
        scale,
        effective_sp,
        min_effective_sp: min_eff,
    }
}

/// Predicate returning `true` when Gear-2 band tiling is required to preserve
/// `effective_sp >= 10.0 px` or handle `>= 12` (including `20+`) staff scores.
pub fn should_trigger_gear2(
    img_w: u32,
    img_h: u32,
    sp_px: f64,
    num_staves: usize,
    opts: &Gear2TriggerOptions,
) -> bool {
    evaluate_gear2_trigger(img_w, img_h, sp_px, num_staves, opts).needs_gear2
}

// ---------------------------------------------------------------------------
// 2. Two-Mode Band-Tiler Planner (Mode-A Vertical Slicing + Mode-B Packing)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BandMode {
    Single,
    ModeA,
    ModeB,
    Uniform,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SystemRegion {
    pub sys_idx: usize,
    pub staff_start: usize,
    pub staff_end: usize,
    pub y0: u32,
    pub y1: u32,
    pub mode: BandMode,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BandPlan {
    pub band_idx: usize,
    pub y0: u32,
    pub y1: u32,
    pub target_w: u32,
    pub target_h: u32,
    pub mode: BandMode,
    pub sys_indices: Vec<usize>,
    pub staff_start: usize,
    pub staff_end: usize,
    pub is_last: bool,
    pub y0_norm: f64,
    pub y1_norm: f64,
    pub effective_sp: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModeAOptions {
    pub sp_px: Option<f64>,
    pub max_band_w: Option<u32>,
    pub max_band_h: Option<u32>,
    pub max_native_band_h: Option<u32>,
    pub patch_mult: u32,
    pub staves_per_band: usize,
    pub overlap_staves: usize,
    pub min_effective_sp: f64,
    pub target_sp: f64,
    pub overlap_frac: f64,
    pub pad_px: Option<u32>,
    pub sys_idx: usize,
    pub sys_y_bounds: Option<(u32, u32)>,
    /// Optional staff-group boundaries `[staff_start, staff_end)` (e.g. braced
    /// piano/choir groups) that Mode-A prefers not to bisect when fitting.
    pub staff_groups: Vec<(usize, usize)>,
}

impl Default for ModeAOptions {
    fn default() -> Self {
        Self {
            sp_px: None,
            max_band_w: None,
            max_band_h: None,
            max_native_band_h: None,
            patch_mult: DEFAULT_PATCH_MULT,
            staves_per_band: 8,
            overlap_staves: 2,
            min_effective_sp: DEFAULT_MIN_EFFECTIVE_SP,
            target_sp: DEFAULT_TARGET_SP,
            overlap_frac: 0.12,
            pad_px: None,
            sys_idx: 0,
            sys_y_bounds: None,
            staff_groups: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModeBOptions {
    pub sp_px: f64,
    pub max_band_w: Option<u32>,
    pub max_band_h: Option<u32>,
    pub max_native_band_h: Option<u32>,
    pub patch_mult: u32,
    pub min_effective_sp: f64,
    pub target_sp: f64,
    pub safety_pad: Option<u32>,
    pub max_systems_per_band: Option<usize>,
    pub overlap_systems: usize,
}

impl Default for ModeBOptions {
    fn default() -> Self {
        Self {
            sp_px: DEFAULT_TARGET_SP,
            max_band_w: None,
            max_band_h: None,
            max_native_band_h: None,
            patch_mult: DEFAULT_PATCH_MULT,
            min_effective_sp: DEFAULT_MIN_EFFECTIVE_SP,
            target_sp: DEFAULT_TARGET_SP,
            safety_pad: None,
            max_systems_per_band: None,
            overlap_systems: 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GutterPartitionOptions {
    pub max_band_h: u32,
    pub left_barline_ink: Option<Vec<Option<bool>>>,
    pub expected_n_systems: Option<usize>,
}

impl Default for GutterPartitionOptions {
    fn default() -> Self {
        Self {
            max_band_h: 1280,
            left_barline_ink: None,
            expected_n_systems: None,
        }
    }
}

fn default_band_caps(
    img_w: u32,
    img_h: u32,
    max_band_w: Option<u32>,
    max_band_h: Option<u32>,
    patch_mult: u32,
    allow_landscape_mode_a_w: bool,
) -> (u32, u32) {
    let mult = patch_mult.max(1);
    let (def_w, def_h) = if img_w > img_h {
        (DEFAULT_B4L_WIDTH, DEFAULT_B4L_HEIGHT)
    } else {
        (DEFAULT_B4P_WIDTH, DEFAULT_B4P_HEIGHT)
    };
    let mut cap_w = floor_mult(max_band_w.unwrap_or(def_w).max(mult), mult);
    if allow_landscape_mode_a_w && img_w > img_h && max_band_w.is_none() {
        cap_w = cap_w.max(floor_mult(DEFAULT_LANDSCAPE_MODE_A_MAX_BAND_W, mult));
    }
    let cap_h = floor_mult(max_band_h.unwrap_or(def_h).max(mult), mult);
    (cap_w, cap_h)
}

#[allow(clippy::too_many_arguments)]
fn compute_band_target_dims(
    native_w: u32,
    band_h: u32,
    sp_px: f64,
    cap_w: u32,
    cap_h: u32,
    patch_mult: u32,
    min_effective_sp: f64,
    target_sp: f64,
) -> (u32, u32) {
    let safe_band_h = band_h.max(1) as f64;
    let safe_w = native_w.max(1) as f64;
    let sp = if sp_px.is_finite() && sp_px > 0.0 {
        sp_px
    } else {
        DEFAULT_TARGET_SP
    };
    let mult = patch_mult.max(1);
    let eff_cap_w = cap_w.max(mult);
    let eff_cap_h = cap_h.max(mult);

    let min_scale_y = min_effective_sp / sp;
    let max_iso_scale = (eff_cap_w as f64 / safe_w).min(eff_cap_h as f64 / safe_band_h);
    let preferred_scale = max_iso_scale.min(min_scale_y.max(target_sp / sp));

    let min_target_h = if (eff_cap_w as f64 / safe_w) >= min_scale_y {
        eff_cap_h.min(ceil_mult(safe_band_h * min_scale_y, mult))
    } else {
        mult
    };
    let max_iso_target_h = floor_mult(
        (safe_band_h * max_iso_scale).floor().max(mult as f64) as u32,
        mult,
    );
    let raw_target_h = round_mult(safe_band_h * preferred_scale, mult);
    let target_h = clamp_mult(
        max_iso_target_h.min(min_target_h.max(raw_target_h)),
        mult,
        eff_cap_h,
        mult,
    );

    let actual_scale = (target_h as f64 / safe_band_h)
        .min(eff_cap_w as f64 / safe_w)
        .min(eff_cap_h as f64 / safe_band_h);
    let target_w = clamp_mult(
        round_mult(safe_w * actual_scale, mult),
        mult,
        eff_cap_w,
        mult,
    );
    (target_w, target_h)
}

fn slice_range_overlapping(
    y0_bound: u32,
    y1_bound: u32,
    max_slice_h: u32,
    overlap_frac: f64,
) -> Vec<(u32, u32)> {
    if y1_bound <= y0_bound {
        return Vec::new();
    }
    let total_h = y1_bound - y0_bound;
    let slice_h = max_slice_h.max(16).min(total_h);
    if total_h <= slice_h {
        return vec![(y0_bound, y1_bound)];
    }
    let frac = if overlap_frac.is_finite() {
        overlap_frac.clamp(0.0, 0.45)
    } else {
        0.12
    };
    let overlap_px = ((slice_h as f64 * frac).round() as u32)
        .max(1)
        .min((slice_h / 2).max(1));
    let stride = (slice_h - overlap_px).max(1);

    let mut ranges: Vec<(u32, u32)> = Vec::new();
    let mut y0 = y0_bound;
    loop {
        let y1 = y0.saturating_add(slice_h);
        if y1 >= y1_bound {
            let mut final_y0 = y1_bound.saturating_sub(slice_h).max(y0_bound);
            if let Some(&(prev_y0, prev_y1)) = ranges.last() {
                if final_y0 <= prev_y0 {
                    let cand = prev_y1
                        .saturating_sub(overlap_px)
                        .min(y1_bound.saturating_sub(1));
                    final_y0 = cand.max(prev_y0 + 1);
                    if y1_bound - final_y0 > max_slice_h {
                        final_y0 = y1_bound.saturating_sub(max_slice_h).max(y0_bound);
                    }
                }
            }
            ranges.push((final_y0, y1_bound));
            break;
        }
        ranges.push((y0, y1));
        y0 = y0.saturating_add(stride);
    }
    ranges
}

fn median_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let mid = s.len() / 2;
    if s.len() % 2 == 1 {
        s[mid]
    } else {
        0.5 * (s[mid - 1] + s[mid])
    }
}

fn infer_sp_from_boxes(boxes: &[(f64, f64, f64)], explicit_sp: Option<f64>) -> f64 {
    if let Some(sp) = explicit_sp {
        if sp.is_finite() && sp > 0.0 {
            return sp.max(1.0);
        }
    }
    let heights: Vec<f64> = boxes
        .iter()
        .map(|&(top, bot, _)| bot - top)
        .filter(|&h| h > 4.0)
        .collect();
    if !heights.is_empty() {
        return (median_f64(&heights) / 4.0).max(1.0);
    }
    if boxes.len() >= 2 {
        let mut diffs = Vec::with_capacity(boxes.len() - 1);
        for i in 0..boxes.len() - 1 {
            let d = boxes[i + 1].2 - boxes[i].2;
            if d > 4.0 {
                diffs.push(d);
            }
        }
        if !diffs.is_empty() {
            return (median_f64(&diffs) / 10.0).max(1.0);
        }
    }
    DEFAULT_TARGET_SP
}

/// Partition sorted 5-line comb staff center coordinates into discrete systems `S_0 .. S_{R-1}`.
///
/// Mirrors `band_tiler.py:partition_systems_by_gutter` and `band_tiler.ts:partitionSystemsByGutter`.
pub fn partition_systems_by_gutter(
    img_h: u32,
    staff_centers_y: &[f64],
    sp_px: f64,
    opts: &GutterPartitionOptions,
) -> Vec<SystemRegion> {
    if img_h == 0 || staff_centers_y.is_empty() {
        return Vec::new();
    }
    let h_f = img_h as f64;
    let sp = if sp_px.is_finite() && sp_px >= 1.0 {
        sp_px
    } else {
        1.0
    };
    let max_band_h = opts.max_band_h.max(1);

    let mut centers: Vec<f64> = staff_centers_y
        .iter()
        .copied()
        .filter(|&y| y.is_finite() && y >= 0.0 && y < h_f)
        .collect();
    if centers.is_empty() {
        return Vec::new();
    }
    centers.sort_by(|a, b| a.total_cmp(b));
    let n = centers.len();

    let force_single_mode_a = opts
        .expected_n_systems
        .is_some_and(|exp| exp <= 1 && n >= 12);

    let mut pitches = Vec::with_capacity(n.saturating_sub(1));
    for i in 0..n - 1 {
        pitches.push(centers[i + 1] - centers[i]);
    }
    let median_intra_pitch = if !pitches.is_empty() {
        let mut sorted_p = pitches.clone();
        sorted_p.sort_by(|a, b| a.total_cmp(b));
        let half = sorted_p.len().div_ceil(2).max(1);
        median_f64(&sorted_p[..half])
    } else {
        (10.0 * sp).max(40.0)
    };

    let mut split_after: Vec<usize> = Vec::new();
    if !force_single_mode_a {
        for (i, &pitch) in pitches.iter().enumerate() {
            let ws_gap = pitch - 4.0 * sp;
            let ink = opts
                .left_barline_ink
                .as_ref()
                .and_then(|v| v.get(i).copied())
                .flatten();
            match ink {
                Some(false) => {
                    if pitch <= 1.25 * median_intra_pitch {
                        if ws_gap >= 10.0 * sp {
                            split_after.push(i);
                        }
                    } else if ws_gap > 2.5 * sp {
                        split_after.push(i);
                    }
                }
                Some(true) => {}
                None => {
                    if pitch > 1.35 * median_intra_pitch && ws_gap > 3.0 * sp {
                        split_after.push(i);
                    }
                }
            }
        }
    }

    let mut intervals: Vec<(usize, usize)> = Vec::with_capacity(split_after.len() + 1);
    let mut cur_start = 0usize;
    for idx in split_after {
        intervals.push((cur_start, idx + 1));
        cur_start = idx + 1;
    }
    intervals.push((cur_start, n));

    let default_pad = ((5.0 * sp).round()).max((0.5 * median_intra_pitch).round());
    let n_sys = intervals.len();
    let mut regions = Vec::with_capacity(n_sys);
    for r in 0..n_sys {
        let (sa, sb) = intervals[r];
        let mut y0 = if r == 0 {
            if centers[sa] <= 2.5 * default_pad {
                0
            } else {
                (centers[sa] - default_pad).floor().max(0.0) as u32
            }
        } else {
            let prev_bot = centers[intervals[r - 1].1 - 1];
            (0.5 * (prev_bot + centers[sa])).round().max(0.0) as u32
        };

        let mut y1 = if r == n_sys - 1 {
            if (h_f - centers[sb - 1]) <= 2.5 * default_pad {
                img_h
            } else {
                (centers[sb - 1] + default_pad).ceil().min(h_f) as u32
            }
        } else {
            let next_top = centers[intervals[r + 1].0];
            (0.5 * (centers[sb - 1] + next_top)).round().min(h_f) as u32
        };

        let min_y0 = (centers[sa] - 2.0 * sp).floor().max(0.0) as u32;
        let max_y1 = (centers[sb - 1] + 2.0 * sp).ceil().min(h_f) as u32;
        y0 = y0.min(min_y0);
        y1 = y1.max(max_y1).min(img_h);
        if y1 <= y0 {
            y1 = img_h.min((y0 + 1).max((centers[sb - 1] + default_pad).ceil().max(1.0) as u32));
        }
        let mode = if force_single_mode_a || ((y1 - y0) > max_band_h && (sb - sa) > 4) {
            BandMode::ModeA
        } else {
            BandMode::ModeB
        };
        regions.push(SystemRegion {
            sys_idx: r,
            staff_start: sa,
            staff_end: sb,
            y0,
            y1,
            mode,
        });
    }
    regions
}

/// Plan Mode-A overlapping vertical staff-group bands for a tall (`20+`-staff) system.
///
/// Guarantees:
/// - Respects `max_band_w`/`max_band_h` (`B4p`/`B4l` defaults) and `max_native_band_h`
///   so `effective_sp >= min_effective_sp` (`10.0 px` default) holds when width permits.
/// - Never cuts horizontally through a staff box `[y_top, y_bot]` and preserves
///   `overlap_staves` (`>= 1`) shared staves between consecutive bands.
/// - Avoids 1-2 staff tail strips via look-ahead and penultimate/last rebalancing.
pub fn plan_mode_a_bands(
    img_w: u32,
    img_h: u32,
    staff_boxes_y: &[(f64, f64)],
    opts: &ModeAOptions,
) -> Vec<BandPlan> {
    if img_w == 0 || img_h == 0 {
        return Vec::new();
    }
    let h_f = img_h as f64;
    let mult = opts.patch_mult.max(1);
    let min_eff_sp = if opts.min_effective_sp.is_finite() && opts.min_effective_sp > 0.0 {
        opts.min_effective_sp
    } else {
        DEFAULT_MIN_EFFECTIVE_SP
    };
    let target_sp = if opts.target_sp.is_finite() && opts.target_sp >= min_eff_sp {
        opts.target_sp
    } else {
        DEFAULT_TARGET_SP.max(min_eff_sp)
    };

    let mut boxes: Vec<(f64, f64, f64)> = staff_boxes_y
        .iter()
        .filter(|&&(a, b)| a.is_finite() && b.is_finite())
        .map(|&(a, b)| {
            let top = a.min(b).clamp(0.0, h_f);
            let bot = a.max(b).clamp(0.0, h_f);
            (top, bot, 0.5 * (top + bot))
        })
        .collect();
    boxes.sort_by(|x, y| x.0.total_cmp(&y.0).then_with(|| x.1.total_cmp(&y.1)));

    let sp = infer_sp_from_boxes(&boxes, opts.sp_px);
    let (cap_w, cap_h) =
        default_band_caps(img_w, img_h, opts.max_band_w, opts.max_band_h, mult, true);
    let max_native_band_h = opts
        .max_native_band_h
        .unwrap_or_else(|| ((cap_h as f64 * sp) / min_eff_sp).floor() as u32)
        .max(mult);

    let (bound_y0, bound_y1) = match opts.sys_y_bounds {
        Some((a, b)) => {
            let lo = a.min(b).min(img_h.saturating_sub(1));
            let hi = a.max(b).clamp(lo + 1, img_h);
            (lo, hi)
        }
        None => (0, img_h),
    };

    if boxes.len() < 2 {
        let slices =
            slice_range_overlapping(bound_y0, bound_y1, max_native_band_h, opts.overlap_frac);
        let n_b = slices.len();
        let n_st = boxes.len();
        return slices
            .into_iter()
            .enumerate()
            .map(|(band_idx, (y0, y1))| {
                let band_h = (y1 - y0).max(1);
                let (target_w, target_h) = compute_band_target_dims(
                    img_w, band_h, sp, cap_w, cap_h, mult, min_eff_sp, target_sp,
                );
                BandPlan {
                    band_idx,
                    y0,
                    y1,
                    target_w,
                    target_h,
                    mode: BandMode::ModeA,
                    sys_indices: vec![opts.sys_idx],
                    staff_start: 0,
                    staff_end: n_st,
                    is_last: band_idx + 1 == n_b,
                    y0_norm: y0 as f64 / h_f,
                    y1_norm: y1 as f64 / h_f,
                    effective_sp: sp * (target_h as f64 / band_h as f64),
                }
            })
            .collect();
    }

    let n_st = boxes.len();
    let max_st = opts.staves_per_band.max(2);
    let ov_st = opts.overlap_staves.max(1).min(max_st - 1);
    let pad_px = opts
        .pad_px
        .map(|p| p as f64)
        .unwrap_or_else(|| (4.5 * sp).round().max(24.0));

    let staff_top_y = |i: usize| -> u32 {
        let (top, _, cy) = boxes[i];
        let base = if top < cy {
            top - 2.0 * sp
        } else {
            cy - pad_px
        };
        let padded = (cy - pad_px).min(base);
        (padded.floor().max(bound_y0 as f64) as u32).min(bound_y1.saturating_sub(1))
    };
    let staff_bot_y = |i: usize| -> u32 {
        let (_, bot, cy) = boxes[i];
        let base = if bot > cy {
            bot + 2.0 * sp
        } else {
            cy + pad_px
        };
        let padded = (cy + pad_px).max(base);
        (padded.ceil().min(bound_y1 as f64) as u32).max(bound_y0 + 1)
    };

    // Map each staff index to its enclosing group end (if inside a declared staff group)
    let mut group_of: Vec<Option<(usize, usize)>> = vec![None; n_st];
    for &(gs, ge) in &opts.staff_groups {
        if gs < ge && ge <= n_st {
            for slot in &mut group_of[gs..ge] {
                *slot = Some((gs, ge));
            }
        }
    }

    let mut raw: Vec<(u32, u32, usize, usize)> = Vec::new();
    let mut st_a = 0usize;
    while st_a < n_st {
        let mut y0 = if st_a == 0 {
            bound_y0
        } else {
            staff_top_y(st_a)
        };
        if let Some(&(_, prev_y1, _, _)) = raw.last() {
            y0 = y0.min(prev_y1);
        }

        let max_end_idx = (n_st - 1).min(st_a + max_st - 1);
        let mut end_idx = st_a;
        for cand in st_a..=max_end_idx {
            let cand_y1 = if cand == n_st - 1 {
                bound_y1
            } else {
                staff_bot_y(cand)
            };
            if cand_y1.saturating_sub(y0) <= max_native_band_h {
                end_idx = cand;
            } else {
                break;
            }
        }

        let mut expanded_wide_gap = false;
        if end_idx == st_a && n_st >= 3 && st_a + 1 < n_st {
            end_idx = st_a + 1;
            expanded_wide_gap = true;
        }

        // Prefer ending at a staff-group boundary when it avoids splitting a braced pair
        // and still preserves forward progress (>= 2 staves if possible).
        if end_idx < n_st - 1 {
            if let Some((gs, ge)) = group_of[end_idx] {
                if end_idx + 1 < ge && gs > st_a + 1 {
                    let grp_end = gs - 1;
                    if grp_end > st_a {
                        end_idx = grp_end;
                    }
                }
            }
        }

        let mut y1;
        if end_idx == n_st - 1 {
            if bound_y1.saturating_sub(y0) <= max_native_band_h || (end_idx - st_a) <= 1 {
                y1 = bound_y1;
            } else {
                end_idx -= 1;
                if end_idx - st_a >= 3 {
                    let cand_ov = ov_st.min((end_idx - st_a).max(1));
                    let next_probe = (end_idx + 1).saturating_sub(cand_ov).max(st_a + 1);
                    if n_st - next_probe <= 2 {
                        end_idx -= 1;
                    }
                }
                y1 = staff_bot_y(end_idx);
            }
        } else {
            let eff_ov_probe = ov_st.min((end_idx - st_a).max(1));
            let next_st_probe = (end_idx + 1).saturating_sub(eff_ov_probe).max(st_a + 1);
            let rem_after = n_st - next_st_probe;
            if rem_after <= 2 && (end_idx - st_a + 1) >= 4 {
                let shift = (3 - rem_after).min((end_idx - st_a + 1) - 3);
                if shift > 0 {
                    end_idx -= shift;
                }
            }
            y1 = staff_bot_y(end_idx);
        }

        if !expanded_wide_gap && y1.saturating_sub(y0) > max_native_band_h && end_idx < n_st - 1 {
            y1 = bound_y1.min(y0.saturating_add(max_native_band_h));
            // Never slice through the staff box itself
            let min_safe_y1 = boxes[end_idx].1.ceil() as u32;
            y1 = y1.max(min_safe_y1).min(bound_y1);
        }
        if y1 <= y0 {
            y1 = bound_y1.min(y0.saturating_add(1));
        }

        raw.push((y0, y1, st_a, end_idx + 1));
        if end_idx >= n_st - 1 {
            break;
        }
        let eff_ov = ov_st.min((end_idx - st_a).max(1));
        st_a = (end_idx + 1).saturating_sub(eff_ov).max(st_a + 1);
    }

    // Rebalance tiny <= 2-staff tail strip when feasible
    if raw.len() >= 2 {
        let len = raw.len();
        let (prev_y0, _prev_y1, prev_sa, _prev_sb) = raw[len - 2];
        let (_last_y0, last_y1, last_sa, last_sb) = raw[len - 1];
        if last_sb - last_sa <= 2 {
            if last_y1.saturating_sub(prev_y0) <= max_native_band_h && (last_sb - prev_sa) <= max_st
            {
                raw[len - 2] = (prev_y0, last_y1, prev_sa, last_sb);
                raw.pop();
            } else if last_sb - prev_sa >= 4 {
                let new_last_sa = (prev_sa + 1).max(last_sb.saturating_sub(max_st.min(3)));
                let new_prev_sb = last_sb.min(new_last_sa + ov_st);
                if new_prev_sb - prev_sa >= 3 && new_prev_sb - prev_sa <= max_st {
                    let new_prev_y1 = staff_bot_y(new_prev_sb - 1);
                    let new_last_y0 = staff_top_y(new_last_sa).min(new_prev_y1);
                    if new_prev_y1.saturating_sub(prev_y0) <= max_native_band_h
                        && last_y1.saturating_sub(new_last_y0) <= max_native_band_h
                    {
                        raw[len - 2] = (prev_y0, new_prev_y1, prev_sa, new_prev_sb);
                        raw[len - 1] = (new_last_y0, last_y1, new_last_sa, last_sb);
                    }
                }
            }
        }
    }

    let n_b = raw.len();
    raw.into_iter()
        .enumerate()
        .map(|(band_idx, (y0, y1, sa, sb))| {
            let band_h = (y1 - y0).max(1);
            let (target_w, target_h) = compute_band_target_dims(
                img_w, band_h, sp, cap_w, cap_h, mult, min_eff_sp, target_sp,
            );
            BandPlan {
                band_idx,
                y0,
                y1,
                target_w,
                target_h,
                mode: BandMode::ModeA,
                sys_indices: vec![opts.sys_idx],
                staff_start: sa,
                staff_end: sb,
                is_last: band_idx + 1 == n_b,
                y0_norm: y0 as f64 / h_f,
                y1_norm: y1 as f64 / h_f,
                effective_sp: sp * (target_h as f64 / band_h as f64),
            }
        })
        .collect()
}

/// Plan Mode-B bands packing atomic staff systems into `B4p`/`B4l` tiles
/// without ever slicing through a staff system.
///
/// Mirrors `band_tiler.py:plan_two_mode_bands` Mode-B loop and `two_gear.ts:planTwoGearBands`.
pub fn plan_mode_b_bands(
    img_w: u32,
    img_h: u32,
    system_bands_y: &[(f64, f64)],
    opts: &ModeBOptions,
) -> Vec<BandPlan> {
    if img_w == 0 || img_h == 0 || system_bands_y.is_empty() {
        return Vec::new();
    }
    let h_f = img_h as f64;
    let mult = opts.patch_mult.max(1);
    let sp = if opts.sp_px.is_finite() && opts.sp_px > 0.0 {
        opts.sp_px.max(1.0)
    } else {
        DEFAULT_TARGET_SP
    };
    let min_eff_sp = if opts.min_effective_sp.is_finite() && opts.min_effective_sp > 0.0 {
        opts.min_effective_sp
    } else {
        DEFAULT_MIN_EFFECTIVE_SP
    };
    let target_sp = if opts.target_sp.is_finite() && opts.target_sp >= min_eff_sp {
        opts.target_sp
    } else {
        DEFAULT_TARGET_SP.max(min_eff_sp)
    };

    let (cap_w, cap_h) =
        default_band_caps(img_w, img_h, opts.max_band_w, opts.max_band_h, mult, false);
    let max_native_band_h = opts
        .max_native_band_h
        .unwrap_or_else(|| ((cap_h as f64 * sp) / min_eff_sp).floor() as u32)
        .max(mult);

    let mut sys_spans: Vec<(usize, u32, u32)> = system_bands_y
        .iter()
        .enumerate()
        .filter(|(_, &(a, b))| a.is_finite() && b.is_finite())
        .map(|(orig_idx, &(a, b))| {
            let y0 = (a.min(b).clamp(0.0, h_f).floor() as u32).min(img_h.saturating_sub(1));
            let y1 = (a.max(b).clamp(0.0, h_f).ceil() as u32).clamp(y0 + 1, img_h);
            (orig_idx, y0, y1)
        })
        .collect();
    if sys_spans.is_empty() {
        return Vec::new();
    }
    sys_spans.sort_by(|x, y| x.1.cmp(&y.1).then_with(|| x.2.cmp(&y.2)));

    let safety_pad = opts
        .safety_pad
        .unwrap_or_else(|| ((2.5 * sp).round() as u32).max(16));

    let mut raw: Vec<(u32, u32, Vec<usize>)> = Vec::new();
    let mut r_pos = 0usize;
    let n_sys = sys_spans.len();
    while r_pos < n_sys {
        let mut y0 = sys_spans[r_pos].1.saturating_sub(safety_pad);
        if let Some(&(_, prev_y1, _)) = raw.last() {
            y0 = y0.min(prev_y1);
        }
        let mut end_r = r_pos;
        for (cand, span) in sys_spans.iter().enumerate().take(n_sys).skip(r_pos) {
            let count = cand - r_pos + 1;
            if let Some(max_s) = opts.max_systems_per_band {
                if cand > r_pos && count > max_s.max(1) {
                    break;
                }
            }
            let cand_y1 = img_h.min(span.2.saturating_add(safety_pad));
            if cand == r_pos || cand_y1.saturating_sub(y0) <= max_native_band_h {
                end_r = cand;
            } else {
                break;
            }
        }
        let mut y1 = img_h.min(sys_spans[end_r].2.saturating_add(safety_pad));
        // Trim excess safety_pad if a single system + padding slightly overshot max_native_band_h
        if y1.saturating_sub(y0) > max_native_band_h && end_r == r_pos {
            let sys_y0 = sys_spans[r_pos].1;
            let sys_y1 = sys_spans[r_pos].2;
            if sys_y1.saturating_sub(sys_y0) <= max_native_band_h {
                let avail = max_native_band_h - (sys_y1 - sys_y0);
                let pad_each = (avail / 2).min(safety_pad);
                y0 = sys_y0.saturating_sub(pad_each);
                if let Some(&(_, prev_y1, _)) = raw.last() {
                    y0 = y0.min(prev_y1);
                }
                y1 = img_h.min(sys_y1.saturating_add(pad_each));
            }
        }

        let sys_indices: Vec<usize> = sys_spans[r_pos..=end_r]
            .iter()
            .map(|&(idx, _, _)| idx)
            .collect();
        raw.push((y0, y1, sys_indices));
        if end_r >= n_sys - 1 {
            break;
        }
        // Preserve >= 1 whole shared system overlap when band holds >= 2 systems
        let step_back = if opts.overlap_systems > 0 && end_r > r_pos {
            opts.overlap_systems.min(end_r - r_pos)
        } else {
            0
        };
        r_pos = (end_r + 1).saturating_sub(step_back).max(r_pos + 1);
    }

    let n_b = raw.len();
    raw.into_iter()
        .enumerate()
        .map(|(band_idx, (y0, y1, sys_indices))| {
            let band_h = (y1 - y0).max(1);
            let (target_w, target_h) = compute_band_target_dims(
                img_w, band_h, sp, cap_w, cap_h, mult, min_eff_sp, target_sp,
            );
            BandPlan {
                band_idx,
                y0,
                y1,
                target_w,
                target_h,
                mode: BandMode::ModeB,
                sys_indices,
                staff_start: 0,
                staff_end: 0,
                is_last: band_idx + 1 == n_b,
                y0_norm: y0 as f64 / h_f,
                y1_norm: y1 as f64 / h_f,
                effective_sp: sp * (target_h as f64 / band_h as f64),
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 3. O(1)-RAM Stem Tile Grid Planner (`web/src/v2_o1_ram.ts`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StemTileCoord {
    pub tx: u32,
    pub ty: u32,
    pub core_x0: u32,
    pub core_y0: u32,
    pub core_w: u32,
    pub core_h: u32,
    pub win_x0: i32,
    pub win_y0: i32,
    pub dst_fx0: u32,
    pub dst_fy0: u32,
    pub copy_fw: u32,
    pub copy_fh: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileGridPlan {
    pub target_width: u32,
    pub target_height: u32,
    pub tile_size: u32,
    pub overlap: u32,
    pub tile_buf_size: u32,
    pub stem_stride: u32,
    pub halo_f: u32,
    pub core_max_feat_w: u32,
    pub core_max_feat_h: u32,
    pub feat_w: u32,
    pub feat_h: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub tiles: Vec<StemTileCoord>,
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

/// Plan O(1)-RAM overlapping stem-tile coordinates matching `web/src/v2_o1_ram.ts:computeStemTilePlan`.
///
/// Uses `stem_stride = 8` when `tile_size` and `overlap` are both divisible by `8`
/// (standard `256` tile / `16` halo -> `288x288` tile buffer), or falls back cleanly
/// to the largest divisor `<= 8` when non-standard tile parameters are supplied.
pub fn plan_tile_grid(img_w: u32, img_h: u32, tile_size: u32, overlap: u32) -> TileGridPlan {
    let t_size = tile_size.max(1);
    let stride = if t_size.is_multiple_of(DEFAULT_STEM_STRIDE)
        && overlap.is_multiple_of(DEFAULT_STEM_STRIDE)
    {
        DEFAULT_STEM_STRIDE
    } else {
        let g = gcd_u32(t_size, overlap);
        if g.is_multiple_of(8) {
            8
        } else if g.is_multiple_of(4) {
            4
        } else if g.is_multiple_of(2) {
            2
        } else {
            1
        }
    };
    let tile_buf_size = t_size.saturating_add(overlap.saturating_mul(2));
    let halo_f = overlap / stride;
    let core_max_feat_w = t_size / stride;
    let core_max_feat_h = t_size / stride;

    if img_w == 0 || img_h == 0 {
        return TileGridPlan {
            target_width: img_w,
            target_height: img_h,
            tile_size: t_size,
            overlap,
            tile_buf_size,
            stem_stride: stride,
            halo_f,
            core_max_feat_w,
            core_max_feat_h,
            feat_w: 0,
            feat_h: 0,
            tiles_x: 0,
            tiles_y: 0,
            tiles: Vec::new(),
        };
    }

    let feat_w = img_w.div_ceil(stride);
    let feat_h = img_h.div_ceil(stride);
    let tiles_x = img_w.div_ceil(t_size).max(1);
    let tiles_y = img_h.div_ceil(t_size).max(1);

    let mut tiles = Vec::with_capacity((tiles_x as usize).saturating_mul(tiles_y as usize));
    for ty in 0..tiles_y {
        let core_y0 = ty * t_size;
        let core_h = t_size.min(img_h - core_y0);
        let dst_fy0 = core_y0 / stride;
        let copy_fh = core_max_feat_h.min(feat_h.saturating_sub(dst_fy0));
        let win_y0 = core_y0 as i32 - overlap as i32;
        for tx in 0..tiles_x {
            let core_x0 = tx * t_size;
            let core_w = t_size.min(img_w - core_x0);
            let dst_fx0 = core_x0 / stride;
            let copy_fw = core_max_feat_w.min(feat_w.saturating_sub(dst_fx0));
            let win_x0 = core_x0 as i32 - overlap as i32;
            tiles.push(StemTileCoord {
                tx,
                ty,
                core_x0,
                core_y0,
                core_w,
                core_h,
                win_x0,
                win_y0,
                dst_fx0,
                dst_fy0,
                copy_fw,
                copy_fh,
            });
        }
    }

    TileGridPlan {
        target_width: img_w,
        target_height: img_h,
        tile_size: t_size,
        overlap,
        tile_buf_size,
        stem_stride: stride,
        halo_f,
        core_max_feat_w,
        core_max_feat_h,
        feat_w,
        feat_h,
        tiles_x,
        tiles_y,
        tiles,
    }
}

// ---------------------------------------------------------------------------
// 4. Unified Page Geometry Orchestrator & JSON Entrypoint
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PageGeometryRequest {
    #[serde(alias = "width", alias = "native_w")]
    pub img_w: u32,
    #[serde(alias = "height", alias = "native_h")]
    pub img_h: u32,
    #[serde(alias = "staff_space_px")]
    pub sp_px: f64,
    #[serde(alias = "est_staves")]
    pub num_staves: Option<usize>,
    pub staff_boxes_y: Option<Vec<(f64, f64)>>,
    pub staff_centers_y: Option<Vec<f64>>,
    pub system_bands_y: Option<Vec<(f64, f64)>>,
    pub left_barline_ink: Option<Vec<Option<bool>>>,
    pub expected_n_systems: Option<usize>,
    pub max_dim: u32,
    pub patch_mult: u32,
    pub min_effective_sp: f64,
    pub target_sp: f64,
    pub max_gear1_staves: usize,
    pub confidence: f64,
    pub conf_threshold: f64,
    pub force_gear2: bool,
    pub max_band_w: Option<u32>,
    pub max_band_h: Option<u32>,
    pub staves_per_band: usize,
    pub overlap_staves: usize,
    pub overlap_frac: f64,
    pub include_tile_grid: bool,
    pub tile_size: u32,
    pub tile_overlap: u32,
}

impl Default for PageGeometryRequest {
    fn default() -> Self {
        Self {
            img_w: 0,
            img_h: 0,
            sp_px: DEFAULT_TARGET_SP,
            num_staves: None,
            staff_boxes_y: None,
            staff_centers_y: None,
            system_bands_y: None,
            left_barline_ink: None,
            expected_n_systems: None,
            max_dim: DEFAULT_MAX_GEAR1_DIM,
            patch_mult: DEFAULT_PATCH_MULT,
            min_effective_sp: DEFAULT_MIN_EFFECTIVE_SP,
            target_sp: DEFAULT_TARGET_SP,
            max_gear1_staves: DEFAULT_MAX_GEAR1_STAVES,
            confidence: 1.0,
            conf_threshold: DEFAULT_CONF_THRESHOLD,
            force_gear2: false,
            max_band_w: None,
            max_band_h: None,
            staves_per_band: 8,
            overlap_staves: 2,
            overlap_frac: 0.12,
            include_tile_grid: false,
            tile_size: DEFAULT_TILE_SIZE,
            tile_overlap: DEFAULT_TILE_HALO,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PageGeometryPlan {
    pub img_w: u32,
    pub img_h: u32,
    pub sp_px: f64,
    pub gear1_w: u32,
    pub gear1_h: u32,
    pub gear1_scale: f64,
    pub gear1_effective_sp: f64,
    pub needs_gear2: bool,
    pub trigger_reason: Gear2TriggerReason,
    pub systems: Vec<SystemRegion>,
    pub bands: Vec<BandPlan>,
    pub tile_grid: Option<TileGridPlan>,
}

/// Plan complete Gear-1 vs Gear-2 resolution, gutter-partitioned systems,
/// Mode-A / Mode-B bands, and optional O(1)-RAM stem-tile grid for a page.
pub fn plan_page_geometry(req: &PageGeometryRequest) -> PageGeometryPlan {
    let sp = if req.sp_px.is_finite() && req.sp_px > 0.0 {
        req.sp_px
    } else {
        0.0
    };
    let mult = req.patch_mult.max(1);

    let h_f = req.img_h as f64;
    let mut boxes_y: Vec<(f64, f64)> = if let Some(ref sb) = req.staff_boxes_y {
        sb.iter()
            .copied()
            .filter(|&(a, b)| {
                if !a.is_finite() || !b.is_finite() {
                    return false;
                }
                let cy = 0.5 * (a + b);
                cy >= 0.0 && cy < h_f
            })
            .collect()
    } else if let Some(ref sc) = req.staff_centers_y {
        sc.iter()
            .copied()
            .filter(|&y| y.is_finite() && y >= 0.0 && y < h_f)
            .map(|y| (y - 2.0 * sp, y + 2.0 * sp))
            .collect()
    } else {
        Vec::new()
    };
    boxes_y.sort_by(|&(a0, b0), &(a1, b1)| (0.5 * (a0 + b0)).total_cmp(&(0.5 * (a1 + b1))));
    let mut centers_y: Vec<f64> = if let Some(ref sc) = req.staff_centers_y {
        sc.iter()
            .copied()
            .filter(|&y| y.is_finite() && y >= 0.0 && y < h_f)
            .collect()
    } else {
        boxes_y.iter().map(|&(a, b)| 0.5 * (a + b)).collect()
    };
    centers_y.sort_by(|a, b| a.total_cmp(b));

    let inferred_staves = req.num_staves.unwrap_or(centers_y.len());

    let (_, default_b_cap_h) = default_band_caps(
        req.img_w,
        req.img_h,
        req.max_band_w,
        req.max_band_h,
        mult,
        false,
    );
    let min_eff_sp = if req.min_effective_sp.is_finite() && req.min_effective_sp > 0.0 {
        req.min_effective_sp
    } else {
        DEFAULT_MIN_EFFECTIVE_SP
    };
    let max_native_h = if sp > 0.0 {
        ((default_b_cap_h as f64 * sp) / min_eff_sp).floor() as u32
    } else {
        default_b_cap_h
    }
    .max(mult);

    let systems: Vec<SystemRegion> = if let Some(ref sys_b) = req.system_bands_y {
        sys_b
            .iter()
            .enumerate()
            .filter(|(_, &(a, b))| a.is_finite() && b.is_finite())
            .map(|(i, &(a, b))| {
                let y0 = (a.min(b).max(0.0).floor() as u32).min(req.img_h.saturating_sub(1));
                let y1 = (a.max(b).min(req.img_h as f64).ceil() as u32)
                    .clamp(y0.saturating_add(1), req.img_h.max(1));
                let sa = centers_y.partition_point(|&c| c < y0 as f64);
                let sb = centers_y.partition_point(|&c| c <= y1 as f64);
                let mode = if y1.saturating_sub(y0) > max_native_h && sb.saturating_sub(sa) > 4 {
                    BandMode::ModeA
                } else {
                    BandMode::ModeB
                };
                SystemRegion {
                    sys_idx: i,
                    staff_start: sa,
                    staff_end: sb,
                    y0,
                    y1,
                    mode,
                }
            })
            .collect()
    } else if !centers_y.is_empty() && req.img_h > 0 {
        partition_systems_by_gutter(
            req.img_h,
            &centers_y,
            sp.max(1.0),
            &GutterPartitionOptions {
                max_band_h: max_native_h,
                left_barline_ink: req.left_barline_ink.clone(),
                expected_n_systems: req.expected_n_systems,
            },
        )
    } else {
        Vec::new()
    };

    let max_sys_staves = systems
        .iter()
        .map(|s| s.staff_end.saturating_sub(s.staff_start))
        .max();

    let trigger = evaluate_gear2_trigger(
        req.img_w,
        req.img_h,
        sp,
        inferred_staves,
        &Gear2TriggerOptions {
            max_dim: req.max_dim,
            patch_mult: mult,
            min_effective_sp: min_eff_sp,
            max_gear1_staves: req.max_gear1_staves,
            max_sys_staves,
            confidence: req.confidence,
            conf_threshold: req.conf_threshold,
            g1_scale_threshold: 0.95,
            force_gear2: req.force_gear2,
        },
    );

    let bands = if req.img_w == 0 || req.img_h == 0 {
        Vec::new()
    } else if !trigger.needs_gear2 {
        vec![BandPlan {
            band_idx: 0,
            y0: 0,
            y1: req.img_h,
            target_w: trigger.gear1_w,
            target_h: trigger.gear1_h,
            mode: BandMode::Single,
            sys_indices: systems.iter().map(|s| s.sys_idx).collect(),
            staff_start: systems.first().map_or(0, |s| s.staff_start),
            staff_end: systems.last().map_or(0, |s| s.staff_end),
            is_last: true,
            y0_norm: 0.0,
            y1_norm: 1.0,
            effective_sp: trigger.effective_sp,
        }]
    } else if !systems.is_empty() {
        let mut out_bands: Vec<BandPlan> = Vec::new();
        let mut idx = 0usize;
        while idx < systems.len() {
            let s = &systems[idx];
            if s.mode == BandMode::ModeA
                || s.staff_end.saturating_sub(s.staff_start) >= req.max_gear1_staves
            {
                let sys_boxes: Vec<(f64, f64)> =
                    if s.staff_end > s.staff_start && s.staff_end <= boxes_y.len() {
                        boxes_y[s.staff_start..s.staff_end].to_vec()
                    } else {
                        Vec::new()
                    };
                let mut sub = plan_mode_a_bands(
                    req.img_w,
                    req.img_h,
                    &sys_boxes,
                    &ModeAOptions {
                        sp_px: Some(sp.max(1.0)),
                        max_band_w: req.max_band_w,
                        max_band_h: req.max_band_h,
                        patch_mult: mult,
                        staves_per_band: req.staves_per_band,
                        overlap_staves: req.overlap_staves,
                        min_effective_sp: min_eff_sp,
                        target_sp: req.target_sp,
                        overlap_frac: req.overlap_frac,
                        sys_idx: s.sys_idx,
                        sys_y_bounds: Some((s.y0, s.y1)),
                        ..ModeAOptions::default()
                    },
                );
                for b in &mut sub {
                    b.staff_start += s.staff_start;
                    b.staff_end += s.staff_start;
                }
                out_bands.extend(sub);
                idx += 1;
            } else {
                let mut run_end = idx;
                while run_end < systems.len()
                    && systems[run_end].mode != BandMode::ModeA
                    && systems[run_end]
                        .staff_end
                        .saturating_sub(systems[run_end].staff_start)
                        < req.max_gear1_staves
                {
                    run_end += 1;
                }
                let run_spans: Vec<(f64, f64)> = systems[idx..run_end]
                    .iter()
                    .map(|sys| (sys.y0 as f64, sys.y1 as f64))
                    .collect();
                let mut sub = plan_mode_b_bands(
                    req.img_w,
                    req.img_h,
                    &run_spans,
                    &ModeBOptions {
                        sp_px: sp.max(1.0),
                        max_band_w: req.max_band_w,
                        max_band_h: req.max_band_h,
                        patch_mult: mult,
                        min_effective_sp: min_eff_sp,
                        target_sp: req.target_sp,
                        ..ModeBOptions::default()
                    },
                );
                for b in &mut sub {
                    if let (Some(&first_local), Some(&last_local)) =
                        (b.sys_indices.first(), b.sys_indices.last())
                    {
                        b.staff_start = systems[idx + first_local].staff_start;
                        b.staff_end = systems[idx + last_local].staff_end;
                    }
                    for si in &mut b.sys_indices {
                        *si = systems[idx + *si].sys_idx;
                    }
                }
                out_bands.extend(sub);
                idx = run_end;
            }
        }
        let total = out_bands.len();
        for (i, b) in out_bands.iter_mut().enumerate() {
            b.band_idx = i;
            b.is_last = i + 1 == total;
        }
        out_bands
    } else if !boxes_y.is_empty() {
        plan_mode_a_bands(
            req.img_w,
            req.img_h,
            &boxes_y,
            &ModeAOptions {
                sp_px: Some(sp.max(1.0)),
                max_band_w: req.max_band_w,
                max_band_h: req.max_band_h,
                patch_mult: mult,
                staves_per_band: req.staves_per_band,
                overlap_staves: req.overlap_staves,
                min_effective_sp: min_eff_sp,
                target_sp: req.target_sp,
                overlap_frac: req.overlap_frac,
                ..ModeAOptions::default()
            },
        )
    } else {
        let (cap_w, cap_h) = default_band_caps(
            req.img_w,
            req.img_h,
            req.max_band_w,
            req.max_band_h,
            mult,
            false,
        );
        let slices = slice_range_overlapping(0, req.img_h, max_native_h, req.overlap_frac);
        let n_b = slices.len();
        let eff_sp = sp.max(1.0);
        slices
            .into_iter()
            .enumerate()
            .map(|(band_idx, (y0, y1))| {
                let band_h = (y1 - y0).max(1);
                let (target_w, target_h) = compute_band_target_dims(
                    req.img_w,
                    band_h,
                    eff_sp,
                    cap_w,
                    cap_h,
                    mult,
                    min_eff_sp,
                    req.target_sp,
                );
                BandPlan {
                    band_idx,
                    y0,
                    y1,
                    target_w,
                    target_h,
                    mode: BandMode::Uniform,
                    sys_indices: Vec::new(),
                    staff_start: 0,
                    staff_end: 0,
                    is_last: band_idx + 1 == n_b,
                    y0_norm: y0 as f64 / req.img_h as f64,
                    y1_norm: y1 as f64 / req.img_h as f64,
                    effective_sp: eff_sp * (target_h as f64 / band_h as f64),
                }
            })
            .collect()
    };

    let tile_grid = if req.include_tile_grid && req.img_w > 0 && req.img_h > 0 {
        let (gw, gh) = if trigger.needs_gear2 {
            (req.img_w, req.img_h)
        } else {
            (trigger.gear1_w.max(1), trigger.gear1_h.max(1))
        };
        Some(plan_tile_grid(gw, gh, req.tile_size, req.tile_overlap))
    } else {
        None
    };

    PageGeometryPlan {
        img_w: req.img_w,
        img_h: req.img_h,
        sp_px: sp,
        gear1_w: trigger.gear1_w,
        gear1_h: trigger.gear1_h,
        gear1_scale: trigger.scale,
        gear1_effective_sp: trigger.effective_sp,
        needs_gear2: trigger.needs_gear2,
        trigger_reason: trigger.reason,
        systems,
        bands,
        tile_grid,
    }
}

/// JSON entrypoint ready for C-ABI / WASM export in Wave 3.
#[cfg(any(feature = "wasm", feature = "ffi", feature = "cli", test))]
pub fn plan_page_geometry_json(input_json: &str) -> Result<String, String> {
    let req: PageGeometryRequest = serde_json::from_str(input_json)
        .map_err(|e| format!("invalid geometry request JSON: {e}"))?;
    let plan = plan_page_geometry(&req);
    serde_json::to_string(&plan).map_err(|e| format!("failed to serialize geometry plan: {e}"))
}

// ---------------------------------------------------------------------------
// 5. Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gear1_resize_preserves_aspect_and_patch_multiple() {
        let (w, h, scale) = compute_gear1_resize(2480, 3508, 1536, 16);
        assert_eq!(h, 1536);
        assert_eq!(w, 1088);
        assert_eq!(w % 16, 0);
        assert_eq!(h % 16, 0);
        assert!((scale - (1536.0 / 3508.0)).abs() < 1e-9);

        // Does not upscale small images
        let (sw, sh, s_small) = compute_gear1_resize(800, 1000, 1536, 16);
        assert!((s_small - 1.0).abs() < 1e-9);
        assert_eq!(sw % 16, 0);
        assert_eq!(sh % 16, 0);
        assert_eq!(sw, 800);
        assert!((992..=1008).contains(&sh));

        // Degenerate inputs
        assert_eq!(compute_gear1_resize(0, 1000, 1536, 16), (0, 0, 0.0));
        assert_eq!(compute_gear1_resize(1000, 0, 1536, 16), (0, 0, 0.0));
        assert_eq!(compute_gear1_resize(1000, 1000, 0, 16), (0, 0, 0.0));
    }

    #[test]
    fn compute_effective_sp_handles_valid_and_invalid_inputs() {
        assert!((compute_effective_sp(14.0, 0.5) - 7.0).abs() < 1e-9);
        assert_eq!(compute_effective_sp(0.0, 0.5), 0.0);
        assert_eq!(compute_effective_sp(-3.0, 0.5), 0.0);
        assert_eq!(compute_effective_sp(12.0, 0.0), 0.0);
        assert_eq!(compute_effective_sp(f64::NAN, 0.5), 0.0);
        assert_eq!(compute_effective_sp(12.0, f64::INFINITY), 0.0);
    }

    #[test]
    fn gear2_trigger_gates_on_effective_sp_under_10_and_high_staff_count() {
        let opts = Gear2TriggerOptions::default();

        // Standard 4-staff piano page: 1200x1600 @ sp=14.0 -> Gear-1 ok (14 * 0.96 = 13.44 >= 10)
        let d_small = evaluate_gear2_trigger(1200, 1600, 14.0, 4, &opts);
        assert!(!d_small.needs_gear2);
        assert_eq!(d_small.reason, Gear2TriggerReason::Gear1Ok);
        assert!(d_small.effective_sp >= 10.0);
        assert!(!should_trigger_gear2(1200, 1600, 14.0, 4, &opts));

        // Tall high-res page where Gear-1 crushes effective_sp < 10.0 (e.g., 2480x3508 @ sp=14.0 -> 6.13 < 10.0)
        let d_crush = evaluate_gear2_trigger(2480, 3508, 14.0, 8, &opts);
        assert!(d_crush.needs_gear2);
        assert_eq!(d_crush.reason, Gear2TriggerReason::LowEffectiveSp);
        assert!(d_crush.effective_sp < 10.0);
        assert!(should_trigger_gear2(2480, 3508, 14.0, 8, &opts));

        // 20+ staff orchestral page triggers even if sp_px would stay above 10.0
        let d_orch = evaluate_gear2_trigger(1200, 1500, 15.0, 24, &opts);
        assert!(d_orch.needs_gear2);
        assert_eq!(d_orch.reason, Gear2TriggerReason::HighStaffCount);

        // Low confidence (blank/noise negative control) never triggers Gear-2
        let low_conf = Gear2TriggerOptions {
            confidence: 0.10,
            ..Gear2TriggerOptions::default()
        };
        let d_nc = evaluate_gear2_trigger(2480, 3508, 14.0, 24, &low_conf);
        assert!(!d_nc.needs_gear2);
        assert_eq!(d_nc.reason, Gear2TriggerReason::LowConfidence);
    }

    #[test]
    fn mode_a_slices_24_staff_orchestral_page_with_overlap_and_effective_sp_ge_10() {
        // 24 staves on 2480x3508 page, sp = 14.0 px, pitch = 130 px
        let img_w = 2480;
        let img_h = 3508;
        let sp = 14.0;
        let staff_boxes: Vec<(f64, f64)> = (0..24)
            .map(|i| {
                let cy = 200.0 + (i as f64) * 130.0;
                (cy - 2.0 * sp, cy + 2.0 * sp)
            })
            .collect();

        let opts = ModeAOptions {
            sp_px: Some(sp),
            staves_per_band: 8,
            overlap_staves: 2,
            staff_groups: vec![(0, 4), (4, 8), (22, 24)],
            ..ModeAOptions::default()
        };
        let bands = plan_mode_a_bands(img_w, img_h, &staff_boxes, &opts);
        assert!(
            bands.len() >= 3,
            "expected >= 3 bands for 24 staves, got {}",
            bands.len()
        );
        assert_eq!(bands[0].y0, 0);
        assert_eq!(bands.last().unwrap().y1, img_h);
        assert_eq!(bands[0].staff_start, 0);
        assert_eq!(bands.last().unwrap().staff_end, 24);
        assert!(bands.last().unwrap().is_last);

        for (i, b) in bands.iter().enumerate() {
            assert_eq!(b.mode, BandMode::ModeA);
            assert_eq!(b.band_idx, i);
            assert_eq!(b.is_last, i + 1 == bands.len());
            assert!(b.target_w <= DEFAULT_B4P_WIDTH);
            assert!(b.target_h <= DEFAULT_B4P_HEIGHT);
            assert_eq!(b.target_w % 16, 0);
            assert_eq!(b.target_h % 16, 0);
            assert!(
                b.effective_sp >= 10.0,
                "band {i} effective_sp {} < 10.0",
                b.effective_sp
            );
            // Verify no staff box inside [staff_start, staff_end) is cut by [y0, y1]
            for (s, &(top, bot)) in staff_boxes
                .iter()
                .enumerate()
                .take(b.staff_end)
                .skip(b.staff_start)
            {
                assert!(
                    (b.y0 as f64) <= top && (b.y1 as f64) >= bot,
                    "band {i} sliced staff {s}: band=[{}, {}], staff=[{top}, {bot}]",
                    b.y0,
                    b.y1
                );
            }
            if i > 0 {
                let prev = &bands[i - 1];
                let shared_staves = prev.staff_end.saturating_sub(b.staff_start);
                assert!(
                    shared_staves >= 1,
                    "expected >= 1 overlap staff between band {} and {i}",
                    i - 1
                );
                assert!(
                    b.y0 <= prev.y1,
                    "vertical gap between band {} and {i}",
                    i - 1
                );
            }
        }
        // Tail band avoids 1-staff orphan strip
        assert!(bands.last().unwrap().staff_end - bands.last().unwrap().staff_start >= 3);
    }

    #[test]
    fn mode_a_handles_52_staff_landscape_conductor_score() {
        let img_w = 3508;
        let img_h = 2480;
        let sp = 9.5;
        let staff_boxes: Vec<(f64, f64)> = (0..52)
            .map(|i| {
                let cy = 100.0 + (i as f64) * 44.0;
                (cy - 2.0 * sp, cy + 2.0 * sp)
            })
            .collect();
        let bands = plan_mode_a_bands(
            img_w,
            img_h,
            &staff_boxes,
            &ModeAOptions {
                sp_px: Some(sp),
                staves_per_band: 8,
                overlap_staves: 2,
                ..ModeAOptions::default()
            },
        );
        assert!(bands.len() >= 6);
        assert_eq!(bands[0].staff_start, 0);
        assert_eq!(bands.last().unwrap().staff_end, 52);
        for b in &bands {
            assert_eq!(b.mode, BandMode::ModeA);
            assert!(b.target_w <= DEFAULT_LANDSCAPE_MODE_A_MAX_BAND_W);
            assert!(b.target_h <= DEFAULT_B4L_HEIGHT);
            assert!(
                b.effective_sp >= 10.0,
                "expected effective_sp >= 10.0, got {}",
                b.effective_sp
            );
        }
    }

    #[test]
    fn mode_b_packs_whole_systems_into_b4p_without_slicing_systems() {
        // 5 systems on a tall 2480x3508 portrait page @ sp=14.0
        let systems = vec![
            (80.0, 620.0),
            (680.0, 1220.0),
            (1280.0, 1820.0),
            (1880.0, 2420.0),
            (2480.0, 3020.0),
        ];
        let bands = plan_mode_b_bands(
            2480,
            3508,
            &systems,
            &ModeBOptions {
                sp_px: 14.0,
                ..ModeBOptions::default()
            },
        );
        assert!(bands.len() >= 3);
        let mut covered = vec![false; systems.len()];
        for (i, b) in bands.iter().enumerate() {
            assert_eq!(b.mode, BandMode::ModeB);
            assert!(b.target_w <= DEFAULT_B4P_WIDTH);
            assert!(b.target_h <= DEFAULT_B4P_HEIGHT);
            assert!(b.effective_sp >= 10.0);
            assert!(!b.sys_indices.is_empty());
            for &si in &b.sys_indices {
                covered[si] = true;
                let (sy0, sy1) = systems[si];
                assert!(
                    (b.y0 as f64) <= sy0 && (b.y1 as f64) >= sy1,
                    "band {i} sliced system {si}"
                );
            }
            if i > 0 && bands[i - 1].sys_indices.len() >= 2 {
                let prev_last = *bands[i - 1].sys_indices.last().unwrap();
                assert_eq!(
                    b.sys_indices[0], prev_last,
                    "expected >= 1 shared overlap system at seam {i}"
                );
            }
        }
        assert!(covered.into_iter().all(|v| v));
    }

    #[test]
    fn tile_grid_matches_o1ram_stem_tile_math() {
        let grid = plan_tile_grid(600, 500, 256, 16);
        assert_eq!(grid.tile_buf_size, 288);
        assert_eq!(grid.stem_stride, 8);
        assert_eq!(grid.halo_f, 2);
        assert_eq!(grid.core_max_feat_w, 32);
        assert_eq!(grid.core_max_feat_h, 32);
        assert_eq!(grid.feat_w, 75);
        assert_eq!(grid.feat_h, 63);
        assert_eq!(grid.tiles_x, 3);
        assert_eq!(grid.tiles_y, 2);
        assert_eq!(grid.tiles.len(), 6);

        // Tile (0, 0)
        assert_eq!(grid.tiles[0].core_x0, 0);
        assert_eq!(grid.tiles[0].core_y0, 0);
        assert_eq!(grid.tiles[0].core_w, 256);
        assert_eq!(grid.tiles[0].core_h, 256);
        assert_eq!(grid.tiles[0].win_x0, -16);
        assert_eq!(grid.tiles[0].win_y0, -16);
        assert_eq!(grid.tiles[0].dst_fx0, 0);
        assert_eq!(grid.tiles[0].dst_fy0, 0);
        assert_eq!(grid.tiles[0].copy_fw, 32);
        assert_eq!(grid.tiles[0].copy_fh, 32);

        // Bottom-right tile (2, 1): remainder core 88 x 244 -> features 11 x 31
        let last = grid.tiles.last().unwrap();
        assert_eq!(last.tx, 2);
        assert_eq!(last.ty, 1);
        assert_eq!(last.core_x0, 512);
        assert_eq!(last.core_y0, 256);
        assert_eq!(last.core_w, 88);
        assert_eq!(last.core_h, 244);
        assert_eq!(last.win_x0, 496);
        assert_eq!(last.win_y0, 240);
        assert_eq!(last.dst_fx0, 64);
        assert_eq!(last.dst_fy0, 32);
        assert_eq!(last.copy_fw, 11);
        assert_eq!(last.copy_fh, 31);

        // Exact core area coverage check
        let total_core_area: u64 = grid
            .tiles
            .iter()
            .map(|t| t.core_w as u64 * t.core_h as u64)
            .sum();
        assert_eq!(total_core_area, 600 * 500);

        // Zero-dimension edge case
        let empty = plan_tile_grid(0, 500, 256, 16);
        assert!(empty.tiles.is_empty());
    }

    #[test]
    fn edge_aspect_ratios_and_json_entrypoint_roundtrip() {
        // Ultra-wide panoramic banner (e.g. single-system strip 6000 x 320)
        let (rw, rh, scale) = compute_gear1_resize(6000, 320, 1536, 16);
        assert_eq!(rw, 1536);
        assert_eq!(rh % 16, 0);
        assert!(rh >= 80);
        assert!((scale - (1536.0 / 6000.0)).abs() < 1e-9);

        // Ultra-tall scroll (e.g. 400 x 8000)
        let (tw, th, tscale) = compute_gear1_resize(400, 8000, 1536, 16);
        assert_eq!(th, 1536);
        assert_eq!(tw % 16, 0);
        assert!(tw >= 64);
        assert!((tscale - (1536.0 / 8000.0)).abs() < 1e-9);

        // JSON entrypoint: 24-staff Gear-2 + tile grid
        let centers: Vec<f64> = (0..24).map(|i| 180.0 + i as f64 * 130.0).collect();
        let req = serde_json::json!({
            "img_w": 2480,
            "img_h": 3508,
            "sp_px": 14.0,
            "staff_centers_y": centers,
            "include_tile_grid": true
        });
        let out_json = plan_page_geometry_json(&req.to_string()).expect("valid json plan");
        let parsed: PageGeometryPlan = serde_json::from_str(&out_json).expect("parse plan");
        assert!(parsed.needs_gear2);
        assert_eq!(parsed.trigger_reason, Gear2TriggerReason::HighStaffCount);
        assert_eq!(parsed.systems.len(), 1);
        assert_eq!(parsed.systems[0].mode, BandMode::ModeA);
        assert!(parsed.bands.len() >= 3);
        assert!(parsed.bands.iter().all(|b| b.effective_sp >= 10.0));
        let tg = parsed.tile_grid.expect("tile grid requested");
        assert_eq!(tg.target_width, 2480);
        assert_eq!(tg.target_height, 3508);

        // Invalid JSON returns Err
        assert!(plan_page_geometry_json("{bad json").is_err());
    }

    #[test]
    fn plan_page_geometry_sorts_unsorted_staff_boxes_y_before_mode_a_slicing() {
        // 24 staves supplied in reversed (bottom-to-top) order -> must still slice top-to-bottom.
        let mut boxes: Vec<(f64, f64)> = (0..24)
            .map(|i| {
                let c = 180.0 + i as f64 * 130.0;
                (c - 28.0, c + 28.0)
            })
            .collect();
        boxes.reverse();
        let req = PageGeometryRequest {
            img_w: 2480,
            img_h: 3508,
            sp_px: 14.0,
            staff_boxes_y: Some(boxes),
            ..Default::default()
        };
        let plan = plan_page_geometry(&req);
        assert!(plan.needs_gear2);
        assert_eq!(plan.systems.len(), 1);
        assert_eq!(plan.systems[0].mode, BandMode::ModeA);
        assert!(plan.bands.len() >= 3);
        for w in plan.bands.windows(2) {
            assert!(
                w[0].y0 <= w[1].y0 && w[0].y1 <= w[1].y1,
                "Mode-A bands out of order: {:?} vs {:?}",
                w[0],
                w[1]
            );
        }
    }

    #[test]
    fn plan_page_geometry_filters_out_of_bounds_boxes_and_centers_consistently() {
        let mut boxes: Vec<(f64, f64)> = vec![(-40.0, -10.0)];
        for i in 0..24 {
            let c = 180.0 + i as f64 * 130.0;
            boxes.push((c - 28.0, c + 28.0));
        }
        boxes.push((3520.0, 3560.0));
        let req = PageGeometryRequest {
            img_w: 2480,
            img_h: 3508,
            sp_px: 14.0,
            staff_boxes_y: Some(boxes),
            ..Default::default()
        };
        let plan = plan_page_geometry(&req);
        assert_eq!(plan.systems.len(), 1);
        assert_eq!(plan.systems[0].staff_start, 0);
        assert_eq!(plan.systems[0].staff_end, 24);
        assert!(plan.bands.iter().all(|b| b.y0 < b.y1 && b.y1 <= 3508));
        assert!(plan.bands.iter().all(|b| b.staff_end <= 24));
    }
}
