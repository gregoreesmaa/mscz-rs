//! Unified `ProseLayoutHead` heatmap box decoder, NMS, and JSON bridge.
//!
//! Pure std Rust + `serde` (`serde_json` gated on
//! `#[cfg(any(feature = "wasm", feature = "ffi", feature = "cli", test))]`)
//! with exact parity against `tmp-train/mvd/prose_layout_head.py` and
//! `web/src/ocr_regions.ts`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Canonical 12-class `ProseLayoutHead` ontology (`ProseV6`; indices `0..11`
/// match the original 11-class ontology and index `11` is `"chord_symbol"`).
pub const PROSE_CLASS_NAMES: [&str; 12] = [
    "title",
    "subtitle",
    "composer",
    "lyricist_arranger",
    "part_label",
    "section_header",
    "tempo_prose",
    "verbal_directive_comment",
    "copyright_footer",
    "lyric_block",
    "page_number",
    "chord_symbol",
];

/// Supported orientation angle classes in degrees `{0, 90, 270}`.
pub const ORIENTATION_CLASSES: [i32; 3] = [0, 90, 270];

/// Return `true` when `cls` is a boilerplate class (`"page_number"`).
#[inline]
pub fn is_boilerplate_class(cls: &str) -> bool {
    cls == "page_number"
}

/// Resolve a class index into its canonical `ProseLayoutHead` name or `"class_<id>"`.
#[inline]
pub fn prose_class_name(cls_id: usize) -> String {
    match PROSE_CLASS_NAMES.get(cls_id) {
        Some(&name) => name.to_string(),
        None => format!("class_{cls_id}"),
    }
}

/// Memory layout of `box_regs` (or optional `orient_logits`) spatial channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BoxRegLayout {
    /// `[H, W, C]` (PyTorch `ProseLayoutHead.boxes_norm` default).
    #[default]
    Nhwc,
    /// `[C, H, W]` (ONNX planar channel-first layout).
    Nchw,
}

/// Coordinate space used when decoding `CenterNetSizeOffset` or `FcosLtrb` boxes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SizeSpace {
    /// Sizes/offsets expressed in grid cells (multiplied by `stride`).
    #[default]
    Grid,
    /// Sizes expressed in pixels.
    Px,
    /// Sizes already normalized to `[0.0, 1.0]` page coordinates.
    Norm,
}

/// Parameterization of the `box_regs` tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoxDecodeMode {
    /// Already content-normalized `[x0, y0, x1, y1]` (default ONNX `prose_boxes_norm`).
    #[default]
    BoxesNorm,
    /// Log-space anchor-free `(dl, dt, dr, db)` decoded via `exp(clamp(z, -4.0, 4.5)) * stride`
    /// around cell center `(cx + 0.5, cy + 0.5) * stride` (matches `ProseLayoutHead._compute_outputs`).
    FcosLtrbExp,
    /// Direct `(dl, dt, dr, db)` distances from cell center `(cx + 0.5, cy + 0.5)` in `size_space`.
    FcosLtrb,
    /// CenterNet `[w, h, dx, dy]` (or 2-channel `[w, h]` with zero offset) in `size_space`.
    CenterNetSizeOffset,
}

/// A single decoded prose/OCR layout region in content-normalized `[0, 1]^4` coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProseRegion {
    /// Zero-based class index.
    pub cls_id: usize,
    /// Canonical class name (`PROSE_CLASS_NAMES[cls_id]` or `"class_<id>"`).
    pub cls: String,
    /// Sigmoid confidence score in `[0.0, 1.0]`.
    pub score: f32,
    /// Content-normalized bounding box `[x0, y0, x1, y1]` clamped to `[0.0, 1.0]`.
    pub bbox_norm: [f32; 4],
    /// Decoded orientation angle in degrees (`0`, `90`, or `270`).
    #[serde(default)]
    pub orientation_deg: i32,
    /// True for boilerplate classes (`"page_number"`).
    #[serde(default)]
    pub is_boilerplate: bool,
    /// Optional Layer-3 `<text_span>` index when anchored to decoded notation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub span_idx: Option<usize>,
}

/// Options controlling `decode_prose_heatmap_boxes` and `decode_prose_regions_json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DecodeProseOptions {
    /// Scalar sigmoid confidence threshold (default `0.35`).
    #[serde(alias = "scoreThresh")]
    pub score_thresh: f32,
    /// Per-class IoU threshold for greedy NMS; `<= 0.0` disables per-class NMS (default `0.45`).
    #[serde(alias = "nmsIou")]
    pub nms_iou: f32,
    /// Maximum detections returned after filtering and NMS (default `64`).
    #[serde(alias = "topk", alias = "maxDetections")]
    pub max_detections: usize,
    /// Optional per-class threshold override (`len == num_classes`).
    #[serde(alias = "perClassThresh", skip_serializing_if = "Option::is_none")]
    pub per_class_thresh: Option<Vec<f32>>,
    /// Minimum normalized box area `(x1 - x0) * (y1 - y0)` required to keep a box (default `0.0`).
    #[serde(alias = "minBoxArea")]
    pub min_box_area: f32,
    /// Optional cross-class (class-agnostic) NMS IoU threshold; `None` or `<= 0.0` disables it.
    #[serde(alias = "classAgnosticNmsIou", skip_serializing_if = "Option::is_none")]
    pub class_agnostic_nms_iou: Option<f32>,
    /// Whether to apply 3x3 max-pool peak filtering on sigmoid probabilities (default `true`).
    #[serde(alias = "use3x3PeakPool")]
    pub use_3x3_peak_pool: bool,
    /// Spatial memory layout of `box_regs` (default `BoxRegLayout::Nhwc`).
    #[serde(alias = "boxLayout")]
    pub box_layout: BoxRegLayout,
    /// Spatial memory layout of optional `orient_logits` (default `BoxRegLayout::Nhwc`).
    #[serde(alias = "orientLayout")]
    pub orient_layout: BoxRegLayout,
    /// Regression parameterization of `box_regs` (default `BoxDecodeMode::BoxesNorm`).
    #[serde(alias = "boxDecodeMode")]
    pub box_decode_mode: BoxDecodeMode,
    /// Feature-map stride in input pixels (default `8.0`).
    pub stride: f32,
    /// Exact content `[height_px, width_px]` used to normalize pixel/grid boxes;
    /// defaults to `[grid_h * stride, grid_w * stride]`.
    #[serde(alias = "contentHwPx", skip_serializing_if = "Option::is_none")]
    pub content_hw_px: Option<[f32; 2]>,
    /// Coordinate space for `CenterNetSizeOffset` / `FcosLtrb` decoding (default `SizeSpace::Grid`).
    #[serde(alias = "sizeSpace")]
    pub size_space: SizeSpace,
}

impl Default for DecodeProseOptions {
    fn default() -> Self {
        Self {
            score_thresh: 0.35,
            nms_iou: 0.45,
            max_detections: 64,
            per_class_thresh: None,
            min_box_area: 0.0,
            class_agnostic_nms_iou: None,
            use_3x3_peak_pool: true,
            box_layout: BoxRegLayout::Nhwc,
            orient_layout: BoxRegLayout::Nhwc,
            box_decode_mode: BoxDecodeMode::BoxesNorm,
            stride: 8.0,
            content_hw_px: None,
            size_space: SizeSpace::Grid,
        }
    }
}

#[inline]
fn clamp01(v: f32) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    v.clamp(0.0, 1.0)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if !x.is_finite() {
        return if x.is_sign_positive() && !x.is_nan() {
            1.0
        } else {
            0.0
        };
    }
    if x <= -80.0 {
        0.0
    } else if x >= 80.0 {
        1.0
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

/// Compute Intersection-over-Union of two `[x0, y0, x1, y1]` boxes.
#[inline]
pub fn box_iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union > 1e-12 {
        inter / union
    } else {
        0.0
    }
}

#[inline]
fn read_spatial_channel(
    data: &[f32],
    layout: BoxRegLayout,
    ch: usize,
    (cy, cx): (usize, usize),
    (grid_h, grid_w): (usize, usize),
    expected_c: usize,
) -> f32 {
    let hw = grid_h * grid_w;
    let idx = match layout {
        BoxRegLayout::Nhwc => (cy * grid_w + cx) * expected_c + ch,
        BoxRegLayout::Nchw => ch * hw + cy * grid_w + cx,
    };
    data.get(idx).copied().unwrap_or(0.0)
}

fn decode_cell_bbox(
    box_regs: &[f32],
    cy: usize,
    cx: usize,
    grid_h: usize,
    grid_w: usize,
    opts: &DecodeProseOptions,
) -> [f32; 4] {
    let hw = grid_h * grid_w;
    let stride = if opts.stride.is_finite() && opts.stride > 0.0 {
        opts.stride
    } else {
        8.0
    };
    let h_content_px = opts
        .content_hw_px
        .map(|v| v[0])
        .filter(|v| v.is_finite() && *v >= 1.0)
        .unwrap_or((grid_h as f32 * stride).max(1.0));
    let w_content_px = opts
        .content_hw_px
        .map(|v| v[1])
        .filter(|v| v.is_finite() && *v >= 1.0)
        .unwrap_or((grid_w as f32 * stride).max(1.0));

    if box_regs.is_empty() {
        return [
            clamp01((cx as f32 * stride) / w_content_px),
            clamp01((cy as f32 * stride) / h_content_px),
            clamp01(((cx + 1) as f32 * stride) / w_content_px),
            clamp01(((cy + 1) as f32 * stride) / h_content_px),
        ];
    }

    // 2-channel [w, h] CenterNet size tensor (zero offset).
    if box_regs.len() >= 2 * hw && box_regs.len() < 4 * hw {
        let bw = read_spatial_channel(box_regs, opts.box_layout, 0, (cy, cx), (grid_h, grid_w), 2)
            .max(0.0);
        let bh = read_spatial_channel(box_regs, opts.box_layout, 1, (cy, cx), (grid_h, grid_w), 2)
            .max(0.0);
        let cx_px = (cx as f32 + 0.5) * stride;
        let cy_px = (cy as f32 + 0.5) * stride;
        return match opts.size_space {
            SizeSpace::Norm => {
                let cx_n = cx_px / w_content_px;
                let cy_n = cy_px / h_content_px;
                [
                    clamp01(cx_n - bw * 0.5),
                    clamp01(cy_n - bh * 0.5),
                    clamp01(cx_n + bw * 0.5),
                    clamp01(cy_n + bh * 0.5),
                ]
            }
            SizeSpace::Px => [
                clamp01((cx_px - bw * 0.5) / w_content_px),
                clamp01((cy_px - bh * 0.5) / h_content_px),
                clamp01((cx_px + bw * 0.5) / w_content_px),
                clamp01((cy_px + bh * 0.5) / h_content_px),
            ],
            SizeSpace::Grid => {
                let bw_px = bw * stride;
                let bh_px = bh * stride;
                [
                    clamp01((cx_px - bw_px * 0.5) / w_content_px),
                    clamp01((cy_px - bh_px * 0.5) / h_content_px),
                    clamp01((cx_px + bw_px * 0.5) / w_content_px),
                    clamp01((cy_px + bh_px * 0.5) / h_content_px),
                ]
            }
        };
    }

    if box_regs.len() < 4 * hw {
        return [
            clamp01((cx as f32 * stride) / w_content_px),
            clamp01((cy as f32 * stride) / h_content_px),
            clamp01(((cx + 1) as f32 * stride) / w_content_px),
            clamp01(((cy + 1) as f32 * stride) / h_content_px),
        ];
    }

    let c0 = read_spatial_channel(box_regs, opts.box_layout, 0, (cy, cx), (grid_h, grid_w), 4);
    let c1 = read_spatial_channel(box_regs, opts.box_layout, 1, (cy, cx), (grid_h, grid_w), 4);
    let c2 = read_spatial_channel(box_regs, opts.box_layout, 2, (cy, cx), (grid_h, grid_w), 4);
    let c3 = read_spatial_channel(box_regs, opts.box_layout, 3, (cy, cx), (grid_h, grid_w), 4);

    match opts.box_decode_mode {
        BoxDecodeMode::BoxesNorm => [clamp01(c0), clamp01(c1), clamp01(c2), clamp01(c3)],
        BoxDecodeMode::FcosLtrbExp => {
            let dl = c0.clamp(-4.0, 4.5).exp() * stride;
            let dt = c1.clamp(-4.0, 4.5).exp() * stride;
            let dr = c2.clamp(-4.0, 4.5).exp() * stride;
            let db = c3.clamp(-4.0, 4.5).exp() * stride;
            let cx_px = (cx as f32 + 0.5) * stride;
            let cy_px = (cy as f32 + 0.5) * stride;
            [
                clamp01((cx_px - dl) / w_content_px),
                clamp01((cy_px - dt) / h_content_px),
                clamp01((cx_px + dr) / w_content_px),
                clamp01((cy_px + db) / h_content_px),
            ]
        }
        BoxDecodeMode::FcosLtrb => {
            let dl = c0.max(0.0);
            let dt = c1.max(0.0);
            let dr = c2.max(0.0);
            let db = c3.max(0.0);
            let cx_px = (cx as f32 + 0.5) * stride;
            let cy_px = (cy as f32 + 0.5) * stride;
            match opts.size_space {
                SizeSpace::Norm => {
                    let cx_n = cx_px / w_content_px;
                    let cy_n = cy_px / h_content_px;
                    [
                        clamp01(cx_n - dl),
                        clamp01(cy_n - dt),
                        clamp01(cx_n + dr),
                        clamp01(cy_n + db),
                    ]
                }
                SizeSpace::Px => [
                    clamp01((cx_px - dl) / w_content_px),
                    clamp01((cy_px - dt) / h_content_px),
                    clamp01((cx_px + dr) / w_content_px),
                    clamp01((cy_px + db) / h_content_px),
                ],
                SizeSpace::Grid => [
                    clamp01((cx_px - dl * stride) / w_content_px),
                    clamp01((cy_px - dt * stride) / h_content_px),
                    clamp01((cx_px + dr * stride) / w_content_px),
                    clamp01((cy_px + db * stride) / h_content_px),
                ],
            }
        }
        BoxDecodeMode::CenterNetSizeOffset => {
            let bw = c0.max(0.0);
            let bh = c1.max(0.0);
            let dx = c2;
            let dy = c3;
            let cx_px = (cx as f32 + 0.5 + dx) * stride;
            let cy_px = (cy as f32 + 0.5 + dy) * stride;
            match opts.size_space {
                SizeSpace::Norm => {
                    let cx_n = cx_px / w_content_px;
                    let cy_n = cy_px / h_content_px;
                    [
                        clamp01(cx_n - bw * 0.5),
                        clamp01(cy_n - bh * 0.5),
                        clamp01(cx_n + bw * 0.5),
                        clamp01(cy_n + bh * 0.5),
                    ]
                }
                SizeSpace::Px => [
                    clamp01((cx_px - bw * 0.5) / w_content_px),
                    clamp01((cy_px - bh * 0.5) / h_content_px),
                    clamp01((cx_px + bw * 0.5) / w_content_px),
                    clamp01((cy_px + bh * 0.5) / h_content_px),
                ],
                SizeSpace::Grid => {
                    let bw_px = bw * stride;
                    let bh_px = bh * stride;
                    [
                        clamp01((cx_px - bw_px * 0.5) / w_content_px),
                        clamp01((cy_px - bh_px * 0.5) / h_content_px),
                        clamp01((cx_px + bw_px * 0.5) / w_content_px),
                        clamp01((cy_px + bh_px * 0.5) / h_content_px),
                    ]
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PeakCandidate {
    score: f32,
    cls_id: usize,
    cy: usize,
    cx: usize,
    flat_idx: usize,
}

/// Decode `ProseLayoutHead` class logits and bounding-box regression outputs into
/// sorted, NMS-filtered [`ProseRegion`] detections.
///
/// `cls_logits` has planar CHW layout `[num_classes, grid_h, grid_w]`.
/// `box_regs` supports `[grid_h, grid_w, 4]` (`BoxRegLayout::Nhwc`, default) or
/// `[4, grid_h, grid_w]` (`BoxRegLayout::Nchw`), 2-channel `[w, h]` CenterNet size
/// tensors, or an empty slice `&[]` (grid-cell fallback).
pub fn decode_prose_heatmap_boxes(
    cls_logits: &[f32],
    box_regs: &[f32],
    num_classes: usize,
    grid_h: usize,
    grid_w: usize,
    opts: &DecodeProseOptions,
) -> Vec<ProseRegion> {
    decode_prose_heatmap_boxes_with_orient(
        cls_logits,
        box_regs,
        None,
        num_classes,
        grid_h,
        grid_w,
        opts,
    )
}

/// Variant of [`decode_prose_heatmap_boxes`] that also decodes optional
/// `orient_logits` (`[grid_h, grid_w, 3]` or `[3, grid_h, grid_w]` over `{0, 90, 270}`).
pub fn decode_prose_heatmap_boxes_with_orient(
    cls_logits: &[f32],
    box_regs: &[f32],
    orient_logits: Option<&[f32]>,
    num_classes: usize,
    grid_h: usize,
    grid_w: usize,
    opts: &DecodeProseOptions,
) -> Vec<ProseRegion> {
    if num_classes == 0 || grid_h == 0 || grid_w == 0 || opts.max_detections == 0 {
        return Vec::new();
    }
    let Some(hw) = grid_h.checked_mul(grid_w) else {
        return Vec::new();
    };
    let Some(total_cells) = num_classes.checked_mul(hw) else {
        return Vec::new();
    };
    if cls_logits.len() < total_cells {
        return Vec::new();
    }

    let mut probs = Vec::with_capacity(total_cells);
    for &logit in &cls_logits[..total_cells] {
        probs.push(sigmoid(logit));
    }

    let mut peaks: Vec<PeakCandidate> = Vec::new();
    for c in 0..num_classes {
        let c_off = c * hw;
        let cls_thresh = opts
            .per_class_thresh
            .as_ref()
            .and_then(|v| v.get(c).copied())
            .unwrap_or(opts.score_thresh);
        for y in 0..grid_h {
            let y_min = y.saturating_sub(1);
            let y_max = (y + 1).min(grid_h - 1);
            let row_off = c_off + y * grid_w;
            for x in 0..grid_w {
                let p = probs[row_off + x];
                if p < cls_thresh {
                    continue;
                }
                if opts.use_3x3_peak_pool {
                    let x_min = x.saturating_sub(1);
                    let x_max = (x + 1).min(grid_w - 1);
                    let mut is_peak = true;
                    'nbr: for ny in y_min..=y_max {
                        let n_row = c_off + ny * grid_w;
                        for nx in x_min..=x_max {
                            if probs[n_row + nx] > p {
                                is_peak = false;
                                break 'nbr;
                            }
                        }
                    }
                    if !is_peak {
                        continue;
                    }
                }
                peaks.push(PeakCandidate {
                    score: p,
                    cls_id: c,
                    cy: y,
                    cx: x,
                    flat_idx: row_off + x,
                });
            }
        }
    }

    if peaks.is_empty() {
        return Vec::new();
    }

    // Deterministic descending score sort with ascending flat_idx tie-break.
    peaks.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.flat_idx.cmp(&b.flat_idx))
    });

    let orient_slice = orient_logits.filter(|s| s.len() >= hw * ORIENTATION_CLASSES.len());
    let mut dets: Vec<ProseRegion> = Vec::with_capacity(opts.max_detections.min(peaks.len()));
    let mut kept_by_cls: BTreeMap<usize, Vec<[f32; 4]>> = BTreeMap::new();
    let mut kept_all: Vec<[f32; 4]> = Vec::new();

    for pk in peaks {
        if dets.len() >= opts.max_detections {
            break;
        }
        let bbox = decode_cell_bbox(box_regs, pk.cy, pk.cx, grid_h, grid_w, opts);
        let bw = bbox[2] - bbox[0];
        let bh = bbox[3] - bbox[1];
        if bbox[2] <= bbox[0] + 1e-6 || bbox[3] <= bbox[1] + 1e-6 {
            continue;
        }
        if opts.min_box_area > 0.0 && (bw * bh) < opts.min_box_area {
            continue;
        }

        if opts.nms_iou > 0.0 {
            if let Some(kept) = kept_by_cls.get(&pk.cls_id) {
                if kept.iter().any(|&kb| box_iou(bbox, kb) >= opts.nms_iou) {
                    continue;
                }
            }
        }
        if let Some(agn_iou) = opts.class_agnostic_nms_iou.filter(|&v| v > 0.0) {
            if kept_all.iter().any(|&kb| box_iou(bbox, kb) >= agn_iou) {
                continue;
            }
        }

        let orientation_deg = if let Some(orients) = orient_slice {
            let mut best_k = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for k in 0..ORIENTATION_CLASSES.len() {
                let v = read_spatial_channel(
                    orients,
                    opts.orient_layout,
                    k,
                    (pk.cy, pk.cx),
                    (grid_h, grid_w),
                    ORIENTATION_CLASSES.len(),
                );
                if v.is_finite() && v > best_v {
                    best_v = v;
                    best_k = k;
                }
            }
            ORIENTATION_CLASSES[best_k]
        } else {
            0
        };

        if opts.nms_iou > 0.0 {
            kept_by_cls.entry(pk.cls_id).or_default().push(bbox);
        }
        if opts.class_agnostic_nms_iou.is_some_and(|v| v > 0.0) {
            kept_all.push(bbox);
        }

        let cls = prose_class_name(pk.cls_id);
        let is_boilerplate = is_boilerplate_class(&cls);
        dets.push(ProseRegion {
            cls_id: pk.cls_id,
            cls,
            score: pk.score,
            bbox_norm: bbox,
            orientation_deg,
            is_boilerplate,
            span_idx: None,
        });
    }

    dets
}

/// JSON entrypoint ready for C-ABI / WASM export: parses `opts_json` (empty/`"{}"`
/// uses [`DecodeProseOptions::default`]), validates per-class threshold lengths,
/// decodes heatmap boxes, and returns serialized `Vec<ProseRegion>` JSON.
#[cfg(any(feature = "wasm", feature = "ffi", feature = "cli", test))]
pub fn decode_prose_regions_json(
    cls_logits: &[f32],
    box_regs: &[f32],
    num_classes: usize,
    grid_h: usize,
    grid_w: usize,
    opts_json: &str,
) -> Result<String, String> {
    let trimmed = opts_json.trim();
    let opts: DecodeProseOptions = if trimmed.is_empty() {
        DecodeProseOptions::default()
    } else {
        serde_json::from_str(trimmed)
            .map_err(|e| format!("invalid DecodeProseOptions JSON: {e}"))?
    };

    if let Some(ref pct) = opts.per_class_thresh {
        if pct.len() != num_classes {
            return Err(format!(
                "Expected per_class_thresh of length {num_classes}, got {}",
                pct.len()
            ));
        }
    }

    let regions =
        decode_prose_heatmap_boxes(cls_logits, box_regs, num_classes, grid_h, grid_w, &opts);
    serde_json::to_string(&regions)
        .map_err(|e| format!("failed to serialize ProseRegion JSON: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_nhwc_boxes(
        grid_h: usize,
        grid_w: usize,
        entries: &[(usize, usize, [f32; 4])],
    ) -> Vec<f32> {
        let mut buf = vec![0.0f32; grid_h * grid_w * 4];
        for &(cy, cx, b) in entries {
            let off = (cy * grid_w + cx) * 4;
            buf[off..off + 4].copy_from_slice(&b);
        }
        buf
    }

    fn make_nchw_boxes(
        grid_h: usize,
        grid_w: usize,
        entries: &[(usize, usize, [f32; 4])],
    ) -> Vec<f32> {
        let hw = grid_h * grid_w;
        let mut buf = vec![0.0f32; 4 * hw];
        for &(cy, cx, b) in entries {
            let cell = cy * grid_w + cx;
            for k in 0..4 {
                buf[k * hw + cell] = b[k];
            }
        }
        buf
    }

    #[test]
    fn ontology_constants_and_boilerplate_match_spec() {
        assert_eq!(PROSE_CLASS_NAMES.len(), 12);
        assert_eq!(PROSE_CLASS_NAMES[0], "title");
        assert_eq!(PROSE_CLASS_NAMES[10], "page_number");
        assert_eq!(PROSE_CLASS_NAMES[11], "chord_symbol");
        assert_eq!(ORIENTATION_CLASSES, [0, 90, 270]);
        assert!(is_boilerplate_class("page_number"));
        assert!(!is_boilerplate_class("title"));
        assert_eq!(prose_class_name(11), "chord_symbol");
        assert_eq!(prose_class_name(12), "class_12");
    }

    #[test]
    fn empty_and_all_below_threshold_return_empty() {
        let opts = DecodeProseOptions::default();
        assert!(decode_prose_heatmap_boxes(&[], &[], 12, 4, 4, &opts).is_empty());
        assert!(decode_prose_heatmap_boxes(&[5.0; 16], &[], 0, 4, 4, &opts).is_empty());
        assert!(decode_prose_heatmap_boxes(&[5.0; 16], &[], 1, 0, 4, &opts).is_empty());

        let zero_max = DecodeProseOptions {
            max_detections: 0,
            ..Default::default()
        };
        assert!(decode_prose_heatmap_boxes(&[5.0; 16], &[], 1, 4, 4, &zero_max).is_empty());

        // Short cls_logits slice returns empty safely
        assert!(decode_prose_heatmap_boxes(&[5.0; 10], &[], 1, 4, 4, &opts).is_empty());

        // All logits below threshold (sigmoid(-100) == 0.0)
        let below = vec![-100.0f32; 12 * 4 * 4];
        let boxes = vec![0.1f32; 4 * 4 * 4];
        assert!(decode_prose_heatmap_boxes(&below, &boxes, 12, 4, 4, &opts).is_empty());
    }

    #[test]
    fn sigmoid_extremes_3x3_peak_and_edge_clamping() {
        let grid_h = 8;
        let grid_w = 10;
        let hw = grid_h * grid_w;
        let mut logits = vec![-6.0f32; 12 * hw];
        // Class 0 peak at (0, 0) with logit=100 -> sigmoid == 1.0, out-of-bounds box clamped to [0, 1]
        logits[0] = 100.0;
        // Neighbor at (0, 1) with lower logit=1.0 -> suppressed by 3x3 peak pooling
        logits[1] = 1.0;
        // Class 10 (page_number) peak at (4, 5)
        logits[10 * hw + 4 * grid_w + 5] = 2.0;

        let boxes = make_nhwc_boxes(
            grid_h,
            grid_w,
            &[
                (0, 0, [-0.25, -0.1, 1.35, 0.25]),
                (0, 1, [0.1, 0.1, 0.3, 0.3]),
                (4, 5, [0.9, 0.92, 0.96, 0.98]),
            ],
        );

        let dets = decode_prose_heatmap_boxes(
            &logits,
            &boxes,
            12,
            grid_h,
            grid_w,
            &DecodeProseOptions::default(),
        );
        assert_eq!(dets.len(), 2);
        assert_eq!(dets[0].cls_id, 0);
        assert_eq!(dets[0].cls, "title");
        assert_eq!(dets[0].score, 1.0);
        assert_eq!(dets[0].bbox_norm, [0.0, 0.0, 1.0, 0.25]);
        assert!(!dets[0].is_boilerplate);

        assert_eq!(dets[1].cls_id, 10);
        assert_eq!(dets[1].cls, "page_number");
        assert!(dets[1].is_boilerplate);
        assert!((dets[1].bbox_norm[0] - 0.9).abs() < 1e-6);
    }

    #[test]
    fn deterministic_score_desc_and_flat_idx_tie_breaking() {
        let grid_h = 4;
        let grid_w = 5;
        let hw = grid_h * grid_w;
        let mut logits = vec![-6.0f32; 3 * hw];
        // Identical score on cls 2 at (0, 1) and cls 0 at (2, 2), and same-class tied plateau at cls 1 (0, 0) & (0, 1)
        logits[2 * hw + 1] = 2.0; // flat_idx = 41
        logits[2 * grid_w + 2] = 2.0; // flat_idx = 12 (lowest flat_idx -> must come first)
        logits[hw] = 2.0; // flat_idx = 20
        logits[hw + 1] = 2.0; // flat_idx = 21

        let boxes = make_nhwc_boxes(
            grid_h,
            grid_w,
            &[
                (0, 1, [0.1, 0.1, 0.2, 0.2]),
                (2, 2, [0.5, 0.5, 0.6, 0.6]),
                (0, 0, [0.7, 0.7, 0.8, 0.8]),
            ],
        );

        let dets = decode_prose_heatmap_boxes(
            &logits,
            &boxes,
            3,
            grid_h,
            grid_w,
            &DecodeProseOptions {
                nms_iou: 0.0,
                ..Default::default()
            },
        );
        // flat_idx 12 (cls 0), 20 (cls 1), 21 (cls 1), 41 (cls 2)
        let order: Vec<(usize, [f32; 4])> = dets.iter().map(|d| (d.cls_id, d.bbox_norm)).collect();
        assert_eq!(order.len(), 4);
        assert_eq!(order[0].0, 0);
        assert_eq!(order[1].0, 1);
        assert_eq!(order[1].1, [0.7, 0.7, 0.8, 0.8]);
        assert_eq!(order[2].0, 1);
        assert_eq!(order[2].1, [0.1, 0.1, 0.2, 0.2]);
        assert_eq!(order[3].0, 2);
    }

    #[test]
    fn per_class_iou_nms_and_class_agnostic_suppression() {
        let grid_h = 4;
        let grid_w = 4;
        let hw = grid_h * grid_w;
        let mut logits = vec![-6.0f32; 2 * hw];
        // Class 0: two overlapping boxes (non-adjacent cells (0,0) and (0,2))
        logits[0] = 3.0;
        logits[2] = 2.0;
        // Class 1: overlapping box at (2,0) with high IoU against class 0's (0,0)
        logits[hw + 2 * grid_w] = 2.5;

        let boxes = make_nhwc_boxes(
            grid_h,
            grid_w,
            &[
                (0, 0, [0.1, 0.1, 0.5, 0.3]),
                (0, 2, [0.12, 0.1, 0.5, 0.3]), // high IoU with (0,0)
                (2, 0, [0.1, 0.1, 0.48, 0.3]), // high IoU with (0,0), different class
            ],
        );

        // Per-class NMS keeps (0,0) [cls 0] and (2,0) [cls 1], suppressing (0,2) [cls 0]
        let per_cls = decode_prose_heatmap_boxes(
            &logits,
            &boxes,
            2,
            grid_h,
            grid_w,
            &DecodeProseOptions {
                nms_iou: 0.45,
                class_agnostic_nms_iou: None,
                ..Default::default()
            },
        );
        assert_eq!(per_cls.len(), 2);
        assert_eq!(per_cls[0].cls_id, 0);
        assert_eq!(per_cls[1].cls_id, 1);

        // Enabling class_agnostic_nms_iou suppresses cls 1 (2,0) as well
        let agn = decode_prose_heatmap_boxes(
            &logits,
            &boxes,
            2,
            grid_h,
            grid_w,
            &DecodeProseOptions {
                nms_iou: 0.45,
                class_agnostic_nms_iou: Some(0.5),
                ..Default::default()
            },
        );
        assert_eq!(agn.len(), 1);
        assert_eq!(agn[0].cls_id, 0);
    }

    #[test]
    fn degenerate_and_min_box_area_filtered_before_max_detections_cap() {
        let grid_h = 4;
        let grid_w = 4;
        let hw = grid_h * grid_w;
        let mut logits = vec![-6.0f32; 4 * hw];
        logits[0] = 5.0; // zero-width box
        logits[hw + 5] = 4.5; // too-small area box (0.05 * 0.05 = 0.0025 < 0.01)
        logits[2 * hw + 10] = 2.0; // valid box

        let boxes = make_nchw_boxes(
            grid_h,
            grid_w,
            &[
                (0, 0, [0.2, 0.2, 0.2, 0.5]),
                (1, 1, [0.1, 0.1, 0.15, 0.15]),
                (2, 2, [0.5, 0.1, 0.9, 0.3]),
            ],
        );

        let dets = decode_prose_heatmap_boxes(
            &logits,
            &boxes,
            4,
            grid_h,
            grid_w,
            &DecodeProseOptions {
                max_detections: 1,
                min_box_area: 0.01,
                box_layout: BoxRegLayout::Nchw,
                ..Default::default()
            },
        );
        assert_eq!(dets.len(), 1);
        assert_eq!(dets[0].cls_id, 2);
        assert_eq!(dets[0].cls, "composer");
    }

    #[test]
    fn centernet_fcos_and_grid_fallback_box_decoding_parity() {
        let grid_h = 10;
        let grid_w = 10;
        let hw = grid_h * grid_w;
        let mut logits = vec![-6.0f32; hw];
        logits[grid_w + 4] = 3.0; // cy=1, cx=4

        // 1. CenterNet size+offset in Grid space: cxPx=(4+0.5)*8=36, bwPx=4*8=32 -> [20/80, 4/80, 52/80, 20/80]
        let cn_boxes = make_nhwc_boxes(grid_h, grid_w, &[(1, 4, [4.0, 2.0, 0.0, 0.0])]);
        let cn_dets = decode_prose_heatmap_boxes(
            &logits,
            &cn_boxes,
            1,
            grid_h,
            grid_w,
            &DecodeProseOptions {
                box_decode_mode: BoxDecodeMode::CenterNetSizeOffset,
                size_space: SizeSpace::Grid,
                stride: 8.0,
                content_hw_px: Some([80.0, 80.0]),
                ..Default::default()
            },
        );
        assert_eq!(cn_dets.len(), 1);
        assert_eq!(cn_dets[0].bbox_norm, [0.25, 0.05, 0.65, 0.25]);

        // 2. FCOS exp(ltrb) matching ProseLayoutHead._compute_outputs:
        // exp(0) * 8 = 8 px on each side around (cx_px=36, cy_px=12) -> [28/80, 4/80, 44/80, 20/80]
        let fcos_boxes = make_nchw_boxes(grid_h, grid_w, &[(1, 4, [0.0, 0.0, 0.0, 0.0])]);
        let fcos_dets = decode_prose_heatmap_boxes(
            &logits,
            &fcos_boxes,
            1,
            grid_h,
            grid_w,
            &DecodeProseOptions {
                box_layout: BoxRegLayout::Nchw,
                box_decode_mode: BoxDecodeMode::FcosLtrbExp,
                stride: 8.0,
                content_hw_px: Some([80.0, 80.0]),
                ..Default::default()
            },
        );
        assert_eq!(fcos_dets.len(), 1);
        assert_eq!(fcos_dets[0].bbox_norm, [0.35, 0.05, 0.55, 0.25]);

        // 3. Empty box_regs falls back to grid cell box [4/10, 1/10, 5/10, 2/10]
        let fb_dets = decode_prose_heatmap_boxes(
            &logits,
            &[],
            1,
            grid_h,
            grid_w,
            &DecodeProseOptions {
                stride: 8.0,
                content_hw_px: Some([80.0, 80.0]),
                ..Default::default()
            },
        );
        assert_eq!(fb_dets.len(), 1);
        assert_eq!(fb_dets[0].bbox_norm, [0.4, 0.1, 0.5, 0.2]);
    }

    #[test]
    fn json_entrypoint_and_orient_decoding_work() {
        let grid_h = 4;
        let grid_w = 4;
        let hw = grid_h * grid_w;
        let mut logits = vec![-6.0f32; 2 * hw];
        logits[5] = 2.0; // cls 0 at (1, 1)
        logits[hw + 14] = 3.0; // cls 1 at (3, 2)

        let boxes = make_nhwc_boxes(
            grid_h,
            grid_w,
            &[(1, 1, [0.1, 0.1, 0.4, 0.2]), (3, 2, [0.2, 0.7, 0.8, 0.85])],
        );

        let mut orients = vec![-2.0f32; hw * 3];
        orients[(grid_w + 1) * 3 + 1] = 4.0; // 90 deg
        orients[(3 * grid_w + 2) * 3 + 2] = 4.0; // 270 deg

        let with_orient = decode_prose_heatmap_boxes_with_orient(
            &logits,
            &boxes,
            Some(&orients),
            2,
            grid_h,
            grid_w,
            &DecodeProseOptions::default(),
        );
        assert_eq!(with_orient.len(), 2);
        assert_eq!(with_orient[0].orientation_deg, 270);
        assert_eq!(with_orient[1].orientation_deg, 90);

        // JSON default + custom per_class_thresh + validation error
        let json_default =
            decode_prose_regions_json(&logits, &boxes, 2, grid_h, grid_w, "").unwrap();
        let parsed: Vec<ProseRegion> = serde_json::from_str(&json_default).unwrap();
        assert_eq!(parsed.len(), 2);

        let json_pct = decode_prose_regions_json(
            &logits,
            &boxes,
            2,
            grid_h,
            grid_w,
            r#"{"per_class_thresh":[0.95,0.5],"topk":4}"#,
        )
        .unwrap();
        let parsed_pct: Vec<ProseRegion> = serde_json::from_str(&json_pct).unwrap();
        assert_eq!(parsed_pct.len(), 1);
        assert_eq!(parsed_pct[0].cls_id, 1);

        let err = decode_prose_regions_json(
            &logits,
            &boxes,
            2,
            grid_h,
            grid_w,
            r#"{"per_class_thresh":[0.5]}"#,
        )
        .unwrap_err();
        assert!(err.contains("Expected per_class_thresh of length 2"));

        // NaN orientation logit must never beat finite logits.
        let mut orients_nan = vec![-2.0f32; hw * 3];
        orients_nan[(grid_w + 1) * 3] = f32::NAN;
        orients_nan[(grid_w + 1) * 3 + 1] = 3.0; // 90 deg
        orients_nan[(3 * grid_w + 2) * 3] = f32::NAN;
        orients_nan[(3 * grid_w + 2) * 3 + 1] = f32::NAN;
        orients_nan[(3 * grid_w + 2) * 3 + 2] = f32::NAN;
        let with_nan_orient = decode_prose_heatmap_boxes_with_orient(
            &logits,
            &boxes,
            Some(&orients_nan),
            2,
            grid_h,
            grid_w,
            &DecodeProseOptions::default(),
        );
        assert_eq!(with_nan_orient.len(), 2);
        assert_eq!(with_nan_orient[0].orientation_deg, 0);
        assert_eq!(with_nan_orient[1].orientation_deg, 90);
    }
}
