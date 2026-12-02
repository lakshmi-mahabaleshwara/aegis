"""
MONAI Aegis Pixel Transforms — RedactPixelPHI / RedactPixelPHId

OCR-based visual PHI detection and redaction for medical images.
Uses EasyOCR for text detection with two classification modes:
  1. Stanford NER (default) — semantic PHI classification via transformer model
  2. Regex Safelist (fallback) — pattern-based clinical marker preservation

Thread-safe: uses threading.local() for per-thread EasyOCR and NER instances.

Raises:
    PixelRedactionError: When OCR detection or redaction fails.
"""
import re
import threading
import numpy as np
import easyocr
import logging
import torch
from typing import Dict, Hashable, Mapping, Any, List, Optional, Tuple
from monai.config import KeysCollection
from monai.transforms import Transform, MapTransform
from monai.data import MetaTensor
from monai.utils.enums import TransformBackends

from monai_aegis.transforms.exceptions import PixelRedactionError
from monai_aegis.transforms.frame_stream import MultiFrameSource
from monai_aegis.transforms import context_keys as ckeys
from monai_aegis.transforms.context_keys import ck

__all__ = [
    "detect_text", "apply_redaction", "group_text_lines", "pad_redaction_boxes",
    "select_keyframe_indices", "build_union_mask", "redact_volume_safe",
    "RedactPixelPHI", "RedactPixelPHId",
]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _bbox_to_xywh(bbox: Any) -> List[int]:
    """Convert an EasyOCR 4-corner bbox to ``[x, y, w, h]`` (top-left + size).

    EasyOCR returns ``[[x0,y0],[x1,y1],[x2,y2],[x3,y3]]``. Ground-truth
    overlay boxes use ``[x, y, w, h]``, so normalise to that convention for
    direct IoU comparison during validation.
    """
    xs = [float(pt[0]) for pt in bbox]
    ys = [float(pt[1]) for pt in bbox]
    x0, y0 = min(xs), min(ys)
    return [int(round(x0)), int(round(y0)),
            int(round(max(xs) - x0)), int(round(max(ys) - y0))]


def group_text_lines(
    bboxes: List[Any],
    gap_ratio: float = 1.5,
    min_vertical_overlap: float = 0.5,
) -> List[List[int]]:
    """Group OCR detections into text lines.

    Two detections are on the same line when they overlap vertically by at
    least ``min_vertical_overlap`` of the shorter box's height and the
    horizontal gap between them is at most ``gap_ratio`` times the taller
    box's height. Lines are the connected groups of that relation, so text
    in separate columns (e.g. patient block on the left, scanner settings
    on the right) stays in separate lines.

    Args:
        bboxes: EasyOCR 4-corner boxes.
        gap_ratio: Maximum horizontal gap, in text heights.
        min_vertical_overlap: Minimum vertical overlap, as a fraction of the
            shorter box's height.

    Returns:
        Lists of detection indices, each ordered left to right.
    """
    rects = []
    for bbox in bboxes:
        x, y, w, h = _bbox_to_xywh(bbox)
        rects.append((x, y, x + w, y + h, max(h, 1)))
    parent = list(range(len(rects)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (ax0, ay0, ax1, ay1, ah) in enumerate(rects):
        for j in range(i + 1, len(rects)):
            bx0, by0, bx1, by1, bh = rects[j]
            overlap = min(ay1, by1) - max(ay0, by0)
            gap = max(bx0 - ax1, ax0 - bx1)
            if overlap >= min_vertical_overlap * min(ah, bh) and gap <= gap_ratio * max(ah, bh):
                parent[find(i)] = find(j)

    lines: Dict[int, List[int]] = {}
    for i in range(len(rects)):
        lines.setdefault(find(i), []).append(i)
    return [sorted(members, key=lambda k: rects[k][0]) for members in lines.values()]


def _apply_line_context(
    results: List[Tuple[Any, str, float]],
    phi_flags: List[bool],
    ner_classifier: Any,
    config: Dict[str, Any],
) -> List[bool]:
    """OR per-fragment PHI flags with flags from whole-line classification.

    See :meth:`PHIClassifier.classify_line`. Only lines with two or more
    fragments, at least one of them not yet flagged, are re-classified, all
    in one :meth:`PHIClassifier.classify_lines` call (batched on a GPU).
    Then a time beside a date and a middle initial after a name are flagged
    too (:func:`~monai_aegis.transforms.ner_classifier.flag_neighbours`).
    Controlled by ``ner.line_context`` (default on) and
    ``ner.line_gap_ratio``.
    """
    from monai_aegis.config.config_loader import as_bool
    from monai_aegis.transforms.ner_classifier import flag_neighbours
    ner_cfg = config.get('ner', {}) or {}
    if not as_bool(ner_cfg.get('line_context'), default=True):
        return phi_flags
    gap_ratio = float(ner_cfg.get('line_gap_ratio', 1.5))
    flags = list(phi_flags)
    # Lines are disjoint, so which lines need re-judging can be decided up front.
    todo = [line for line in group_text_lines([bbox for bbox, _, _ in results], gap_ratio=gap_ratio)
            if len(line) >= 2 and not all(flags[i] for i in line)]
    if not todo:
        return flags
    all_line_flags = ner_classifier.classify_lines([[results[i][1] for i in line] for line in todo])
    for line, line_flags in zip(todo, all_line_flags):
        for i, flagged in zip(line, line_flags):
            if flagged is True:
                flags[i] = True
        # A time beside a date, an initial after a name: PHI by what they stand next to.
        neighbours = flag_neighbours([results[i][1] for i in line], [flags[i] for i in line])
        for i, flagged in zip(line, neighbours):
            if flagged:
                flags[i] = True
    return flags


# Redaction padding: a column beside a redacted box counts as more text when at
# least INK_MIN_PIXELS of its pixels are within INK_TOLERANCE (per channel) of
# the box's text colour and at most MAX_FOREIGN_FRACTION are neither text nor
# background colour. A run of more than MAX_FOREIGN_RUN mostly-foreign columns
# is image content (e.g. speckle in an ultrasound fan, which can hit the text
# colour) and ends the extension; one or two such columns are the anti-aliased
# edge of a letter (the grey first column of "K" in "Riley K."), which the
# extension crosses without counting them as ink. Boxes whose text barely
# differs from the background (MIN_TEXT_CONTRAST) are not extended.
INK_TOLERANCE = 48
INK_MIN_PIXELS = 2
MAX_FOREIGN_FRACTION = 0.5
MAX_FOREIGN_RUN = 2
MIN_TEXT_CONTRAST = 60
INK_GAP_RATIO = 0.8      # stop after a run of blank columns wider than this x height
INK_MARGIN = 2           # px kept around the last ink column (anti-aliasing)


def _text_colour(region: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """``(text colour, background colour)`` inside a box, or None if it has no clear text.

    The background is the median of the box border; the text colour is the
    mean of the 10% of pixels furthest from it.
    """
    px = region.reshape(-1, region.shape[-1] if region.ndim == 3 else 1).astype(np.float32)
    border = np.concatenate([region[0], region[-1], region[:, 0], region[:, -1]])
    background = np.median(border.reshape(-1, px.shape[1]).astype(np.float32), axis=0)
    distance = np.abs(px - background).max(axis=1)
    if distance.max() < MIN_TEXT_CONTRAST:
        return None
    return px[distance >= np.percentile(distance, 90)].mean(axis=0), background


def _ink_extent(
    image: np.ndarray, y0: int, y1: int, columns: range,
    colours: Tuple[np.ndarray, np.ndarray], max_gap: int,
) -> Optional[int]:
    """Walk *columns* outward from a box edge; return the last column holding text ink.

    Stops at the first run of more than *max_gap* columns without ink, and
    at the first run of more than ``MAX_FOREIGN_RUN`` columns that are mostly
    neither text nor background colour. A shorter run of those (a letter's
    anti-aliased edge) is crossed, and counts as columns without ink.
    """
    text, background = colours
    last, blank, foreign = None, 0, 0
    for c in columns:
        col = image[y0:y1, c].reshape(y1 - y0, -1).astype(np.float32)
        is_text = np.abs(col - text).max(axis=1) <= INK_TOLERANCE
        is_background = np.abs(col - background).max(axis=1) <= INK_TOLERANCE
        if (~is_text & ~is_background).sum() > MAX_FOREIGN_FRACTION * (y1 - y0):
            foreign += 1
            blank += 1
            if foreign > MAX_FOREIGN_RUN or blank > max_gap:
                break
            continue
        foreign = 0
        if is_text.sum() >= INK_MIN_PIXELS:
            last, blank = c, 0
        else:
            blank += 1
            if blank > max_gap:
                break
    return last


def pad_redaction_boxes(
    redact_bboxes: List[Any],
    keep_bboxes: List[Any],
    padding_ratio: float,
    image: Optional[np.ndarray] = None,
    min_vertical_overlap: float = 0.5,
) -> List[List[List[int]]]:
    """Widen redaction boxes sideways to cover text OCR did not detect.

    OCR's text detector drops very short tokens next to longer ones — a
    middle initial ("S."), a suffix ("Jr."), a lone digit — so they are
    never classified and stay visible beside a redacted name.

    Each box may grow left and right by up to ``padding_ratio`` times its
    height, never into a kept (not redacted) detection on the same line.
    With *image*, a box grows only across adjacent columns holding pixels
    of the box's own text colour, stopping at the first gap wider than a
    word space — so plain background and image content beside the text
    (e.g. an ultrasound fan) are left alone. Without *image* the full
    allowance is used.

    Args:
        redact_bboxes: EasyOCR 4-corner boxes to redact.
        keep_bboxes: EasyOCR 4-corner boxes that must stay visible.
        padding_ratio: Maximum growth per side, in box heights. ``0`` returns
            the boxes unchanged.
        image: The image OCR read, ``(H, W)`` or ``(H, W, C)``.
        min_vertical_overlap: Vertical overlap (fraction of the shorter box)
            for a kept box to count as being on the same line.

    Returns:
        Axis-aligned EasyOCR 4-corner boxes (right/bottom edges exclusive,
        as :func:`apply_redaction` slices them).
    """
    if padding_ratio <= 0:
        return list(redact_bboxes)
    keeps = []
    for bbox in keep_bboxes:
        x, y, w, h = _bbox_to_xywh(bbox)
        keeps.append((x, y, x + w, y + h))
    width = image.shape[1] if image is not None else None
    padded = []
    for bbox in redact_bboxes:
        x, y, w, h = _bbox_to_xywh(bbox)
        x0, y0, x1, y1 = x, y, x + w, y + h
        pad = int(round(padding_ratio * max(h, 1)))
        left, right = x0 - pad, x1 + pad              # left inclusive, right exclusive
        for kx0, ky0, kx1, ky1 in keeps:
            if min(y1, ky1) - max(y0, ky0) < min_vertical_overlap * max(1, min(h, ky1 - ky0)):
                continue
            if kx0 >= x1:
                right = min(right, kx0)
            elif kx1 <= x0:
                left = max(left, kx1)
        left, right = max(left, 0), right if width is None else min(right, width)

        if image is not None:
            ry0, ry1 = max(y0, 0), min(y1, image.shape[0])
            region = image[ry0:ry1, max(x0, 0):min(x1, width)]
            colours = _text_colour(region) if region.size and min(region.shape[:2]) >= 2 else None
            if colours is None:
                left, right = x0, x1
            else:
                gap = max(2, int(round(INK_GAP_RATIO * max(h, 1))))
                last_r = _ink_extent(image, ry0, ry1, range(max(x1, 0), right), colours, gap)
                last_l = _ink_extent(image, ry0, ry1, range(min(x0, width) - 1, left - 1, -1), colours, gap)
                right = x1 if last_r is None else min(last_r + 1 + INK_MARGIN, right)
                left = x0 if last_l is None else max(last_l - INK_MARGIN, left)

        left, right = min(left, x0), max(right, x1)
        padded.append([[left, y0], [right, y0], [right, y1], [left, y1]])
    return padded


LOW_CONFIDENCE_ACTIONS = ('review', 'redact')


def low_confidence_action(config: Dict[str, Any]) -> str:
    """``ocr.low_confidence_action``: what happens to text OCR cannot read confidently.

    ``review`` (default): the text is left as it is and counted in
    ``low_confidence_count``, so the runners send the file to the review
    folder. ``redact``: the text is redacted like PHI and the file is not
    held back for it.

    Raises:
        ValueError: For any other value.
    """
    value = (config.get('ocr', {}) or {}).get('low_confidence_action')
    action = 'review' if value is None else str(value).strip().lower()
    if action not in LOW_CONFIDENCE_ACTIONS:
        raise ValueError(
            f"ocr.low_confidence_action must be one of {', '.join(LOW_CONFIDENCE_ACTIONS)}; got {value!r}")
    return action


def _make_detection(bbox: Any, text: str, prob: float, decision: str) -> Dict[str, Any]:
    """Build one per-region audit record for ground-truth reporting."""
    return {
        'bbox': _bbox_to_xywh(bbox),
        'ocr_text': str(text),
        'confidence': round(float(prob), 4),
        'decision': decision,
    }


def detect_text(
    pixel_array: np.ndarray,
    ocr_reader: easyocr.Reader,
    config: Dict[str, Any],
    ner_classifier: Optional[Any] = None,
) -> Tuple[List[List], Dict[str, Any]]:
    """
    Detect text in an image and return bounding boxes of PHI regions.

    Uses one of two classification strategies:
      - **NER mode** (when ``ner_classifier`` is provided): sends OCR text to
        the Stanford de-identifier NER model for semantic PHI classification.
      - **Safelist mode** (fallback): checks text against regex patterns from config.

    Args:
        pixel_array: Image data as numpy array, ``uint8`` preferred.
            Shape should be ``(H, W)`` for grayscale or ``(H, W, 3)`` for RGB.
        ocr_reader: Initialized EasyOCR Reader instance.
        config: Configuration dict with ``'ocr'`` and ``'safelist'`` sections.
        ner_classifier: Optional :py:class:`PHIClassifier` instance for
            NER-based detection. If ``None``, falls back to safelist mode.

    Returns:
        Tuple of ``(bboxes, stats)``:
          - ``bboxes``: List of EasyOCR-format bounding boxes for redaction.
          - ``stats``: Dict with ``total_detections``, ``low_confidence_count``,
            ``low_confidence_redacted_count``, ``safelisted_count``,
            ``ner_classified_count``, ``redacted_count``.

    Raises:
        PixelRedactionError: If EasyOCR or NER classification raises an error.
        ValueError: If ``ocr.low_confidence_action`` is not a known action.
    """
    bboxes = []
    stats: Dict[str, Any] = {
        'total_detections': 0,
        'low_confidence_count': 0,
        'low_confidence_redacted_count': 0,
        'safelisted_count': 0,
        'ner_classified_count': 0,
        'redacted_count': 0,
    }
    # Per-region audit trail (one entry per OCR detection) for ground-truth
    # reporting/validation. Each entry: {bbox, ocr_text, confidence, decision}
    # where decision is one of: 'redacted', 'safelisted', 'low_confidence'
    # (left for review) or 'low_confidence_redacted' (redacted unread, with
    # ocr.low_confidence_action: redact).
    detections: List[Dict[str, Any]] = []
    ocr_settings = config.get('ocr', {})

    decoder = ocr_settings.get('decoder', 'beamsearch')
    beam_width = ocr_settings.get('beam_width', 5)
    confidence_threshold = ocr_settings.get('confidence_threshold', 0.4)
    redact_unreadable = low_confidence_action(config) == 'redact'

    try:
        results = ocr_reader.readtext(
            pixel_array,
            decoder=decoder,
            beamWidth=beam_width
        )

        stats['total_detections'] = len(results)

        # Separate low-confidence detections first
        confident_results = []
        kept_bboxes = []  # detections left visible; redaction padding stops at them
        for (bbox, text, prob) in results:
            if prob < confidence_threshold and redact_unreadable:
                # Unreadable text may be PHI: redact it instead of holding the file.
                bboxes.append(bbox)
                stats['low_confidence_redacted_count'] += 1
                stats['redacted_count'] += 1
                detections.append(_make_detection(bbox, text, prob, 'low_confidence_redacted'))
            elif prob < confidence_threshold:
                stats['low_confidence_count'] += 1
                kept_bboxes.append(bbox)
                detections.append(_make_detection(bbox, text, prob, 'low_confidence'))
            else:
                confident_results.append((bbox, text, prob))

        if ner_classifier is not None:
            # --- NER Mode: semantic PHI classification ---
            texts = [text for (_, text, _) in confident_results]
            if texts:
                phi_flags = ner_classifier.classify_texts(texts)
                # Re-judge split lines as a whole ("Robinson," + "Brandy S.").
                phi_flags = _apply_line_context(confident_results, phi_flags, ner_classifier, config)
                for (bbox, text, prob), is_phi in zip(confident_results, phi_flags):
                    stats['ner_classified_count'] += 1
                    if is_phi:
                        bboxes.append(bbox)
                        stats['redacted_count'] += 1
                        detections.append(_make_detection(bbox, text, prob, 'redacted'))
                    else:
                        stats['safelisted_count'] += 1
                        kept_bboxes.append(bbox)
                        detections.append(_make_detection(bbox, text, prob, 'safelisted'))
        else:
            # --- Safelist Mode: regex-based clinical marker preservation ---
            safelist_patterns = config.get('safelist', [])
            compiled_patterns = [re.compile(p) for p in safelist_patterns]

            for (bbox, text, prob) in confident_results:
                is_safe = any(pattern.search(text) for pattern in compiled_patterns)
                if is_safe:
                    stats['safelisted_count'] += 1
                    kept_bboxes.append(bbox)
                    detections.append(_make_detection(bbox, text, prob, 'safelisted'))
                else:
                    bboxes.append(bbox)
                    stats['redacted_count'] += 1
                    detections.append(_make_detection(bbox, text, prob, 'redacted'))

        # Cover short tokens OCR drops beside a redacted fragment ("S." after
        # "Brandy"). Report rows keep the OCR box; only the blanked area grows.
        bboxes = pad_redaction_boxes(
            bboxes, kept_bboxes, float(ocr_settings.get('redaction_padding', 0) or 0),
            image=pixel_array,
        )

    except Exception as e:
        raise PixelRedactionError(
            f"OCR/redaction failed: {e}",
            transform="detect_text",
        ) from e

    stats['detections'] = detections
    return bboxes, stats


def apply_redaction(
    pixel_array: np.ndarray,
    bboxes: List[List[List[int]]],
) -> np.ndarray:
    """
    Applies black-box redaction to specified bounding boxes.
    Works on a copy to prevent side effects in the transform chain.

    Args:
        pixel_array: Image data as numpy array.
        bboxes: List of EasyOCR-format bounding boxes to redact.

    Returns:
        Redacted copy of the image.
    """
    output_array = pixel_array.copy()

    for bbox in bboxes:
        tl, tr, br, bl = bbox
        x_min = int(max(0, min(tl[0], bl[0])))
        x_max = int(min(output_array.shape[1], max(tr[0], br[0])))
        y_min = int(max(0, min(tl[1], tr[1])))
        y_max = int(min(output_array.shape[0], max(bl[1], br[1])))

        if output_array.ndim == 3:
            output_array[y_min:y_max, x_min:x_max, :] = 0
        else:
            output_array[y_min:y_max, x_min:x_max] = 0

    return output_array


# ---------------------------------------------------------------------------
# Adaptive keyframe selection and union-mask helpers
# ---------------------------------------------------------------------------

def select_keyframe_indices(
    num_frames: int,
    *,
    sample_pct: float = 0.10,
    floor: int = 3,
    ceiling: int = 25,
) -> List[int]:
    """Adaptive keyframe selection — scales with series length.

    Priority rules:

    1. ``num_frames <= floor`` → scan every frame (100% coverage).
    2. ``raw = round(num_frames * sample_pct)``.
    3. ``k = clamp(raw, floor, ceiling)``.
    4. Distribute *k* indices evenly across ``[0, num_frames-1]``.
    5. Always include frame 0 and frame ``num_frames-1``.

    Examples::

        select_keyframe_indices(5)    # [0,1,2,3,4]  — 100%, below floor
        select_keyframe_indices(30)   # [0,14,29]     — 3 frames (floor)
        select_keyframe_indices(100)  # [0,11,...,99] — 10 frames
        select_keyframe_indices(300)  # 25 frames     — ceiling hit

    Args:
        num_frames: Total number of frames in the volume.
        sample_pct: Fraction of frames to sample (default 10%).
        floor: Minimum number of keyframes regardless of series length.
        ceiling: Maximum number of keyframes regardless of series length.

    Returns:
        Sorted list of unique frame indices.
    """
    if num_frames <= 0:
        return []
    if num_frames <= floor:
        return list(range(num_frames))

    raw = round(num_frames * sample_pct)
    k = max(floor, min(ceiling, raw))

    # Evenly distribute k points across [0, num_frames-1]
    indices = sorted({
        round(i * (num_frames - 1) / (k - 1))
        for i in range(k)
    })

    # Boundary guarantee — first and last always included
    if 0 not in indices:
        indices = [0] + indices
    if (num_frames - 1) not in indices:
        indices = indices + [num_frames - 1]

    return sorted(set(indices))


def build_union_mask(
    volume: np.ndarray,
    keyframe_indices: List[int],
    ocr_fn: Any,
    *,
    existing_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run OCR on selected keyframes; return pixel-level union of all masks.

    A pixel is flagged if PHI was detected there on **any** keyframe.
    Conservative by design — may slightly over-redact, never under-redacts.

    Args:
        volume: Pixel volume with shape ``(T, C, H, W)``.
        keyframe_indices: Frame indices from :func:`select_keyframe_indices`.
        ocr_fn: Callable ``(C, H, W) → bool (H, W)`` — detects PHI and
            returns a spatial mask.
        existing_mask: Optional ``bool (H, W)`` mask (e.g. from
            ``RedactByUSRegionsd``) merged into the union via bitwise OR.

    Returns:
        Tuple of ``(union_mask, stats)``:

        - ``union_mask``: ``bool (H, W)`` to apply to all frames.
        - ``stats``: Audit dict with keys ``keyframes_scanned``,
          ``keyframe_indices``, ``per_keyframe_phi_pixels``,
          ``union_phi_pixels``, ``total_frames``, ``pct_frames_scanned``.
    """
    H, W = volume.shape[2], volume.shape[3]
    union: np.ndarray = np.zeros((H, W), dtype=bool)
    per_kf: Dict[int, int] = {}

    for idx in keyframe_indices:
        frame_mask = ocr_fn(volume[idx])   # (C, H, W) → bool (H, W)
        per_kf[idx] = int(frame_mask.sum())
        union |= frame_mask

    if existing_mask is not None:
        union |= existing_mask

    T = volume.shape[0]
    stats: Dict[str, Any] = {
        "keyframes_scanned":       len(keyframe_indices),
        "keyframe_indices":        keyframe_indices,
        "per_keyframe_phi_pixels": per_kf,
        "union_phi_pixels":        int(union.sum()),
        "total_frames":            T,
        "pct_frames_scanned":      round(100 * len(keyframe_indices) / max(T, 1), 1),
    }
    return union, stats


def redact_volume_safe(
    volume: np.ndarray,
    ocr_fn: Any,
    *,
    sample_pct: float = 0.10,
    floor: int = 3,
    ceiling: int = 25,
    existing_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Adaptive keyframe sampling + union mask application.

    Single entry point — replaces the old count-based propagation.
    A pixel flagged on **any** keyframe is zeroed on **all** frames.

    Args:
        volume: Pixel volume ``(T, C, H, W)`` — modified **in-place**.
        ocr_fn: Callable ``(C, H, W) → bool (H, W)``.
        sample_pct: Fraction of frames to sample (default 10%).
        floor: Minimum keyframes (default 3).
        ceiling: Maximum keyframes (default 25).
        existing_mask: Optional ``bool (H, W)`` mask merged into union.

    Returns:
        Tuple of ``(volume, union_mask, stats)``.
    """
    indices = select_keyframe_indices(
        volume.shape[0],
        sample_pct=sample_pct,
        floor=floor,
        ceiling=ceiling,
    )
    union_mask, stats = build_union_mask(
        volume, indices, ocr_fn, existing_mask=existing_mask
    )
    # Single vectorised write — no Python loop over frames
    volume[:, :, union_mask] = 0
    return volume, union_mask, stats


# ---------------------------------------------------------------------------
# Array Transform
# ---------------------------------------------------------------------------

class RedactPixelPHI(Transform):
    """Array transform: Detect and redact burned-in PHI text from a medical image.

    Uses EasyOCR to detect text, then classifies each detection using either:
      - **Stanford NER model** (when ``ner.enabled: true`` in config) for
        semantic, context-aware PHI detection.
      - **Regex safelist** (fallback) for pattern-based clinical marker preservation.

    Thread-safe: uses ``threading.local()`` so each worker thread gets its
    own EasyOCR reader and NER classifier instances (loaded lazily on first use).
    This enables safe use with ``DataLoader(num_workers > 0)``.

    Args:
        config: Configuration dict with 'ocr', 'ner', and 'safelist' sections.

    Example::

        transform = RedactPixelPHI(config=config)
        redacted = transform(image_array)  # numpy array in, numpy array out
    """

    backend = [TransformBackends.NUMPY]

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self._thread_local = threading.local()
        self._ner_enabled = config.get('ner', {}).get('enabled', False)

    def __getstate__(self):
        """Exclude threading.local() from pickling for DataLoader multiprocessing."""
        state = self.__dict__.copy()
        if '_thread_local' in state:
            del state['_thread_local']
        return state
        
    def __setstate__(self, state):
        """Rehydrate threading.local() in the worker process."""
        self.__dict__.update(state)
        self._thread_local = threading.local()


    @property
    def reader(self) -> easyocr.Reader:
        """Lazily create a per-thread EasyOCR reader.

        ``ocr.model_storage_directory`` points EasyOCR at a pre-bundled
        weights directory, and ``ocr.download_enabled: false`` guarantees
        no network access — together they support air-gapped deployment.
        """
        if not hasattr(self._thread_local, 'reader'):
            from monai_aegis.config.config_loader import as_bool
            ocr_cfg = self.config['ocr']
            self._thread_local.reader = easyocr.Reader(
                ocr_cfg.get('languages', ['en']),
                gpu=ocr_cfg.get('gpu_usage', False),
                model_storage_directory=ocr_cfg.get('model_storage_directory') or None,
                download_enabled=as_bool(ocr_cfg.get('download_enabled'), default=True),
            )
        return self._thread_local.reader

    @property
    def ner_classifier(self) -> Optional[Any]:
        """Lazily create a per-thread NER classifier (if NER is enabled).

        Returns:
            A :py:class:`PHIClassifier` instance, or ``None`` if NER is disabled.
        """
        if not self._ner_enabled:
            return None
        if not hasattr(self._thread_local, 'ner_classifier'):
            from monai_aegis.transforms.ner_classifier import PHIClassifier
            self._thread_local.ner_classifier = PHIClassifier(self.config)
            logger.info("NER classifier initialized for thread: %s",
                        threading.current_thread().name)
        return self._thread_local.ner_classifier

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Detect and redact burned-in PHI text.

        Standard MONAI array-transform contract: array in, array out.
        Callers that need the detection/redaction audit record should use
        :meth:`redact` instead, which returns ``(redacted, stats)``.

        Args:
            image: Image array in channel-first format.
                ``(C, H, W)`` for a single image or
                ``(C, D, H, W)`` for a volume.

        Returns:
            Redacted array in the same format and dtype as input.
        """
        redacted, _ = self.redact(image)
        return redacted

    def redact(self, image: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Detect and redact burned-in PHI text, returning the audit record.

        Handles both 2D images ``(C, H, W)`` and 3D volumes
        ``(C, D, H, W)``.  For volumes, keyframe-based OCR is used
        to avoid running OCR on every slice.

        Stateless with respect to the transform instance — results flow
        back as return values, never through instance attributes, so a
        single instance is safe to share across threads.

        Args:
            image: Image array in channel-first format.

        Returns:
            Tuple of ``(redacted, stats)`` where ``stats`` is the
            detection/redaction audit dict for this call.
        """
        if image.ndim == 4:
            return self._redact_volume(image)
        return self._redact_single(image)

    def _redact_single(self, image: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Redact PHI from a single 2D image ``(C, H, W)``; return ``(redacted, stats)``."""
        orig_dtype = image.dtype
        pixel_array = image.copy()

        # Handle channel-first → channel-last for OCR
        is_grayscale = False
        is_rgb = False

        if pixel_array.ndim == 3:
            if pixel_array.shape[0] == 1:
                is_grayscale = True
                pixel_array = pixel_array.squeeze(0)
            elif pixel_array.shape[0] == 3:
                is_rgb = True
                pixel_array = np.transpose(pixel_array, (1, 2, 0))

        # Normalize to uint8 for EasyOCR, in float32 for integer input too:
        # the loaders used to convert every image to float32, so this keeps
        # OCR seeing the same image now that volumes keep their stored dtype.
        ocr_src = (pixel_array if np.issubdtype(pixel_array.dtype, np.floating)
                   else pixel_array.astype(np.float32))
        p_min, p_max = ocr_src.min(), ocr_src.max()
        norm_ocr = (255 * (ocr_src - p_min) / (p_max - p_min + 1e-5)).astype(np.uint8)

        # Detect and Redact (with NER if enabled)
        bboxes, stats = detect_text(
            norm_ocr, self.reader, self.config, self.ner_classifier
        )
        redacted = apply_redaction(pixel_array, bboxes)

        # Restore channel-first
        if is_grayscale:
            redacted = redacted[np.newaxis, ...]
        elif is_rgb:
            redacted = np.transpose(redacted, (2, 0, 1))

        return redacted.astype(orig_dtype), stats

    def _redact_volume(self, volume: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Redact PHI from a 3D volume ``(C, D, H, W)`` using adaptive keyframe sampling.

        Zeros every pixel :meth:`detect_volume` flags, on every frame, in a
        copy: the input is not modified.

        Args:
            volume: Volume array ``(C, D, H, W)``.

        Returns:
            Tuple of ``(redacted_volume, stats)`` — same shape and dtype
            as the input, plus the aggregated audit record.
        """
        union_mask, stats = self.detect_volume(volume)
        result = volume.copy()
        result[:, :, union_mask] = 0
        return result, stats

    def detect_volume(
        self,
        volume: np.ndarray,
        scope: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Find burnt-in PHI in a volume ``(C, D, H, W)`` without modifying it.

        Samples an adaptive percentage of frames (10%, floor=3, ceiling=25)
        and builds a pixel-level union mask across all sampled keyframes.
        A pixel detected as PHI on **any** keyframe is redacted on **all**
        frames — no count-based heuristics, no silent misses when PHI
        shifts position across slices.

        Args:
            volume: Volume array ``(C, D, H, W)``; only read.
            scope: Optional ``bool (H, W)`` mask of the regions to OCR (the
                ultrasound PHI zones): each keyframe's pixels outside it
                are zeroed before OCR, on a copy of that keyframe only.

        Returns:
            Tuple of ``(union_mask, stats)``: the ``bool (H, W)`` pixels to
            zero on every frame, and the aggregated audit record.

        Raises:
            PixelRedactionError: If the volume does not have 1 or 3 channels.
        """
        if volume.shape[0] not in (1, 3):
            # A (C, D, H, W) volume always has 1 or 3 channels. Anything
            # else means the frames were stacked on the wrong axis (e.g. a
            # raw (D, H, W, 3) cine loop): keyframe OCR would then read
            # cross-sections instead of frames and redact nothing. Fail
            # closed so the file is quarantined instead of passed through.
            raise PixelRedactionError(
                f"Expected a (C, D, H, W) volume with 1 or 3 channels, "
                f"got shape {tuple(volume.shape)}",
                transform="RedactPixelPHI",
            )
        # The keyframes are read as (T, C, H, W) frames: a transposed view, no copy.
        return self.detect_frames(np.transpose(volume, (1, 0, 2, 3)), scope=scope)

    def detect_frames(
        self,
        frames: Any,
        scope: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """:meth:`detect_volume` for frames indexed first: ``(T, C, H, W)``.

        *frames* is an array, or any object with that ``shape`` whose
        ``frames[i]`` is frame ``i`` as ``(C, H, W)``: a multi-frame file
        streamed from disk decodes only the keyframes that way. If it has a
        ``prefetch(indices)`` method, it is given the keyframe indices
        (in the order they are read) before the first one is read.
        """
        D = frames.shape[0]

        series_cfg = self.config.get('series', {})
        sampling = series_cfg.get('keyframe_sampling', {})
        # Legacy fallback: honour old keyframe_count as floor
        legacy_floor = series_cfg.get('keyframe_count', 3)
        sample_pct = sampling.get('sample_pct', 0.10)
        floor      = sampling.get('floor', legacy_floor)
        ceiling    = sampling.get('ceiling', 25)

        # Per-keyframe OCR stats accumulate into a local list via closure —
        # locals are per-call, so concurrent redact() calls cannot interleave.
        per_keyframe_stats: List[Dict[str, Any]] = []

        def ocr_fn(frame: np.ndarray) -> np.ndarray:
            """OCR one ``(C, H, W)`` keyframe → ``bool (H, W)`` PHI mask."""
            if scope is not None:
                frame = frame.copy()
                frame[:, ~scope] = 0
            redacted_frame, frame_stats = self._redact_single(frame)
            per_keyframe_stats.append(frame_stats)
            return np.any(frame != redacted_frame, axis=0)

        indices = select_keyframe_indices(
            D,
            sample_pct=sample_pct,
            floor=floor,
            ceiling=ceiling,
        )
        prefetch = getattr(frames, 'prefetch', None)
        if prefetch is not None:
            prefetch(indices)
        union_mask, kf_stats = build_union_mask(frames, indices, ocr_fn)

        acc = per_keyframe_stats
        phi_pixels = int(union_mask.sum())

        # Flatten per-keyframe detections, stamping each with the frame index
        # it was found on (acc order matches keyframe_indices order).
        kf_indices = kf_stats.get('keyframe_indices', [])
        volume_detections: List[Dict[str, Any]] = []
        for frame_idx, frame_stats in zip(kf_indices, acc):
            for det in frame_stats.get('detections', []):
                det = dict(det)
                det['frame_index'] = int(frame_idx)
                volume_detections.append(det)

        stats = {
            'total_detections':    sum(s.get('total_detections', 0) for s in acc),
            'low_confidence_count': sum(s.get('low_confidence_count', 0) for s in acc),
            'low_confidence_redacted_count': sum(s.get('low_confidence_redacted_count', 0) for s in acc),
            'safelisted_count':    sum(s.get('safelisted_count', 0) for s in acc),
            'ner_classified_count': sum(s.get('ner_classified_count', 0) for s in acc),
            'redacted_count':      phi_pixels,
            'volume_strategy':     'adaptive_union',
            'num_slices':          D,
            'keyframe_indices':    kf_indices,
            'keyframe_stats':      kf_stats,
            'detections':          volume_detections,
        }

        logger.info(
            "Volume OCR: %d keyframes scanned (%.1f%% of %d), union mask %d px",
            kf_stats.get('keyframes_scanned', 0),
            kf_stats.get('pct_frames_scanned', 0.0),
            D,
            phi_pixels,
        )
        return union_mask, stats


# ---------------------------------------------------------------------------
# Dictionary Transform
# ---------------------------------------------------------------------------

class RedactPixelPHId(MapTransform):
    """
    Dictionary transform: Detect and redact burned-in PHI text from medical images.

    Dictionary-based wrapper of :py:class:`RedactPixelPHI`. This is a
    destructive transform: once PHI pixels are zeroed, the original image
    content cannot be reconstructed from downstream state.

    Thread-safe via per-thread EasyOCR reader (``threading.local()``).
    Preserves MetaTensor metadata throughout the transform.

    Args:
        keys: Keys of the data dictionary to process.
        config: Configuration dict with 'ocr' and 'safelist' sections.
        allow_missing_keys: If True, skip missing keys instead of raising.
        inplace: Redact a ``(C, D, H, W)`` volume in the input's own buffer
            instead of a copy, so the input array is modified. Meant for
            pipelines whose loader created the array, where nothing else
            holds it (the builders in :mod:`monai_aegis.transforms.pipeline`
            set it). Saves a full copy of the volume, two with an
            ultrasound mask. Pixels, stats and mask are the same either
            way. Single images are always redacted on a copy.

    Example::

        transform = RedactPixelPHId(keys=["image"], config=config)
        data = transform({"image": meta_tensor})
    """

    def __init__(
        self,
        keys: KeysCollection,
        config: Dict[str, Any],
        allow_missing_keys: bool = False,
        inplace: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.transform = RedactPixelPHI(config=config)
        self.inplace = inplace

    def __call__(self, data: Mapping[Hashable, Any]) -> Dict[Hashable, Any]:
        """Detect and redact PHI text for each keyed image in the data dict.

        Side-effects written per key:
            - ``{key}`` — redacted MetaTensor with updated pixels.
            - ``{key}_redaction_stats`` — dict of detection/redaction counts.
            - ``{key}_redaction_mask`` — binary ``uint8`` array ``(H, W)``
              where ``1`` = pixel was redacted (for a ``(C, D, H, W)``
              volume: changed on at least one frame; every frame is
              redacted in the same place).

        Args:
            data: Pipeline data dictionary containing MetaTensors.

        Returns:
            Updated data dictionary with redacted images and metadata.

        Raises:
            PixelRedactionError: If OCR detection or redaction fails.
        """
        d = dict(data)
        for key in self.key_iterator(d):
            # Extract uri for error context
            meta = d.get(ck(key, ckeys.META_DICT), {})
            uri = meta.get('filename_or_obj', '<unknown>')
            if isinstance(uri, list):
                uri = uri[0]

            try:
                input_tensor = d[key]

                if isinstance(input_tensor, MultiFrameSource):
                    # A cine loop streamed from its file: never loaded whole.
                    us_phi_mask = self._us_phi_mask(d, key)
                    source, stats, redaction_mask = self._redact_streamed(input_tensor, us_phi_mask)
                    if us_phi_mask is not None:
                        stats['us_region_mask_applied'] = True
                    d[ck(key, ckeys.REDACTION_STATS)] = stats
                    d[ck(key, ckeys.REDACTION_MASK)] = redaction_mask
                    d[key] = source
                    continue

                # Safety lock: warn if prior spatial transforms detected
                if isinstance(input_tensor, MetaTensor):
                    applied_ops = input_tensor.applied_operations if hasattr(input_tensor, 'applied_operations') else []
                    if len(applied_ops) > 0:
                        logger.warning(
                            "Aegis detected prior spatial transforms; "
                            "OCR accuracy may be compromised."
                        )

                # Extract numpy from MetaTensor/Tensor
                if hasattr(input_tensor, 'detach'):
                    pixel_array = input_tensor.detach().cpu().numpy()
                else:
                    pixel_array = np.array(input_tensor)

                # --- US Region Mask: scope OCR to PHI zones only ---
                us_phi_mask = self._us_phi_mask(d, key)

                # OCR + redaction; stats returned as a value — never read
                # from instance state.
                if self.inplace and pixel_array.ndim == 4 and pixel_array.flags.writeable:
                    redacted, stats, redaction_mask = self._redact_volume_in_place(
                        pixel_array, us_phi_mask
                    )
                else:
                    redacted, stats, redaction_mask = self._redact_copy(pixel_array, us_phi_mask)

                # Store redaction stats for downstream routing
                if us_phi_mask is not None:
                    stats['us_region_mask_applied'] = True
                d[ck(key, ckeys.REDACTION_STATS)] = stats
                d[ck(key, ckeys.REDACTION_MASK)] = redaction_mask

                # Preserve MetaTensor
                if isinstance(input_tensor, MetaTensor):
                    d[key] = MetaTensor(torch.as_tensor(redacted), meta=input_tensor.meta)
                else:
                    d[key] = redacted
            except PixelRedactionError:
                raise
            except Exception as e:
                raise PixelRedactionError(
                    f"Pixel redaction failed: {e}",
                    uri=str(uri),
                    transform="RedactPixelPHId",
                ) from e

        return d

    @staticmethod
    def _us_phi_mask(d: Mapping[Hashable, Any], key: Hashable) -> Optional[np.ndarray]:
        """The ultrasound PHI-zone mask ``RedactByUSRegionsd`` stored for *key*, if any."""
        us_phi_mask = d.get(ck(key, ckeys.US_PHI_MASK))
        if us_phi_mask is not None:
            logger.info(
                "US PHI mask applied: OCR scoped to %d%% of frame",
                int(100 * us_phi_mask.sum() / us_phi_mask.size),
            )
        return us_phi_mask

    def _redact_streamed(
        self,
        source: MultiFrameSource,
        us_phi_mask: Optional[np.ndarray],
    ) -> Tuple[MultiFrameSource, Dict[str, Any], np.ndarray]:
        """Redact a cine loop streamed from its file: ``(redacted source, stats, redaction_mask)``.

        The same stats and mask as :meth:`_redact_volume_in_place`, and the
        frames it reads are those pixels: OCR decodes only the keyframes,
        then every frame is decoded once (one at a time) to find the pixels
        zeroing changes and the redacted frames' value range, which the
        header scrub needs before any pixel is written. The frames
        themselves are redacted as they are written.

        Raises:
            PixelRedactionError: If the file has fewer frames than it states.
        """
        with source.keyframes() as frames:
            union_mask, stats = self.transform.detect_frames(frames, scope=us_phi_mask)
        region = union_mask if us_phi_mask is None else union_mask & us_phi_mask

        changed = np.zeros((source.rows, source.columns), dtype=bool)
        low = high = None
        count = 0
        for frame in source.iter_frames():
            changed |= (frame != 0) if frame.ndim == 2 else np.any(frame != 0, axis=-1)
            frame[region] = 0
            frame_low, frame_high = frame.min().item(), frame.max().item()
            low = frame_low if low is None else min(low, frame_low)
            high = frame_high if high is None else max(high, frame_high)
            count += 1
        if count != source.frames:
            raise PixelRedactionError(
                f"The file has {count} frames, not {source.frames}",
                uri=source.uri,
                transform="RedactPixelPHId",
            )
        changed &= region
        return source.with_redaction(region, (low, high)), stats, changed.view(np.uint8)

    def _redact_copy(
        self,
        pixel_array: np.ndarray,
        us_phi_mask: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, Dict[str, Any], np.ndarray]:
        """Redact a copy of *pixel_array*: ``(redacted, stats, redaction_mask)``.

        *pixel_array* (``(C, H, W)`` or ``(C, D, H, W)``) is not modified.
        """
        original_pixels = pixel_array
        if us_phi_mask is not None:
            # Mask the diagnostic region before OCR so EasyOCR only
            # processes the annotation/overlay areas. The input itself is
            # the original: it is never modified (OCR runs on the masked
            # copy below, and redact() works on its own copy), so it needs
            # no copy of its own.
            # Zero out diagnostic pixels (mask=False) across all channels
            if pixel_array.ndim == 3:
                # (C, H, W) — broadcast mask over channels
                pixel_array = pixel_array.copy()
                pixel_array[:, ~us_phi_mask] = 0
            elif pixel_array.ndim == 4:
                # (C, D, H, W) — broadcast mask over channels and depth
                pixel_array = pixel_array.copy()
                pixel_array[:, :, ~us_phi_mask] = 0

        redacted, stats = self.transform.redact(pixel_array)

        # --- Restore diagnostic region pixels after OCR ---
        if us_phi_mask is not None:
            pixel_array = original_pixels          # drop the masked OCR copy
            if redacted.ndim in (3, 4):
                # In place, broadcasting the (H, W) mask over channels and
                # frames: no full-size temporary, unlike fancy indexing.
                np.copyto(redacted, original_pixels, where=~us_phi_mask)

        # Binary (H, W) redaction mask, from the difference between original
        # and redacted: a pixel counts if any channel (of any frame) changed.
        if original_pixels.ndim == 3:
            diff = np.any(original_pixels != redacted, axis=0)
        else:
            diff = np.zeros(original_pixels.shape[2:], dtype=bool)
            for frame in range(original_pixels.shape[1]):
                diff |= np.any(original_pixels[:, frame] != redacted[:, frame], axis=0)
        return redacted, stats, diff.view(np.uint8)    # 0/1, without another copy

    def _redact_volume_in_place(
        self,
        volume: np.ndarray,
        us_phi_mask: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, Dict[str, Any], np.ndarray]:
        """Redact a ``(C, D, H, W)`` volume in its own buffer: ``(volume, stats, redaction_mask)``.

        Same pixels, stats and mask as :meth:`_redact_copy`, without its
        full-volume copies: OCR reads only the keyframes (each blanked
        outside the PHI zones on its own copy), and redaction is one
        ``(H, W)`` mask zeroed on every frame.
        """
        union_mask, stats = self.transform.detect_volume(volume, scope=us_phi_mask)
        # _redact_copy restores the original pixels outside the PHI zones,
        # so only the part of the mask inside them changes anything.
        region = union_mask if us_phi_mask is None else union_mask & us_phi_mask
        # The pixels zeroing will change: in the region, and not already 0
        # on every channel of every frame. One frame at a time, so the mask
        # is (H, W) with no full-volume temporary.
        changed = np.zeros(volume.shape[2:], dtype=bool)
        for frame in range(volume.shape[1]):
            changed |= np.any(volume[:, frame] != 0, axis=0)
        changed &= region
        np.copyto(volume, 0, where=region)
        return volume, stats, changed.view(np.uint8)
