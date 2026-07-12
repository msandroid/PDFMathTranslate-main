"""Build pdf2zh translate_patch layout masks from compact layout JSON (Swift layout_elements_v1)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

VCLS_NON_TEXT = frozenset(
    {
        "abandon",
        "figure",
        "table",
        "isolate_formula",
        "formula_caption",
    }
)


def _clip_pixel_rect_from_normalized(
    bbox: Sequence[float], w: int, h: int
) -> Tuple[int, int, int, int]:
    xmin, ymin, xmax, ymax = bbox
    x1_pixel = xmin * w
    y1_pixel = ymin * h
    x2_pixel = xmax * w
    y2_pixel = ymax * h
    x0 = max(0, min(int(x1_pixel - 1), w - 1))
    x1 = max(0, min(int(x2_pixel + 1), w - 1))
    y0 = max(0, min(h - 1 - int(y2_pixel), h - 1))
    y1 = max(0, min(h - 1 - int(y1_pixel) + 1, h - 1))
    return x0, y0, x1, y1


def _paint_rect(
    flat: np.ndarray, w: int, h: int, x0: int, y0: int, x1: int, y1: int, value: int
) -> None:
    for y in range(y0, y1 + 1):
        if y >= h:
            break
        row = y * w
        for x in range(x0, x1 + 1):
            if x < w:
                flat[row + x] = value


def _expand_elements_split_two_column_body(
    elements: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for el in elements:
        cn = str(el.get("class", "unknown")).lower()
        if cn not in ("plain_text", "text"):
            out.append(el)
            continue
        bbox = el.get("bbox") or [0, 0, 0, 0]
        if len(bbox) != 4:
            out.append(el)
            continue
        xmin, ymin, xmax, ymax = bbox
        rw = xmax - xmin
        rh = ymax - ymin
        wide = rw > 0.36
        tall = rh > 0.13
        spans_mid = xmin < 0.47 and xmax > 0.53
        left_wn = 0.5 - xmin
        right_wn = xmax - 0.5
        min_piece = 0.11
        if (
            wide
            and tall
            and spans_mid
            and left_wn >= min_piece
            and right_wn >= min_piece
        ):
            conf = el.get("confidence", 0.0)
            out.append(
                {
                    "class": el.get("class", "plain_text"),
                    "bbox": [xmin, ymin, 0.5, ymax],
                    "confidence": conf,
                }
            )
            out.append(
                {
                    "class": el.get("class", "plain_text"),
                    "bbox": [0.5, ymin, xmax, ymax],
                    "confidence": conf,
                }
            )
        else:
            out.append(el)
    return out


def _fill_unassigned_adjacent(
    flat: np.ndarray, h: int, w: int, iterations: int
) -> None:
    if iterations <= 0 or h <= 0 or w <= 0:
        return
    dy = (-1, 1, 0, 0)
    dx = (0, 0, -1, 1)
    for _ in range(iterations):
        unassigned: List[Tuple[int, int]] = []
        for y in range(h):
            row = y * w
            for x in range(w):
                if flat[row + x] == 1:
                    unassigned.append((y, x))
        if not unassigned:
            break
        nxt = flat.copy()
        for y, x in unassigned:
            counts: Dict[int, int] = {}
            for k in range(4):
                ny = y + dy[k]
                nx = x + dx[k]
                if ny < 0 or ny >= h or nx < 0 or nx >= w:
                    continue
                v = int(flat[ny * w + nx])
                if v >= 2:
                    counts[v] = counts.get(v, 0) + 1
            if not counts:
                continue
            best_v = min(counts.keys(), key=lambda v: (-counts[v], v))
            nxt[y * w + x] = best_v
        flat[:] = nxt


def build_layout_box_from_elements_json(
    data: Dict[str, Any], height: int, width: int
) -> np.ndarray:
    """Mirror Swift `LayoutMaskBuilder.convertLayoutResultToBoxArray`."""
    opts = data.get("options") or {}
    split_two = bool(opts.get("split_two_column_body", False))
    fill_adj = bool(opts.get("fill_adjacent_unassigned", True))
    fill_iter = int(opts.get("fill_iterations", 1 if fill_adj else 0))

    elements: List[Dict[str, Any]] = list(data.get("elements") or [])
    if split_two:
        elements = _expand_elements_split_two_column_body(elements)

    flat = np.ones(height * width, dtype=np.int32)

    text_idx = 0
    for el in elements:
        class_name = str(el.get("class", "unknown")).lower()
        if class_name in VCLS_NON_TEXT:
            continue
        bbox = el.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x0, y0, x1, y1 = _clip_pixel_rect_from_normalized(bbox, width, height)
        if x0 > x1 or y0 > y1:
            continue
        lid = text_idx + 2
        _paint_rect(flat, width, height, x0, y0, x1, y1, lid)
        text_idx += 1

    for el in elements:
        class_name = str(el.get("class", "unknown")).lower()
        if class_name not in VCLS_NON_TEXT:
            continue
        bbox = el.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x0, y0, x1, y1 = _clip_pixel_rect_from_normalized(bbox, width, height)
        if x0 > x1 or y0 > y1:
            continue
        _paint_rect(flat, width, height, x0, y0, x1, y1, 0)

    if fill_adj and fill_iter > 0:
        _fill_unassigned_adjacent(flat, height, width, fill_iter)

    return flat.reshape(height, width)


def load_layout_box_from_json_file(
    path: str, height: int, width: int
) -> np.ndarray:
    import json

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and raw.get("format") == "layout_elements_v1":
        json_w = raw.get("width")
        json_h = raw.get("height")
        if json_w is not None and json_h is not None:
            jw, jh = int(json_w), int(json_h)
            if jw != width or jh != height:
                raise ValueError(
                    f"layout_elements_v1 pixel size ({jw}x{jh}) != pixmap ({width}x{height})"
                )
        return build_layout_box_from_elements_json(raw, height, width)
    if isinstance(raw, list):
        box = np.array(raw, dtype=np.int32)
        if box.shape != (height, width):
            raise ValueError(
                f"legacy layout JSON shape {box.shape} != pixmap ({height}, {width})"
            )
        return box
    raise ValueError(f"unsupported layout JSON format in {path}")
