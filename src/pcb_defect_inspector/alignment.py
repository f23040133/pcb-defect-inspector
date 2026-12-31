"""Reference alignment utilities for photographed PCB images."""

from __future__ import annotations

import numpy as np
from PIL import Image

from .transforms import _perspective_coefficients, translate_pair


def _grayscale(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 3:
        array = array[..., :3].mean(axis=2)
    return array - float(array.mean())


def estimate_translation(
    image: np.ndarray, reference: np.ndarray
) -> tuple[int, int, float]:
    """Estimate integer translation with FFT phase correlation.

    Returns ``(dx, dy, response)`` where applying ``(dx, dy)`` to the
    inspected image aligns it toward the reference.
    """

    moving = _grayscale(image)
    fixed = _grayscale(reference)
    if moving.shape != fixed.shape:
        raise ValueError("Image and reference must have the same shape")
    height, width = moving.shape
    window = np.outer(np.hanning(height), np.hanning(width)).astype(np.float32)
    moving_fft = np.fft.fft2(moving * window)
    fixed_fft = np.fft.fft2(fixed * window)
    cross_power = moving_fft * np.conj(fixed_fft)
    cross_power /= np.maximum(np.abs(cross_power), 1e-12)
    correlation = np.fft.ifft2(cross_power).real
    peak_y, peak_x = np.unravel_index(int(np.argmax(correlation)), correlation.shape)
    dy = int(peak_y if peak_y <= height // 2 else peak_y - height)
    dx = int(peak_x if peak_x <= width // 2 else peak_x - width)
    return dx, dy, float(correlation[peak_y, peak_x])


def align_to_reference(
    image: np.ndarray, reference: np.ndarray
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Align an image to a reference by the estimated integer translation."""

    dx, dy, response = estimate_translation(image, reference)
    empty_mask = np.zeros(np.asarray(image).shape[:2], dtype=np.uint8)
    aligned, _ = translate_pair(image, empty_mask, dx, dy)
    return aligned, {"dx": dx, "dy": dy, "phase_response": response}


def perspective_correct(
    image: np.ndarray,
    corners: list[tuple[float, float]],
    output_size: tuple[int, int] = (640, 480),
) -> np.ndarray:
    """Warp four detected board corners to a rectangular reference view."""

    if len(corners) != 4:
        raise ValueError("Exactly four board corners are required")
    width, height = output_size
    target = [(0.0, 0.0), (float(width), 0.0), (float(width), float(height)), (0.0, float(height))]
    coefficients = _perspective_coefficients(target, corners)
    rendered = Image.fromarray(np.asarray(image)[..., :3].astype(np.uint8)).transform(
        output_size,
        Image.Transform.PERSPECTIVE,
        coefficients,
        resample=Image.Resampling.BILINEAR,
    )
    return np.asarray(rendered, dtype=np.uint8)


def _subpixel_peak_offset(corr: np.ndarray, peak_y: int, peak_x: int) -> tuple[float, float]:
    """Parabolic sub-pixel refinement around an integer FFT correlation peak."""

    h, w = corr.shape
    ym, yp = (peak_y - 1) % h, (peak_y + 1) % h
    xm, xp = (peak_x - 1) % w, (peak_x + 1) % w
    denom_y = float(corr[ym, peak_x] - 2.0 * corr[peak_y, peak_x] + corr[yp, peak_x])
    denom_x = float(corr[peak_y, xm] - 2.0 * corr[peak_y, peak_x] + corr[peak_y, xp])
    off_y = 0.5 * float(corr[ym, peak_x] - corr[yp, peak_x]) / denom_y if abs(denom_y) > 1e-12 else 0.0
    off_x = 0.5 * float(corr[peak_y, xm] - corr[peak_y, xp]) / denom_x if abs(denom_x) > 1e-12 else 0.0
    off_y = float(np.clip(off_y, -0.5, 0.5))
    off_x = float(np.clip(off_x, -0.5, 0.5))
    dy = float(peak_y if peak_y <= h // 2 else peak_y - h) + off_y
    dx = float(peak_x if peak_x <= w // 2 else peak_x - w) + off_x
    return dx, dy


def _phase_correlation_subpixel(moving_gray: np.ndarray, fixed_gray: np.ndarray) -> tuple[float, float, float]:
    height, width = moving_gray.shape
    window = np.outer(np.hanning(height), np.hanning(width)).astype(np.float32)
    moving_fft = np.fft.fft2(moving_gray * window)
    fixed_fft = np.fft.fft2(fixed_gray * window)
    cross_power = moving_fft * np.conj(fixed_fft)
    cross_power /= np.maximum(np.abs(cross_power), 1e-12)
    correlation = np.fft.ifft2(cross_power).real
    peak_y, peak_x = np.unravel_index(int(np.argmax(correlation)), correlation.shape)
    dx, dy = _subpixel_peak_offset(correlation, int(peak_y), int(peak_x))
    return dx, dy, float(correlation[peak_y, peak_x])


def _erode_mask(mask: np.ndarray, radius: int = 3) -> np.ndarray:
    """Fast separable binary erosion using cumulative sums (no SciPy required)."""

    if radius <= 0:
        return mask.astype(bool)
    arr = mask.astype(np.int32)
    window = 2 * radius + 1
    # Horizontal pass
    pad_x = np.pad(arr, ((0, 0), (radius, radius)), mode="constant", constant_values=0)
    cs_x = np.pad(np.cumsum(pad_x, axis=1), ((0, 0), (1, 0)), mode="constant", constant_values=0)
    horiz = (cs_x[:, window:] - cs_x[:, :-window]) == window
    # Vertical pass
    pad_y = np.pad(horiz.astype(np.int32), ((radius, radius), (0, 0)), mode="constant", constant_values=0)
    cs_y = np.pad(np.cumsum(pad_y, axis=0), ((1, 0), (0, 0)), mode="constant", constant_values=0)
    vert = (cs_y[window:, :] - cs_y[:-window, :]) == window
    return np.asarray(vert, dtype=bool)


def detect_corner_fiducials(
    image: np.ndarray,
    *,
    roi_fraction: float = 0.16,
    min_area: int = 45,
    max_area: int = 420,
) -> list[tuple[float, float]] | None:
    """Detect four bright circular corner mounting holes / fiducials to sub-pixel precision.

    Returns ``[(x_tl, y_tl), (x_tr, y_tr), (x_br, y_br), (x_bl, y_bl)]`` if all four
    corner fiducials are reliably detected, else ``None``.
    """

    from .detector import _label_4connected

    rgb = np.asarray(image)[..., :3].astype(np.float32)
    height, width = rgb.shape[:2]
    roi_w = max(44, min(96, int(round(width * roi_fraction))))
    roi_h = max(44, min(96, int(round(height * roi_fraction))))

    # Order: top-left, top-right, bottom-right, bottom-left
    corners = [
        (0, 0, roi_w, roi_h),
        (width - roi_w, 0, width, roi_h),
        (width - roi_w, height - roi_h, width, height),
        (0, height - roi_h, roi_w, height),
    ]
    detected: list[tuple[float, float]] = []

    for x0, y0, x1, y1 in corners:
        patch = rgb[y0:y1, x0:x1]
        min_ch = np.min(patch, axis=2)
        chroma = np.max(patch, axis=2) - min_ch
        lum = patch.mean(axis=2)

        # Bright, low-saturation metallic/white fiducial candidate pixels
        thresh = max(135.0, float(np.percentile(min_ch, 94)))
        cand = (min_ch >= thresh) & (chroma <= 42.0)
        labels, num = _label_4connected(cand)
        if num == 0:
            return None

        best_score = -1.0
        best_pt: tuple[float, float] | None = None
        for comp_id in range(1, num + 1):
            ys, xs = np.where(labels == comp_id)
            area = int(len(xs))
            if area < min_area or area > max_area:
                continue
            bw = int(xs.max() - xs.min() + 1)
            bh = int(ys.max() - ys.min() + 1)
            aspect = min(bw, bh) / max(bw, bh)
            fill_ratio = area / max(1.0, float(bw * bh))
            # Circular disk has fill_ratio ~ pi/4 = 0.785 and aspect ~ 1.0
            if aspect < 0.65 or fill_ratio < 0.50:
                continue
            weights = np.maximum(lum[ys, xs] - thresh + 1.0, 1.0)
            cx = float(np.sum(xs * weights) / np.sum(weights)) + x0
            cy = float(np.sum(ys * weights) / np.sum(weights)) + y0
            score = float(aspect * (1.0 - abs(fill_ratio - 0.785)) * float(lum[ys, xs].mean()))
            if score > best_score:
                best_score = score
                best_pt = (cx, cy)

        if best_pt is None:
            return None
        detected.append(best_pt)

    return detected


def estimate_rotation_translation(
    image: np.ndarray,
    reference: np.ndarray,
    *,
    max_angle: float = 3.0,
    coarse_step: float = 0.5,
    fine_step: float = 0.1,
) -> tuple[float, float, float, float]:
    """Estimate ``(angle_deg, dx, dy, response)`` via coarse-to-fine rotation + phase correlation.

    Applying ``rotate(angle_deg)`` then shifting by ``(dx, dy)`` aligns ``image`` to ``reference``.
    """

    fixed = _grayscale(reference)
    src_pil = Image.fromarray(np.asarray(image)[..., :3].astype(np.uint8))

    def _eval_angle(deg: float) -> tuple[float, float, float]:
        rot = np.asarray(
            src_pil.rotate(deg, resample=Image.Resampling.BILINEAR, expand=False),
            dtype=np.uint8,
        )
        return _phase_correlation_subpixel(_grayscale(rot), fixed)

    best_angle = 0.0
    best_dx, best_dy, best_resp = _eval_angle(0.0)
    n_coarse = int(round(max_angle / coarse_step))
    for k in range(-n_coarse, n_coarse + 1):
        deg = round(k * coarse_step, 4)
        if deg == 0.0:
            continue
        dx, dy, resp = _eval_angle(deg)
        if resp > best_resp:
            best_angle, best_dx, best_dy, best_resp = deg, dx, dy, resp

    # Fine search around best coarse angle
    n_fine = int(round(coarse_step / fine_step))
    center = best_angle
    for k in range(-n_fine, n_fine + 1):
        deg = round(center + k * fine_step, 4)
        if deg == center:
            continue
        dx, dy, resp = _eval_angle(deg)
        if resp > best_resp:
            best_angle, best_dx, best_dy, best_resp = deg, dx, dy, resp

    return best_angle, best_dx, best_dy, best_resp


def _apply_affine_transform(
    image: np.ndarray,
    mask: np.ndarray | None,
    angle_deg: float,
    dx: float,
    dy: float,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Apply inverse-mapped affine (rotation around centre + sub-pixel translation)."""

    height, width = np.asarray(image).shape[:2]
    cx, cy = width / 2.0, height / 2.0
    theta = np.deg2rad(angle_deg)
    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))
    # PIL Image.Transform.AFFINE maps output (x, y) -> input (a*x + b*y + c, d*x + e*y + f).
    # First shift output coords by (dx, dy) as in translate_pair (x' = x + dx, y' = y + dy),
    # then apply inverse of CCW rotate(angle_deg):
    # x_in = cx + cos_t * (x' - cx) - sin_t * (y' - cy)
    # y_in = cy + sin_t * (x' - cx) + cos_t * (y' - cy)
    a = cos_t
    b = -sin_t
    c = cx + cos_t * (dx - cx) - sin_t * (dy - cy)
    d = sin_t
    e = cos_t
    f = cy + sin_t * (dx - cx) + cos_t * (dy - cy)
    coeffs = (a, b, c, d, e, f)

    reg_img = np.asarray(
        Image.fromarray(np.asarray(image)[..., :3].astype(np.uint8)).transform(
            (width, height),
            Image.Transform.AFFINE,
            coeffs,
            resample=Image.Resampling.BILINEAR,
        ),
        dtype=np.uint8,
    )
    reg_mask: np.ndarray | None = None
    if mask is not None:
        reg_mask = np.asarray(
            Image.fromarray(np.asarray(mask, dtype=np.uint8), mode="L").transform(
                (width, height),
                Image.Transform.AFFINE,
                coeffs,
                resample=Image.Resampling.NEAREST,
            ),
            dtype=np.uint8,
        )
    ones = Image.new("L", (width, height), 255)
    valid_raw = np.asarray(
        ones.transform((width, height), Image.Transform.AFFINE, coeffs, resample=Image.Resampling.NEAREST),
        dtype=np.uint8,
    )
    valid_mask = _erode_mask(valid_raw > 127, radius=3)
    return reg_img, reg_mask, valid_mask


def register_to_reference(
    image: np.ndarray,
    reference: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    method: str = "auto",
) -> tuple[np.ndarray, np.ndarray | None, dict[str, object]]:
    """Register ``image`` (and optional ``mask``) onto ``reference``.

    Supports:
    - ``"auto"`` (default): tries 4-corner fiducial homography first, falling back to
      coarse-to-fine rotation search + sub-pixel phase correlation if fiducials are not
      cleanly detected.
    - ``"fiducial_homography"``: force 4-point fiducial homography (raises if undetected).
    - ``"rotation_phase"``: force coarse-to-fine rotation + sub-pixel phase correlation.
    """

    height, width = np.asarray(reference).shape[:2]
    if np.asarray(image).shape[:2] != (height, width):
        raise ValueError("Image and reference must have the same spatial dimensions")

    use_fiducial = method in ("auto", "fiducial_homography")
    ref_pts = detect_corner_fiducials(reference) if use_fiducial else None
    src_pts = detect_corner_fiducials(image) if (use_fiducial and ref_pts is not None) else None

    if ref_pts is not None and src_pts is not None:
        coeffs = _perspective_coefficients(ref_pts, src_pts)
        reg_img = np.asarray(
            Image.fromarray(np.asarray(image)[..., :3].astype(np.uint8)).transform(
                (width, height),
                Image.Transform.PERSPECTIVE,
                coeffs,
                resample=Image.Resampling.BILINEAR,
            ),
            dtype=np.uint8,
        )
        reg_mask: np.ndarray | None = None
        if mask is not None:
            reg_mask = np.asarray(
                Image.fromarray(np.asarray(mask, dtype=np.uint8), mode="L").transform(
                    (width, height),
                    Image.Transform.PERSPECTIVE,
                    coeffs,
                    resample=Image.Resampling.NEAREST,
                ),
                dtype=np.uint8,
            )
        ones = Image.new("L", (width, height), 255)
        valid_raw = np.asarray(
            ones.transform(
                (width, height),
                Image.Transform.PERSPECTIVE,
                coeffs,
                resample=Image.Resampling.NEAREST,
            ),
            dtype=np.uint8,
        )
        valid_mask = _erode_mask(valid_raw > 127, radius=3)

        post_pts = detect_corner_fiducials(reg_img)
        residual_px: float | None = None
        if post_pts is not None:
            dists = [
                float(np.hypot(p[0] - r[0], p[1] - r[1]))
                for p, r in zip(post_pts, ref_pts, strict=True)
            ]
            residual_px = round(float(np.mean(dists)), 4)

        return (
            reg_img,
            reg_mask,
            {
                "method": "fiducial_homography",
                "fiducial_residual_px": residual_px,
                "ref_fiducials": [[round(x, 3), round(y, 3)] for x, y in ref_pts],
                "src_fiducials": [[round(x, 3), round(y, 3)] for x, y in src_pts],
                "valid_mask": valid_mask,
            },
        )

    if method == "fiducial_homography":
        raise RuntimeError("Could not detect all 4 corner fiducials for homography registration")

    angle_deg, dx, dy, resp = estimate_rotation_translation(image, reference)
    reg_img, reg_mask, valid_mask = _apply_affine_transform(image, mask, angle_deg, dx, dy)
    post_pts = detect_corner_fiducials(reg_img)
    ref_pts_chk = ref_pts if ref_pts is not None else detect_corner_fiducials(reference)
    residual_px = None
    if post_pts is not None and ref_pts_chk is not None:
        dists = [
            float(np.hypot(p[0] - r[0], p[1] - r[1]))
            for p, r in zip(post_pts, ref_pts_chk, strict=True)
        ]
        residual_px = round(float(np.mean(dists)), 4)
    return (
        reg_img,
        reg_mask,
        {
            "method": "rotation_phase_correlation",
            "angle_deg": round(float(angle_deg), 4),
            "dx": round(float(dx), 4),
            "dy": round(float(dy), 4),
            "phase_response": round(float(resp), 6),
            "fiducial_residual_px": residual_px,
            "valid_mask": valid_mask,
        },
    )

