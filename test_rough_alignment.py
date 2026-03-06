"""
test_rough_alignment.py — Unit tests for RoughAlignmentAnalyzer analysis functions.

All tests use synthetic numpy arrays so they run in < 1 second without
needing real scan images.

Run:
    pytest test_rough_alignment.py -v
"""

import os
import json
import tempfile
import base64
import pytest
import numpy as np

from RoughAlignmentAnalyzer import (
    interpolate_ref_line,
    interpolate_ref_band,
    find_dip_center,
    analyze_scan,
    generate_zoom_image,
    generate_scan_zooms,
    analyze_folder,
    BAND_LO, BAND_HI, REF_LO, REF_HI,
    Y0, Y1, T_CENTER_X, T_CENTER_Y,
    PIXEL_TO_MM_X, PIXEL_TO_DEG_Y, PIXEL_TO_DEG_ROT,
)


# ── Helpers ───────────────────────────────────────────────────────────

BAND_W = BAND_HI - BAND_LO + 1  # 30
REF_LO_REL = REF_LO - BAND_LO   # 19
REF_HI_REL = REF_HI - BAND_LO   # 20


def make_flat_row(value=100.0, spike_cols=None, spike_val=200.0):
    """Create a 1-D row of length BAND_W with optional spike at ref columns."""
    row = np.full(BAND_W, value, dtype=np.float32)
    if spike_cols is None:
        spike_cols = [REF_LO_REL, REF_HI_REL]
    for c in spike_cols:
        row[c] = spike_val
    return row


def make_synthetic_image(n_droplets=20, x_center=1020.0, slope=0.0, bg=100.0,
                         dip_depth=40.0, dip_width=5):
    """Build a minimal synthetic image with dark dips in the band region.

    Returns (img, expected_y_positions) where img is float32 (Y1+100, 2048).
    Droplets are placed every 41 px starting at Y0 + 50.
    """
    h = Y1 + 100
    w = 2048
    img = np.full((h, w), bg, dtype=np.float32)

    # Bright ref line
    img[:, REF_LO:REF_HI + 1] = bg + 80

    pitch = 41
    y_positions = []
    for i in range(n_droplets):
        y = Y0 + 50 + i * pitch
        if y >= Y1:
            break
        x_at_y = x_center + slope * (y - Y0)
        x_int = int(round(x_at_y))
        # Draw a dark dip (Gaussian-ish) in the band
        half = dip_width // 2
        for dx in range(-half, half + 1):
            col = x_int + dx
            if BAND_LO <= col <= BAND_HI and col not in (REF_LO, REF_HI):
                depth = dip_depth * (1.0 - abs(dx) / (half + 1))
                for dy in range(-2, 3):
                    r = y + dy
                    if 0 <= r < h:
                        img[r, col] = bg - depth
        y_positions.append(y)

    return img, y_positions


# ── interpolate_ref_line ──────────────────────────────────────────────

class TestInterpolateRefLine:
    def test_replaces_ref_columns(self):
        row = make_flat_row(value=100.0, spike_val=200.0)
        assert row[REF_LO_REL] == 200.0
        assert row[REF_HI_REL] == 200.0

        result = interpolate_ref_line(row, BAND_LO)
        # After interpolation, ref columns should NOT be 200 anymore
        assert result[REF_LO_REL] != 200.0
        assert result[REF_HI_REL] != 200.0

    def test_interpolated_values_between_neighbors(self):
        row = np.arange(BAND_W, dtype=np.float64)
        left = row[REF_LO_REL - 1]
        right = row[REF_HI_REL + 1]
        result = interpolate_ref_line(row, BAND_LO)
        # Interpolated values should lie between left and right
        for i in range(REF_LO_REL, REF_HI_REL + 1):
            assert left <= result[i] <= right or right <= result[i] <= left

    def test_linear_interpolation_values(self):
        row = np.full(BAND_W, 100.0, dtype=np.float64)
        row[REF_LO_REL - 1] = 90.0   # left neighbor
        row[REF_HI_REL + 1] = 120.0   # right neighbor
        row[REF_LO_REL] = 999.0       # spike to be replaced
        row[REF_HI_REL] = 999.0

        result = interpolate_ref_line(row, BAND_LO)
        # 2 columns interpolated: frac = 1/3 and 2/3
        expected_lo = 90.0 + (1 / 3) * (120.0 - 90.0)  # 100.0
        expected_hi = 90.0 + (2 / 3) * (120.0 - 90.0)  # 110.0
        assert abs(result[REF_LO_REL] - expected_lo) < 0.01
        assert abs(result[REF_HI_REL] - expected_hi) < 0.01

    def test_does_not_modify_other_columns(self):
        row = np.arange(BAND_W, dtype=np.float64)
        original = row.copy()
        result = interpolate_ref_line(row, BAND_LO)
        for i in range(BAND_W):
            if i not in (REF_LO_REL, REF_HI_REL):
                assert result[i] == original[i]

    def test_does_not_modify_input(self):
        row = make_flat_row()
        original = row.copy()
        interpolate_ref_line(row, BAND_LO)
        np.testing.assert_array_equal(row, original)

    def test_edge_case_ref_at_boundary(self):
        # If band_lo is such that ref falls at index 0, should return unchanged
        row = np.full(5, 50.0, dtype=np.float64)
        result = interpolate_ref_line(row, REF_LO)  # ref_lo_rel = 0
        np.testing.assert_array_equal(result, row)


# ── interpolate_ref_band (vectorized) ─────────────────────────────────

class TestInterpolateRefBand:
    def test_matches_row_by_row(self):
        """Vectorized result must match applying interpolate_ref_line to each row."""
        np.random.seed(42)
        n_rows = 50
        band = np.random.uniform(80, 120, (n_rows, BAND_W)).astype(np.float32)
        # Set ref columns to a bright spike
        band[:, REF_LO_REL] = 200.0
        band[:, REF_HI_REL] = 200.0

        vectorized = interpolate_ref_band(band)

        for i in range(n_rows):
            row_result = interpolate_ref_line(band[i], BAND_LO)
            np.testing.assert_allclose(vectorized[i], row_result, atol=1e-4,
                                       err_msg="Row %d mismatch" % i)

    def test_does_not_modify_input(self):
        band = np.random.uniform(80, 120, (10, BAND_W)).astype(np.float32)
        original = band.copy()
        interpolate_ref_band(band)
        np.testing.assert_array_equal(band, original)

    def test_correct_shape(self):
        band = np.ones((100, BAND_W), dtype=np.float32)
        result = interpolate_ref_band(band)
        assert result.shape == band.shape

    def test_replaces_ref_columns_all_rows(self):
        band = np.full((20, BAND_W), 100.0, dtype=np.float32)
        band[:, REF_LO_REL] = 250.0
        band[:, REF_HI_REL] = 250.0
        result = interpolate_ref_band(band)
        # No row should still have 250 at ref columns
        assert not np.any(result[:, REF_LO_REL] == 250.0)
        assert not np.any(result[:, REF_HI_REL] == 250.0)


# ── find_dip_center ──────────────────────────────────────────────────

class TestFindDipCenter:
    def test_symmetric_dip_at_band_center(self):
        """A symmetric dark dip should yield centroid at the dip center."""
        h, w = 100, 2048
        img = np.full((h, w), 100.0, dtype=np.float32)
        dip_x = (BAND_LO + BAND_HI) // 2  # ~1019
        for dx in range(-3, 4):
            col = dip_x + dx
            if BAND_LO <= col <= BAND_HI:
                img[:, col] = 100.0 - 30.0 * (1 - abs(dx) / 4.0)

        x_center = find_dip_center(img, 50)
        assert abs(x_center - dip_x) < 1.0

    def test_dip_at_known_position(self):
        """Single dark pixel at a known X should yield centroid near that X."""
        h, w = 100, 2048
        img = np.full((h, w), 100.0, dtype=np.float32)
        target_x = 1015
        img[48:53, target_x] = 40.0  # dark pixel

        x_center = find_dip_center(img, 50)
        assert abs(x_center - target_x) < 2.0

    def test_uniform_image_returns_band_center(self):
        """If no dip exists, should return band midpoint."""
        h, w = 100, 2048
        img = np.full((h, w), 100.0, dtype=np.float32)
        x_center = find_dip_center(img, 50)
        expected_mid = (BAND_LO + BAND_HI) / 2.0
        assert abs(x_center - expected_mid) < 0.5

    def test_dip_near_ref_line_still_detected(self):
        """A dip adjacent to the ref line should still be found after interpolation."""
        h, w = 100, 2048
        img = np.full((h, w), 100.0, dtype=np.float32)
        img[:, REF_LO:REF_HI + 1] = 180.0  # bright ref line
        # Place dip at X=1022, just left of ref line
        target_x = 1022
        for dx in range(-2, 3):
            col = target_x + dx
            if BAND_LO <= col <= BAND_HI:
                img[48:53, col] = 60.0

        x_center = find_dip_center(img, 50)
        assert abs(x_center - target_x) < 2.0

    def test_y_clamping_at_top_edge(self):
        """Should not crash when y_abs is near 0."""
        h, w = 10, 2048
        img = np.full((h, w), 100.0, dtype=np.float32)
        img[0:3, 1015] = 50.0
        x_center = find_dip_center(img, 1)
        assert BAND_LO <= x_center <= BAND_HI


# ── analyze_scan ──────────────────────────────────────────────────────

class TestAnalyzeScan:
    def test_returns_none_for_blank_image(self):
        """A uniform image with no dips should return None."""
        img = np.full((Y1 + 100, 2048), 100.0, dtype=np.float32)
        result = analyze_scan(img, "blank")
        assert result is None

    def test_detects_synthetic_droplets(self):
        """Synthetic image with 250 dips should detect most of them."""
        img, y_pos = make_synthetic_image(n_droplets=250, x_center=1020.0)
        result = analyze_scan(img, "synthetic")
        assert result is not None
        assert result["scan_name"] == "synthetic"
        assert result["peaks"] >= 100  # should find most of the 250

    def test_output_keys_complete(self):
        img, _ = make_synthetic_image(n_droplets=250)
        result = analyze_scan(img, "test_keys")
        assert result is not None
        expected_keys = {
            "scan_name", "peaks",
            "n0_dx_px", "n0_dx_mm", "n0_dy_px", "n0_dy_deg",
            "x_top_fit", "x_bot_fit", "x_dev_fit_px", "rot_fit_deg",
            "x_first", "y_first", "x_last", "y_last",
            "x_dev_raw_px", "rot_raw_deg",
            "_droplet_xs", "_droplet_ys",
        }
        assert expected_keys.issubset(result.keys())

    def test_no_slope_image_has_small_rotation(self):
        """Droplets at constant X should give near-zero rotation."""
        img, _ = make_synthetic_image(n_droplets=250, x_center=1020.0, slope=0.0)
        result = analyze_scan(img, "no_slope")
        if result is not None:
            assert abs(result["x_dev_fit_px"]) < 5.0
            assert abs(result["x_dev_raw_px"]) < 5.0

    def test_positive_slope_gives_positive_deviation(self):
        """Droplets drifting rightward (positive slope) should give positive X dev."""
        img, _ = make_synthetic_image(n_droplets=250, x_center=1015.0, slope=0.001)
        result = analyze_scan(img, "pos_slope")
        if result is not None and result["peaks"] >= 50:
            assert result["x_dev_fit_px"] > 0

    def test_physical_unit_conversions(self):
        """Verify mm and degree conversions use correct constants."""
        img, _ = make_synthetic_image(n_droplets=250, x_center=1020.0)
        result = analyze_scan(img, "units")
        if result is not None:
            assert abs(result["n0_dx_mm"] - result["n0_dx_px"] * PIXEL_TO_MM_X) < 0.001
            assert abs(result["n0_dy_deg"] - result["n0_dy_px"] * PIXEL_TO_DEG_Y) < 0.5
            assert abs(result["rot_fit_deg"] - result["x_dev_fit_px"] * PIXEL_TO_DEG_ROT) < 0.5
            assert abs(result["rot_raw_deg"] - result["x_dev_raw_px"] * PIXEL_TO_DEG_ROT) < 0.5

    def test_droplet_lists_match_peaks(self):
        img, _ = make_synthetic_image(n_droplets=250)
        result = analyze_scan(img, "lists")
        if result is not None:
            assert len(result["_droplet_xs"]) == result["peaks"]
            assert len(result["_droplet_ys"]) == result["peaks"]

    def test_y_first_within_roi(self):
        img, _ = make_synthetic_image(n_droplets=250)
        result = analyze_scan(img, "roi")
        if result is not None:
            assert Y0 <= result["y_first"] <= Y1
            assert Y0 <= result["y_last"] <= Y1


# ── generate_zoom_image ──────────────────────────────────────────────

class TestGenerateZoomImage:
    def test_returns_valid_base64_png(self):
        img = np.random.uniform(50, 150, (500, 2048)).astype(np.float32)
        b64, x0, y0, x1, y1 = generate_zoom_image(img, 1020.0, 250.0)
        assert len(b64) > 100
        # Decode and verify it's a valid PNG
        raw = base64.b64decode(b64)
        assert raw[:4] == b'\x89PNG'

    def test_crop_bounds_within_image(self):
        img = np.random.uniform(50, 150, (500, 2048)).astype(np.float32)
        _, x0, y0, x1, y1 = generate_zoom_image(img, 1020.0, 250.0)
        assert 0 <= x0 < x1 <= 2048
        assert 0 <= y0 < y1 <= 500

    def test_crop_at_image_edge(self):
        """Should not crash when center is near image boundary."""
        img = np.random.uniform(50, 150, (500, 2048)).astype(np.float32)
        b64, x0, y0, x1, y1 = generate_zoom_image(img, 10.0, 10.0)
        assert len(b64) > 100
        assert x0 == 0
        assert y0 == 0

    def test_zoom_factor_affects_output_size(self):
        from PIL import Image as PILImage
        import io
        img = np.random.uniform(50, 150, (500, 2048)).astype(np.float32)

        b64_3, *_ = generate_zoom_image(img, 1020.0, 250.0, zoom=3, crop_w=20, crop_h=20)
        b64_5, *_ = generate_zoom_image(img, 1020.0, 250.0, zoom=5, crop_w=20, crop_h=20)

        img3 = PILImage.open(io.BytesIO(base64.b64decode(b64_3)))
        img5 = PILImage.open(io.BytesIO(base64.b64decode(b64_5)))
        assert img5.width > img3.width
        assert img5.height > img3.height

    def test_uniform_image_no_crash(self):
        img = np.full((500, 2048), 100.0, dtype=np.float32)
        b64, *_ = generate_zoom_image(img, 1020.0, 250.0)
        assert len(b64) > 0


# ── generate_scan_zooms ──────────────────────────────────────────────

class TestGenerateScanZooms:
    def test_returns_three_zoom_keys(self):
        img = np.random.uniform(50, 150, (11000, 2048)).astype(np.float32)
        result = {
            "_droplet_xs": [1020.0, 1019.5, 1021.0, 1018.0, 1020.5],
            "_droplet_ys": [500, 3000, 5500, 8000, 10500],
        }
        zooms = generate_scan_zooms(img, result)
        assert set(zooms.keys()) == {"top", "center", "bottom"}

    def test_top_uses_first_droplet(self):
        img = np.random.uniform(50, 150, (11000, 2048)).astype(np.float32)
        result = {
            "_droplet_xs": [1015.0, 1018.0, 1020.0],
            "_droplet_ys": [600, 5000, 10000],
        }
        zooms = generate_scan_zooms(img, result)
        assert zooms["top"]["x"] == 1015.0
        assert zooms["top"]["y"] == 600

    def test_bottom_uses_last_droplet(self):
        img = np.random.uniform(50, 150, (11000, 2048)).astype(np.float32)
        result = {
            "_droplet_xs": [1015.0, 1018.0, 1022.0],
            "_droplet_ys": [600, 5000, 10000],
        }
        zooms = generate_scan_zooms(img, result)
        assert zooms["bottom"]["x"] == 1022.0
        assert zooms["bottom"]["y"] == 10000

    def test_center_uses_middle_droplet(self):
        img = np.random.uniform(50, 150, (11000, 2048)).astype(np.float32)
        xs = [1015.0 + i * 0.1 for i in range(10)]
        ys = [500 + i * 1000 for i in range(10)]
        result = {"_droplet_xs": xs, "_droplet_ys": ys}
        zooms = generate_scan_zooms(img, result)
        mid = len(xs) // 2
        assert zooms["center"]["x"] == round(xs[mid], 2)

    def test_empty_droplets_returns_empty(self):
        img = np.random.uniform(50, 150, (11000, 2048)).astype(np.float32)
        result = {"_droplet_xs": [], "_droplet_ys": []}
        zooms = generate_scan_zooms(img, result)
        assert zooms == {}

    def test_each_zoom_has_valid_b64(self):
        img = np.random.uniform(50, 150, (11000, 2048)).astype(np.float32)
        result = {
            "_droplet_xs": [1020.0, 1019.0, 1018.0],
            "_droplet_ys": [600, 5000, 10000],
        }
        zooms = generate_scan_zooms(img, result)
        for key in ("top", "center", "bottom"):
            raw = base64.b64decode(zooms[key]["b64"])
            assert raw[:4] == b'\x89PNG'


# ── analyze_folder ────────────────────────────────────────────────────

class TestAnalyzeFolder:
    def test_missing_scans_dir_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(FileNotFoundError, match="Scans subfolder not found"):
                analyze_folder(tmpdir)

    def test_empty_scans_dir_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            os.makedirs(os.path.join(tmpdir, "Scans"))
            with pytest.raises(FileNotFoundError, match="No Scan_.*png"):
                analyze_folder(tmpdir)

    def test_integration_with_synthetic_scan(self):
        """Write a synthetic scan PNG to a temp folder and run full pipeline."""
        img, _ = make_synthetic_image(n_droplets=250, x_center=1020.0)
        # Convert to uint16 for saving as PNG (PIL needs integer type)
        img_uint8 = np.clip(img, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(img_uint8, mode='L')

        with tempfile.TemporaryDirectory() as tmpdir:
            scans_dir = os.path.join(tmpdir, "Scans")
            os.makedirs(scans_dir)
            pil_img.save(os.path.join(scans_dir, "Scan_1.png"))

            result = analyze_folder(tmpdir)

            assert result["num_scans"] >= 1
            assert result["folder_name"] == os.path.basename(tmpdir)
            assert result["t_center_x"] == T_CENTER_X
            assert result["t_center_y"] == T_CENTER_Y
            assert len(result["scans"]) >= 1

            s = result["scans"][0]
            assert s["scan_name"] == "Scan_1"
            assert "zooms" in s
            # _droplet_xs/_droplet_ys should have been removed
            assert "_droplet_xs" not in s
            assert "_droplet_ys" not in s

    def test_printer_name_from_csv(self):
        """Printer name should be read from the second line of the dataset CSV."""
        with tempfile.TemporaryDirectory() as tmpdir:
            scans_dir = os.path.join(tmpdir, "Scans")
            os.makedirs(scans_dir)

            # Write a minimal scan image
            img, _ = make_synthetic_image(n_droplets=250)
            img_uint8 = np.clip(img, 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(img_uint8, mode='L')
            pil_img.save(os.path.join(scans_dir, "Scan_1.png"))

            # Write a dataset CSV
            csv_path = os.path.join(tmpdir, "test-dataset.csv")
            with open(csv_path, "w") as f:
                f.write("Exclude;PrintJob;Printer;Extra\n")
                f.write(";SomeJob;MY_PRINTER_42;stuff\n")

            result = analyze_folder(tmpdir)
            assert result["printer"] == "MY_PRINTER_42"

    def test_missing_csv_gives_empty_printer(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            scans_dir = os.path.join(tmpdir, "Scans")
            os.makedirs(scans_dir)
            img, _ = make_synthetic_image(n_droplets=250)
            img_uint8 = np.clip(img, 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(img_uint8, mode='L')
            pil_img.save(os.path.join(scans_dir, "Scan_1.png"))

            result = analyze_folder(tmpdir)
            assert result["printer"] == ""


# ── Constants sanity checks ───────────────────────────────────────────

class TestConstants:
    def test_band_contains_ref_line(self):
        assert BAND_LO <= REF_LO
        assert REF_HI <= BAND_HI

    def test_y_roi_valid(self):
        assert Y0 < Y1
        assert Y0 >= 0

    def test_conversion_factors_positive(self):
        assert PIXEL_TO_MM_X > 0
        assert PIXEL_TO_DEG_Y > 0
        assert PIXEL_TO_DEG_ROT > 0

    def test_t_center_within_band(self):
        assert BAND_LO <= T_CENTER_X <= BAND_HI


# Need PIL Image for integration tests
from PIL import Image
