# Rough Alignment Scan Analyzer

![CI](https://github.com/MphoLecholo/NozzleCheckAnalyzer/actions/workflows/test.yml/badge.svg)

A self-contained Python web app that analyzes rough alignment scan images from KM1024i printhead calibration logs. It detects nozzle droplets, measures offsets from the T-shape reference mark, converts to physical units, and displays results with 500% zoom views — all from a browser UI.

---

## Requirements

- **Python 3.10+**
- **Libraries**: `numpy`, `Pillow`, `scipy`

Install dependencies (if not already available):

```
pip install numpy Pillow scipy
```

---

## Quick Start

**Option A — Double-click the launcher:**

```
Run_RoughAlignmentAnalyzer.bat
```

**Option B — Run from terminal:**

```
python RoughAlignmentAnalyzer.py
```

The app starts a local HTTP server on **http://127.0.0.1:8788** and opens your default browser automatically.

---

## Usage

1. **Paste a log folder path** into the input field, e.g.:
   ```
   C:\Users\mple2709\Downloads\log-RD2.26.387255
   ```
   The folder must contain a `Scans\` subfolder with `Scan_1.png` through `Scan_8.png`.

2. **Click Analyze** (or press Enter). Analysis takes ~30–60 seconds for 8 scans.

3. **View results** in four tables (in order):
   | # | Table | Formula | Unit |
   |---|-------|---------|------|
   | 1 | Y Rotation — Linear Fit | X_dev × 70 | degrees |
   | 2 | Y Rotation — Raw Top-to-Bottom | X_dev × 70 | degrees |
   | 3 | Y Offset — Nozzle 0 from T-Center | dY × 20 | degrees |
   | 4 | X Offset — Nozzle 0 from T-Center | dX × 0.007 | mm |

4. **Inspect 500% zoom images** for each scan showing top, center, and bottom nozzle droplets with:
   - Green crosshair = T-shape reference center (1024.5, 533.0)
   - Red circle = detected droplet centroid

5. **Export results** using the toolbar buttons:
   - 📄 **HTML Report** — standalone dark-themed report with zoom images embedded
   - 📊 **CSV** — all numeric results in spreadsheet-ready format
   - 📎 **Copy to Clipboard** — plain text of the results section

---

## How It Works

### Analysis Pipeline

1. **Load scan image** — 16-bit grayscale PNG (~11,400 × 2,048 px)
2. **Interpolate reference line** — Columns X=1024–1025 (bright vertical bar) are replaced with linearly interpolated values from neighbors, vectorized across all rows
3. **Detect dark dips** — Find minimum intensity per row in the band X=1005–1034; apply inverted peak detection with cascading thresholds (15→2) until ≥200 peaks found
4. **Compute centroids** — For each detected dip, compute the X center-of-mass using thresholded inverted intensity as weights
5. **Linear fit** — Fit X position vs Y position across all droplets to measure rotation
6. **Physical conversion** — Convert pixel offsets to mm (×0.007) and degrees (×20 for Y offset, ×70 for rotation)
7. **Generate zoom crops** — 500% nearest-neighbor upscale of 60×80 px crops at top/center/bottom droplets

### Key Constants

| Constant | Value | Description |
|----------|-------|-------------|
| T-Center | (1024.5, 533.0) | T-shape reference mark center |
| Y range | 453–10,908 | Nozzle ROI vertical extent |
| Band | X=1005–1034 | Droplet search band (30 px wide) |
| Ref line | X=1024–1025 | Bright reference line (interpolated out) |
| PX_TO_MM_X | 0.007 | Pixel-to-mm conversion for X offset |
| PX_TO_DEG_Y | 20 | Pixel-to-degree conversion for Y offset |
| PX_TO_DEG_ROT | 70 | Pixel-to-degree conversion for rotation |

---

## Browser Testing Checklist

Use the test folder: `C:\Users\mple2709\Downloads\log-RD2.26.387255`

### Functional Tests

| Test | Expected Result |
|------|-----------------|
| Page loads at http://127.0.0.1:8788 | Dark-themed UI with input field and Analyze button |
| Press Enter in empty input | Nothing happens (no crash) |
| Paste valid path + click Analyze | Spinner appears, results load after ~30–60s |
| Paste invalid path + Analyze | Red error box: "Scans subfolder not found" |
| Scan_1 droplets detected | 256 |
| Scan_1 first droplet X | ≈ 1024.59 |
| Scan_1 last droplet X | ≈ 1017.09 |
| Scan_1 raw X deviation | ≈ -7.50 px |
| Printer name in summary bar | V6PM01Y23A02 |
| T-Center in summary bar | (1024.5, 533.0) |

### Zoom Image Tests

| Test | Expected Result |
|------|-----------------|
| Each scan shows 3 zoom images | Top, Center, Bottom |
| Green crosshair visible | At T-shape center position |
| Red circle visible on top zoom | Around detected droplet |
| Images are pixelated (nearest-neighbor) | No blurry interpolation |

### Export Tests

| Test | Expected Result |
|------|-----------------|
| Click 📄 HTML Report | Downloads `log-RD2.26.387255_rough_alignment.html` |
| Open downloaded HTML | Self-contained dark-themed report with zoom images |
| Click 📊 CSV | Downloads `.csv` with 8 data rows + header |
| Click 📎 Copy to Clipboard | Button shows "✓ Copied!", text is on clipboard |

### Table Order Tests

| Position | Table |
|----------|-------|
| 1st | Y Rotation — Linear Fit |
| 2nd | Y Rotation — Raw Top-to-Bottom |
| 3rd | Y Offset |
| 4th | X Offset |

---

## File Structure

```
NozzleCheckAnalyzer/
├── RoughAlignmentAnalyzer.py          # Single-file web app (analysis + server + UI)
├── Run_RoughAlignmentAnalyzer.bat     # Double-click launcher
├── README_RoughAlignment.md           # This file
├── NozzleCheckAnalyzer.py             # Companion tool (nozzle check JSON analysis)
└── Run_NozzleCheckAnalyzer.bat        # Companion launcher
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: numpy` | Run `pip install numpy Pillow scipy` |
| `OSError: [Errno 10048] port already in use` | Kill existing process: `Get-NetTCPConnection -LocalPort 8788` then `Stop-Process -Id <PID>` |
| Analysis takes very long | Normal for 8 large scans; vectorized ref-line interpolation runs ~30–60s total |
| Browser doesn't open | Manually navigate to http://127.0.0.1:8788 |
| "Scans subfolder not found" | Ensure the path points to the log folder containing a `Scans\` directory |
