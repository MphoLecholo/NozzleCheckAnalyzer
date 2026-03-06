"""
RoughAlignmentAnalyzer.py - Self-contained web app for rough alignment scan analysis.

Analyzes rough alignment scan images, detects nozzle droplets, measures offsets
from the T-shape reference, converts to physical units, and displays results
with 500% zoom views - all from a browser UI.

Usage:
    python RoughAlignmentAnalyzer.py
    Then open http://127.0.0.1:8788 in your browser.
"""

import json
import os
import io
import base64
import glob
import webbrowser
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import find_peaks

# ── Constants ─────────────────────────────────────────────────────────
PIXEL_TO_MM_X = 0.007
PIXEL_TO_DEG_Y = 20
PIXEL_TO_DEG_ROT = 70
PORT = 8788

Y0, Y1 = 453, 10908
T_CENTER_X = 1024.5
T_CENTER_Y = 533.0
BAND_LO, BAND_HI = 1005, 1034
REF_LO, REF_HI = 1024, 1025


# ── Analysis Engine ───────────────────────────────────────────────────

def interpolate_ref_line(row_data, band_lo):
    result = row_data.copy()
    ref_lo_rel = REF_LO - band_lo
    ref_hi_rel = REF_HI - band_lo
    if ref_lo_rel < 1 or ref_hi_rel >= len(result) - 1:
        return result
    left_val = result[ref_lo_rel - 1]
    right_val = result[ref_hi_rel + 1]
    n_interp = ref_hi_rel - ref_lo_rel + 1
    for i in range(n_interp):
        frac = (i + 1) / (n_interp + 1)
        result[ref_lo_rel + i] = left_val + frac * (right_val - left_val)
    return result


def find_dip_center(img, y_abs):
    y_lo = max(0, y_abs - 2)
    y_hi = min(img.shape[0], y_abs + 3)
    band = np.mean(img[y_lo:y_hi, BAND_LO:BAND_HI + 1], axis=0)
    band_interp = interpolate_ref_line(band, BAND_LO)
    bg = np.max(band_interp)
    inv = np.maximum(bg - band_interp, 0)
    threshold = (bg - np.min(band_interp)) * 0.3
    inv[inv < threshold] = 0
    x_coords = np.arange(BAND_LO, BAND_HI + 1, dtype=np.float64)
    total = np.sum(inv)
    if total > 0:
        x_center = float(np.sum(inv * x_coords) / total)
    else:
        x_center = float(BAND_LO + BAND_HI) / 2
    return x_center


def interpolate_ref_band(band):
    """Vectorized ref-line interpolation across all rows at once.
    band shape: (N_rows, BAND_HI - BAND_LO + 1)
    Replaces columns corresponding to REF_LO..REF_HI with linear interpolation.
    """
    result = band.copy()
    ref_lo_rel = REF_LO - BAND_LO   # 19
    ref_hi_rel = REF_HI - BAND_LO   # 20
    if ref_lo_rel < 1 or ref_hi_rel >= result.shape[1] - 1:
        return result
    left = result[:, ref_lo_rel - 1]
    right = result[:, ref_hi_rel + 1]
    n_interp = ref_hi_rel - ref_lo_rel + 1  # 2
    for i in range(n_interp):
        frac = (i + 1) / (n_interp + 1)
        result[:, ref_lo_rel + i] = left + frac * (right - left)
    return result


def analyze_scan(img, scan_name):
    # Vectorized interpolation: only process the band columns, all rows at once
    band_region = img[Y0:Y1, BAND_LO:BAND_HI + 1]
    band_interp = interpolate_ref_band(band_region)

    band_min = np.min(band_interp, axis=1)
    bg = np.median(band_min)
    darkness = bg - band_min

    peaks = np.array([], dtype=int)
    for thresh in [15, 10, 8, 5, 3, 2]:
        peaks, _ = find_peaks(darkness, height=thresh, distance=30, prominence=2)
        if len(peaks) >= 200:
            break

    if len(peaks) < 10:
        return None

    x_centroids = []
    y_positions = []
    for p in peaks:
        y_abs = p + Y0
        x_center = find_dip_center(img, y_abs)
        x_centroids.append(x_center)
        y_positions.append(float(y_abs))

    x_arr = np.array(x_centroids)
    y_arr = np.array(y_positions)

    coeffs = np.polyfit(y_arr, x_arr, 1)
    slope, intercept = coeffs[0], coeffs[1]
    x_top_fit = slope * Y0 + intercept
    x_bot_fit = slope * Y1 + intercept
    x_dev_fit = x_bot_fit - x_top_fit

    x_n0 = slope * T_CENTER_Y + intercept
    dx_from_t = x_n0 - T_CENTER_X
    dy_from_t = y_arr[0] - T_CENTER_Y

    x_first, x_last = x_arr[0], x_arr[-1]
    x_dev_raw = x_last - x_first

    return {
        "scan_name": scan_name,
        "peaks": int(len(peaks)),
        "n0_dx_px": round(float(dx_from_t), 2),
        "n0_dx_mm": round(float(dx_from_t * PIXEL_TO_MM_X), 4),
        "n0_dy_px": round(float(dy_from_t), 1),
        "n0_dy_deg": round(float(dy_from_t * PIXEL_TO_DEG_Y), 1),
        "x_top_fit": round(float(x_top_fit), 2),
        "x_bot_fit": round(float(x_bot_fit), 2),
        "x_dev_fit_px": round(float(x_dev_fit), 2),
        "rot_fit_deg": round(float(x_dev_fit * PIXEL_TO_DEG_ROT), 1),
        "x_first": round(float(x_first), 2),
        "y_first": int(y_arr[0]),
        "x_last": round(float(x_last), 2),
        "y_last": int(y_arr[-1]),
        "x_dev_raw_px": round(float(x_dev_raw), 2),
        "rot_raw_deg": round(float(x_dev_raw * PIXEL_TO_DEG_ROT), 1),
        "_droplet_xs": [round(float(x), 2) for x in x_arr],
        "_droplet_ys": [int(y) for y in y_arr],
    }


def generate_zoom_image(img, x_center, y_center, zoom=5, crop_w=60, crop_h=80):
    h, w = img.shape
    x0 = max(0, int(x_center - crop_w // 2))
    y0c = max(0, int(y_center - crop_h // 2))
    x1 = min(w, x0 + crop_w)
    y1c = min(h, y0c + crop_h)
    crop = img[y0c:y1c, x0:x1]
    vmin = float(np.percentile(crop, 1))
    vmax = float(np.percentile(crop, 99))
    if vmax <= vmin:
        vmax = vmin + 1
    normalized = np.clip((crop - vmin) / (vmax - vmin) * 255, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(normalized, mode='L')
    zoomed_w, zoomed_h = pil_img.width * zoom, pil_img.height * zoom
    pil_img = pil_img.resize((zoomed_w, zoomed_h), Image.NEAREST).convert('RGB')
    draw = ImageDraw.Draw(pil_img)
    t_x_rel = (T_CENTER_X - x0) * zoom
    t_y_rel = (T_CENTER_Y - y0c) * zoom
    if 0 <= t_x_rel < zoomed_w:
        draw.line([(int(t_x_rel), 0), (int(t_x_rel), zoomed_h)], fill=(0, 255, 0), width=1)
    if 0 <= t_y_rel < zoomed_h:
        draw.line([(0, int(t_y_rel)), (zoomed_w, int(t_y_rel))], fill=(0, 255, 0), width=1)
    d_x_rel = (x_center - x0) * zoom
    d_y_rel = (y_center - y0c) * zoom
    r = 6
    if 0 <= d_x_rel < zoomed_w and 0 <= d_y_rel < zoomed_h:
        draw.ellipse([int(d_x_rel - r), int(d_y_rel - r), int(d_x_rel + r), int(d_y_rel + r)],
                     outline=(255, 80, 80), width=2)
    buf = io.BytesIO()
    pil_img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii'), x0, y0c, x1, y1c


def generate_scan_zooms(img, result):
    zooms = {}
    xs = result["_droplet_xs"]
    ys = result["_droplet_ys"]
    if not xs:
        return zooms
    positions = [
        ("top", 0, "Top (nozzle 0)"),
        ("center", len(xs) // 2, "Center (nozzle %d)" % (len(xs) // 2)),
        ("bottom", -1, "Bottom (nozzle %d)" % (len(xs) - 1)),
    ]
    for key, idx, label in positions:
        b64, x0, y0, x1, y1 = generate_zoom_image(img, xs[idx], ys[idx])
        zooms[key] = {"b64": b64, "label": label,
                      "x": round(xs[idx], 2), "y": ys[idx],
                      "crop": [x0, y0, x1, y1]}
    return zooms


def analyze_folder(folder_path):
    scans_dir = os.path.join(folder_path, "Scans")
    if not os.path.isdir(scans_dir):
        raise FileNotFoundError("Scans subfolder not found in: %s" % folder_path)
    scan_files = sorted(glob.glob(os.path.join(scans_dir, "Scan_*.png")))
    if not scan_files:
        raise FileNotFoundError("No Scan_*.png files found in: %s" % scans_dir)

    folder_name = os.path.basename(folder_path.rstrip("/\\"))
    printer = ""
    for cf in glob.glob(os.path.join(folder_path, "*-dataset.csv")):
        try:
            with open(cf, "r", encoding="utf-8") as f:
                f.readline()  # skip header
                data_line = f.readline()
            parts = data_line.split(";")
            if len(parts) > 2 and parts[2].strip():
                printer = parts[2].strip()
                break
        except Exception:
            pass

    results = []
    for scan_path in scan_files:
        scan_name = os.path.basename(scan_path).replace(".png", "")
        print("  Analyzing %s..." % scan_name, flush=True)
        img = np.array(Image.open(scan_path), dtype=np.float32)
        res = analyze_scan(img, scan_name)
        if res is None:
            continue
        res["zooms"] = generate_scan_zooms(img, res)
        del res["_droplet_xs"]
        del res["_droplet_ys"]
        results.append(res)

    return {
        "folder": folder_path,
        "folder_name": folder_name,
        "printer": printer,
        "num_scans": len(results),
        "t_center_x": T_CENTER_X,
        "t_center_y": T_CENTER_Y,
        "scans": results,
    }


# ── HTML Template ─────────────────────────────────────────────────────
# Split into parts to stay within limits

HTML_TEMPLATE = (
    # --- Part 1: Head + CSS ---
    r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Rough Alignment Analyzer</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',Tahoma,sans-serif;background:#0d1117;color:#c9d1d9;padding:20px}
h1{color:#58a6ff;margin-bottom:4px;font-size:22px}
h2{color:#79c0ff;margin:24px 0 10px 0;font-size:16px;border-bottom:1px solid #30363d;padding-bottom:6px}
.subtitle{color:#8b949e;font-size:13px;margin-bottom:16px}
.input-row{display:flex;gap:8px;margin-bottom:16px;align-items:center}
.input-row input{flex:1;padding:8px 12px;font-size:14px;background:#161b22;border:1px solid #30363d;color:#c9d1d9;border-radius:6px;font-family:'Consolas',monospace}
.input-row input:focus{outline:none;border-color:#58a6ff}
.input-row button{padding:8px 18px;background:#238636;color:#fff;border:none;border-radius:6px;font-size:14px;cursor:pointer;font-weight:600;white-space:nowrap}
.input-row button:hover{background:#2ea043}
.status{padding:8px 14px;background:#161b22;border:1px solid #30363d;border-radius:6px;font-size:13px;margin-bottom:16px;color:#8b949e;display:flex;flex-wrap:wrap;gap:12px}
.status b{color:#c9d1d9}
table{width:100%;border-collapse:collapse;margin-bottom:16px;font-size:13px}
th{background:#161b22;color:#58a6ff;text-align:left;padding:8px 10px;border-bottom:2px solid #30363d;white-space:nowrap}
td{padding:6px 10px;border-bottom:1px solid #21262d;white-space:nowrap}
tr:hover td{background:#161b22}
.num{text-align:right;font-family:'Consolas',monospace}
.flag{color:#f85149;font-weight:600}
.ok-val{color:#3fb950}
.warn-val{color:#d29922}
.zoom-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px;margin-bottom:16px}
.zoom-card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px}
.zoom-card .zt{font-weight:600;color:#58a6ff;margin-bottom:6px;font-size:13px}
.zoom-card .zi{font-size:11px;color:#8b949e;margin-bottom:8px;font-family:'Consolas',monospace}
.zoom-card img{max-width:100%;border:1px solid #30363d;border-radius:4px;image-rendering:pixelated}
.scan-section{background:#0d1117;border:1px solid #21262d;border-radius:8px;padding:16px;margin-bottom:20px}
.scan-header{font-size:15px;font-weight:700;color:#58a6ff;margin-bottom:10px}
.scan-stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:8px;margin-bottom:12px}
.sc{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:8px 12px}
.sc .sl{font-size:11px;color:#8b949e;margin-bottom:2px}
.sc .sv{font-size:16px;font-weight:600;font-family:'Consolas',monospace}
.sc .su{font-size:11px;color:#8b949e}
#export-bar{display:none;margin-bottom:16px;gap:8px;flex-wrap:wrap}
#export-bar.show{display:flex}
.export-btn{padding:6px 14px;background:#30363d;color:#c9d1d9;border:1px solid #484f58;border-radius:6px;font-size:13px;cursor:pointer;font-weight:500}
.export-btn:hover{background:#484f58}
#loading{display:none;color:#58a6ff;padding:20px;text-align:center;font-size:15px}
.spinner{display:inline-block;width:20px;height:20px;border:3px solid #30363d;border-top:3px solid #58a6ff;border-radius:50%;animation:spin .8s linear infinite;margin-right:10px;vertical-align:middle}
@keyframes spin{to{transform:rotate(360deg)}}
#error{display:none;padding:10px 14px;background:#161b22;border:1px solid #f85149;border-radius:6px;color:#f85149;margin-bottom:16px;font-size:13px}
#results{display:none}
</style>
</head>
<body>
<h1>Rough Alignment Scan Analyzer</h1>
<p class="subtitle">Paste the path to a rough alignment log folder and click Analyze</p>
<div class="input-row">
  <input type="text" id="pathInput" placeholder="C:\Users\...\log-RD2.26.387255" autofocus />
  <button onclick="runAnalysis()">Analyze</button>
</div>
<div id="export-bar">
  <button class="export-btn" onclick="downloadHTML()">&#128196; HTML Report</button>
  <button class="export-btn" onclick="downloadCSV()">&#128202; CSV</button>
  <button class="export-btn" onclick="copyText()">&#128206; Copy to Clipboard</button>
</div>
<div id="loading"><span class="spinner"></span> Analyzing scans &mdash; this may take a minute&hellip;</div>
<div id="error"></div>
<div id="results"></div>
"""

    # --- Part 2: JavaScript ---
    + r"""<script>
const pathInput = document.getElementById('pathInput');
pathInput.addEventListener('keydown', e => { if (e.key === 'Enter') runAnalysis(); });
let lastData = null;

async function runAnalysis() {
  const p = pathInput.value.trim();
  if (!p) return;
  document.getElementById('loading').style.display = 'block';
  document.getElementById('results').style.display = 'none';
  document.getElementById('error').style.display = 'none';
  document.getElementById('export-bar').classList.remove('show');
  try {
    const resp = await fetch('/analyze', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({path: p})
    });
    const data = await resp.json();
    if (data.error) throw new Error(data.error);
    lastData = data;
    renderResults(data);
  } catch (e) {
    document.getElementById('error').textContent = 'Error: ' + e.message;
    document.getElementById('error').style.display = 'block';
  }
  document.getElementById('loading').style.display = 'none';
}

function esc(s) { const d = document.createElement('div'); d.textContent = s; return d.innerHTML; }
function cv(val, lo, hi) { const a = Math.abs(val); return a <= lo ? 'ok-val' : a <= hi ? 'warn-val' : 'flag'; }

function renderResults(r) {
  const el = document.getElementById('results');
  el.style.display = 'block';
  document.getElementById('export-bar').classList.add('show');
  let h = '';

  h += '<div class="status">';
  h += '<span>Folder: <b>' + esc(r.folder_name) + '</b></span>';
  if (r.printer) h += '<span>Printer: <b>' + esc(r.printer) + '</b></span>';
  h += '<span>Scans: <b>' + r.num_scans + '</b></span>';
  h += '<span>T-Center: <b>(' + r.t_center_x + ', ' + r.t_center_y + ')</b></span>';
  h += '</div>';

  // Table 1: Y Rotation - Linear Fit
  h += '<h2>1) Y Rotation \u2014 Linear Fit <span style="font-weight:normal;color:#8b949e">(X_dev \u00d7 70 = degrees)</span></h2>';
  h += '<table><tr><th>Head</th><th class="num">X top fit</th><th class="num">X bot fit</th><th class="num">X dev (px)</th><th class="num">Rotation (\u00b0)</th></tr>';
  for (const s of r.scans) {
    h += '<tr><td><b>' + esc(s.scan_name) + '</b></td>';
    h += '<td class="num">' + s.x_top_fit.toFixed(2) + '</td>';
    h += '<td class="num">' + s.x_bot_fit.toFixed(2) + '</td>';
    h += '<td class="num">' + s.x_dev_fit_px.toFixed(2) + '</td>';
    h += '<td class="num ' + cv(s.rot_fit_deg, 100, 500) + '">' + s.rot_fit_deg.toFixed(1) + '</td></tr>';
  }
  h += '</table>';

  // Table 2: Y Rotation - Raw
  h += '<h2>2) Y Rotation \u2014 Raw Top-to-Bottom <span style="font-weight:normal;color:#8b949e">(X_dev \u00d7 70 = degrees)</span></h2>';
  h += '<table><tr><th>Head</th><th class="num">X first</th><th class="num">Y first</th><th class="num">X last</th><th class="num">Y last</th><th class="num">X dev (px)</th><th class="num">Rot (\u00b0)</th></tr>';
  for (const s of r.scans) {
    h += '<tr><td><b>' + esc(s.scan_name) + '</b></td>';
    h += '<td class="num">' + s.x_first.toFixed(2) + '</td>';
    h += '<td class="num">' + s.y_first + '</td>';
    h += '<td class="num">' + s.x_last.toFixed(2) + '</td>';
    h += '<td class="num">' + s.y_last + '</td>';
    h += '<td class="num">' + s.x_dev_raw_px.toFixed(2) + '</td>';
    h += '<td class="num ' + cv(s.rot_raw_deg, 100, 500) + '">' + s.rot_raw_deg.toFixed(1) + '</td></tr>';
  }
  h += '</table>';

  // Table 3: Y Offset
  h += '<h2>3) Y Offset \u2014 Nozzle 0 from T-Center <span style="font-weight:normal;color:#8b949e">(dY \u00d7 20 = degrees)</span></h2>';
  h += '<table><tr><th>Head</th><th class="num">dY (px)</th><th class="num">dY (\u00b0)</th></tr>';
  for (const s of r.scans) {
    h += '<tr><td><b>' + esc(s.scan_name) + '</b></td>';
    h += '<td class="num">' + s.n0_dy_px.toFixed(1) + '</td>';
    h += '<td class="num ' + cv(s.n0_dy_deg, 100, 500) + '">' + s.n0_dy_deg.toFixed(1) + '</td></tr>';
  }
  h += '</table>';

  // Table 4: X Offset
  h += '<h2>4) X Offset \u2014 Nozzle 0 from T-Center <span style="font-weight:normal;color:#8b949e">(dX \u00d7 0.007 = mm)</span></h2>';
  h += '<table><tr><th>Head</th><th class="num">dX (px)</th><th class="num">dX (mm)</th></tr>';
  for (const s of r.scans) {
    h += '<tr><td><b>' + esc(s.scan_name) + '</b></td>';
    h += '<td class="num">' + s.n0_dx_px.toFixed(2) + '</td>';
    h += '<td class="num ' + cv(s.n0_dx_mm, 0.05, 0.2) + '">' + s.n0_dx_mm.toFixed(4) + '</td></tr>';
  }
  h += '</table>';

  // Per-scan zoom images
  h += '<h2>500% Zoom \u2014 Droplet Detail</h2>';
  for (const s of r.scans) {
    if (!s.zooms) continue;
    h += '<div class="scan-section">';
    h += '<div class="scan-header">' + esc(s.scan_name) + ' \u2014 ' + s.peaks + ' droplets detected</div>';
    h += '<div class="scan-stats">';
    h += '<div class="sc"><div class="sl">X Offset</div><div class="sv">' + s.n0_dx_mm.toFixed(4) + ' <span class="su">mm</span></div></div>';
    h += '<div class="sc"><div class="sl">Y Offset</div><div class="sv">' + s.n0_dy_deg.toFixed(1) + ' <span class="su">\u00b0</span></div></div>';
    h += '<div class="sc"><div class="sl">Rotation (fit)</div><div class="sv">' + s.rot_fit_deg.toFixed(1) + ' <span class="su">\u00b0</span></div></div>';
    h += '<div class="sc"><div class="sl">Rotation (raw)</div><div class="sv">' + s.rot_raw_deg.toFixed(1) + ' <span class="su">\u00b0</span></div></div>';
    h += '</div>';
    h += '<div class="zoom-grid">';
    for (const pos of ['top', 'center', 'bottom']) {
      const z = s.zooms[pos];
      if (!z) continue;
      h += '<div class="zoom-card">';
      h += '<div class="zt">' + esc(z.label) + '</div>';
      h += '<div class="zi">X=' + z.x.toFixed(2) + ', Y=' + z.y + '</div>';
      h += '<img src="data:image/png;base64,' + z.b64 + '" />';
      h += '</div>';
    }
    h += '</div></div>';
  }
  el.innerHTML = h;
}

function getFolderName() { return lastData ? (lastData.folder_name || 'Report') : 'Report'; }

function downloadBlob(content, filename, mime) {
  const blob = new Blob([content], {type: mime + ';charset=utf-8'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a'); a.href = url; a.download = filename;
  document.body.appendChild(a); a.click(); document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function downloadHTML() {
  if (!lastData) return;
  const css = document.querySelector('style').textContent;
  const body = document.getElementById('results').innerHTML;
  const full = '<!DOCTYPE html><html><head><meta charset="UTF-8"><title>Rough Alignment Report</title><style>' +
    css + '</style></head><body><h1>Rough Alignment Report</h1>' +
    '<p style="color:#8b949e;font-size:12px;margin-bottom:16px">Generated: ' + new Date().toLocaleString() + '</p>' +
    body + '</body></html>';
  downloadBlob(full, getFolderName() + '_rough_alignment.html', 'text/html');
}

function downloadCSV() {
  if (!lastData) return;
  let csv = 'Scan,Droplets,dX(px),dX(mm),dY(px),dY(deg),Xtop,Xbot,XdevFit(px),RotFit(deg),Xfirst,Yfirst,Xlast,Ylast,XdevRaw(px),RotRaw(deg)\n';
  for (const s of lastData.scans) {
    csv += [s.scan_name,s.peaks,s.n0_dx_px,s.n0_dx_mm,s.n0_dy_px,s.n0_dy_deg,
            s.x_top_fit,s.x_bot_fit,s.x_dev_fit_px,s.rot_fit_deg,
            s.x_first,s.y_first,s.x_last,s.y_last,s.x_dev_raw_px,s.rot_raw_deg].join(',') + '\n';
  }
  downloadBlob(csv, getFolderName() + '_rough_alignment.csv', 'text/csv');
}

function copyText() {
  if (!lastData) return;
  const text = document.getElementById('results').innerText;
  navigator.clipboard.writeText(text).then(() => {
    const btn = event.target;
    const orig = btn.textContent;
    btn.textContent = '\u2713 Copied!';
    setTimeout(() => btn.textContent = orig, 2000);
  });
}
</script>
</body>
</html>"""
)


# ── HTTP Server ───────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML_TEMPLATE.encode("utf-8"))

    def do_POST(self):
        if self.path == "/analyze":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            folder = body.get("path", "").strip().strip('"').strip("'")
            try:
                result = analyze_folder(folder)
                self._json_response(200, result)
            except Exception as ex:
                self._json_response(200, {"error": str(ex)})
        else:
            self.send_response(404)
            self.end_headers()

    def _json_response(self, code, obj):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(obj).encode("utf-8"))

    def log_message(self, fmt, *args):
        pass


def main():
    server = HTTPServer(("127.0.0.1", PORT), Handler)
    url = "http://127.0.0.1:%d" % PORT
    print("Rough Alignment Analyzer running at %s" % url)
    print("Press Ctrl+C to quit.\n")
    threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()
