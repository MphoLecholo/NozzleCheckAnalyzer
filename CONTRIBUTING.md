# Contributing to Rough Alignment Scan Analyzer

Thank you for your interest in contributing! This guide covers the development setup, testing workflow, and CI/CD pipeline.

---

## Development Setup

### Prerequisites

- **Python 3.10+** (tested on 3.10, 3.11, 3.12)
- **Git**

### Clone and Install

```bash
git clone https://github.com/MphoLecholo/NozzleCheckAnalyzer.git
cd NozzleCheckAnalyzer
python -m pip install numpy Pillow scipy pytest
```

### Verify Setup

```bash
# Check syntax
python -c "import ast; ast.parse(open('RoughAlignmentAnalyzer.py').read()); print('OK')"

# Run tests
python -m pytest test_rough_alignment.py -v
```

You should see **43 passed** with no failures.

---

## Project Structure

```
NozzleCheckAnalyzer/
├── RoughAlignmentAnalyzer.py        # Main app (analysis engine + HTTP server + frontend)
├── test_rough_alignment.py          # Unit tests (43 tests, synthetic data, no real images needed)
├── Run_RoughAlignmentAnalyzer.bat   # Windows launcher
├── README_RoughAlignment.md         # User documentation
├── CONTRIBUTING.md                  # This file
├── .github/workflows/test.yml      # CI/CD pipeline
└── .gitignore
```

All application code lives in a single file (`RoughAlignmentAnalyzer.py`). The file has three sections:

1. **Analysis Engine** (lines 38–200) — Pure functions: `interpolate_ref_line`, `interpolate_ref_band`, `find_dip_center`, `analyze_scan`, `generate_zoom_image`, `generate_scan_zooms`, `analyze_folder`
2. **HTML Template** (lines 240–470) — Inline HTML/CSS/JS served to the browser
3. **HTTP Server** (lines 475–536) — `Handler` class and `main()` entry point

---

## Running Tests

### Full Suite

```bash
python -m pytest test_rough_alignment.py -v
```

### Single Test Class

```bash
python -m pytest test_rough_alignment.py::TestInterpolateRefLine -v
python -m pytest test_rough_alignment.py::TestAnalyzeScan -v
```

### Single Test

```bash
python -m pytest test_rough_alignment.py::TestFindDipCenter::test_symmetric_dip_at_band_center -v
```

### With Coverage (optional)

```bash
python -m pip install pytest-cov
python -m pytest test_rough_alignment.py --cov=RoughAlignmentAnalyzer --cov-report=term-missing
```

### Test Categories

| Test Class | Count | What It Covers |
|---|---|---|
| `TestInterpolateRefLine` | 6 | Single-row ref line interpolation: values, boundaries, immutability |
| `TestInterpolateRefBand` | 4 | Vectorized batch interpolation: correctness vs row-by-row, shape |
| `TestFindDipCenter` | 5 | Dark dip centroid: symmetric, known position, uniform, ref-line adjacency, edges |
| `TestAnalyzeScan` | 8 | Full scan pipeline: blank image, synthetic droplets, slope, unit conversions, output keys |
| `TestGenerateZoomImage` | 5 | Zoom crops: valid PNG, bounds, edge clamping, zoom factor, uniform input |
| `TestGenerateScanZooms` | 6 | Orchestrator: three keys, correct index mapping, empty input, valid output |
| `TestAnalyzeFolder` | 5 | Integration: missing dir, empty dir, synthetic scan, printer CSV parsing |
| `TestConstants` | 4 | Sanity checks on constant relationships |

All tests use synthetic numpy arrays — **no real scan images are needed**. The full suite runs in ~6 seconds.

---

## CI/CD Pipeline

### How It Works

The GitHub Actions workflow (`.github/workflows/test.yml`) runs automatically on:

- **Push** to any branch modifying `RoughAlignmentAnalyzer.py`, `test_rough_alignment.py`, or the workflow file
- **Pull requests** touching the same files
- **Manual trigger** via the Actions tab (`workflow_dispatch`)

### Jobs

| Job | What It Does |
|---|---|
| `test` | Runs `pytest` across a 6-cell matrix: Ubuntu + Windows × Python 3.10, 3.11, 3.12 |
| `lint` | Runs `flake8` on source and test files (max line length 120) |

### Checking CI Status

After pushing, check the status at:
```
https://github.com/MphoLecholo/NozzleCheckAnalyzer/actions
```

The CI badge in `README_RoughAlignment.md` shows the current status:

![CI](https://github.com/MphoLecholo/NozzleCheckAnalyzer/actions/workflows/test.yml/badge.svg)

### Running CI Checks Locally

Before pushing, you can replicate what CI does:

```bash
# 1. Syntax check
python -c "import ast; ast.parse(open('RoughAlignmentAnalyzer.py').read()); print('OK')"

# 2. Lint (install flake8 first: pip install flake8)
flake8 RoughAlignmentAnalyzer.py --max-line-length=120 --ignore=E501,W503,E303
flake8 test_rough_alignment.py --max-line-length=120 --ignore=E501,W503,E303

# 3. Tests
python -m pytest test_rough_alignment.py -v
```

All three must pass before a PR will be merged.

---

## Making Changes

### Adding or Modifying Analysis Logic

1. Edit the relevant function in `RoughAlignmentAnalyzer.py`
2. Add or update tests in `test_rough_alignment.py`
3. Run the test suite locally
4. Test manually with a real scan folder if available:
   ```bash
   python RoughAlignmentAnalyzer.py
   # Open http://127.0.0.1:8788, paste a log folder path, click Analyze
   ```

### Adding a New Analysis Function

1. Add the function in the **Analysis Engine** section of `RoughAlignmentAnalyzer.py`
2. Add a corresponding `TestYourFunction` class in `test_rough_alignment.py`
3. Use synthetic numpy arrays for test data (see `make_synthetic_image()` as an example)
4. Ensure all tests pass before committing

### Modifying the Frontend

The HTML/CSS/JS is embedded in the `HTML_TEMPLATE` string inside `RoughAlignmentAnalyzer.py`. To test frontend changes:

1. Start the server: `python RoughAlignmentAnalyzer.py`
2. Open `http://127.0.0.1:8788`
3. Modify the template, restart the server, and refresh the browser

### Key Constants

If you need to adjust detection parameters, these are defined at the top of `RoughAlignmentAnalyzer.py`:

| Constant | Current Value | Purpose |
|---|---|---|
| `BAND_LO, BAND_HI` | 1005, 1034 | X-range to search for droplet dips |
| `REF_LO, REF_HI` | 1024, 1025 | Reference line columns (interpolated out) |
| `Y0, Y1` | 453, 10908 | Vertical ROI for nozzle detection |
| `T_CENTER_X, T_CENTER_Y` | 1024.5, 533.0 | T-shape reference mark center |

Changing these may require updating `TestConstants` and other tests.

---

## Submitting a Pull Request

1. **Fork** the repository
2. Create a **feature branch**: `git checkout -b feature/my-improvement`
3. Make your changes and add tests
4. Run locally:
   ```bash
   python -m pytest test_rough_alignment.py -v   # all 43+ tests must pass
   flake8 RoughAlignmentAnalyzer.py --max-line-length=120 --ignore=E501,W503,E303
   ```
5. Commit with a descriptive message
6. Push and open a PR — CI will run automatically
7. Ensure the CI badge shows ✅ before requesting review

---

## Questions?

For questions about the analysis pipeline, constants, or image format, see `README_RoughAlignment.md`. For issues or feature requests, open a GitHub Issue.
