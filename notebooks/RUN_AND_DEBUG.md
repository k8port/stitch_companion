# Running and Debugging `stitch-companion.ipynb`

A comprehensive guide to executing, validating, and troubleshooting the cross-stitch pattern-generation notebook at [notebooks/stitch-companion.ipynb](notebooks/stitch-companion.ipynb).

---

## 1. Environment Setup

### 1.1 Python environment

The repo includes a pre-built virtual environment at [jlab-env/](jlab-env/).

```bash
# from repo root
source jlab-env/bin/activate
```

### 1.2 Required packages

The first cell installs/imports dependencies. If a fresh kernel is missing packages, uncomment and run the `%pip install` lines in **Cell 1**:

```python
%pip install --upgrade pip
%pip install Pillow scikit-learn colormath opencv-python pandas matplotlib
```

### 1.3 Known compatibility shim

`colormath` calls the deprecated `numpy.asscalar`. Cell 1 patches it:

```python
if not hasattr(np, 'asscalar'):
    setattr(np, "asscalar", lambda a: a.item())
```

Do **not** remove this — `delta_e_cie2000` will crash on NumPy ≥ 1.23 without it.

### 1.4 Kernel selection in VS Code

1. Open the notebook.
2. Click the kernel picker (top-right).
3. Choose the interpreter from `jlab-env/bin/python` (Python 3.13).

---

## 2. Notebook Structure

The notebook is organized into **9 stages**. Markdown headers separate stages, so the VS Code outline (`Cmd+Shift+O`) and sticky-scroll header give you a table of contents.

| Stage                              | Position | Cells                                                                                             | Purpose                                                                                                         |
| ---------------------------------- | -------: | ------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| 1. Setup                           |      top | imports (incl. `cv2`), `minimumOf`, constants, `save_image`                                       | Bootstraps environment; defines `np.asscalar` shim, sizing constants, and the file-save utility                 |
| 2. Image loading & sizing          |          | `sizingToRatio`, `load_and_resize_image`, `get_number_of_pixels`, `get_unique_color_count`        | Aspect-preserving resize to `MAX_WIDTH × MAX_HEIGHT`, snapped to `GRID_SIZE` multiples                          |
| 3. Quantization                    |          | `quantize_image`                                                                                  | KMeans clustering → `(quantized_image, labels, palette_list)`; pixels cast to `float64` to avoid uint8 overflow |
| 4. Thread library & color matching |          | `load_threads`, `closest_color`, `map_colors_to_thread`, `symbol_dict_create`                     | Loads DMC RGB table, maps each centroid via CIE-Lab Δ E2000, assigns a printable symbol per thread              |
| 5. Background segmentation         |          | `detect_bg_color`, `color_based_segmentation`                                                     | Samples border pixels in HSV; returns a foreground-only PIL image (used by Driver B)                            |
| 6. Output rendering                |          | `apply_palette_to_image`, `generate_legend`, `generate_pattern_grid`, `generate_pattern_grid_mag` | Reapplies DMC palette to image, draws legend, paginates pattern grid (with optional magnification)              |
| 7. Driver A                        |          | minimal run                                                                                       | End-to-end on one image with `num_colors=18`. Produces mapped image + legend                                    |
| 8. Driver B                        |          | full run                                                                                          | Background removal + quantize + DMC map + magnified paginated pattern                                           |
| 9. Sandbox                         |   bottom | `find_palette_match`, `color_based_segmentation_bg`, multi-image cv2 exploration, empty scratch   | Exploratory / unused-by-drivers code. **`cv2.imshow` calls here block the kernel** — skip during Run All        |

### 2.1 Function reference

| Function                                                   | Stage | Purpose                                                                 |
| ---------------------------------------------------------- | ----: | ----------------------------------------------------------------------- |
| `minimumOf(a, b)`                                          |     1 | Safe `min()` with `TypeError` handling                                  |
| `save_image(image, path)`                                  |     1 | `os.makedirs` + `image.save`                                            |
| `sizingToRatio(w, h)`                                      |     2 | Computes target dimensions preserving aspect ratio                      |
| `load_and_resize_image(image)`                             |     2 | LANCZOS resize, snaps to `GRID_SIZE` multiples                          |
| `get_number_of_pixels(image)`                              |     2 | Returns `(width, height, total_pixels)`                                 |
| `get_unique_color_count(image)`                            |     2 | Counts unique RGB triples                                               |
| `quantize_image(image, num_colors)`                        |     3 | KMeans clustering → `(quantized_image, labels, palette_list)`           |
| `load_threads(csv_file)`                                   |     4 | Parses `dmc_colors.csv` → `{"floss: name": (r,g,b)}`                    |
| `closest_color(target_rgb, library)`                       |     4 | CIE-Lab Δ E2000 nearest match                                           |
| `map_colors_to_thread(palette, library)`                   |     4 | Maps centroids to DMC threads; `'UNMAPPED'` fallback                    |
| `symbol_dict_create(dmc, mapped)`                          |     4 | Builds `symbol_map` (rgb → glyph) and `pattern_floss` (name → rgb)      |
| `detect_bg_color(image, n_clusters)`                       |     5 | Samples border pixels, KMeans in HSV                                    |
| `color_based_segmentation(image, tol)`                     |     5 | PIL-in / PIL-out background removal with morphology clean-up            |
| `apply_palette_to_image(image, labels, mapped, filename)`  |     6 | Maps pixels to DMC RGB, saves to `images/output/`                       |
| `generate_legend(mapped, symbol_map, filename)`            |     6 | PIL canvas with color square + name + symbol; saves to `images/legend/` |
| `generate_pattern_grid(image, symbol_map, GRID_SIZE, ...)` |     6 | Per-cell most-common-color → glyph; paginates to `images/pattern/`      |
| `generate_pattern_grid_mag(..., magnification_factor)`     |     6 | Same with scaled cells/font for printable patterns                      |
| `find_palette_match(original, mapped)`                     |     9 | (Sandbox) Euclidean nearest in mapped thread set — unused               |
| `color_based_segmentation_bg(image_path)`                  |     9 | (Sandbox) Blocking `cv2.imshow` foreground preview                      |

---

## 3. Layout History — Why This Order

The notebook was reorganized to fix five issues that made `Restart Kernel → Run All` brittle:

1. **Constants drift.** The original layout defined `MAX_WIDTH/MAX_HEIGHT/GRID_SIZE` in two places (the constants cell *and* inside an exploratory cell at the bottom). Whichever ran last won. → Now defined exactly once, in stage 1.
2. **Hidden imports.** `import cv2` (and its `%pip install`) used to live inside the `detect_bg_color` cell, so any cell using cv2 failed on a fresh kernel until that cell ran. → All third-party imports now live in the cell 1 imports block.
3. **Helpers after their first caller.** Driver A originally ran *before* the pattern-grid and segmentation helpers were defined. → Drivers are now isolated at the bottom (stages 7 & 8) after all helpers.
4. **Dead/blocking code in the hot path.** `find_palette_match` (unused) and `color_based_segmentation_bg` (blocking `cv2.imshow`) were interleaved with pipeline cells. → Quarantined in stage 9.
5. **No navigation anchors.** Every cell was code, so the VS Code outline was empty. → Markdown headers per stage now populate the outline and sticky-scroll header.

After the reorder, **`Restart Kernel → Run All` through stage 8 produces both pipeline outputs** with no hidden ordering traps. Stage 9 is opt-in.

### 3.1 Outstanding follow-ups (not yet applied)

- **Hard-coded absolute paths.** Drivers and `apply_palette_to_image` / `generate_legend` / `generate_pattern_grid*` still use `/Users/dk8furia/...`. Replace with paths relative to the notebook (e.g. `Path.cwd().parent / 'images' / 'output'`) — this eliminates the most common "nothing got saved" debugging session.
- **`find_palette_match` is unused.** Either wire it into a driver or delete from stage 9.

---

## 4. Execution Order

### 4.1 Cold start (full pipeline)

`Restart Kernel → Run All` works end-to-end through **stage 8** (skip stage 9):

```txt
Stage 1 (Setup) ──► Stage 2 (Loading) ──► Stage 3 (Quantize)
   ──► Stage 4 (Threads) ──► Stage 5 (Segmentation)
   ──► Stage 6 (Rendering) ──► Stage 7 (Driver A) ──► Stage 8 (Driver B)
```

Driver A runs first and produces output + legend without segmentation. Driver B runs immediately after with segmentation enabled, `num_colors=31`, and a magnified paginated pattern.

### 4.2 Quick re-run after editing a function

After editing any helper, re-run that cell **plus** the relevant driver (stage 7 or 8). The kernel keeps the old binding otherwise.

### 4.3 Run only one driver

- **Driver A only** → run stages 1–4 + stage 6 + stage 7. (Stage 5 segmentation is unused by Driver A.)
- **Driver B only** → run stages 1–6 + stage 8.

### 4.4 Validation checkpoints

|  After stage | Expected observable                                                                                                                            |
| -----------: | ---------------------------------------------------------------------------------------------------------------------------------------------- |
|            1 | Imports succeed, `Maximum dimension is 180` printed                                                                                            |
|            2 | Functions defined; no output unless called                                                                                                     |
|            3 | `quantize_image` defined                                                                                                                       |
|            4 | Thread library + symbol-mapping helpers defined                                                                                                |
|            5 | `detect_bg_color`, `color_based_segmentation` defined                                                                                          |
|            6 | All output-rendering helpers defined                                                                                                           |
| 7 (Driver A) | `original size`, `resized size`, KMeans inertia, palette list, closest-thread for steel blue, **legend window opens**, PNG in `images/output/` |
| 8 (Driver B) | foreground window, quantized image, legend window, paginated PNGs in `images/pattern/`                                                         |

---

## 5. Running Inside VS Code

| Action            | Shortcut                              |
| ----------------- | ------------------------------------- |
| Run current cell  | `Shift+Enter`                         |
| Run all cells     | Notebook toolbar → **Run All**        |
| Run all above     | Cell hover → **Execute Above Cells**  |
| Restart kernel    | Toolbar → **Restart**                 |
| Clear all outputs | Toolbar → `…` → **Clear All Outputs** |

For a clean reproducible run: **Restart Kernel → Run All**, then stop before stage 9 (its `cv2.imshow` calls block the kernel).

---

## 6. Debugging Workflows

### 6.1 Inline debugging (VS Code Jupyter)

1. Place a breakpoint in the cell margin.
2. Click the bug icon (▷ next to the run button) → **Debug Cell**.
3. Use the Debug toolbar: step over `F10`, step into `F11`, continue `F5`.

### 6.2 IPython debugger after an exception

Add a new cell after a failure:

```python
%debug
```

Then use `u`/`d`/`p var` at the `ipdb>` prompt.

### 6.3 Programmatic breakpoints

Insert anywhere in a cell:

```python
import pdb; pdb.set_trace()
# or, on Python 3.7+:
breakpoint()
```

### 6.4 Tracing KMeans / colormath

Useful diagnostic snippets:

```python
print(palette)              # cluster centroids
print(len(set(map(tuple, palette))))  # are centroids actually distinct?
print(palette_colors[:5])   # mapped DMC entries
print(key_map)              # rgb → glyph
```

### 6.5 Visualizing intermediate images

```python
resized_image.show()
quantized_image.show()
foreground.show()
```

Or inline:

```python
import matplotlib.pyplot as plt
plt.imshow(np.array(quantized_image))
plt.axis('off'); plt.show()
```

---

## 7. Common Issues and Fixes

| Symptom                                                      | Cause                                            | Fix                                                                                                             |
| ------------------------------------------------------------ | ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- |
| `AttributeError: module 'numpy' has no attribute 'asscalar'` | NumPy ≥ 1.23, colormath unpatched                | Re-run the **stage 1 imports cell** (defines the shim)                                                          |
| `ValueError: n_samples=N should be >= n_clusters`            | `num_colors` larger than image pixels            | Lower `num_colors` or use a larger image                                                                        |
| `RuntimeWarning: overflow encountered in matmul` from KMeans | uint8 pixel input                                | Already handled — pixels cast to `float64` in `quantize_image` (stage 3)                                        |
| `cv2.imshow` window hangs / kernel "busy"                    | `waitKey(0)` blocks until key press              | Focus the OpenCV window and press any key. Skip stage 9 during **Run All**                                      |
| `NameError: cv2 is not defined`                              | Stage 1 imports cell wasn't run                  | Re-run stage 1 — `import cv2` lives there now                                                                   |
| `IOError: cannot open resource` for `arial.ttf`              | Font missing on macOS                            | Already handled — falls back to `ImageFont.load_default()`                                                      |
| `FileNotFoundError: dmc_colors.csv`                          | Hard-coded path                                  | Update absolute paths in Drivers A and B to your repo location, or use `Path.cwd().parent / 'dmc_colors.csv'`   |
| Output PNGs not appearing                                    | Hard-coded output paths point to `dk8furia` user | Edit `apply_palette_to_image`, `generate_legend`, and `generate_pattern_grid*` (stage 6) to use a relative path |
| `image.show()` opens nothing                                 | macOS "Preview" not associated                   | Use `IPython.display.display(image)` instead                                                                    |
| KMeans non-deterministic results                             | `random_state` not set                           | Already fixed (`random_state=42`) — confirm `quantize_image` wasn't edited                                      |
| Stale function definition after edit                         | Kernel cached old binding                        | Re-run the edited cell **and** the driver                                                                       |

---

## 8. Logging and Diagnostics

The notebook uses `print()` for visibility. Key diagnostic prints:

- `quantize_image` (stage 3): `KMeans inertia` (lower = tighter clusters), `Palette list` (RGB triples)
- `get_unique_color_count` (stage 2): `Unique colors` count
- Drivers A & B (stages 7, 8): `original size`, `resized size`
- `detect_bg_color` (stage 5): `Image shape`, `Border pixels shape`

To silence repetitive prints during debugging, wrap call sites:

```python
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    quantized_image, labels, palette = quantize_image(resized_image, num_colors)
```

---

## 9. Repro Checklist

- [ ] `jlab-env` activated, kernel selected
- [ ] `dmc_colors.csv` exists at repo root
- [ ] Input image exists at the path used in the driver cell (default: `images/sailor-1.jpeg`)
- [ ] `images/output/`, `images/legend/`, `images/pattern/` writable
- [ ] Stage 1 imports cell ran without errors
- [ ] Constants in stage 1 match the desired pattern size
- [ ] `num_colors` in driver cell is realistic (typically 12–40)

---

## 10. Related Files

- [notebooks/stitch-companion.ipynb](notebooks/stitch-companion.ipynb) — the notebook
- [notebooks/run_checklist.adoc](notebooks/run_checklist.adoc) — author's run checklist
- [dmc_colors.csv](dmc_colors.csv) — DMC thread reference data
- [scripts/](scripts/) — standalone R&D variants of the same pipeline
