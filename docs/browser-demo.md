# Browser demo: export pipeline, model sizes, and Python-to-TypeScript parity

The interactive demo at [ts-impute.vercel.app](https://ts-impute.vercel.app)
(`web/`) runs all five imputers completely client-side in plain TypeScript with
zero backend servers and zero API keys.

## Export pipeline (`scripts/export_demo_data.py`)

Running `python scripts/export_demo_data.py` builds four deterministic JSON
artifacts in `web/src/data/`:

| File | Size (bytes) | Contents |
| --- | ---: | --- |
| `demo_windows.json` | 28,695 | 6 clean 240 h (10-day) windows from held-out 2013–2014, 2010–2012 Kalman parameters, `results/heldout.csv` summary |
| `parity_fixtures.json` | 24,524 | Python golden outputs & MAE/RMSE for 5 representative gaps (1 h, 6 h, 24 h, 72 h) |
| `weights_temp.json` | 1,279,106 | Trained `TEMP` masked-window MLP weights (`results/learned_TEMP.npz`) |
| `weights_pm25.json` | 1,279,107 | Trained `pm2.5` masked-window MLP weights (`results/learned_pm25.npz`) |

### Zero-leakage design

- **Held-out windows:** Every demo window starts at index `>= TRAIN_END`
  (`26304`, `2013-01-01 00:00`) and has zero native `NaN` readings. Neither the
  learned MLPs nor the exported Kalman variances ever saw 2013–2014.
- **Kalman parameters:** The `seasonal_level` state-space variances
  (`q_level`, `q_season`, `h`, period 24 h, 3 harmonics, `P0 = 1e4 I`) are
  fitted by maximum likelihood on the last 8,760 hours of the 2010–2012
  training split (`TEMP`: `q_level = 8.606e-3`, `q_season = 6.865e-7`,
  `h = 1.571e-4`; `pm2.5`: `q_level = 6.757e-2`, `q_season = 1.072e-6`,
  `h = 3.691e-8`). At interaction time, the browser standardises the observed
  points of the 240 h window and runs the exact 7-state Kalman filter + RTS
  smoother in < 2 ms without waiting on Nelder-Mead.
- **MLP weights:** Each trained `WindowMLP` has `window = 168`, `hidden = 256`,
  input dimension `3 * 168 + 6 = 510`, and `239,784` parameters
  (`W1: 510×256`, `b1: 256`, `W2: 256×256`, `b2: 256`, `W3: 256×168`, `b3: 168`).
  Tensors are stored as base64-encoded little-endian IEEE 754 `float32` buffers
  matching `results/learned_*.npz` bit-for-bit, then widened to `Float64Array`
  at decode time just like `LearnedImputer.load`. The Vite production bundle is
  2,589 kB raw (1,915 kB gzipped), dominated by the two 240k-parameter models.

## Python-to-TypeScript numerical parity

`web/test/imputers.test.ts` runs all five TypeScript imputers on the 5 golden
fixtures in `web/src/data/parity_fixtures.json` (127 hidden points across
1 h, 6 h, 24 h, and 72 h gaps on both `TEMP` and `pm2.5`) and compares every
hidden-point prediction and metric against the Python outputs.

Measured worst-case absolute difference across all 127 fixture points:

| Imputer / output | Max \|Python − TypeScript\| | CI assertion threshold |
| --- | ---: | ---: |
| `forwardFill` | `0` | `< 1e-12` |
| `linearInterpolation` | `1.42e-14` | `< 1e-12` |
| `cubicSpline` (Thomas algorithm) | `4.55e-13` | `< 1e-10` |
| `seasonalKalman` mean | `7.68e-11` | `< 1e-7` |
| `seasonalKalman` std | `3.20e-12` | `< 1e-7` |
| `learnedMlp` (239,784 params) | `2.84e-14` | `< 1e-11` |

The small `7.7e-11` difference in the Kalman smoother mean comes solely from
Gaussian elimination pivot ordering vs LAPACK `dgesv` inside the 7×7 RTS gain
solve `Pp^{-1} (T Pf)`.

## Rebuilding locally

```bash
python scripts/export_demo_data.py
cd web
npm ci
npm run typecheck
npm test
npm run build
```
