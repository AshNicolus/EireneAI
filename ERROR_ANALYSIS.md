# Error Analysis

## Case 1 — Short Text

- **Text:** “okay”
- **Problem:** insufficient signal
- **Fix:** rely more on metadata

## Case 2 — Contradiction

- **Text:** “calm but uneasy”
- **Problem:** mixed signals
- **Fix:** detect contradiction → reduce confidence

## Case 3 — Noisy Language

- **Text:** “idk tbh”
- **Problem:** weak semantic meaning
- **Fix:** metadata weighting

## Case 4 — Label Noise

- **Text:** Same text → different labels
- **Fix:** smoothing / confidence threshold
