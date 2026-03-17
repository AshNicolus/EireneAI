# Edge Plan

## Goals

- Use lightweight models (TF-IDF + LogisticRegression)
- Target latency < 100ms on edge/mobile devices
- Convert models to ONNX for mobile compatibility
- Apply quantization for optimization
- Accept a small accuracy drop in exchange for speed and efficiency

## Notes

- Prioritize deterministic inference behavior across platforms.
- Design the pipeline so that core preprocessing (TF-IDF + metadata scaling) is compatible with ONNX conversion.
