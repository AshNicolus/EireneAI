# Emotion Detector

This repository contains a simple emotion detection pipeline.

## Project structure

- `data/`: training and test datasets
- `src/`: preprocessing, feature engineering, model training, prediction, and uncertainty estimation
- `outputs/`: generated outputs such as predictions

## Getting Started

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Train models (expects `data/train.csv` with columns including `journal_text`, `emotional_state`, and `intensity`):

```bash
python src/train.py --input data/train.csv --emotion-model outputs/emotion_model.joblib --intensity-model outputs/intensity_model.joblib
```

3. Generate predictions (expects `data/test.csv` with `journal_text` and metadata columns):

```bash
python src/predict.py --input data/test.csv --emotion-model outputs/emotion_model.joblib --intensity-model outputs/intensity_model.joblib --output outputs/predictions.csv
```
