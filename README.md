# Ransomware Detection Using Behavioral Machine Learning

Project to detect ransomware-like behavior using synthetic behavioral telemetry and three ML approaches: Isolation Forest (anomaly detection), Autoencoder (neural reconstruction), and Random Forest (supervised baseline).

## Project structure

- `data/` - contains synthetic dataset generator and sample CSV
- `models/` - saved model artifacts (created after training)
- `outputs/` - generated plots and evaluation artifacts
- `src/` - core scripts
  - `data_generator.py` - generates labeled synthetic dataset
  - `data_processing.py` - preprocessing and EDA
  - `models.py` - model definitions and training helpers
  - `train_and_eval.py` - orchestrates training and evaluation
  - `utils.py` - plotting helpers
- `streamlit_app.py` - Streamlit GUI for uploading CSV and running detection
- `requirements.txt` - Python dependencies

## Quick start

1. Create a Python environment (recommended):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Generate synthetic data:

```powershell
python src/data_generator.py --output data/synthetic_ransomware.csv --n 5000
```

3. Train models and evaluate:

```powershell
python src/train_and_eval.py --data data/synthetic_ransomware.csv
```

4. Run the Streamlit GUI:

```powershell
streamlit run streamlit_app.py
```

## Notes

- The dataset is synthetic and intended for demonstration and development only.
- The Streamlit app accepts a CSV with the same columns as the generated dataset.
