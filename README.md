# AI-Based Predictive Maintenance System Using TensorFlow LSTM

## 1. Project overview
This postgraduate project estimates the Remaining Useful Life (RUL) of simulated turbofan engines from multivariate sensor time series. It uses NASA C-MAPSS FD001, an established prognostics research benchmark.

**Task:** regression — predict remaining operating cycles before failure.

**Model:** stacked LSTM with dropout and a dense regression output.

**Deployment:** Streamlit dashboard.

> Research limitation: C-MAPSS is simulated data. This project is a research prototype, not a certified aircraft maintenance system.

## 2. Project structure
```text
predictive_maintenance_project/
├── app.py
├── train.py
├── download_data.py
├── requirements.txt
├── README.md
├── src/
│   └── data_utils.py
├── data/
│   └── raw/                 # downloaded files go here
├── models/                  # created after training
└── outputs/                 # metrics, predictions and plots
```

## 3. Setup
Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 4. Download dataset
```bash
python download_data.py
```
The downloader tries the NASA data catalog archive and then the Zenodo-hosted archive. If automatic download fails, download `CMAPSSData.zip` from https://zenodo.org/records/15346912 and extract the FD001 files into `data/raw/`.

Required files:
- `data/raw/train_FD001.txt`
- `data/raw/test_FD001.txt`
- `data/raw/RUL_FD001.txt`

## 5. Train and evaluate
```bash
python train.py
```
The script:
1. Loads FD001.
2. Computes capped training RUL labels (cap = 125 cycles).
3. Splits training engines into train and validation groups to avoid engine-level leakage.
4. Fits a standard scaler on training engines only.
5. Creates 30-cycle sequence windows.
6. Trains an LSTM with early stopping and learning-rate reduction.
7. Evaluates one final-window prediction per test engine using the official RUL labels.
8. Saves model, scaler, metrics, predictions and plots.

Outputs:
- `models/rul_lstm.keras`
- `models/scaler.joblib`
- `outputs/metrics.json`
- `outputs/test_predictions.csv`
- `outputs/training_history.png`
- `outputs/actual_vs_predicted.png`

Metrics reported: MAE, RMSE and R². Do not claim a performance score until the training script has actually run.

## 6. Launch deployment
```bash
streamlit run app.py
```
Choose an engine from the FD001 test set, or upload one engine's sensor history as a CSV with the original 26 columns and no header. Rows must be in chronological order.

## 7. Methodology
- Input: 3 operational settings + 21 sensor measurements.
- Excluded from model inputs: engine ID and cycle index.
- Window length: 30 cycles.
- Target: remaining useful life, capped at 125 cycles for training.
- Architecture: LSTM(64, return_sequences=True) → Dropout(0.20) → LSTM(32) → Dense(32, ReLU) → Dropout(0.15) → Dense(1).
- Optimizer: Adam.
- Loss: mean squared error.
- Evaluation: MAE, RMSE, R² on the provided FD001 test engine endpoints.

## 8. Important research considerations
- Keep all windows from a given engine in one split; random row splitting causes leakage.
- Fit scaling only on training engines.
- The official test labels refer to the RUL at the last observed cycle of each test engine.
- This baseline uses a single FD001 subset. A stronger dissertation extension is to benchmark FD002–FD004, compare LSTM against 1D-CNN/GRU and XGBoost baselines, tune window length and RUL cap, and report multiple random seeds.
- The dashboard's status thresholds (20 and 50 cycles) are illustrative only and must be justified or tuned for the study.

## 9. Dataset citation
Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*. Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08), Denver, CO.

Dataset: NASA Prognostics Center of Excellence, C-MAPSS Turbofan Engine Degradation Simulation Data Set.

## 10. Academic integrity
Run the code yourself, preserve your actual metrics and plots, explain design decisions in your own words, and cite the dataset and relevant literature in your submitted report. Do not present placeholder or unrun results as experimental findings.
"# Maintenance" 
