# 🛡️ Network Anomaly & Intrusion Detection System (NIDS)

An end-to-end Machine Learning system and interactive web dashboard built to classify network traffic connections as **Normal** or **Malicious Anomalies** using **Logistic Regression** and **Random Forest**.

---

## 📌 Project Overview
- **Problem**: Modern networks face diverse threats ranging from Denial-of-Service (DoS) floods to stealthy port scans and unauthorized access attempts.
- **Goal**: Develop and benchmark two contrasting machine learning models (a linear baseline vs. a non-linear ensemble) and deploy an interactive web dashboard for real-time packet inspection and bulk CSV log analysis.
- **Dataset**: [NSL-KDD Benchmark](https://www.unb.ca/cic/datasets/nsl.html) (125,973 training records, 22,544 test records, 41 traffic features).

---

## 📊 Benchmark Results

Evaluated on the unseen test dataset (`KDDTest+`):

| Metric | Logistic Regression | Random Forest Classifier | Winner |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 75.43% | **77.59%** | 🌲 Random Forest |
| **Precision** | 91.76% | **96.79%** | 🌲 Random Forest |
| **Recall (Detection Rate)** | 62.43% | **62.71%** | 🌲 Random Forest |
| **F1-Score** | 74.31% | **76.11%** | 🌲 Random Forest |
| **ROC-AUC** | 0.7921 | **0.9639** | 🌲 Random Forest (+17.2%) |
| **Inference Speed** | **0.006s** | 0.237s | 📈 Logistic Regression |

> **Academic Note**: In NSL-KDD, the test set includes 17 novel zero-day attack variants never exposed during training. The **0.9639 ROC-AUC** of Random Forest confirms its superior discriminative power in ranking malicious traffic even under distribution shift.

---

## 🚀 How to Run the Project

### 1. Launch the Interactive Web Dashboard
Run the command below (or double-click `run_app.bat` on Windows):
```bash
streamlit run app.py
```
This opens the web app in your browser at `http://localhost:8501`.

### 2. Retrain the Models (Optional)
If you wish to re-execute the training and evaluation pipeline:
```bash
python src/train.py
```
This updates the models in `saved_models/` and regenerates the diagnostic plots in `outputs/`.

---

## 🖥️ Web Application Features

1. **📁 Batch Packet Inspection (CSV Upload)**:
   - Drag & drop network traffic CSV logs.
   - Built-in **"Download Sample Test CSV"** button (100 real packets ready to test).
   - Real-time threat rate metric, status banners, filterable results table, and one-click CSV export.
2. **⚡ Live Connection Simulator**:
   - Manually adjust connection parameters (protocol, service, flag, bytes, error rates).
   - Instant attack presets: **Normal Web Traffic**, **SYN Flood DoS**, and **Port Sweep Recon**.
   - Visual attack confidence meter and side-by-side model verdict.
3. **📈 Academic Model Benchmarks**:
   - Side-by-side performance table.
   - High-resolution Confusion Matrix heatmaps, ROC curve overlays, and Gini Feature Importance charts.

---

## 📂 Project Architecture

```text
AI/
├── app.py                     # Streamlit web application
├── run_app.bat                # Windows 1-click launcher
├── README.md                  # Project documentation
├── data/                      # NSL-KDD train and test datasets
│   ├── KDDTrain+.txt
│   └── KDDTest+.txt
├── src/                       # Core ML pipeline modules
│   ├── preprocess.py          # Data ingestion, encoding, and scaling
│   ├── models.py              # Logistic Regression & Random Forest definitions
│   └── train.py               # Training, evaluation, and plotting script
├── saved_models/              # Serialized binaries (.joblib) & sample data
│   ├── preprocessor.joblib
│   ├── logistic_regression.joblib
│   ├── random_forest.joblib
│   ├── metrics.json
│   └── sample_test.csv
└── outputs/                   # High-res diagnostic figures
    ├── confusion_matrices.png
    ├── roc_curves.png
    └── feature_importance.png
```

