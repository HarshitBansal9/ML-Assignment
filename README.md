# Automated ML Pipeline for Clinical Prediction under Temporal Shift

**Team X** | BITS F464 Machine Learning | Assignment 2

## Project Overview

An end-to-end ML pipeline that predicts medical conditions from synthetic EHR data. The pipeline handles temporal data drift by splitting data into historical (Dataset 1) and current (Dataset 2) periods, trains Decision Tree, SVM, and Neural Network classifiers, evaluates cross-dataset generalization, and applies continual learning.

## Directory Structure

```
ML/
├── csv/                          # Raw EHR dataset (17 CSV files)
│   ├── patients.csv
│   ├── observations.csv
│   ├── conditions.csv
│   ├── encounters.csv
│   └── ...
├── src/                          # Source code
│   ├── data_loading.py           # Load and merge multi-table CSV data
│   ├── feature_engineering.py    # Aggregate observations, encode, scale
│   ├── temporal_split.py         # Split into Dataset 1/2 + train/test
│   ├── eda.py                    # Exploratory data analysis & plots
│   ├── models.py                 # DT, SVM, MLP training & evaluation
│   ├── complexity_analysis.py    # Bias-variance trade-off curves
│   ├── continual_learning.py     # Fine-tune models on Dataset 2
│   ├── pipeline.py               # Main pipeline (runs everything)
│   └── dashboard.py              # Streamlit dashboard
├── models/                       # Saved trained models (.joblib)
├── plots/                        # Generated plots (.png)
├── outputs/                      # Any additional outputs
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

### 1. Clone the repository

```bash
git clone <repo-url>
cd ML
```

### 2. Create a virtual environment (recommended)

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## How to Run

### Step 1: Run the full pipeline

This loads data, performs EDA, trains all models, runs complexity analysis, and applies continual learning. All plots are saved to `plots/` and trained models to `models/`.

```bash
python src/pipeline.py
```

### Step 2: Launch the Streamlit dashboard

```bash
streamlit run src/dashboard.py
```

The dashboard opens in your browser and provides interactive views of:
- Data overview and table summaries
- EDA visualizations and class distributions
- Model performance metrics (D1 and D2)
- Complexity/bias-variance analysis
- Continual learning results
- Feature importance (Decision Tree)

## Pipeline Steps

1. **Data Loading** - Loads 17 CSV tables from `csv/`, merges on patient ID
2. **Feature Engineering** - Aggregates numeric observations (mean, std per patient), encodes categoricals, standardizes features
3. **Temporal Split** - Splits into Dataset 1 (before 2015) and Dataset 2 (2015+)
4. **EDA** - Descriptive stats, class distributions, feature distributions, drift analysis
5. **Model Training** - Trains Decision Tree, SVM, MLP on Dataset 1 train set
6. **Evaluation** - Evaluates on both D1 test and D2 test sets (accuracy, precision, recall, F1, ROC)
7. **Continual Learning** - Fine-tunes models on Dataset 2 train set, evaluates on D2 test

## Submission

To generate the submission zip (replace X with team number):

```bash
# After flattening dashboard into single file:
zip TeamXX_Assignment2.zip TeamXX_Assignment2_dashboard.py TeamXX_Assignment2_video.mp4
```
