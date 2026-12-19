# Tourism Experience Analytics

An interactive machine-learning application for exploring tourism reviews, estimating attraction ratings, predicting visitor travel modes, and recommending attractions from historical rating patterns.

**Project author:** Ankit Kumar Sharma  
**Repository:** [Ankit-604/Tourism-Experience-Analytics](https://github.com/Ankit-604/Tourism-Experience-Analytics)

**Live application:** [Open Tourism Experience Analytics](https://tourism-experience-analytics-1.streamlit.app/)

**Streamlit Community Cloud:** Set the app's Python version to **3.12** in its advanced settings, then reboot it. The saved model artifacts were created with scikit-learn 1.7.2, which is pinned in `requirements.txt`; the published Linux wheel for this version supports Python 3.12, not the Python 3.14 runtime shown in the startup error.

## What the application does

- **Rating forecast:** estimates an attraction's rating from its visit date, visitor mode, attraction, and location identifiers.
- **Visit-mode prediction:** predicts a likely travel group, such as Couples, Family, Friends, Solo, or Business.
- **Attraction discovery:** ranks attractions with similar historical visitor-rating patterns.
- **Tourism overview:** summarizes review, traveller, attraction, and rating counts.

The models are trained on the included project dataset. Their outputs are estimates and should not be treated as guaranteed results. The visit-mode model has class-imbalance limitations, and the recommendation similarity is based on rating patterns rather than geographic distance or semantic features.

## Project contents

```text
Tourism-Experience-Analytics/
├── app.py
├── data/
│   ├── processed/
│   │   ├── attraction_info.csv
│   │   └── master_dataset.csv
│   └── raw/                     # Source Excel datasets
├── models/
│   ├── attraction_recommendation_model.pkl
│   ├── rating_regression_model.pkl
│   └── visit_mode_classification_model.pkl
├── notebooks/
│   └── 01_Data_Understanding.ipynb
├── requirements.txt
└── README.md
```

## Run locally

Use Python 3.11 for a straightforward Windows setup.

### 1. Clone the repository

```powershell
git clone https://github.com/Ankit-604/Tourism-Experience-Analytics.git
cd Tourism-Experience-Analytics
```

### 2. Create and activate a virtual environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell prevents environment activation, either allow activation for the current terminal according to your organization's policy or run the virtual environment's Python directly in the commands below.

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Start Streamlit

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually <http://localhost:8501>.

The app loads all CSV data and saved models from paths relative to `app.py`, so it can be launched from the project root or another working directory. It reports a clear message if a required dataset or model file is missing.

On Windows, if package installation reports that a filename or extension is too long, clone the repository into a shorter folder such as `C:\tourism` and repeat the setup there.

## Data and models

The project includes nine source datasets: transactions, users, items (attractions), visit modes, attraction types, cities, regions, countries, and continents. The processed CSV files in `data/processed/` are used directly by the app. Saved estimators and the recommendation similarity matrix are in `models/`.

The notebook `notebooks/01_Data_Understanding.ipynb` documents data exploration and model development. To open it, install the project dependencies and launch Jupyter:

```powershell
python -m pip install jupyter
python -m jupyter notebook
```

The saved regression and classification models were created with scikit-learn 1.7.2. The exact version is pinned in `requirements.txt` because scikit-learn model files are not guaranteed to load across versions. For Streamlit Community Cloud, use Python 3.12. If you retrain and replace the model files, update the dependency pin to match the version used to create them.

## Technology

Python · Streamlit · Pandas · NumPy · scikit-learn · Joblib · Matplotlib · Seaborn

## Model evaluation

Recorded notebook evaluation results:

| Model | Metric | Result |
|---|---|---:|
| Rating regression | MAE | 0.7084 |
| Rating regression | R² | 0.1161 |
| Visit-mode classification | Accuracy | 47.06% |
| Visit-mode classification | Balanced accuracy | 26.92% |

These are historical evaluation results from the notebook; they are not recomputed at application startup. The regression score suggests substantial room for improvement, and the classifier performs unevenly across visit-mode classes.

## Author

**Ankit Kumar Sharma**  
[GitHub profile](https://github.com/Ankit-604) · [Project repository](https://github.com/Ankit-604/Tourism-Experience-Analytics)
