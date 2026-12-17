# Predicting Pediatric Bone Marrow Transplant Survival using Machine Learning Models for Classification

## Project Overview

This project compares four supervised machine learning classification models using the **Bone Marrow Transplant: Children** dataset. The goal is to predict whether a pediatric patient survived following a bone marrow transplant, based on patient, donor, disease, and transplant-related characteristics available in the dataset.

The project emphasizes a consistent modeling workflow: exploratory data analysis, preprocessing, hyperparameter tuning, repeated evaluation, and comparison of model performance.

> **Important:** This is an educational machine learning project. Its predictions are not intended for clinical use and should not be used to make medical decisions.

## Models Compared

The notebook implements and compares:

1. Logistic Regression
2. Random Forest
3. Adaptive Boosting (AdaBoost)
4. Extreme Gradient Boosting (XGBoost)

## Dataset

- **Name:** Bone Marrow Transplant: Children
- **Source:** UCI Machine Learning Repository
- **Dataset ID:** 565
- **Dataset page:** https://archive.ics.uci.edu/dataset/565/bone+marrow+transplant+children
- **Access method:** The notebook retrieves the dataset with the `ucimlrepo` Python package.

The dataset contains information about pediatric bone marrow transplant patients. The notebook uses `survival_status` to create a binary target:

- `0` — Alive
- `1` — Deceased

The classification task is therefore to identify patients recorded as deceased versus alive in the dataset.

## Methodology

The notebook follows these main steps:

1. **Exploratory data analysis:** Reviews feature distributions, missingness, class balance, and relationships between selected variables and survival status.
2. **Data preprocessing:** Removes selected post-transplant or outcome-related variables to reduce the risk of target leakage, removes selected redundant variables, handles missing values, and transforms selected skewed features.
3. **Train/test splitting:** Uses a stratified 80/20 train/test split so the class proportions are represented in both partitions.
4. **Preprocessing pipelines:** Fits imputation and scaling steps using training data, then applies the fitted transformations to the test data.
5. **Hyperparameter tuning:** Uses `RandomizedSearchCV` with stratified 5-fold cross-validation and ROC-AUC scoring.
6. **Repeated evaluation:** Repeats the train/test split and model-tuning workflow across 30 random seeds to examine performance variability.
7. **Model comparison:** Compares accuracy, precision, recall, and F1-score, and visualizes results with metric comparisons, boxplots, confusion matrices, and feature-importance analysis.

The notebook treats **deceased patients (`1`) as the positive class** for precision, recall, and F1-score.

## Evaluation

The primary reported evaluation metrics are:

- **Accuracy:** Overall proportion of correct predictions.
- **Precision:** Of the patients predicted as deceased, the proportion actually recorded as deceased.
- **Recall:** Of the patients recorded as deceased, the proportion correctly identified.
- **F1-score:** Harmonic mean of precision and recall.

The notebook's written interpretation reports that AdaBoost achieved the highest average accuracy and precision, while Logistic Regression achieved the highest average recall and F1-score. The notebook also examines the spread of results across 30 repetitions rather than relying on a single train/test split.

### Visualizations

**Model Performance Across 30 Splits**
![Model performance comparison across accuracy, precision, recall, and F1-score](figures/model%20performance.png)

**Aggregate Test Confusion Matrices**
![Aggregate test confusion matrices across classification models](figures/agg%20test%20confusion%20matrices.png)

*For additional plots (including Logistic Regression weights and continuous features by survival), see the `figures/` folder.*

## Repository Contents

```text
Predicting-Pediatric-Bone-Marrow-Transplant-Survival/
├── figures/
│   ├── LG weights.png
│   ├── agg test confusion matrices.png
│   ├── cont features by survival.png
│   └── model performance.png
├── .gitignore
├── Machine_Learning_Models_Performance_for_Classification.ipynb
├── README.md
└── requirements.txt
```

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/MaggieKinsella/Predicting-Pediatric-Bone-Marrow-Transplant-Survival.git
cd Predicting-Pediatric-Bone-Marrow-Transplant-Survival
```

### 2. Set up the environment

It is recommended to use a virtual environment.

```bash
python -m venv .venv
```

Activate it:

- **Windows:** `.venv\Scripts\activate`
- **macOS/Linux:** `source .venv/bin/activate`

Install the project dependencies:

```bash
pip install -r requirements.txt
```

### 3. Run the notebook

Open Jupyter Notebook or JupyterLab:

```bash
jupyter notebook
```

Then open `Machine_Learning_Models_Performance_for_Classification.ipynb` and run the cells from top to bottom. The notebook downloads the dataset from the UCI repository through `ucimlrepo`; a separate dataset file is not required.

## Tools and Libraries

- Python
- Jupyter Notebook
- pandas and NumPy
- scikit-learn
- XGBoost
- Matplotlib and Seaborn
- ucimlrepo

## Limitations

- The dataset is relatively small, which can make model performance sensitive to the particular train/test split and to individual observations.
- The available features may not capture all clinical and biological factors associated with transplant survival.
- Repeated random splits provide information about variability on this dataset, but they do not replace evaluation on a separate external patient population.
- Performance metrics depend on the classification threshold and the class distribution. Accuracy alone may hide poor identification of the minority class.
- The results describe patterns in this dataset and should not be interpreted as evidence that any model can predict an individual patient's clinical outcome reliably.

## Future Improvements

Potential next steps include evaluating the models on an independent dataset, exploring carefully justified feature engineering and feature selection, assessing alternative classification thresholds, and investigating methods for handling class imbalance.

## Author

**Maggie Kinsella**

---

*This repository contains an academic project created to practice and demonstrate data analysis, preprocessing, classification, hyperparameter optimization, and model evaluation.*
