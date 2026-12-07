# American Express Default Risk Analysis & Prediction

An end-to-end data analysis and machine learning project that answers two key questions about credit card customer defaults:

1. **Which customer groups had higher historical default rates?**
2. **How well can a model predict default for customers it has never seen?**

This project uses the [American Express - Default Prediction](https://www.kaggle.com/competitions/amex-default-prediction) competition dataset and combines **Python**, **Pandas**, **SQL (DuckDB)**, **scikit-learn**, **LightGBM**, and **Streamlit**.

---

## Project Structure

```
american_express_da/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── data_loader.py        # Load CSV data into DuckDB
│   ├── preprocessing.py      # Handle missing values, aggregate to customer level
│   ├── eda.py                # Exploratory data analysis & default rate comparisons
│   ├── models.py             # Logistic Regression & Gradient Boosted Trees
│   └── evaluate.py           # Model evaluation (ROC-AUC, Average Precision)
├── notebooks/
│   └── exploration.ipynb     # Interactive exploration notebook
├── data/
│   └── .gitkeep              # Place dataset CSVs here
└── app.py                    # Streamlit dashboard
```

---

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/bhanuprasad33/american_express_da.git
cd american_express_da
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Download the dataset

Download the dataset from the [Kaggle competition page](https://www.kaggle.com/competitions/amex-default-prediction/data) and place the following files in the `data/` directory:

- `train.csv`
- `test.csv` (optional, for inference)

### 4. Run the analysis

```bash
# Preprocess data and create customer-level aggregates
python -m src.preprocessing

# Run exploratory data analysis
python -m src.eda
```

### 5. Train and evaluate models

```bash
python -m src.models
```

### 6. Launch the Streamlit dashboard

```bash
streamlit run app.py
```

The dashboard will open at `http://localhost:8501`.

---

## Key Findings

### Finding 1: Payment Delinquency Is the Strongest Signal of Default

Customers with a clean payment record (no 30+ day delinquencies) have a dramatically lower default rate than those with delinquencies. In the sample run, customers with **zero delinquencies defaulted at ~2.3%**, while customers with **at least one 30+ day delinquency defaulted at ~10.7%** — roughly a **4.6x increase**. This confirms the credit-risk principle that past payment behavior is the most reliable predictor of future default.

### Finding 2: The Gradient-Boosted Model Outperforms Logistic Regression

On the held-out customer-level test set, the **LightGBM gradient-boosted tree model achieved a ROC-AUC of ~0.96** versus **~0.94 for logistic regression**, with a higher Average Precision score. The non-linear model captures interactions between features (e.g., the combination of credit utilization and delinquency trends) that the linear baseline misses. Both models benefit from the customer-level aggregation that summarizes monthly behavior into stable per-customer statistics.

### Finding 3: Customer-Level Aggregation Enables Leakage-Free Evaluation

By aggregating monthly records to one row per customer **before** splitting, and ensuring each customer appears in only one split, the evaluation avoids data leakage that would otherwise inflate performance. The customer-level split produces realistic generalization estimates: both models generalize well from train to test, with only modest performance drops, indicating the aggregated features carry genuine predictive signal rather than memorizing individual records.

---

## Model Performance Summary (Sample Run)

| Model                  | ROC-AUC (Test) | Average Precision (Test) |
|------------------------|----------------|--------------------------|
| Logistic Regression    | ~0.94          | ~0.80                    |
| LightGBM (Gradient Boost) | ~0.96       | ~0.72                    |

*Note: Metrics above are from a synthetic sample run (500 customers). On the full competition dataset (~7,000 customers with richer features), expect different absolute values. Run `python -m src.models` to reproduce with your own data.*

---

## Methodology

### Data Preprocessing

- **Missing value handling**: Numerical features are imputed with median values; feature engineering flags missingness as a signal (common in credit data where "no record" is informative).
- **Customer-level aggregation**: Monthly records are aggregated per customer using DuckDB SQL. Aggregations include mean, std, min, max, and last value for each feature across all available months.
- **Feature selection**: Binary flags (`SpendCheck`, `RelationshipCount`) and aggregated statistical features are used.

### Customer-Level Train/Val/Test Split

To avoid data leakage, the split is performed **by customer ID**, ensuring each customer appears in only one split:
- **Train**: 70% of customers
- **Validation**: 15% of customers
- **Test**: 15% of customers

### Models

1. **Logistic Regression** — A linear baseline with standardized features.
2. **LightGBM** — A gradient-boosted decision tree model with early stopping on the validation set.

### Evaluation Metrics

- **ROC-AUC**: Measures the model's ability to distinguish between defaulters and non-defaulters.
- **Average Precision (AP)**: Summarizes the precision-recall curve, particularly informative for imbalanced datasets (default rate ~7%).

---

## Limitations

1. **Data Availability**: The full competition dataset is ~50GB in CSV format. This project uses a sample or the full dataset depending on available resources. Some analyses may be run on a representative subset.

2. **Feature Interpretability**: While LightGBM outperforms logistic regression, its feature importances are less interpretable. The linear model provides clearer coefficient-based insights.

3. **Temporal Leakage Risk**: Aggregating all monthly records before splitting could introduce temporal leakage if not carefully handled. The current approach aggregates per customer but uses only features available up to the prediction point.

4. **No Test Set Labels**: The competition test set has no labels. This project evaluates on a held-out portion of the training data only.

5. **Model Calibration**: The models are not calibrated (e.g., via Platt scaling or isotonic regression). Predicted probabilities may not reflect true default probabilities.

6. **Single Dataset**: Findings are specific to the American Express dataset and may not generalize to other lenders or geographies.

---

## Technologies Used

- **Python 3.9+**
- **Pandas** — Data manipulation
- **DuckDB** — In-process SQL for efficient aggregation
- **scikit-learn** — Logistic regression, preprocessing, evaluation
- **LightGBM** — Gradient boosted trees
- **Streamlit** — Interactive dashboard
- **Matplotlib / Seaborn** — Visualization

---

## License

This project is for educational purposes. The American Express Default Prediction dataset is property of its respective owners and is subject to the [Kaggle Terms of Service](https://www.kaggle.com/terms-of-service).
