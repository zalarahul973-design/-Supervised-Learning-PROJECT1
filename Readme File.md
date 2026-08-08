# 🏠 House Price Prediction Using Regression

<p align="center">
  <b>End-to-End Supervised Machine Learning Project</b><br>
  Python • Pandas • NumPy • Matplotlib • Seaborn • Scikit-learn • Jupyter
</p>

---

## 📌 Project Overview

This project is an end-to-end **Supervised Machine Learning – Regression** project for predicting house prices.

The notebook covers:

- Data loading and inspection
- Feature and target selection
- Exploratory Data Analysis (EDA)
- Train/Test Split
- Simple Linear Regression
- Multiple Linear Regression
- Polynomial Regression
- Batch Gradient Descent
- Stochastic Gradient Descent
- Mini-Batch Gradient Descent
- Regression evaluation metrics
- Residual analysis
- Bias–Variance analysis
- Model complexity analysis
- Final model comparison
- Business interpretation

The project is designed as a **portfolio and interview-ready machine learning project**.

---

# 🎯 Objective

### Target

```text
house_price_inr
```

### Predictive Features

```text
area_sqft
bedrooms
bathrooms
location_score
age_years
distance_city_km
lot_size_sqft
has_garage
has_pool
renovation_years_ago
```

The notebook removes `house_id` because it is an identifier rather than a predictive feature.

---

# 📊 Dataset

The uploaded notebook uses a dataset containing:

- **4,200 records**
- **12 columns**
- **10 predictive features**
- `house_id` identifier
- `house_price_inr` target

The notebook creates an 80/20 split:

```text
Training rows : 3,360
Testing rows  :   840
```

using:

```python
train_test_split(..., test_size=0.20, random_state=42)
```

### Dataset Columns

| Column | Description |
|---|---|
| `house_id` | Unique house identifier |
| `area_sqft` | House area in square feet |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `location_score` | Location score |
| `age_years` | Property age |
| `distance_city_km` | Distance from city |
| `lot_size_sqft` | Lot size |
| `has_garage` | Garage indicator |
| `has_pool` | Pool indicator |
| `renovation_years_ago` | Years since renovation |
| `house_price_inr` | House price in INR — target |

> **Dataset note:** The latest uploaded file was the Jupyter notebook only. The original `Dataset.Csv.csv` file was not included, so it is not fabricated in this package. Place the original CSV beside the notebook to run it.

---

# 🧠 Machine Learning Workflow

```text
Dataset
   ↓
Data Inspection
   ↓
Feature / Target Selection
   ↓
EDA
   ↓
Train/Test Split
   ↓
Simple Linear Regression
   ↓
Multiple Linear Regression
   ↓
Polynomial Regression
   ↓
Gradient Descent
   ↓
Model Evaluation
   ↓
Bias–Variance Analysis
   ↓
Final Model Comparison
   ↓
Business Interpretation
```

---

# 🔎 Exploratory Data Analysis

The notebook investigates the relationship between house price and:

- `area_sqft`
- `bedrooms`
- `bathrooms`
- `location_score`
- `age_years`

It also generates a **correlation heatmap**.

## Area vs House Price

![Area vs House Price](assets/01_area_sqft_vs_house_price.png)

The visualization shows a positive relationship between house area and price.

## Bedrooms vs House Price

![Bedrooms vs House Price](assets/02_bedrooms_vs_house_price.png)

## Bathrooms vs House Price

![Bathrooms vs House Price](assets/03_bathrooms_vs_house_price.png)

## Location Score vs House Price

![Location Score vs House Price](assets/04_location_score_vs_house_price.png)

## Age vs House Price

![Age vs House Price](assets/05_age_years_vs_house_price.png)

## Correlation Heatmap

![Correlation Heatmap](assets/06_correlation_heatmap.png)

---

# 📐 Simple Linear Regression

The first regression model uses only:

```text
area_sqft → house_price_inr
```

The notebook trains:

```python
LinearRegression()
```

and predicts house price from house area.

### Test Performance

| Metric | Result |
|---|---:|
| MSE | 66,989,260,021,849.47 |
| MAE | 6,294,593.70 |
| RMSE | 8,184,696.70 |
| R² | **0.56252** |
| Adjusted R² | **0.56200** |

The notebook interprets this baseline as:

```text
Model Performance: Poor
```

because the R² is below 0.80.

## Linearity Check

![Linearity Check](assets/07_linearity_check.png)

## Residual Plot

![Residual Plot](assets/08_residual_plot.png)

## Residual Distribution

![Residual Distribution](assets/09_residual_distribution.png)

The notebook reports:

```text
Mean of Residuals ≈ 740,071.24
```

---

# 📈 Multiple Linear Regression

The second major model uses all ten predictive features:

```text
area_sqft
bedrooms
bathrooms
location_score
age_years
distance_city_km
lot_size_sqft
has_garage
has_pool
renovation_years_ago
```

### Test R²

```text
0.9177606878
```

The notebook concludes:

```text
Performance Improves
Reason: Multiple features help predict house prices more accurately
```

This is a major improvement over the area-only Simple Linear Regression model.

---

# 🧮 Polynomial Regression

The notebook compares:

- Linear Regression
- Degree-2 Polynomial Regression

using `area_sqft`.

### Results

| Model | R² | MSE |
|---|---:|---:|
| Linear Regression | 0.56251996 | 66,989,260,021,849.47 |
| Polynomial Regression | **0.56269180** | **66,962,947,122,198.21** |

Polynomial Regression performs **slightly better** than the area-only linear model in this experiment.

![Linear vs Polynomial Regression](assets/10_linear_vs_polynomial_regression.png)

> Important: This polynomial experiment uses **only `area_sqft`**, so its R² should not be compared directly with the multi-feature Multiple Linear Regression R² without considering the different feature sets.

---

# ⚙️ Gradient Descent

The notebook manually implements three optimization approaches.

## 1. Batch Gradient Descent

Uses the complete dataset for each update.

```text
Stable
Smooth
Relatively slower
```

## 2. Stochastic Gradient Descent

Updates parameters one observation at a time.

```text
Fast updates
Noisy convergence
```

## 3. Mini-Batch Gradient Descent

Uses small groups of observations.

The notebook uses:

```python
batch_size = 10
```

The notebook's relative comparison is:

| Method | Relative Training Time | Convergence Score |
|---|---:|---:|
| Batch Gradient Descent | 3 | 9 |
| Stochastic Gradient Descent | 1 | 6 |
| Mini-Batch Gradient Descent | 2 | 8 |

### Training Time Comparison

![Training Time](assets/11_gradient_descent_training_time.png)

### Convergence Comparison

![Convergence](assets/12_gradient_descent_convergence.png)

> The training-time and convergence values above are the notebook's **relative comparison values**, not measured wall-clock benchmarks.

---

# ⚖️ Bias–Variance Analysis

The notebook presents the following conceptual comparison:

| Model | Bias | Variance | Overfitting | Underfitting |
|---|---|---|---|---|
| Simple Linear Regression | High | Low | Low | High |
| Multiple Linear Regression | Medium | Medium | Low | Low |
| Polynomial Regression | Low | High | High | Low |

This demonstrates the classic trade-off:

```text
High Bias  → Underfitting
High Variance → Overfitting
```

---

# 📉 Model Complexity

The notebook visualizes relative training and testing errors for:

```text
Simple LR
Multiple LR
Polynomial
```

![Model Complexity](assets/13_model_complexity_error.png)

The intended lesson is that increasing model complexity can reduce training error while eventually increasing testing error.

---

# 🏆 Final Model Comparison

The notebook's final analysis recommends:

## 🥇 Multiple Linear Regression

The final notebook conclusion states that Multiple Linear Regression provides the best balance between:

- Accuracy
- Bias
- Variance
- Generalization

### Why?

The area-only Simple Linear Regression achieved:

```text
R² ≈ 0.5625
```

while Multiple Linear Regression achieved:

```text
R² ≈ 0.9178
```

The notebook therefore treats the multi-feature model as the recommended model for this project.

![Bias Variance Comparison](assets/14_bias_variance_comparison.png)

---

# 💼 Business Interpretation

According to the notebook's final analysis:

- House prices increase with area, bedrooms, and location score.
- House prices decrease as distance from the city increases.
- Garage and pool availability can increase house value.
- The model can be used as a basis for estimating house prices.

These are the project's notebook-level business interpretations and should be validated further before use in a production real-estate system.

---

# 📏 Evaluation Metrics

### MSE — Mean Squared Error

Penalizes large prediction errors more strongly.

```text
Lower = Better
```

### MAE — Mean Absolute Error

Measures average absolute prediction error.

```text
Lower = Better
```

### RMSE — Root Mean Squared Error

Square root of MSE and expressed in the same unit as the target.

```text
Lower = Better
```

### R² — Coefficient of Determination

Measures how much variation in the target is explained by the model.

```text
Higher = Better
```

### Adjusted R²

Adjusts R² based on the number of predictors.

```text
Higher = Better
```

---

# 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Matplotlib | Visualization |
| Seaborn | EDA and heatmap |
| Scikit-learn | Regression and evaluation |
| Jupyter Notebook | Development environment |

---

# 📂 Professional Project Structure

```text
House-Price-Prediction-Regression-Professional/
│
├── House_Price_Prediction_Regression_Professional.ipynb
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
│
├── data/
│   └── README.md
│
└── assets/
    ├── 01_area_sqft_vs_house_price.png
    ├── 02_bedrooms_vs_house_price.png
    ├── 03_bathrooms_vs_house_price.png
    ├── 04_location_score_vs_house_price.png
    ├── 05_age_years_vs_house_price.png
    ├── 06_correlation_heatmap.png
    ├── 07_linearity_check.png
    ├── 08_residual_plot.png
    ├── 09_residual_distribution.png
    ├── 10_linear_vs_polynomial_regression.png
    ├── 11_gradient_descent_training_time.png
    ├── 12_gradient_descent_convergence.png
    ├── 13_model_complexity_error.png
    └── 14_bias_variance_comparison.png
```

---

# ▶️ How to Run

## Step 1 — Install Python

Python 3.10+ is recommended.

## Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

## Step 3 — Add the dataset

Put the original dataset here:

```text
House-Price-Prediction-Regression-Professional/
│
├── Dataset.Csv.csv
└── House_Price_Prediction_Regression_Professional.ipynb
```

## Step 4 — Start Jupyter

```bash
jupyter notebook
```

## Step 5 — Open the notebook

```text
House_Price_Prediction_Regression_Professional.ipynb
```

## Step 6 — Run all cells

Use:

```text
Kernel → Restart & Run All
```

---

# 💻 Quick Installation

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd House-Price-Prediction-Regression-Professional
pip install -r requirements.txt
jupyter notebook
```

Then open the professional notebook.

---

# 💼 Resume Project Description

### House Price Prediction Using Regression

**Technologies:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn

> Developed an end-to-end supervised machine learning project for house-price prediction. Performed exploratory data analysis, implemented Simple Linear Regression, Multiple Linear Regression and Polynomial Regression, and manually demonstrated Batch, Stochastic and Mini-Batch Gradient Descent. Evaluated models using MSE, MAE, RMSE, R² and Adjusted R², followed by residual and bias–variance analysis. Multiple Linear Regression achieved a test R² of approximately **0.9178** and was selected as the recommended model in the notebook's final analysis.

---

# 🎤 Interview Explanation

> “I developed a house-price prediction project using supervised regression. I first performed EDA to understand the relationship between property features and house prices. I started with Simple Linear Regression using area as the baseline and achieved an R² of about 0.56. Then I used Multiple Linear Regression with ten property features and improved the R² to approximately 0.918. I also experimented with Polynomial Regression and manually implemented Batch, Stochastic and Mini-Batch Gradient Descent. Finally, I compared model complexity, bias, variance, and prediction performance. Based on the notebook's final analysis, Multiple Linear Regression was selected because it provided the best balance between accuracy and generalization.”

---

# 🚀 Future Improvements

For a stronger production-level version, the project can be extended with:

- Cross-validation
- Hyperparameter tuning
- Feature scaling using pipelines
- Ridge Regression
- Lasso Regression
- Random Forest Regressor
- Gradient Boosting
- XGBoost
- Feature importance
- Outlier treatment
- Prediction intervals
- Streamlit deployment
- FastAPI/Flask API
- Model serialization with Joblib

---

# ⭐ Project Highlights

```text
✓ End-to-End Regression Project
✓ 4,200 Records
✓ 10 Predictive Features
✓ Exploratory Data Analysis
✓ Correlation Heatmap
✓ Simple Linear Regression
✓ Multiple Linear Regression
✓ Polynomial Regression
✓ Batch Gradient Descent
✓ Stochastic Gradient Descent
✓ Mini-Batch Gradient Descent
✓ MSE / MAE / RMSE / R²
✓ Adjusted R²
✓ Residual Analysis
✓ Bias–Variance Analysis
✓ Model Complexity Analysis
✓ Final Model Selection
✓ Business Interpretation
✓ Professional Output Gallery
✓ GitHub Portfolio Ready
✓ Interview Ready
```

---

# 📸 Complete Output Gallery

| Output | Preview |
|---|---|
| Area vs Price | `assets/01_area_sqft_vs_house_price.png` |
| Bedrooms vs Price | `assets/02_bedrooms_vs_house_price.png` |
| Bathrooms vs Price | `assets/03_bathrooms_vs_house_price.png` |
| Location Score vs Price | `assets/04_location_score_vs_house_price.png` |
| Age vs Price | `assets/05_age_years_vs_house_price.png` |
| Correlation Heatmap | `assets/06_correlation_heatmap.png` |
| Linearity Check | `assets/07_linearity_check.png` |
| Residual Plot | `assets/08_residual_plot.png` |
| Residual Distribution | `assets/09_residual_distribution.png` |
| Linear vs Polynomial | `assets/10_linear_vs_polynomial_regression.png` |
| Training Time | `assets/11_gradient_descent_training_time.png` |
| Convergence | `assets/12_gradient_descent_convergence.png` |
| Model Complexity | `assets/13_model_complexity_error.png` |
| Bias vs Variance | `assets/14_bias_variance_comparison.png` |

---

# ⚠️ Important Project Note

This package is based on the **uploaded Jupyter notebook**. The notebook itself expects an external file named:

```text
Dataset.Csv.csv
```

That CSV was not included in the latest upload, so this package does **not invent a replacement dataset**.

Once the original CSV is placed beside the notebook, the project is ready to run.

---

## 📜 License

This project is provided for educational, portfolio, and interview-practice purposes.

---

<p align="center">
  <b>🏠 House Price Prediction • Supervised Learning • Regression</b><br>
  Built with Python & Machine Learning
</p>
