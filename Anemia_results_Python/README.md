# Anaemia Prevalence Analysis

## Overview
This repository investigates the prevalence of anemia in children aged 6–59 months across different countries and continents using multiple linear regression (MLR). Specifically, the analysis models childhood anemia prevalence against explanatory factors—such as anemia prevalence in pregnant women and women of reproductive age—while evaluating regional differences, centered variables, and country-level interaction effects.

## Repository Structure

### Data & Scripts
* `Anaemia Estimates/` — Directory containing raw and cleaned anemia datasets, including centered explanatory variables.
* `Anaemia_Analysis.py` — Primary Python pipeline for descriptive statistics, correlation analysis, OLS regression, multicollinearity checks (VIF), model comparisons, and diagnostic plotting.
* `Anemia_Analysis.R` — R script replicating and cross-validating the statistical modeling and ANOVA outputs.

### Statistical Outputs & Results
* **Summary & Diagnostics:** `descriptive_statistics.csv`, `correlation_matrix.csv`, `vif_results.csv`, `assumption_tests.csv`, `anova_results.csv`
* **Regression Models:** 
  * `regression_results.txt` — Baseline multiple linear regression summary
  * `country_regression_results.txt` & `country_model_comparison.csv` — Main-effects models incorporating country/regional indicators
  * `interaction_regression_results.txt` & `interaction_model_comparison.csv` — Interaction models testing whether slopes vary across countries
  * `full_regression_results.txt` — Comprehensive model output across specifications
* **Geographical Breakdown:** `country_analysis.csv`

### Visualizations
* `country_comparison.png` — Visual comparison of anemia prevalence across countries/regions
* `residual_plot.png` — Residuals vs. fitted values to assess linearity and homoscedasticity
* `qq_plot.png` — Normal Q-Q plot to evaluate residual normality
* `scale_location_plot.png` — Scale-location plot to inspect variance stability

## Methodology
1. **Exploratory Data Analysis:** Computed summary statistics and pairwise correlations across demographic anemia indicators.
2. **Baseline & Centered OLS Modeling:** Built multiple linear regression models predicting childhood anemia (6–59 months), applying mean-centering to explanatory variables to improve interpretability and reduce non-essential collinearity.
3. **Geographical & Interaction Modeling:** Added country indicators and interaction terms, comparing nested models via ANOVA and goodness-of-fit metrics.
4. **Model Diagnostics:** Assessed Gauss-Markov assumptions using Variance Inflation Factors (VIF), formal assumption tests, residual plots, scale-location plots, and normal Q-Q plots.

## How to Run

### Python
1. Ensure Python 3.9+ is installed along with required packages:
   ```bash
   pip install pandas numpy scipy statsmodels matplotlib scikit-learn openpyxl
   ```
2. Run the analysis script from the root directory:
   ```bash
   python Anaemia_Analysis.py
   ```

### R
1. Open `Anemia_Analysis.R` in RStudio or run via command line (requires `readxl` and base `stats`):
   ```bash
   Rscript Anemia_Analysis.R
   ```

## Contributors
* [@Destin-Ng](https://github.com/Destin-Ng)
* [@Adrian-Ora](https://github.com/Adrian-Ora)
