import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Load Dataset
DATA_FILE = r"C:\Users\User\Documents\Personal\BridgeWater Uni\Class\Fall 2026\MATH 350\Final Project\Anaemia_Analysis\Anaemia Estimates\Cleaned Anemia Dataset.xlsx"

df = pd.read_excel(DATA_FILE, sheet_name="Cleaned data")

# Centering Variables
df["YEAR_centered"] = df["YEAR"] - df["YEAR"].mean()

df["PREGNANT_centered"] = (
    df["PREVALENCE OF ANEMIA IN PREGANT WOMEN"]
    - df["PREVALENCE OF ANEMIA IN PREGANT WOMEN"].mean()
)

df["WOMEN_centered"] = (
    df["PREVALENCE OF ANEMIA IN WOMEN OF REPRODUCTIVE AGE"]
    - df["PREVALENCE OF ANEMIA IN WOMEN OF REPRODUCTIVE AGE"].mean()
)

# Select Variables
Y = df["PREVALENCE OF CHILDREN WITH ANEMIA AGED 6-59 MONTHS"]

X = df[[
    "PREVALENCE OF ANEMIA IN PREGANT WOMEN",
    "PREVALENCE OF ANEMIA IN WOMEN OF REPRODUCTIVE AGE"
]]

# Descriptive Statistics
print("DESCRIPTIVE STATISTICS")

descriptive_stats = df[[Y.name] + list(X.columns)].describe()
print(descriptive_stats)

descriptive_stats.to_csv("descriptive_statistics.csv")

# Correlation Analysis
print("CORRELATION MATRIX")

correlation = df[[Y.name] + list(X.columns)].corr()
print(correlation)

correlation.to_csv("correlation_matrix.csv")

# Multiple Linear Regression
print("REGRESSION RESULTS")

X = sm.add_constant(X)
model = sm.OLS(Y, X).fit()

print(model.summary())

with open("regression_results.txt", "w") as file:
    file.write(model.summary().as_text())

# ANOVA
print("ANOVA RESULTS")

anova_model = sm.OLS.from_formula(
    "Q('PREVALENCE OF CHILDREN WITH ANEMIA AGED 6-59 MONTHS') ~ "
    "Q('PREVALENCE OF ANEMIA IN PREGANT WOMEN') + "
    "Q('PREVALENCE OF ANEMIA IN WOMEN OF REPRODUCTIVE AGE')",
    data=df
).fit()

anova_results = sm.stats.anova_lm(anova_model, typ=2)

print(anova_results)

anova_results.to_csv("anova_results.csv")

# Hypothesis Testing
print("HYPOTHESIS TESTING")

print("Overall F-test p-value:", model.f_pvalue)

for variable in model.params.index:
    if variable != "const":
        print(variable, "p-value:", model.pvalues[variable])

# Variance Inflation Factor (VIF)
print("VIF RESULTS")

vif_results = pd.DataFrame({
    "Variable": X.columns[1:],
    "VIF": [
        variance_inflation_factor(X.values, i)
        for i in range(1, X.shape[1])
    ]
})

print(vif_results)

vif_results.to_csv("vif_results.csv")

# Full Regression Model
print("REGRESSION MODEL")

full_model = sm.OLS.from_formula(
    "Q('PREVALENCE OF CHILDREN WITH ANEMIA AGED 6-59 MONTHS') ~ "
    "YEAR_centered + PREGNANT_centered + WOMEN_centered + C(COUNTRY)",
    data=df
).fit()

print(full_model.summary())

with open("full_regression_results.txt", "w") as file:
    file.write(full_model.summary().as_text())
    
# Reduced Regression Models
print("REDUCED REGRESSION MODELS")

reduced_model_2 = sm.OLS.from_formula(
    "Q('PREVALENCE OF CHILDREN WITH ANEMIA AGED 6-59 MONTHS') ~ "
    "YEAR_centered + WOMEN_centered + C(COUNTRY)",
    data=df
).fit()

reduced_model_3 = sm.OLS.from_formula(
    "Q('PREVALENCE OF CHILDREN WITH ANEMIA AGED 6-59 MONTHS') ~ "
    "YEAR_centered + PREGNANT_centered + C(COUNTRY)",
    data=df
).fit()

print("\nReduced Model 2:")
print(reduced_model_2.summary())

print("\nReduced Model 3:")
print(reduced_model_3.summary())

print("\nAdjusted R-squared comparison:")
print("Full Model:", full_model.rsquared_adj)
print("Reduced Model 2:", reduced_model_2.rsquared_adj)
print("Reduced Model 3:", reduced_model_3.rsquared_adj)

# General Linear Tests
print("MODEL COMPARISON")

print("\nFull Model vs Reduced Model 2:")
print(sm.stats.anova_lm(reduced_model_2, full_model))

print("\nFull Model vs Reduced Model 3:")
print(sm.stats.anova_lm(reduced_model_3, full_model))

# Residual Plot
plt.figure(figsize=(6, 4))
plt.scatter(model.fittedvalues, model.resid)
plt.axhline(y=0, color="red", linestyle="--")
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.tight_layout()
plt.savefig("residual_plot.png")
plt.show()

# Q-Q Plot
plt.figure(figsize=(6, 4))
stats.probplot(model.resid, dist="norm", plot=plt)
plt.title("Normal Q-Q Plot of Residuals")
plt.tight_layout()
plt.savefig("qq_plot.png")
plt.show()

# Scale-Location Plot
standardized_resid = model.get_influence().resid_studentized_internal
sqrt_abs_resid = np.sqrt(np.abs(standardized_resid))

plt.figure(figsize=(6, 4))
plt.scatter(model.fittedvalues, sqrt_abs_resid, alpha=0.7)
plt.xlabel("Predicted Values")
plt.ylabel("Square Root of Absolute Standardized Residuals")
plt.title("Scale-Location Plot")
plt.tight_layout()
plt.savefig("scale_location_plot.png")
plt.show()

# Geographical Analysis by Country

print("GEOGRAPHICAL ANALYSIS")

country_analysis = df.groupby("COUNTRY")[
    "PREVALENCE OF CHILDREN WITH ANEMIA AGED 6-59 MONTHS"
].mean().reset_index()

country_analysis = country_analysis.rename(columns={
    "PREVALENCE OF CHILDREN WITH ANEMIA AGED 6-59 MONTHS":
    "Average Child Anaemia Prevalence"
})

country_analysis = country_analysis.sort_values(
    by="Average Child Anaemia Prevalence",
    ascending=False
)

print("\n10 Countries with Highest Child Anaemia Prevalence:")
print(country_analysis.head(10))

print("\n10 Countries with Lowest Child Anaemia Prevalence:")
print(country_analysis.tail(10))

country_analysis.to_csv("country_analysis.csv", index=False)

# Country Comparison Graph

plt.figure(figsize=(12, 6))

top_countries = country_analysis.head(10)

plt.bar(
    top_countries["COUNTRY"],
    top_countries["Average Child Anaemia Prevalence"]
)

plt.xlabel("Country")
plt.ylabel("Average Child Anaemia Prevalence (%)")
plt.title("10 Countries with Highest Child Anaemia Prevalence")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig("country_comparison.png")
plt.show()

# Regression Including Country

print("REGRESSION WITH COUNTRY")

formula_basic = (
    "Q('PREVALENCE OF CHILDREN WITH ANEMIA AGED 6-59 MONTHS') ~ "
    "Q('PREVALENCE OF ANEMIA IN PREGANT WOMEN') + "
    "Q('PREVALENCE OF ANEMIA IN WOMEN OF REPRODUCTIVE AGE')"
)

formula_country = (
    "Q('PREVALENCE OF CHILDREN WITH ANEMIA AGED 6-59 MONTHS') ~ "
    "Q('PREVALENCE OF ANEMIA IN PREGANT WOMEN') + "
    "Q('PREVALENCE OF ANEMIA IN WOMEN OF REPRODUCTIVE AGE') + "
    "C(COUNTRY)"
)

basic_model = sm.OLS.from_formula(formula_basic, data=df).fit()

country_model = sm.OLS.from_formula(formula_country, data=df).fit()

print(country_model.summary())

print("\nComparison: Basic Model vs Country Model")

country_comparison = sm.stats.anova_lm(
    basic_model,
    country_model
)

print(country_comparison)

country_comparison.to_csv("country_model_comparison.csv")

with open("country_regression_results.txt", "w") as file:
    file.write(country_model.summary().as_text())
    
# Country Interaction Regression

print("COUNTRY INTERACTION REGRESSION")

formula_interaction = (
    "Q('PREVALENCE OF CHILDREN WITH ANEMIA AGED 6-59 MONTHS') ~ "
    "Q('PREVALENCE OF ANEMIA IN PREGANT WOMEN') * C(COUNTRY) + "
    "Q('PREVALENCE OF ANEMIA IN WOMEN OF REPRODUCTIVE AGE')"
)

interaction_model = sm.OLS.from_formula(
    formula_interaction,
    data=df
).fit()

print(interaction_model.summary())

print("\nComparison: Country Model vs Interaction Model")

interaction_comparison = sm.stats.anova_lm(
    country_model,
    interaction_model
)

print(interaction_comparison)

interaction_comparison.to_csv("interaction_model_comparison.csv")

with open("interaction_regression_results.txt", "w") as file:
    file.write(interaction_model.summary().as_text())

# Regression Assumption Tests

from statsmodels.stats.diagnostic import het_breuschpagan

print("REGRESSION ASSUMPTION TESTS")

# Shapiro-Wilk Test: Normality of Residuals
shapiro_test = stats.shapiro(interaction_model.resid)

print("\nShapiro-Wilk Test")
print("Test Statistic:", shapiro_test.statistic)
print("P-value:", shapiro_test.pvalue)

if shapiro_test.pvalue < 0.05:
    print("Reject H0: Residuals are not normally distributed")
else:
    print("Fail to reject H0: No significant evidence against normality")

# Breusch-Pagan Test: Constant Variance
bp_test = het_breuschpagan(
    interaction_model.resid,
    interaction_model.model.exog
)

print("\nBreusch-Pagan Test")
print("LM Statistic:", bp_test[0])
print("P-value:", bp_test[1])

if bp_test[1] < 0.05:
    print("Reject H0: Evidence of unequal residual variance")
else:
    print("Fail to reject H0: No significant evidence of unequal residual variance")

# Save Test Results
assumption_results = pd.DataFrame({
    "Test": ["Shapiro-Wilk", "Breusch-Pagan"],
    "Statistic": [shapiro_test.statistic, bp_test[0]],
    "P-value": [shapiro_test.pvalue, bp_test[1]]
})

assumption_results.to_csv("assumption_tests.csv", index=False)

# Regression Assumption Tests

from statsmodels.stats.diagnostic import het_breuschpagan

print("REGRESSION ASSUMPTION TESTS")

# Shapiro-Wilk Test: Normality of Residuals
shapiro_test = stats.shapiro(interaction_model.resid)

print("\nShapiro-Wilk Test")
print("Test Statistic:", shapiro_test.statistic)
print("P-value:", shapiro_test.pvalue)

if shapiro_test.pvalue < 0.05:
    print("Reject H0: Residuals are not normally distributed")
else:
    print("Fail to reject H0: No significant evidence against normality")

# Breusch-Pagan Test: Constant Variance
bp_test = het_breuschpagan(
    interaction_model.resid,
    interaction_model.model.exog
)

print("\nBreusch-Pagan Test")
print("LM Statistic:", bp_test[0])
print("P-value:", bp_test[1])

if bp_test[1] < 0.05:
    print("Reject H0: Evidence of unequal residual variance")
else:
    print("Fail to reject H0: No significant evidence of unequal residual variance")

# Save Test Results
assumption_results = pd.DataFrame({
    "Test": ["Shapiro-Wilk", "Breusch-Pagan"],
    "Statistic": [shapiro_test.statistic, bp_test[0]],
    "P-value": [shapiro_test.pvalue, bp_test[1]]
})

assumption_results.to_csv("assumption_tests.csv", index=False)

# Diagnostic Plots for Interaction Model
# Residual Plot
plt.figure(figsize=(6, 4))
plt.scatter(interaction_model.fittedvalues, interaction_model.resid)
plt.axhline(y=0, color="red", linestyle="--")
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Plot - Interaction Model")
plt.tight_layout()
plt.savefig("residual_plot.png")
plt.show()

# Q-Q Plot
plt.figure(figsize=(6, 4))
stats.probplot(interaction_model.resid, dist="norm", plot=plt)
plt.title("Q-Q Plot - Interaction Model")
plt.tight_layout()
plt.savefig("qq_plot.png")
plt.show()

# Scale-Location Plot
standardized_resid = interaction_model.get_influence().resid_studentized_internal
sqrt_abs_resid = np.sqrt(np.abs(standardized_resid))

plt.figure(figsize=(6, 4))
plt.scatter(interaction_model.fittedvalues, sqrt_abs_resid, alpha=0.7)
plt.xlabel("Predicted Values")
plt.ylabel("Square Root of Absolute Standardized Residuals")
plt.title("Scale-Location Plot - Interaction Model")
plt.tight_layout()
plt.savefig("scale_location_plot.png")
plt.show()
