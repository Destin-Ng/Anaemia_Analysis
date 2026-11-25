import pandas as pd
from scipy import stats
import statsmodels.api as sm
import matplotlib.pyplot as plt
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Load dataset
DATA_FILE = r"C:\Users\User\Documents\Personal\BridgeWater Uni\Class\Fall 2026\MATH 350\Final Project\Anaemia_Analysis\Anaemia Estimates\Cleaned Anemia Dataset.xlsx"

df = pd.read_excel(DATA_FILE, sheet_name="Cleaned data")

# Select the variables
Y = df["PREVALENCE OF CHILDREN WITH ANEMIA AGED 6-59 MONTHS"]
X = df[[
    "PREVALENCE OF ANEMIA IN PREGANT WOMEN",
    "PREVALENCE OF ANEMIA IN WOMEN OF REPRODUCTIVE AGE"
]]

# Descriptive statistics
print("Descriptive Statistics")
print(df[[Y.name] + list(X.columns)].describe())

# Correlation
print("\nCorrelation")
print(df[[Y.name] + list(X.columns)].corr())

# Multiple Linear Regression
X = sm.add_constant(X)
model = sm.OLS(Y, X).fit()

print("\nRegression Results")
print(model.summary())

# ANOVA
print("\nANOVA")
print(sm.stats.anova_lm(
    sm.OLS.from_formula(
        "Q('PREVALENCE OF CHILDREN WITH ANEMIA AGED 6-59 MONTHS') ~ Q('PREVALENCE OF ANEMIA IN PREGANT WOMEN') + Q('PREVALENCE OF ANEMIA IN WOMEN OF REPRODUCTIVE AGE')",
        data=df
    ).fit(),
    typ=2
))

# Hypothesis Tests
print("\nHypothesis Tests")
print("Overall F-test p-value:", model.f_pvalue)

for variable in model.params.index:
    if variable != "const":
        print(variable, "p-value:", model.pvalues[variable])

# VIF
print("\nVIF")
for i in range(1, X.shape[1]):
    print(X.columns[i], variance_inflation_factor(X.values, i))
    
# Residual Plot
plt.scatter(model.fittedvalues, model.resid)
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()

# Q-Q Plot (Normality of Residuals)
plt.figure(figsize=(6, 4))
stats.probplot(model.resid, dist="norm", plot=plt)
plt.title("Normal Q-Q Plot of Residuals")
plt.tight_layout()
plt.show()