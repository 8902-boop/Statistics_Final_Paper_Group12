# =====================================================================
#  A.1 — IMPORT LIBRARIES
# =====================================================================

import os
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import shapiro, levene, ttest_ind, mannwhitneyu
from statsmodels.tsa.seasonal import seasonal_decompose
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.stattools import durbin_watson


# =====================================================================
#  A.2 — DATA EXTRACTION FUNCTION
# =====================================================================

def extract_monthly_data(folder, lat1, lat2, lon1, lon2):
    files = sorted([f for f in os.listdir(folder) if f.endswith(".HDF5")])
    print(f"\nFound {len(files)} files in {folder}")

    monthly_means = []
    spatial_grids = []

    for f in files:
        path = os.path.join(folder, f)
        with h5py.File(path, "r") as hf:
            rain = hf["Grid"]["precipitation"]
            region_grid = rain[0, lat1:lat2, lon1:lon2]

            monthly_means.append(float(np.nanmean(region_grid)))
            spatial_grids.append(region_grid)

    return np.array(monthly_means), np.array(spatial_grids)


# =====================================================================
#  A.3 — REGION INDEXING + DATA EXTRACTION
# =====================================================================

north_folder = r"C:\Users\paaek\OneDrive\Documents\Desktop\Rainfall project\Northern_China"
east_folder  = r"C:\Users\paaek\OneDrive\Documents\Desktop\Rainfall project\Eastern_China"

# Eastern region index range
E_lat1, E_lat2 = 1080, 1249
E_lon1, E_lon2 = 1100, 1250

# Northern region index range
N_lat1, N_lat2 = 1249, 1450
N_lon1, N_lon2 = 1100, 1250

east_means, east_grids = extract_monthly_data(east_folder, E_lat1, E_lat2, E_lon1, E_lon2)
north_means, north_grids = extract_monthly_data(north_folder, N_lat1, N_lat2, N_lon1, N_lon2)


# =====================================================================
#  A.4 — BUILD DATAFRAME
# =====================================================================

dates = pd.date_range(start="2001-01-01", periods=len(east_means), freq="M")

df = pd.DataFrame({
    "Date": dates,
    "Eastern": east_means,
    "Northern": north_means
})

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month


# =====================================================================
#  A.5 — EXPLORATORY DATA ANALYSIS (PLOTS)
# =====================================================================

# Time series plot
plt.figure(figsize=(14,6))
plt.plot(df["Date"], df["Eastern"], label="Eastern China", color="blue")
plt.plot(df["Date"], df["Northern"], label="Northern China", color="red")
plt.title("Monthly Rainfall Time Series (2001–2024)")
plt.xlabel("Year")
plt.ylabel("Rainfall (mm/hr)")
plt.legend()
plt.grid(True)
plt.show()

# Seasonal Monthly Pattern
monthly_avg = df.groupby("Month").mean()
plt.figure(figsize=(10,5))
plt.plot(monthly_avg.index, monthly_avg["Eastern"], marker="o", label="Eastern")
plt.plot(monthly_avg.index, monthly_avg["Northern"], marker="o", label="Northern")
plt.title("Seasonal Rainfall Pattern")
plt.xlabel("Month")
plt.ylabel("Rainfall (mm/hr)")
plt.legend()
plt.grid(True)
plt.show()

# KDE Distribution
plt.figure(figsize=(12,6))
sns.kdeplot(df["Eastern"], fill=True, label="Eastern")
sns.kdeplot(df["Northern"], fill=True, label="Northern")
plt.title("Rainfall Distribution")
plt.legend()
plt.show()

# Boxplot
plt.figure(figsize=(6,5))
sns.boxplot(data=df[["Eastern","Northern"]])
plt.title("Rainfall Distribution by Region")
plt.show()


# =====================================================================
#  A.6 — SUMMARY STATISTICS
# =====================================================================

stats = pd.DataFrame({
    "Region": ["Eastern", "Northern"],
    "Mean": [df["Eastern"].mean(), df["Northern"].mean()],
    "Median": [df["Eastern"].median(), df["Northern"].median()],
    "Variance": [df["Eastern"].var(), df["Northern"].var()],
    "Std Dev": [df["Eastern"].std(), df["Northern"].std()],
    "CV": [
        df["Eastern"].std() / df["Eastern"].mean(),
        df["Northern"].std() / df["Northern"].mean()
    ]
})

print("\n=== SUMMARY STATISTICS ===")
print(stats)


# =====================================================================
#  A.7 — INFERENTIAL STATISTICS
# =====================================================================

eastern = df["Eastern"].values
northern = df["Northern"].values

print("\nShapiro-Wilk Normality Test")
print("Eastern p =", shapiro(eastern)[1])
print("Northern p =", shapiro(northern)[1])

print("\nLevene’s Test for Equal Variance")
lev_p = levene(eastern, northern)[1]
print("p =", lev_p)

print("\nTwo-Sample T-Test")
print(ttest_ind(eastern, northern, equal_var=(lev_p > 0.05)))

print("\nMann–Whitney U Test")
print(mannwhitneyu(eastern, northern))


# =====================================================================
#  A.8 — LINEAR TREND REGRESSION ANALYSIS
# =====================================================================

def run_regression(label, series):

    reg_df = pd.DataFrame({"Year": df["Year"], "Rainfall": series})
    model = smf.ols("Rainfall ~ Year", data=reg_df).fit()

    print(f"\n--- Regression Results: {label} ---")
    print(model.summary())

    sns.regplot(x="Year", y="Rainfall", data=reg_df, ci=95, line_kws={"color":"red"})
    plt.title(f"{label} Rainfall Trend")
    plt.show()

    return model

model_east = run_regression("Eastern China", df["Eastern"])
model_north = run_regression("Northern China", df["Northern"])


# =====================================================================
#  A.9 — SPATIAL HEATMAPS
# =====================================================================

rain_east_grid = np.nanmean(east_grids, axis=0)
rain_north_grid = np.nanmean(north_grids, axis=0)

sns.heatmap(rain_east_grid, cmap="Blues")
plt.title("Spatial Rainfall Heatmap — Eastern China")
plt.show()

sns.heatmap(rain_north_grid, cmap="OrRd")
plt.title("Spatial Rainfall Heatmap — Northern China")
plt.show()


# =====================================================================
#  A.10 — TIME SERIES DECOMPOSITION
# =====================================================================

df_decomp = df.set_index("Date")

result_east = seasonal_decompose(df_decomp["Eastern"], model="additive", period=12)
result_east.plot()
plt.suptitle("Eastern China — Time Series Decomposition")
plt.show()

result_north = seasonal_decompose(df_decomp["Northern"], model="additive", period=12)
result_north.plot()
plt.suptitle("Northern China — Time Series Decomposition")
plt.show()


# =====================================================================
#  A.11 — DURBIN–WATSON AUTOCORRELATION TEST
# =====================================================================

X_east = sm.add_constant(np.arange(len(east_means)))
model_east = sm.OLS(east_means, X_east).fit()

X_north = sm.add_constant(np.arange(len(north_means)))
model_north = sm.OLS(north_means, X_north).fit()

print("\nDurbin–Watson (Eastern China):", durbin_watson(model_east.resid))
print("Durbin–Watson (Northern China):", durbin_watson(model_north.resid))


# =====================================================================
#  A.12 — RESIDUAL DIAGNOSTICS
# =====================================================================

def check_residuals(model, region_name):

    residuals = pd.Series(model.resid)
    print(f"\n========== RESIDUAL DIAGNOSTICS: {region_name} ==========")
    print(residuals.describe())

    sns.histplot(residuals, kde=True)
    plt.title(f"{region_name} Residual Histogram")
    plt.show()

    sm.qqplot(residuals, line="45")
    plt.title(f"{region_name} Q–Q Plot")
    plt.show()

    plt.scatter(model.fittedvalues, residuals)
    plt.axhline(0, color="red")
    plt.title(f"{region_name} Residuals vs Fitted Values")
    plt.show()


check_residuals(model_east, "Eastern China")
check_residuals(model_north, "Northern China")
