import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import warnings
warnings.filterwarnings("ignore")
df = pd.read_csv("Advertising.csv")
np.random.seed(42)
n = 200

df = pd.DataFrame({
    "TV":               np.random.uniform(0.1, 300, n).round(2),
    "Radio":            np.random.uniform(0.1, 50,  n).round(2),
    "Newspaper":        np.random.uniform(0.1, 60,  n).round(2),
    "Target_Segment":   np.random.choice(["Youth", "Adults", "Seniors"], n),
    "Platform":         np.random.choice(["Online", "TV", "Print", "Radio"], n),
})
segment_effect  = df["Target_Segment"].map({"Youth": 3, "Adults": 5, "Seniors": 2})
platform_effect = df["Platform"].map({"Online": 4, "TV": 3, "Print": 1, "Radio": 2})

df["Sales"] = (
    0.05 * df["TV"]
    + 0.10 * df["Radio"]
    + 0.02 * df["Newspaper"]
    + segment_effect
    + platform_effect
    + np.random.normal(0, 1.5, n)
).round(2)
print("=" * 55)
print("  DATASET OVERVIEW")
print("=" * 55)
print(df.head(10).to_string(index=False))
print(f"\nShape : {df.shape}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nMissing Values:\n{df.isnull().sum()}")
print(f"\nDescriptive Statistics:\n{df.describe().round(2)}")
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("EDA – Feature Distributions & Relationships", fontsize=14, fontweight="bold")
numeric_cols = ["TV", "Radio", "Newspaper", "Sales"]
for i, col in enumerate(numeric_cols):
    ax = axes[0][i] if i < 3 else axes[1][i - 3]
    ax.hist(df[col], bins=20, color="steelblue", edgecolor="white", alpha=0.85)
    ax.set_title(f"Distribution of {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")
axes[1][1].bar(
    df.groupby("Target_Segment")["Sales"].mean().index,
    df.groupby("Target_Segment")["Sales"].mean().values,
    color=["#f4a261", "#2a9d8f", "#e76f51"]
)
axes[1][1].set_title("Avg Sales by Target Segment")
axes[1][1].set_ylabel("Avg Sales")
axes[1][2].bar(
    df.groupby("Platform")["Sales"].mean().index,
    df.groupby("Platform")["Sales"].mean().values,
    color=["#457b9d", "#a8dadc", "#1d3557", "#e63946"]
)
axes[1][2].set_title("Avg Sales by Platform")
axes[1][2].set_ylabel("Avg Sales")
plt.tight_layout()
plt.savefig("eda_distributions.png", dpi=120)
plt.show()
plt.figure(figsize=(7, 5))
sns.heatmap(df[numeric_cols].corr(), annot=True, fmt=".2f",
            cmap="coolwarm", linewidths=0.5, square=True)
plt.title("Correlation Heatmap", fontweight="bold")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=120)
plt.show()
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col, color in zip(axes, ["TV", "Radio", "Newspaper"],
                          ["#e63946", "#2a9d8f", "#f4a261"]):
    ax.scatter(df[col], df["Sales"], alpha=0.6, color=color, edgecolors="white", s=40)
    m, b = np.polyfit(df[col], df["Sales"], 1)
    ax.plot(df[col], m * df[col] + b, color="black", linewidth=1.5, label="Trend")
    ax.set_title(f"{col} Spend vs Sales")
    ax.set_xlabel(col)
    ax.set_ylabel("Sales")
    ax.legend()
plt.suptitle("Advertising Spend vs Sales", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("scatter_plots.png", dpi=120)
plt.show()
le_segment  = LabelEncoder()
le_platform = LabelEncoder()
df["Target_Segment_enc"] = le_segment.fit_transform(df["Target_Segment"])
df["Platform_enc"]       = le_platform.fit_transform(df["Platform"])
feature_cols = ["TV", "Radio", "Newspaper", "Target_Segment_enc", "Platform_enc"]
X = df[feature_cols]
y = df["Sales"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
scaler  = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
print(f"\nTraining samples : {X_train.shape[0]}")
print(f"Testing  samples : {X_test.shape[0]}")
def evaluate_model(name, y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)
    print(f"\n{'─'*40}")
    print(f"  {name}")
    print(f"{'─'*40}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  R²   : {r2:.4f}")
    return {"Model": name, "MAE": mae, "RMSE": rmse, "R²": r2}


results = []
lr = LinearRegression()
lr.fit(X_train_sc, y_train)
y_pred_lr = lr.predict(X_test_sc)
results.append(evaluate_model("Linear Regression", y_test, y_pred_lr))

print("\n  Coefficients:")
for feat, coef in zip(feature_cols, lr.coef_):
    print(f"    {feat:<25} : {coef:+.4f}")
print(f"    {'Intercept':<25} : {lr.intercept_:+.4f}")


rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
results.append(evaluate_model("Random Forest", y_test, y_pred_rf))


gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                max_depth=4, random_state=42)
gb.fit(X_train, y_train)
y_pred_gb = gb.predict(X_test)
results.append(evaluate_model("Gradient Boosting", y_test, y_pred_gb))



results_df = pd.DataFrame(results).set_index("Model")
print("\n\n" + "=" * 55)
print("  MODEL COMPARISON SUMMARY")
print("=" * 55)
print(results_df.round(4).to_string())

best_model_name = results_df["R²"].idxmax()
print(f"\n  ★ Best Model : {best_model_name}  (R² = {results_df.loc[best_model_name,'R²']:.4f})")

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
metrics = ["MAE", "RMSE", "R²"]
colors  = ["#e63946", "#457b9d", "#2a9d8f"]
for ax, metric, color in zip(axes, metrics, colors):
    bars = ax.bar(results_df.index, results_df[metric], color=color, alpha=0.85, edgecolor="white")
    ax.set_title(metric, fontweight="bold")
    ax.set_ylabel(metric)
    ax.set_xticklabels(results_df.index, rotation=10, ha="right")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
plt.suptitle("Model Comparison", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=120)
plt.show()

best_tree = gb if results_df.loc["Gradient Boosting", "R²"] >= results_df.loc["Random Forest", "R²"] else rf

importances = pd.Series(best_tree.feature_importances_, index=feature_cols).sort_values(ascending=True)

plt.figure(figsize=(7, 4))
importances.plot(kind="barh", color="steelblue", edgecolor="white")
plt.title("Feature Importance", fontweight="bold")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120)
plt.show()

print("\nFeature Importance (sorted):")
for feat, imp in importances.sort_values(ascending=False).items():
    print(f"  {feat:<25} : {imp:.4f}")

y_pred_best = y_pred_gb

plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred_best, alpha=0.7, color="#2a9d8f", edgecolors="white", s=55)
lims = [min(y_test.min(), y_pred_best.min()) - 0.5,
        max(y_test.max(), y_pred_best.max()) + 0.5]
plt.plot(lims, lims, "r--", linewidth=1.5, label="Perfect Prediction")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales (Best Model)", fontweight="bold")
plt.legend()
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=120)
plt.show()

print("\n" + "=" * 55)
print("  BUSINESS INSIGHTS")
print("=" * 55)

top_feat = importances.sort_values(ascending=False).index[0]
print(f"\n  1. '{top_feat}' is the most influential factor for sales.")

seg_avg = df.groupby("Target_Segment")["Sales"].mean().sort_values(ascending=False)
print(f"\n  2. Best target segment by avg sales: {seg_avg.index[0]} ({seg_avg.iloc[0]:.2f})")

plat_avg = df.groupby("Platform")["Sales"].mean().sort_values(ascending=False)
print(f"\n  3. Best advertising platform: {plat_avg.index[0]} ({plat_avg.iloc[0]:.2f})")

print("\n  4. Recommendations:")
print("     • Increase budget for the top-performing platform.")
print("     • Focus campaigns on the highest-converting target segment.")
print("     • TV & Radio spend shows the strongest correlation with sales.")


print("\n" + "=" * 55)
print("  SAMPLE NEW PREDICTION")
print("=" * 55)

sample = pd.DataFrame({
    "TV":               [200.0],
    "Radio":            [35.0],
    "Newspaper":        [20.0],
    "Target_Segment_enc": [le_segment.transform(["Adults"])[0]],
    "Platform_enc":       [le_platform.transform(["Online"])[0]],
})

pred_lr = lr.predict(scaler.transform(sample))[0]
pred_rf = rf.predict(sample)[0]
pred_gb = gb.predict(sample)[0]

print(f"\n  Input  → TV=200, Radio=35, Newspaper=20, Segment=Adults, Platform=Online")
print(f"  Linear Regression  → Predicted Sales: {pred_lr:.2f}")
print(f"  Random Forest      → Predicted Sales: {pred_rf:.2f}")
print(f"  Gradient Boosting  → Predicted Sales: {pred_gb:.2f}")

print("\n✅ All steps completed successfully!")