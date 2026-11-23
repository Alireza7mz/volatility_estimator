



# Data processing and numerical computations
import numpy as np
import pandas as pd

# Plotting and reporting
import matplotlib.pyplot as plt
import seaborn as sns

# Preprocessing and Ridge modeling
from sklearn.linear_model import RidgeCV

# Multicollinearity check (VIF)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

# Model evaluation metrics
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    accuracy_score,
    confusion_matrix,
    classification_report,
    max_error,
    silhouette_score
)




from data_loader import get_cleaned_data

# Daily Data
daily_df = get_cleaned_data(timeframe="1D")
df = get_cleaned_data(timeframe="1h")







# =========================================================================== 1. TARGET VARIABLE Y (Predict t+1 volatility)



# Target: tomorrow's Rogers-Satchell log-volatility
daily_df["Target_Y"] = np.log(daily_df["RS_Vol_1D"] + 1e-8).shift(-1)




# Final feature list (Variance + Memory categories)
feature_cols = [
    # Variance category
    "Log_RS_Vol_1D_ZScore",
    "Candle_Efficiency_Abs",
    "Jump_Ratio_ZScore",
    "SV_Asymmetry_ZScore",
    "Drift_ZScore",

    # Memory category
    "Vol_Divergence_1_5",
    "Vol_Term_Structure_5_22",
    "Log_RS_Vol_22D_ZScore",
    "Vol_of_Vol_ZScore",
    "Log_RS_Autocorr1",
    "KER_22D",
]


# Drop last row (Target_Y is NaN for the last day) and clean initial NaNs
clean_df = daily_df.dropna(subset=feature_cols + ["Target_Y"]).copy()


X = clean_df[feature_cols]
y = clean_df["Target_Y"]




# =========================================================================== 2. WALK-FORWARD VALIDATION (Expanding Window)




min_train_size = 252  # Minimum training size: 1 trading year
predictions = []
actuals = []
dates = []
coefficients = []



# Alpha range for Ridge
alphas = np.logspace(-3, 3, 50)



# Walk-Forward loop (train on past, predict exactly 1 day ahead)
for i in range(min_train_size, len(clean_df)):
    # Training data: from start to day i-1
    X_train = X.iloc[:i]
    y_train = y.iloc[:i]

    # Test data: exactly day i (out-of-sample)
    X_test = X.iloc[i : i + 1]
    y_test = y.iloc[i]

    # Ridge with internal CV on training data
    model = RidgeCV(alphas=alphas, cv=5)
    model.fit(X_train, y_train)

    # Out-of-sample prediction
    y_pred = model.predict(X_test)[0]

    # Store results
    predictions.append(y_pred)
    actuals.append(y_test)
    dates.append(clean_df.index[i])
    coefficients.append(model.coef_)



# Results DataFrame
results_df = pd.DataFrame(
    {"Actual": actuals, "Predicted": predictions}, index=dates
)




# =========================================================================== 3. OUT-OF-SAMPLE EVALUATION METRICS

oos_r2 = r2_score(results_df["Actual"], results_df["Predicted"])
oos_rmse = np.sqrt(
    mean_squared_error(results_df["Actual"], results_df["Predicted"])
)
oos_mae = np.mean(np.abs(results_df["Actual"] - results_df["Predicted"]))

# Directional accuracy (vol expansion/contraction)
actual_diff = np.diff(results_df["Actual"])
pred_diff = np.diff(results_df["Predicted"])
dir_accuracy = np.mean(np.sign(actual_diff) == np.sign(pred_diff)) * 100




# print("=== Out-of-Sample Evaluation Results (Walk-Forward) ===")
# print(f"OOS R-Squared (R²): {oos_r2:.4f}")
# print(f"OOS RMSE:           {oos_rmse:.4f}")
# print(f"OOS MAE:            {oos_mae:.4f}")
# print(f"Directional Acc:    {dir_accuracy:.2f}%")






# # =========================================================================== CALCULATE MODEL ERROR IN PIPS

# # 1. Convert actual and predicted values to pips
# close_prices = clean_df.loc[results_df["Actual"].index, "Close"]

# actual_pips = np.exp(results_df["Actual"]) * close_prices * 10000
# predicted_pips = np.exp(results_df["Predicted"]) * close_prices * 10000

# # 2. MAE in pips
# mae_pips = np.mean(np.abs(actual_pips - predicted_pips))

# # 3. RMSE in pips
# rmse_pips = np.sqrt(np.mean((actual_pips - predicted_pips) ** 2))

# # 4. Corrected R2 in pips space
# r2_pips_corrected = r2_score(actual_pips, predicted_pips)

# print(
#     f"Mean Absolute Error (MAE) in pips: {mae_pips:.2f} Pips"
# )
# print(f"Root Mean Squared Error (RMSE) in pips: {rmse_pips:.2f} Pips")
# print(f"R-Squared (Corrected, Pips Space): {r2_pips_corrected:.4f}")


# # Calculate Median Absolute Error
# medae_pips = np.median(np.abs(actual_pips - predicted_pips))

# print(f"Mean Absolute Error (MAE): {mae_pips:.2f} Pips")
# print(f"Median Absolute Error (MedAE - normal days): {medae_pips:.2f} Pips")






# ---------------------------------------------------------
# 4. EXPORT CLEAN LINEAR MODEL PREDICTIONS FOR PIPELINE
# ---------------------------------------------------------

# 1. Create output dataframe with standard columns
df_linear_export = pd.DataFrame(
    {
        "pred_linear": results_df[
            "Predicted"
        ],  # OOS predictions from linear model for next-day volatility
        "target_actual": results_df[
            "Actual"
        ],  # Actual target values (for error calculation / benchmarking)
    },
    index=results_df.index,
)



# 2. Convert datetime index to timestamp column
df_linear_export = df_linear_export.reset_index()
df_linear_export = df_linear_export.rename(columns={"index": "timestamp"})



# 3. Save clean output to CSV file
df_linear_export.to_csv("linear_model_preds.csv", index=False)



print("✅ Linear model output file successfully saved:")
print(f"Number of predicted records: {len(df_linear_export)}")
print(df_linear_export.head())

