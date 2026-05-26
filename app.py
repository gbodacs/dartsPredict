import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from darts import TimeSeries
from darts.metrics import mae, rmse
from darts.models import LightGBMModel


# ------------------------------------------------------------
# Load configuration
# ------------------------------------------------------------
def load_config(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------
# Create output directory
# ------------------------------------------------------------
def ensure_output_folder(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# Save predictions to CSV
# ------------------------------------------------------------
def save_predictions_csv(test_df, predictions_df, output_path):
    merged = test_df.copy()
    merged["prediction"] = predictions_df["prediction"].values

    merged.to_csv(output_path, index=False)


# ------------------------------------------------------------
# Plot actual vs prediction
# ------------------------------------------------------------
def plot_prediction_vs_actual(actual_series,
                              prediction_series,
                              output_file):
    plt.figure(figsize=(14, 6))

    actual_series.plot(label="Actual")
    prediction_series.plot(label="Prediction")

    plt.title("Prediction vs Actual")
    plt.xlabel("Time")
    plt.ylabel("Target")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()


# ------------------------------------------------------------
# Plot feature trends
# ------------------------------------------------------------
def plot_feature_trends(df,
                        date_column,
                        feature_columns,
                        output_folder):

    for feature in feature_columns:
        plt.figure(figsize=(14, 5))

        plt.plot(df[date_column], df[feature])

        plt.title(f"Trend - {feature}")
        plt.xlabel("Date")
        plt.ylabel(feature)
        plt.grid(True)

        plt.tight_layout()

        output_file = os.path.join(
            output_folder,
            f"trend_{feature}.png"
        )

        plt.savefig(output_file)
        plt.close()


# ------------------------------------------------------------
# Build model from config
# ------------------------------------------------------------
def build_model(model_config: dict):
    model_type = model_config.get("type")

    if model_type == "LightGBMModel":
        return LightGBMModel(
            lags=model_config.get("lags", 14),
            lags_past_covariates=model_config.get(
                "lags_past_covariates",
                14
            ),
            output_chunk_length=model_config.get(
                "output_chunk_length",
                7
            ),
            random_state=model_config.get("random_state", 42)
        )

    raise ValueError(f"Unsupported model type: {model_type}")


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Darts Forecasting Sample Application"
    )

    parser.add_argument(
        "--csv",
        required=True,
        help="Path to input CSV file"
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Path to JSON configuration file"
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Load config
    # --------------------------------------------------------
    config = load_config(args.config)

    date_column = config["date_column"]
    target_column = config["target_column"]
    input_columns = config["input_columns"]
    forecast_horizon = config["forecast_horizon"]
    output_folder = config["output_folder"]

    ensure_output_folder(output_folder)

    # --------------------------------------------------------
    # Load CSV data
    # --------------------------------------------------------
    df = pd.read_csv(args.csv)

    df[date_column] = pd.to_datetime(df[date_column])

    df = df.sort_values(by=date_column)

    # --------------------------------------------------------
    # Create Darts TimeSeries objects
    # --------------------------------------------------------
    target_series = TimeSeries.from_dataframe(
        df,
        time_col=date_column,
        value_cols=target_column
    )

    covariate_series = TimeSeries.from_dataframe(
        df,
        time_col=date_column,
        value_cols=input_columns
    )

    # --------------------------------------------------------
    # Train / test split (80/20)
    # --------------------------------------------------------
    split_index = int(len(df) * 0.8)

    train_target = target_series[:split_index]
    test_target = target_series[split_index:]

    train_covariates = covariate_series[:split_index]
    test_covariates = covariate_series[split_index:]

    test_df = df.iloc[split_index:].copy()


    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------
    model = build_model(config["model"])

    # --------------------------------------------------------
    # Train model
    # --------------------------------------------------------
    model.fit(
        series=train_target,
        past_covariates=train_covariates
    )

    # --------------------------------------------------------
    # Predict
    # --------------------------------------------------------
    predictions = model.predict(
        n=len(test_target),
        past_covariates=covariate_series
    )


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------
    mae_value = mae(test_target, predictions)
    rmse_value = rmse(test_target, predictions)

    print(f"MAE  : {mae_value:.4f}")
    print(f"RMSE : {rmse_value:.4f}")

    # --------------------------------------------------------
    # Convert predictions to dataframe
    # --------------------------------------------------------
    predictions_df = predictions.to_dataframe()
    predictions_df.columns = ["prediction"]

    # --------------------------------------------------------
    # Save predictions CSV
    # --------------------------------------------------------
    predictions_csv_path = os.path.join(
        output_folder,
        "predictions.csv"
    )

    save_predictions_csv(
        test_df,
        predictions_df,
        predictions_csv_path
    )

    print(f"Predictions saved to: {predictions_csv_path}")

    # --------------------------------------------------------
    # Plot predictions vs actual
    # --------------------------------------------------------
    prediction_plot_path = os.path.join(
        output_folder,
        "prediction_vs_actual.png"
    )

    plot_prediction_vs_actual(
        test_target,
        predictions,
        prediction_plot_path
    )

    print(
        f"Prediction chart saved to: {prediction_plot_path}"
    )

    # --------------------------------------------------------
    # Plot feature trends
    # --------------------------------------------------------
    plot_feature_trends(
        df,
        date_column,
        input_columns + [target_column],
        output_folder
    )

    print("Trend charts created.")


if __name__ == "__main__":
    main()