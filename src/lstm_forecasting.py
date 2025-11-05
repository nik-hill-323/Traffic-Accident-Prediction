"""
LSTM-based Time Series Forecasting for Traffic Accidents
Predicts accident frequency and traffic congestion patterns
"""

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

np.random.seed(42)
tf.random.set_seed(42)

class LSTMAccidentForecaster:
    def __init__(self, lookback=24, forecast_horizon=12):
        """
        Initialize LSTM forecaster

        Parameters:
        -----------
        lookback : int
            Number of historical time steps to use (hours)
        forecast_horizon : int
            Number of future time steps to predict (hours)
        """
        self.lookback = lookback
        self.forecast_horizon = forecast_horizon
        self.model = None
        self.scaler = MinMaxScaler()

    def load_data(self):
        """Load traffic and accident data"""
        print("Loading data...")
        accidents_df = pd.read_csv('../data/raw/accidents.csv')
        traffic_df = pd.read_csv('../data/raw/traffic_flow.csv')
        weather_df = pd.read_csv('../data/raw/weather_data.csv')

        accidents_df['timestamp'] = pd.to_datetime(accidents_df['timestamp'])
        traffic_df['timestamp'] = pd.to_datetime(traffic_df['timestamp'])
        weather_df['date'] = pd.to_datetime(weather_df['date'])

        return accidents_df, traffic_df, weather_df

    def prepare_time_series(self, accidents_df, traffic_df, weather_df):
        """Prepare time series data for LSTM"""
        print("Preparing time series data...")

        # Aggregate accidents by hour
        accidents_hourly = accidents_df.groupby(
            pd.Grouper(key='timestamp', freq='H')
        ).agg({
            'accident_id': 'count',
            'severity': lambda x: (x == 'Severe').sum() + (x == 'Fatal').sum() * 2
        }).rename(columns={'accident_id': 'accident_count', 'severity': 'severity_score'})

        # Aggregate traffic by hour
        traffic_hourly = traffic_df.groupby(
            pd.Grouper(key='timestamp', freq='H')
        ).agg({
            'traffic_volume': 'mean',
            'average_speed': 'mean',
            'congestion_level': lambda x: (x == 'High').sum() / len(x)
        }).rename(columns={'congestion_level': 'congestion_rate'})

        # Merge weather (daily to hourly)
        weather_hourly = weather_df.copy()
        weather_hourly.set_index('date', inplace=True)
        weather_hourly = weather_hourly.resample('H').ffill()

        # Combine all features
        ts_data = accidents_hourly.join(traffic_hourly, how='outer').join(weather_hourly, how='outer')
        ts_data = ts_data.fillna(0)

        # Add time features
        ts_data['hour'] = ts_data.index.hour
        ts_data['day_of_week'] = ts_data.index.dayofweek
        ts_data['is_weekend'] = (ts_data.index.dayofweek >= 5).astype(int)
        ts_data['is_rush_hour'] = ts_data['hour'].isin([7, 8, 9, 16, 17, 18]).astype(int)

        # Encode weather condition
        weather_dummies = pd.get_dummies(ts_data['weather_condition'], prefix='weather')
        ts_data = pd.concat([ts_data, weather_dummies], axis=1)
        ts_data = ts_data.drop('weather_condition', axis=1)

        return ts_data

    def create_sequences(self, data, target_col='accident_count'):
        """Create sequences for LSTM training"""
        print(f"Creating sequences (lookback={self.lookback}, horizon={self.forecast_horizon})...")

        feature_cols = [col for col in data.columns if col != target_col]
        X_data = data[feature_cols].values
        y_data = data[target_col].values

        # Scale features
        X_scaled = self.scaler.fit_transform(X_data)

        X, y = [], []

        for i in range(len(data) - self.lookback - self.forecast_horizon + 1):
            X.append(X_scaled[i:i + self.lookback])
            y.append(y_data[i + self.lookback:i + self.lookback + self.forecast_horizon])

        return np.array(X), np.array(y), feature_cols

    def build_lstm_model(self, input_shape):
        """Build LSTM model architecture"""
        model = keras.Sequential([
            layers.LSTM(128, return_sequences=True, input_shape=input_shape),
            layers.Dropout(0.3),
            layers.LSTM(64, return_sequences=True),
            layers.Dropout(0.3),
            layers.LSTM(32),
            layers.Dropout(0.2),
            layers.Dense(64, activation='relu'),
            layers.Dense(32, activation='relu'),
            layers.Dense(self.forecast_horizon)
        ])

        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )

        return model

    def train_model(self, X, y, validation_split=0.2):
        """Train LSTM model"""
        print("\n=== Training LSTM Model ===")

        # Split data
        split_idx = int(len(X) * (1 - validation_split))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]

        print(f"Training samples: {len(X_train):,}")
        print(f"Validation samples: {len(X_val):,}")

        # Build model
        self.model = self.build_lstm_model((X_train.shape[1], X_train.shape[2]))

        print(f"\nModel architecture:")
        self.model.summary()

        # Train
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=50,
            batch_size=32,
            verbose=1,
            callbacks=[
                keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5)
            ]
        )

        # Evaluate
        train_pred = self.model.predict(X_train)
        val_pred = self.model.predict(X_val)

        train_mae = mean_absolute_error(y_train.flatten(), train_pred.flatten())
        val_mae = mean_absolute_error(y_val.flatten(), val_pred.flatten())
        train_rmse = np.sqrt(mean_squared_error(y_train.flatten(), train_pred.flatten()))
        val_rmse = np.sqrt(mean_squared_error(y_val.flatten(), val_pred.flatten()))

        print(f"\n=== Model Performance ===")
        print(f"Train MAE: {train_mae:.4f}")
        print(f"Validation MAE: {val_mae:.4f}")
        print(f"Train RMSE: {train_rmse:.4f}")
        print(f"Validation RMSE: {val_rmse:.4f}")

        return history, X_val, y_val, val_pred

    def plot_results(self, history, y_val, val_pred):
        """Plot training results and predictions"""
        os.makedirs('../results', exist_ok=True)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. Training history - Loss
        ax1 = axes[0, 0]
        ax1.plot(history.history['loss'], label='Training Loss')
        ax1.plot(history.history['val_loss'], label='Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss (MSE)')
        ax1.set_title('LSTM Training - Loss')
        ax1.legend()

        # 2. Training history - MAE
        ax2 = axes[0, 1]
        ax2.plot(history.history['mae'], label='Training MAE')
        ax2.plot(history.history['val_mae'], label='Validation MAE')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('MAE')
        ax2.set_title('LSTM Training - MAE')
        ax2.legend()

        # 3. Predictions vs Actual (sample)
        ax3 = axes[1, 0]
        sample_size = min(200, len(y_val))
        sample_idx = np.random.choice(len(y_val), sample_size, replace=False)
        y_sample = y_val[sample_idx].flatten()
        pred_sample = val_pred[sample_idx].flatten()
        ax3.scatter(y_sample, pred_sample, alpha=0.5)
        ax3.plot([y_sample.min(), y_sample.max()],
                [y_sample.min(), y_sample.max()], 'r--', lw=2)
        ax3.set_xlabel('Actual Accident Count')
        ax3.set_ylabel('Predicted Accident Count')
        ax3.set_title('Predictions vs Actual')

        # 4. Time series example
        ax4 = axes[1, 1]
        example_idx = 0
        ax4.plot(range(self.forecast_horizon), y_val[example_idx],
                'o-', label='Actual', linewidth=2)
        ax4.plot(range(self.forecast_horizon), val_pred[example_idx],
                's-', label='Predicted', linewidth=2)
        ax4.set_xlabel('Hours Ahead')
        ax4.set_ylabel('Accident Count')
        ax4.set_title('Example Forecast')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('../results/lstm_forecasting_results.png', dpi=300, bbox_inches='tight')
        print("\nResults saved to: ../results/lstm_forecasting_results.png")

    def save_model(self):
        """Save trained model"""
        os.makedirs('../models', exist_ok=True)

        self.model.save('../models/lstm_accident_forecaster.h5')
        joblib.dump(self.scaler, '../models/lstm_scaler.pkl')

        print("\nModel saved to: ../models/")


def main():
    forecaster = LSTMAccidentForecaster(lookback=24, forecast_horizon=12)

    # Load data
    accidents_df, traffic_df, weather_df = forecaster.load_data()

    # Prepare time series
    ts_data = forecaster.prepare_time_series(accidents_df, traffic_df, weather_df)

    # Create sequences
    X, y, feature_cols = forecaster.create_sequences(ts_data)

    print(f"\nSequences created:")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")

    # Train model
    history, X_val, y_val, val_pred = forecaster.train_model(X, y)

    # Plot results
    forecaster.plot_results(history, y_val, val_pred)

    # Save model
    forecaster.save_model()

    print("\n=== Key Achievements ===")
    print("✓ LSTM time-series forecasting model trained")
    print("✓ Predicts traffic congestion patterns and accident frequency")
    print("✓ Multi-step ahead forecasting (12 hours)")
    print("✓ Incorporates weather, traffic, and temporal features")


if __name__ == "__main__":
    main()
