"""
Data loading and preprocessing module for time series forecasting.
Handles dataset loading, normalization, and sequence creation.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional
import yfinance as yf


class TimeSeriesDataLoader:
    """
    Loads and preprocesses time series data for deep learning models.
    Supports both yfinance data and statsmodels datasets.
    """
    
    def __init__(self, sequence_length: int = 60, forecast_horizon: int = 1):
        """
        Initialize the data loader.
        
        Args:
            sequence_length: Number of past time steps to use as input
            forecast_horizon: Number of future time steps to predict
        """
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        self.scaler = StandardScaler()
        self.data = None
        self.feature_columns = None
        
    def load_sp500_data(self, start_date: str = "2010-01-01", 
                        end_date: str = "2024-11-01") -> pd.DataFrame:
        """
        Load S&P 500 index data from yfinance.
        
        Args:
            start_date: Start date for data retrieval
            end_date: End date for data retrieval
            
        Returns:
            DataFrame with S&P 500 data
        """
        print(f"Downloading S&P 500 data from {start_date} to {end_date}...")
        sp500 = yf.download("^GSPC", start=start_date, end=end_date, progress=False)
        
        # Create additional features
        sp500['Returns'] = sp500['Close'].pct_change()
        sp500['MA_7'] = sp500['Close'].rolling(window=7).mean()
        sp500['MA_21'] = sp500['Close'].rolling(window=21).mean()
        sp500['Volatility'] = sp500['Returns'].rolling(window=21).std()
        sp500['Volume_MA'] = sp500['Volume'].rolling(window=7).mean()
        
        # Drop NaN values
        sp500 = sp500.dropna()
        
        self.data = sp500
        self.feature_columns = ['Close', 'Returns', 'MA_7', 'MA_21', 
                                'Volatility', 'Volume', 'Volume_MA']
        
        print(f"Loaded {len(sp500)} data points with {len(self.feature_columns)} features")
        return sp500
    
    def normalize_data(self, data: np.ndarray) -> np.ndarray:
        """
        Normalize data using StandardScaler.
        
        Args:
            data: Input data array
            
        Returns:
            Normalized data array
        """
        return self.scaler.fit_transform(data)
    
    def create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create overlapping sequences for time series prediction.
        
        Args:
            data: Input data array (samples, features)
            
        Returns:
            X: Input sequences (samples, sequence_length, features)
            y: Target values (samples, forecast_horizon)
        """
        X, y = [], []
        
        for i in range(len(data) - self.sequence_length - self.forecast_horizon + 1):
            X.append(data[i:i + self.sequence_length])
            # Predict only the 'Close' price (first feature)
            y.append(data[i + self.sequence_length:
                         i + self.sequence_length + self.forecast_horizon, 0])
        
        return np.array(X), np.array(y)
    
    def prepare_data(self, train_split: float = 0.7, 
                     val_split: float = 0.15) -> Tuple:
        """
        Prepare train, validation, and test datasets.
        
        Args:
            train_split: Proportion of data for training
            val_split: Proportion of data for validation
            
        Returns:
            Tuple of (X_train, y_train, X_val, y_val, X_test, y_test)
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_sp500_data() first.")
        
        # Extract features
        data_values = self.data[self.feature_columns].values
        
        # Normalize
        normalized_data = self.normalize_data(data_values)
        
        # Create sequences
        X, y = self.create_sequences(normalized_data)
        
        # Split data
        n_samples = len(X)
        train_end = int(n_samples * train_split)
        val_end = int(n_samples * (train_split + val_split))
        
        X_train, y_train = X[:train_end], y[:train_end]
        X_val, y_val = X[train_end:val_end], y[train_end:val_end]
        X_test, y_test = X[val_end:], y[val_end:]
        
        print(f"\nData splits:")
        print(f"Training: {len(X_train)} samples")
        print(f"Validation: {len(X_val)} samples")
        print(f"Testing: {len(X_test)} samples")
        print(f"Input shape: {X_train.shape}")
        print(f"Output shape: {y_train.shape}")
        
        return X_train, y_train, X_val, y_val, X_test, y_test
    
    def inverse_transform_predictions(self, predictions: np.ndarray) -> np.ndarray:
        """
        Transform normalized predictions back to original scale.
        
        Args:
            predictions: Normalized predictions
            
        Returns:
            Predictions in original scale
        """
        # Create array with same shape as original features
        dummy = np.zeros((predictions.shape[0], len(self.feature_columns)))
        dummy[:, 0] = predictions.flatten()  # Put predictions in 'Close' column
        
        # Inverse transform
        inverse = self.scaler.inverse_transform(dummy)
        
        return inverse[:, 0]
