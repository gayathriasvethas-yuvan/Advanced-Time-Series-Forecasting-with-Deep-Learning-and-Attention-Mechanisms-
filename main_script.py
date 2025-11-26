"""
Main execution script for time series forecasting project.
Orchestrates the entire pipeline from data loading to evaluation.
"""

import torch
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from data_loader import TimeSeriesDataLoader
from transformer_model import TransformerTimeSeries, LSTMBaseline
from train import ModelTrainer
from baseline_models import evaluate_baseline_models
from evaluation import ModelEvaluator
from attention_analysis import AttentionAnalyzer
from hyperparameter_tuning import HyperparameterTuner

import argparse
from pathlib import Path


def setup_directories():
    """Create necessary directories for outputs."""
    dirs = ['checkpoints', 'plots', 'results']
    for d in dirs:
        Path(d).mkdir(exist_ok=True)


def main(args):
    """
    Main execution function.
    
    Args:
        args: Command line arguments
    """
    print("=" * 80)
    print("ADVANCED TIME SERIES FORECASTING WITH DEEP LEARNING")
    print("=" * 80)
    
    setup_directories()
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    print(f"\nUsing device: {device}")
    
    # Set random seeds for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # ========================================================================
    # STEP 1: DATA LOADING AND PREPROCESSING
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 1: DATA LOADING AND PREPROCESSING")
    print("=" * 80)
    
    data_loader = TimeSeriesDataLoader(
        sequence_length=args.seq_length,
        forecast_horizon=args.forecast_horizon
    )
    
    # Load S&P 500 data
    data_loader.load_sp500_data(
        start_date=args.start_date,
        end_date=args.end_date
    )
    
    # Prepare train/val/test splits
    X_train, y_train, X_val, y_val, X_test, y_test = data_loader.prepare_data(
        train_split=args.train_split,
        val_split=args.val_split
    )
    
    # ========================================================================
    # STEP 2: HYPERPARAMETER TUNING (Optional)
    # ========================================================================
    if args.tune_hyperparameters:
        print("\n" + "=" * 80)
        print("STEP 2: HYPERPARAMETER TUNING")
        print("=" * 80)
        
        tuner = HyperparameterTuner(X_train, y_train, X_val, y_val, device)
        tuning_results = tuner.optimize(n_trials=args.n_trials)
        
        best_params = tuning_results['best_params']
        print(f"\nBest hyperparameters: {best_params}")
    else:
        # Use default parameters
        best_params = {
            'd_model': 128,
            'nhead': 8,
            'num_layers': 3,
            'dim_feedforward': 512,
            'dropout': 0.2,
            'learning_rate': 0.001,
            'batch_size': 64
        }
        print("\nUsing default hyperparameters (skip tuning with --no-tune)")
    
    # ========================================================================
    # STEP 3: TRAIN TRANSFORMER MODEL
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 3: TRAINING TRANSFORMER MODEL")
    print("=" * 80)
    
    transformer = TransformerTimeSeries(
        input_dim=X_train.shape[2],
        d_model=best_params['d_model'],
        nhead=best_params['nhead'],
        num_layers=best_params['num_layers'],
        dim_feedforward=best_params['dim_feedforward'],
        dropout=best_params['dropout'],
        forecast_horizon=args.forecast_horizon
    )
    
    transformer_trainer = ModelTrainer(transformer, device)
    transformer_history = transformer_trainer.train(
        X_train, y_train, X_val, y_val,
        n_epochs=args.epochs,
        batch_size=best_params['batch_size'],
        learning_rate=best_params['learning_rate'],
        patience=args.patience
    )
    
    # ========================================================================
    # STEP 4: TRAIN LSTM BASELINE
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 4: TRAINING LSTM BASELINE")
    print("=" * 80)
    
    lstm = LSTMBaseline(
        input_dim=X_train.shape[2],
        hidden_dim=128,
        num_layers=2,
        dropout=0.2,
        forecast_horizon=args.forecast_horizon
    )
    
    lstm_trainer = ModelTrainer(lstm, device)
    lstm_history = lstm_trainer.train(
        X_train, y_train, X_val, y_val,
        n_epochs=args.epochs,
        batch_size=64,
        learning_rate=0.001,
        patience=args.patience
    )
    
    # ========================================================================
    # STEP 5: TRAIN TRADITIONAL BASELINES (ARIMA)
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 5: TRAINING TRADITIONAL BASELINES")
    print("=" * 80)
    
    # Extract close prices for ARIMA (univariate)
    close_prices = data_loader.data['Close'].values
    n_train = int(len(close_prices) * args.train_split)
    n_val = int(len(close_prices) * (args.train_split + args.val_split))
    
    train_close = close_prices[:n_train]
    test_close = close_prices[n_val:]
    
    baseline_results = evaluate_baseline_models(train_close, test_close)
    
    # ========================================================================
    # STEP 6: EVALUATION AND COMPARISON
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 6: MODEL EVALUATION")
    print("=" * 80)
    
    evaluator = ModelEvaluator()
    
    # Predict with deep learning models
    transformer_preds = transformer_trainer.predict(X_test)
    lstm_preds = lstm_trainer.predict(X_test)
    
    # Inverse transform predictions
    transformer_preds_original = data_loader.inverse_transform_predictions(transformer_preds)
    lstm_preds_original = data_loader.inverse_transform_predictions(lstm_preds)
    y_test_original = data_loader.inverse_transform_predictions(y_test)
    
    # Evaluate all models
    evaluator.evaluate_model('Transformer', y_test_original, transformer_preds_original)
    evaluator.evaluate_model('LSTM', y_test_original, lstm_preds_original)
    
    # Add baseline results (align test set)
    min_len = min(len(y_test_original), len(baseline_results['ARIMA']['predictions']))
    evaluator.evaluate_model('ARIMA', 
                            test_close[:min_len], 
                            baseline_results['ARIMA']['predictions'][:min_len])
    evaluator.evaluate_model('Naive', 
                            test_close[:min_len], 
                            baseline_results['Naive']['predictions'][:min_len])
    
    # Generate comparison table
    comparison_df = evaluator.create_comparison_table()
    print("\n" + "=" * 80)
    print("PERFORMANCE COMPARISON TABLE")
    print("=" * 80)
    print(comparison_df.to_string(index=False))
    
    # Save comparison table
    comparison_df.to_csv('results/model_comparison.csv', index=False)
    print("\nComparison table saved to results/model_comparison.csv")
    
    # ========================================================================
    # STEP 7: VISUALIZATIONS
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 7: GENERATING VISUALIZATIONS")
    print("=" * 80)
    
    # Plot predictions
    evaluator.plot_predictions('plots/predictions_comparison.png')
    
    # Plot metrics comparison
    evaluator.plot_metrics_comparison('plots/metrics_comparison.png')
    
    # Plot error distributions
    evaluator.plot_error_distribution('plots/error_distribution.png')
    
    # Plot training history
    evaluator.plot_training_history(
        transformer_history['train_losses'],
        transformer_history['val_losses'],
        'plots/transformer_training_history.png'
    )
    
    evaluator.plot_training_history(
        lstm_history['train_losses'],
        lstm_history['val_losses'],
        'plots/lstm_training_history.png'
    )
    
    # Generate evaluation report
    evaluator.generate_report('results/evaluation_report.txt')
    
    # ========================================================================
    # STEP 8: ATTENTION ANALYSIS
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 8: ATTENTION MECHANISM ANALYSIS")
    print("=" * 80)
    
    analyzer = AttentionAnalyzer(transformer, device)
    
    # Analyze attention patterns
    attention_matrices = analyzer.analyze_temporal_patterns(X_test, n_samples=5)
    
    # Plot attention heatmap for first sample
    analyzer.plot_attention_heatmap(
        attention_matrices[0],
        'plots/attention_heatmap.png',
        'Attention Weights - Sample 1'
    )
    
    # Plot attention summary
    analyzer.plot_attention_summary(
        attention_matrices[0],
        'plots/attention_summary.png'
    )
    
    # Plot multiple patterns
    analyzer.plot_multiple_attention_patterns(
        attention_matrices[:3],
        'plots/attention_patterns.png'
    )
    
    # Generate attention report
    analyzer.generate_attention_report(
        attention_matrices,
        'results/attention_analysis_report.txt'
    )
    
    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    print("\n" + "=" * 80)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("\nGenerated outputs:")
    print("  - Checkpoints: checkpoints/")
    print("  - Plots: plots/")
    print("  - Results: results/")
    print("\nBest performing model:", comparison_df.iloc[0]['Model'])
    print(f"Best RMSE: {comparison_df.iloc[0]['RMSE']:.6f}")
    print("\n" + "=" * 80)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Advanced Time Series Forecasting with Deep Learning'
    )
    
    # Data parameters
    parser.add_argument('--start-date', type=str, default='2010-01-01',
                       help='Start date for data (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, default='2024-11-01',
                       help='End date for data (YYYY-MM-DD)')
    parser.add_argument('--seq-length', type=int, default=60,
                       help='Sequence length (lookback window)')
    parser.add_argument('--forecast-horizon', type=int, default=1,
                       help='Forecast horizon (steps ahead)')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=100,
                       help='Maximum number of training epochs')
    parser.add_argument('--patience', type=int, default=15,
                       help='Early stopping patience')
    parser.add_argument('--train-split', type=float, default=0.7,
                       help='Training data proportion')
    parser.add_argument('--val-split', type=float, default=0.15,
                       help='Validation data proportion')
    
    # Hyperparameter tuning
    parser.add_argument('--no-tune', dest='tune_hyperparameters', 
                       action='store_false',
                       help='Skip hyperparameter tuning')
    parser.add_argument('--n-trials', type=int, default=30,
                       help='Number of Optuna trials')
    
    # System parameters
    parser.add_argument('--cpu', action='store_true',
                       help='Force CPU usage')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    parser.set_defaults(tune_hyperparameters=True)
    
    args = parser.parse_args()
    main(args)
