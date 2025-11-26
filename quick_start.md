# Quick Start Guide

## 5-Minute Setup

### Step 1: Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### Step 2: Run the Project

```bash
# Full pipeline with hyperparameter tuning (45-60 min)
python main.py

# OR quick run without tuning (10-15 min)
python main.py --no-tune --epochs 50
```

### Step 3: View Results

```bash
# Check output directories
ls plots/          # All visualizations
ls results/        # Performance reports
ls checkpoints/    # Saved models
```

## Command Examples

### Basic Usage

```bash
# Minimal run
python main.py --no-tune --epochs 30

# Use CPU only
python main.py --cpu --no-tune

# Custom date range
python main.py --start-date 2015-01-01 --end-date 2024-01-01
```

### Advanced Usage

```bash
# Full hyperparameter search
python main.py --n-trials 50 --epochs 150

# Short sequences, longer horizon
python main.py --seq-length 30 --forecast-horizon 5

# Custom train/val split
python main.py --train-split 0.8 --val-split 0.1
```

## Expected Output Structure

```
project/
├── checkpoints/
│   ├── TransformerTimeSeries_best.pth
│   └── LSTMBaseline_best.pth
│
├── plots/
│   ├── predictions_comparison.png
│   ├── metrics_comparison.png
│   ├── error_distribution.png
│   ├── transformer_training_history.png
│   ├── lstm_training_history.png
│   ├── attention_heatmap.png
│   ├── attention_summary.png
│   └── attention_patterns.png
│
└── results/
    ├── model_comparison.csv
    ├── evaluation_report.txt
    └── attention_analysis_report.txt
```

## Understanding the Output

### Console Output

```
=== STEP 1: DATA LOADING ===
Loading S&P 500 data...
✓ Loaded 3750 data points with 7 features

Training: 1800 samples
Validation: 400 samples
Testing: 400 samples

=== STEP 2: HYPERPARAMETER TUNING ===
Trial 1: val_loss = 0.0085
Trial 2: val_loss = 0.0072
...
Best trial value: 0.0065

=== STEP 3: TRAINING TRANSFORMER ===
Epoch [10/100] - Train Loss: 0.008500, Val Loss: 0.007200
Epoch [20/100] - Train Loss: 0.005200, Val Loss: 0.006800
...
Early stopping triggered at epoch 35
Best validation loss: 0.006500

=== PERFORMANCE COMPARISON ===
Model         RMSE      MAE      MAPE
Transformer   47.32    36.85     0.95
LSTM          52.18    40.21     1.08
ARIMA         58.94    45.67     1.23
```

### Key Files

1. **`model_comparison.csv`**: Numerical results for all models
2. **`evaluation_report.txt`**: Detailed text report
3. **`predictions_comparison.png`**: Visual comparison of forecasts
4. **`attention_heatmap.png`**: Attention weight visualization

## Interpreting Results

### Good Performance Indicators

✓ **RMSE < 60**: Reasonable prediction accuracy
✓ **MAPE < 1.5%**: Less than 1.5% average error
✓ **R² > 0.95**: Explains 95%+ of variance
✓ **Transformer beats baselines**: Validates architecture

### Common Issues

❌ **RMSE > 100**: May need more tuning or data
❌ **All models similar**: Features may not be informative
❌ **Overfitting**: Large gap between train/val loss

## Next Steps

### Analyze Attention Patterns
```bash
# Look at attention_heatmap.png
# Dark red = high attention
# Check which past timesteps influence predictions
```

### Modify Hyperparameters
```python
# Edit main.py or use command line
python main.py --seq-length 90 --epochs 200
```

### Try Different Data
```python
# Modify data_loader.py
# Load custom CSV or different stock ticker
```

## Troubleshooting

### Problem: Slow Training
**Solution**: Use GPU or reduce sequence length
```bash
python main.py --seq-length 30 --no-tune
```

### Problem: Out of Memory
**Solution**: Reduce batch size
```bash
python main.py --no-tune  # Uses smaller default batch
```

### Problem: Poor Performance
**Solution**: Run hyperparameter tuning
```bash
python main.py --n-trials 50
```

### Problem: Data Download Fails
**Solution**: Check internet and try alternative date range
```bash
python main.py --start-date 2020-01-01
```

## Performance Expectations

### Training Time
- **CPU**: 45-60 minutes (full run)
- **GPU**: 5-8 minutes (full run)
- **No tuning**: 10-15 minutes

### Memory Usage
- **RAM**: 2-4 GB
- **GPU VRAM**: 2-4 GB (if using GPU)
- **Disk**: ~100 MB for outputs

### Model Performance
- **Transformer RMSE**: 45-55 (typical)
- **Improvement over ARIMA**: 15-25%
- **R² Score**: 0.95-0.98

## Tips for Best Results

1. **Use GPU**: 10x faster training
2. **Run hyperparameter tuning**: Can improve 5-10%
3. **Longer training**: More epochs = better results (up to a point)
4. **More data**: Longer date range improves generalization
5. **Adjust sequence length**: Try 30, 60, 90 days

## Get Help

### Documentation
- `README.md`: Full documentation
- `PROJECT_SUMMARY.md`: Technical deep dive
- Code docstrings: Detailed function descriptions

### Common Commands Reference
```bash
# See all options
python main.py --help

# Quick test run
python main.py --no-tune --epochs 10

# Production run
python main.py --n-trials 50 --epochs 150

# Reproduce results
python main.py --seed 42
```

---

Happy forecasting! 🚀📈
