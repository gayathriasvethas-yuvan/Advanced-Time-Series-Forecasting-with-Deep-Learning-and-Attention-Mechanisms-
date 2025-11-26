{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Time Series Forecasting - Interactive Exploration\n",
    "\n",
    "This notebook provides an interactive way to explore the project and its results."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Setup and Imports"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import torch\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "\n",
    "from data_loader import TimeSeriesDataLoader\n",
    "from transformer_model import TransformerTimeSeries\n",
    "from train import ModelTrainer\n",
    "from evaluation import ModelEvaluator\n",
    "from attention_analysis import AttentionAnalyzer\n",
    "\n",
    "# Set style\n",
    "plt.style.use('seaborn-v0_8-darkgrid')\n",
    "sns.set_palette(\"husl\")\n",
    "\n",
    "# Device\n",
    "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n",
    "print(f\"Using device: {device}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Load and Explore Data"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Initialize data loader\n",
    "data_loader = TimeSeriesDataLoader(sequence_length=60, forecast_horizon=1)\n",
    "\n",
    "# Load S&P 500 data\n",
    "df = data_loader.load_sp500_data(start_date='2010-01-01', end_date='2024-11-01')\n",
    "\n",
    "# Display basic info\n",
    "print(f\"Dataset shape: {df.shape}\")\n",
    "print(f\"\\nColumns: {df.columns.tolist()}\")\n",
    "print(f\"\\nDate range: {df.index[0]} to {df.index[-1]}\")\n",
    "df.head()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Plot price history\n",
    "fig, axes = plt.subplots(2, 1, figsize=(15, 10))\n",
    "\n",
    "# Close price\n",
    "axes[0].plot(df.index, df['Close'], linewidth=1.5)\n",
    "axes[0].set_title('S&P 500 Close Price', fontsize=14, fontweight='bold')\n",
    "axes[0].set_ylabel('Price ($)')\n",
    "axes[0].grid(True, alpha=0.3)\n",
    "\n",
    "# Returns\n",
    "axes[1].plot(df.index, df['Returns'] * 100, linewidth=1, alpha=0.7)\n",
    "axes[1].set_title('Daily Returns', fontsize=14, fontweight='bold')\n",
    "axes[1].set_ylabel('Return (%)')\n",
    "axes[1].set_xlabel('Date')\n",
    "axes[1].axhline(y=0, color='red', linestyle='--', alpha=0.5)\n",
    "axes[1].grid(True, alpha=0.3)\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Statistical summary\n",
    "print(\"Statistical Summary:\")\n",
    "print(df[['Close', 'Returns', 'Volatility']].describe())"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Prepare Data"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Prepare train/val/test splits\n",
    "X_train, y_train, X_val, y_val, X_test, y_test = data_loader.prepare_data(\n",
    "    train_split=0.7,\n",
    "    val_split=0.15\n",
    ")\n",
    "\n",
    "print(f\"Training samples: {len(X_train)}\")\n",
    "print(f\"Validation samples: {len(X_val)}\")\n",
    "print(f\"Test samples: {len(X_test)}\")\n",
    "print(f\"\\nInput shape: {X_train.shape}\")\n",
    "print(f\"Output shape: {y_train.shape}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Train Transformer Model"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Create model\n",
    "model = TransformerTimeSeries(\n",
    "    input_dim=X_train.shape[2],\n",
    "    d_model=128,\n",
    "    nhead=8,\n",
    "    num_layers=3,\n",
    "    dim_feedforward=512,\n",
    "    dropout=0.2,\n",
    "    forecast_horizon=1\n",
    ")\n",
    "\n",
    "print(f\"Model created with {sum(p.numel() for p in model.parameters()):,} parameters\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Train model\n",
    "trainer = ModelTrainer(model, device)\n",
    "history = trainer.train(\n",
    "    X_train, y_train,\n",
    "    X_val, y_val,\n",
    "    n_epochs=50,\n",
    "    batch_size=64,\n",
    "    learning_rate=0.001,\n",
    "    patience=10\n",
    ")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Plot training history\n",
    "plt.figure(figsize=(12, 6))\n",
    "plt.plot(history['train_losses'], label='Training Loss', linewidth=2)\n",
    "plt.plot(history['val_losses'], label='Validation Loss', linewidth=2)\n",
    "plt.xlabel('Epoch')\n",
    "plt.ylabel('Loss (MSE)')\n",
    "plt.title('Training History', fontsize=14, fontweight='bold')\n",
    "plt.legend()\n",
    "plt.grid(True, alpha=0.3)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Make Predictions and Evaluate"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Make predictions\n",
    "predictions = trainer.predict(X_test)\n",
    "\n",
    "# Inverse transform to original scale\n",
    "predictions_original = data_loader.inverse_transform_predictions(predictions)\n",
    "y_test_original = data_loader.inverse_transform_predictions(y_test)\n",
    "\n",
    "print(f\"Predictions shape: {predictions_original.shape}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Evaluate\n",
    "evaluator = ModelEvaluator()\n",
    "evaluator.evaluate_model('Transformer', y_test_original, predictions_original)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Plot predictions vs actual\n",
    "n_plot = 200  # Plot first 200 points\n",
    "\n",
    "plt.figure(figsize=(15, 6))\n",
    "plt.plot(y_test_original[:n_plot], label='Actual', linewidth=2, alpha=0.7)\n",
    "plt.plot(predictions_original[:n_plot], label='Predicted', linewidth=2, alpha=0.7)\n",
    "plt.xlabel('Time Step')\n",
    "plt.ylabel('Price ($)')\n",
    "plt.title('Transformer Predictions vs Actual', fontsize=14, fontweight='bold')\n",
    "plt.legend()\n",
    "plt.grid(True, alpha=0.3)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Error analysis\n",
    "errors = y_test_original - predictions_original\n",
    "\n",
    "fig, axes = plt.subplots(1, 2, figsize=(15, 5))\n",
    "\n",
    "# Error histogram\n",
    "axes[0].hist(errors, bins=50, alpha=0.7, edgecolor='black')\n",
    "axes[0].axvline(x=0, color='red', linestyle='--', linewidth=2)\n",
    "axes[0].set_xlabel('Prediction Error')\n",
    "axes[0].set_ylabel('Frequency')\n",
    "axes[0].set_title('Error Distribution', fontsize=12, fontweight='bold')\n",
    "axes[0].grid(True, alpha=0.3)\n",
    "\n",
    "# Error over time\n",
    "axes[1].plot(errors[:n_plot], linewidth=1, alpha=0.7)\n",
    "axes[1].axhline(y=0, color='red', linestyle='--', linewidth=2)\n",
    "axes[1].set_xlabel('Time Step')\n",
    "axes[1].set_ylabel('Prediction Error')\n",
    "axes[1].set_title('Errors Over Time', fontsize=12, fontweight='bold')\n",
    "axes[1].grid(True, alpha=0.3)\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()\n",
    "\n",
    "print(f\"Error Mean: {errors.mean():.4f}\")\n",
    "print(f\"Error Std: {errors.std():.4f}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Attention Analysis"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Analyze attention\n",
    "analyzer = AttentionAnalyzer(model, device)\n",
    "attention_matrices = analyzer.analyze_temporal_patterns(X_test, n_samples=3)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Plot attention heatmap\n",
    "plt.figure(figsize=(12, 10))\n",
    "sns.heatmap(attention_matrices[0], cmap='YlOrRd', \n",
    "            cbar_kws={'label': 'Attention Weight'},\n",
    "            square=True)\n",
    "plt.title('Attention Weights - Sample 1', fontsize=14, fontweight='bold')\n",
    "plt.xlabel('Key Position')\n",
    "plt.ylabel('Query Position')\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Average attention per position\n",
    "avg_attention = attention_matrices[0].mean(axis=0)\n",
    "\n",
    "plt.figure(figsize=(15, 6))\n",
    "plt.bar(range(len(avg_attention)), avg_attention, alpha=0.7)\n",
    "plt.xlabel('Time Step')\n",
    "plt.ylabel('Average Attention Weight')\n",
    "plt.title('Average Attention per Position', fontsize=14, fontweight='bold')\n",
    "plt.grid(True, alpha=0.3)\n",
    "plt.show()\n",
    "\n",
    "# Find top positions\n",
    "top_k = 10\n",
    "top_indices = np.argsort(avg_attention)[-top_k:][::-1]\n",
    "print(f\"\\nTop {top_k} most important positions:\")\n",
    "for i, idx in enumerate(top_indices, 1):\n",
    "    print(f\"{i}. Position {idx}: {avg_attention[idx]:.6f}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 7. Load and Compare with Saved Results"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Load comparison results if available\n",
    "try:\n",
    "    comparison_df = pd.read_csv('results/model_comparison.csv')\n",
    "    print(\"Model Comparison Results:\")\n",
    "    print(comparison_df.to_string(index=False))\n",
    "    \n",
    "    # Plot comparison\n",
    "    fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
    "    \n",
    "    metrics = ['RMSE', 'MAE', 'MAPE']\n",
    "    for idx, metric in enumerate(metrics):\n",
    "        axes[idx].bar(comparison_df['Model'], comparison_df[metric], alpha=0.7)\n",
    "        axes[idx].set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')\n",
    "        axes[idx].set_ylabel(metric)\n",
    "        axes[idx].tick_params(axis='x', rotation=45)\n",
    "        axes[idx].grid(True, alpha=0.3, axis='y')\n",
    "    \n",
    "    plt.tight_layout()\n",
    "    plt.show()\n",
    "    \n",
    "except FileNotFoundError:\n",
    "    print(\"No saved results found. Run main.py first to generate comparison.\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 8. Experiment with Different Configurations"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Try different sequence lengths\n",
    "sequence_lengths = [30, 60, 90]\n",
    "results = {}\n",
    "\n",
    "for seq_len in sequence_lengths:\n",
    "    print(f\"\\nTesting sequence length: {seq_len}\")\n",
    "    \n",
    "    # Load data with new sequence length\n",
    "    loader = TimeSeriesDataLoader(sequence_length=seq_len, forecast_horizon=1)\n",
    "    loader.data = df\n",
    "    loader.feature_columns = data_loader.feature_columns\n",
    "    \n",
    "    X_tr, y_tr, X_v, y_v, X_te, y_te = loader.prepare_data()\n",
    "    \n",
    "    # Train small model\n",
    "    test_model = TransformerTimeSeries(\n",
    "        input_dim=X_tr.shape[2],\n",
    "        d_model=64,\n",
    "        nhead=4,\n",
    "        num_layers=2,\n",
    "        dim_feedforward=256,\n",
    "        dropout=0.2\n",
    "    )\n",
    "    \n",
    "    test_trainer = ModelTrainer(test_model, device)\n",
    "    test_history = test_trainer.train(\n",
    "        X_tr, y_tr, X_v, y_v,\n",
    "        n_epochs=20,\n",
    "        batch_size=64,\n",
    "        learning_rate=0.001,\n",
    "        patience=5\n",
    "    )\n",
    "    \n",
    "    results[seq_len] = test_history['best_val_loss']\n",
    "\n",
    "# Plot results\n",
    "plt.figure(figsize=(10, 6))\n",
    "plt.bar(results.keys(), results.values(), alpha=0.7)\n",
    "plt.xlabel('Sequence Length')\n",
    "plt.ylabel('Best Validation Loss')\n",
    "plt.title('Impact of Sequence Length', fontsize=14, fontweight='bold')\n",
    "plt.grid(True, alpha=0.3, axis='y')\n",
    "plt.show()\n",
    "\n",
    "print(\"\\nResults:\")\n",
    "for seq_len, val_loss in results.items():\n",
    "    print(f\"Sequence length {seq_len}: {val_loss:.6f}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Conclusion\n",
    "\n",
    "This notebook demonstrates:\n",
    "- Data loading and exploration\n",
    "- Model training and evaluation\n",
    "- Attention mechanism analysis\n",
    "- Comparison with baselines\n",
    "- Experimentation with configurations\n",
    "\n",
    "For production runs, use `main.py` with full hyperparameter tuning."
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}
