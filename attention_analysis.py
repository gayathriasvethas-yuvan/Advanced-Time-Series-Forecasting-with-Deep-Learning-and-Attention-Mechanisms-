"""
Attention weight analysis and visualization.
Interprets learned attention patterns for model explainability.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple


class AttentionAnalyzer:
    """
    Analyzes and visualizes attention weights from Transformer model.
    Provides insights into which time steps the model focuses on.
    """
    
    def __init__(self, model: torch.nn.Module, device: str = 'cpu'):
        """
        Initialize attention analyzer.
        
        Args:
            model: Trained Transformer model
            device: Device for computation
        """
        self.model = model.to(device)
        self.device = device
        self.model.eval()
        
    def extract_attention_weights(self, input_sequence: torch.Tensor) -> torch.Tensor:
        """
        Extract attention weights from model.
        
        Args:
            input_sequence: Input tensor (1, seq_len, features)
            
        Returns:
            Attention weights tensor
        """
        with torch.no_grad():
            input_sequence = input_sequence.to(self.device)
            
            # Forward pass through input projection
            x = self.model.input_projection(input_sequence)
            x = self.model.pos_encoder(x)
            
            # Extract attention from first encoder layer
            encoder_layer = self.model.transformer_encoder.layers[0]
            
            # Get attention weights
            attn_output, attn_weights = encoder_layer.self_attn(
                x, x, x, average_attn_weights=True
            )
            
        return attn_weights.cpu()
    
    def plot_attention_heatmap(self, attention_weights: np.ndarray,
                               save_path: str = 'attention_heatmap.png',
                               title: str = 'Attention Weights Heatmap'):
        """
        Plot attention weights as a heatmap.
        
        Args:
            attention_weights: Attention weights matrix (seq_len, seq_len)
            save_path: Path to save figure
            title: Plot title
        """
        plt.figure(figsize=(12, 10))
        
        sns.heatmap(attention_weights, cmap='YlOrRd', 
                   cbar_kws={'label': 'Attention Weight'},
                   square=True, linewidths=0.5)
        
        plt.title(title, fontsize=14, fontweight='bold', pad=20)
        plt.xlabel('Key Position', fontsize=12)
        plt.ylabel('Query Position', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Attention heatmap saved to {save_path}")
        plt.close()
    
    def plot_attention_summary(self, attention_weights: np.ndarray,
                              save_path: str = 'attention_summary.png'):
        """
        Plot summary statistics of attention weights.
        
        Args:
            attention_weights: Attention weights matrix (seq_len, seq_len)
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        seq_len = attention_weights.shape[0]
        
        # 1. Average attention per position
        avg_attention = attention_weights.mean(axis=0)
        axes[0, 0].bar(range(seq_len), avg_attention, alpha=0.7, color='steelblue')
        axes[0, 0].set_title('Average Attention per Position', 
                            fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Time Step')
        axes[0, 0].set_ylabel('Average Attention Weight')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Attention spread (std dev per position)
        std_attention = attention_weights.std(axis=0)
        axes[0, 1].bar(range(seq_len), std_attention, alpha=0.7, color='coral')
        axes[0, 1].set_title('Attention Spread per Position', 
                            fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Time Step')
        axes[0, 1].set_ylabel('Std Dev of Attention')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Attention focus (max attention per query)
        max_attention = attention_weights.max(axis=1)
        axes[1, 0].plot(range(seq_len), max_attention, 
                       linewidth=2, marker='o', markersize=4, alpha=0.7)
        axes[1, 0].set_title('Maximum Attention Focus per Query', 
                            fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Query Position')
        axes[1, 0].set_ylabel('Max Attention Weight')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Attention distribution
        axes[1, 1].hist(attention_weights.flatten(), bins=50, 
                       alpha=0.7, color='green', edgecolor='black')
        axes[1, 1].set_title('Distribution of Attention Weights', 
                            fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Attention Weight')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Attention summary plot saved to {save_path}")
        plt.close()
    
    def analyze_temporal_patterns(self, X_test: np.ndarray, 
                                  n_samples: int = 5) -> List[np.ndarray]:
        """
        Analyze attention patterns across multiple samples.
        
        Args:
            X_test: Test data array
            n_samples: Number of samples to analyze
            
        Returns:
            List of attention weight matrices
        """
        attention_matrices = []
        
        print(f"Analyzing attention patterns for {n_samples} samples...")
        
        for i in range(min(n_samples, len(X_test))):
            sample = torch.FloatTensor(X_test[i:i+1])
            attention_weights = self.extract_attention_weights(sample)
            attention_matrices.append(attention_weights[0].numpy())
        
        return attention_matrices
    
    def plot_multiple_attention_patterns(self, 
                                        attention_matrices: List[np.ndarray],
                                        save_path: str = 'attention_patterns.png'):
        """
        Plot attention patterns from multiple samples.
        
        Args:
            attention_matrices: List of attention weight matrices
            save_path: Path to save figure
        """
        n_samples = len(attention_matrices)
        fig, axes = plt.subplots(1, n_samples, figsize=(6*n_samples, 5))
        
        if n_samples == 1:
            axes = [axes]
        
        for idx, attn in enumerate(attention_matrices):
            im = axes[idx].imshow(attn, cmap='YlOrRd', aspect='auto')
            axes[idx].set_title(f'Sample {idx+1}', fontsize=12, fontweight='bold')
            axes[idx].set_xlabel('Key Position')
            axes[idx].set_ylabel('Query Position')
            plt.colorbar(im, ax=axes[idx])
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Multiple attention patterns saved to {save_path}")
        plt.close()
    
    def identify_important_timesteps(self, attention_weights: np.ndarray,
                                    top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Identify most important time steps based on attention.
        
        Args:
            attention_weights: Attention weights matrix
            top_k: Number of top positions to return
            
        Returns:
            List of (position, importance_score) tuples
        """
        # Calculate importance as average attention received
        importance_scores = attention_weights.mean(axis=0)
        
        # Get top k positions
        top_indices = np.argsort(importance_scores)[-top_k:][::-1]
        top_scores = importance_scores[top_indices]
        
        results = list(zip(top_indices, top_scores))
        
        print(f"\nTop {top_k} most important time steps:")
        for pos, score in results:
            print(f"  Position {pos}: {score:.6f}")
        
        return results
    
    def generate_attention_report(self, attention_matrices: List[np.ndarray],
                                 save_path: str = 'attention_report.txt'):
        """
        Generate text report of attention analysis.
        
        Args:
            attention_matrices: List of attention weight matrices
            save_path: Path to save report
        """
        with open(save_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("ATTENTION MECHANISM ANALYSIS REPORT\n")
            f.write("=" * 80 + "\n\n")
            
            # Average statistics across samples
            avg_attn = np.mean(attention_matrices, axis=0)
            
            f.write("OVERALL STATISTICS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Number of samples analyzed: {len(attention_matrices)}\n")
            f.write(f"Sequence length: {avg_attn.shape[0]}\n")
            f.write(f"Average attention weight: {avg_attn.mean():.6f}\n")
            f.write(f"Std dev of attention: {avg_attn.std():.6f}\n")
            f.write(f"Max attention weight: {avg_attn.max():.6f}\n")
            f.write(f"Min attention weight: {avg_attn.min():.6f}\n\n")
            
            # Important positions
            f.write("MOST IMPORTANT TIME STEPS (Average across samples)\n")
            f.write("-" * 80 + "\n")
            important_steps = self.identify_important_timesteps(avg_attn, top_k=10)
            for pos, score in important_steps:
                f.write(f"Position {pos:3d}: {score:.6f}\n")
            
            f.write("\n" + "=" * 80 + "\n")
        
        print(f"\nAttention analysis report saved to {save_path}")
