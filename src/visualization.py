"""
Visualization utilities for latent space and clustering results
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import umap
from typing import Optional, Tuple
import os


def plot_latent_space_2d(latent_features: np.ndarray, 
                         labels: Optional[np.ndarray] = None,
                         method: str = 'tsne',
                         title: str = 'Latent Space Visualization',
                         save_path: Optional[str] = None,
                         figsize: Tuple[int, int] = (10, 8)):
    """
    Visualize latent space in 2D using t-SNE or UMAP
    
    Args:
        latent_features: Latent representations (n_samples, latent_dim)
        labels: Cluster labels for coloring
        method: 'tsne' or 'umap'
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    # Reduce to 2D
    if method == 'tsne':
        reducer = TSNE(n_components=2, random_state=42, perplexity=30)
        embedded = reducer.fit_transform(latent_features)
    elif method == 'umap':
        reducer = umap.UMAP(n_components=2, random_state=42)
        embedded = reducer.fit_transform(latent_features)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Plot
    plt.figure(figsize=figsize)
    
    if labels is not None:
        scatter = plt.scatter(embedded[:, 0], embedded[:, 1], 
                            c=labels, cmap='tab10', s=50, alpha=0.6)
        plt.colorbar(scatter, label='Cluster')
    else:
        plt.scatter(embedded[:, 0], embedded[:, 1], s=50, alpha=0.6)
    
    plt.title(f'{title} ({method.upper()})', fontsize=14, fontweight='bold')
    plt.xlabel(f'{method.upper()} Component 1', fontsize=12)
    plt.ylabel(f'{method.upper()} Component 2', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()


def plot_clustering_comparison(features: np.ndarray,
                              clustering_results: dict,
                              method: str = 'tsne',
                              save_path: Optional[str] = None,
                              figsize: Tuple[int, int] = (15, 10)):
    """
    Plot multiple clustering results side by side
    
    Args:
        features: Feature matrix
        clustering_results: Dict mapping method name to labels
        method: Dimensionality reduction method ('tsne' or 'umap')
        save_path: Path to save figure
    """
    n_methods = len(clustering_results)
    n_cols = min(3, n_methods)
    n_rows = (n_methods + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_methods == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    # Reduce dimensionality once
    if method == 'tsne':
        reducer = TSNE(n_components=2, random_state=42, perplexity=30)
        embedded = reducer.fit_transform(features)
    else:
        reducer = umap.UMAP(n_components=2, random_state=42)
        embedded = reducer.fit_transform(features)
    
    for idx, (method_name, labels) in enumerate(clustering_results.items()):
        ax = axes[idx]
        scatter = ax.scatter(embedded[:, 0], embedded[:, 1], 
                           c=labels, cmap='tab10', s=30, alpha=0.6)
        ax.set_title(f'{method_name}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax, label='Cluster')
    
    # Hide extra subplots
    for idx in range(n_methods, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle(f'Clustering Comparison ({method.upper()})', 
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()


def plot_reconstruction_examples(model, test_loader, device, 
                                n_examples: int = 5,
                                save_path: Optional[str] = None,
                                figsize: Tuple[int, int] = (15, 6)):
    """
    Plot original vs reconstructed examples from VAE
    
    Args:
        model: Trained VAE model
        test_loader: Test data loader
        device: torch device
        n_examples: Number of examples to show
        save_path: Path to save figure
    """
    import torch
    
    model.eval()
    
    # Get one batch
    data = next(iter(test_loader))
    if isinstance(data, (tuple, list)):
        x = data[0]
    else:
        x = data
    
    x = x[:n_examples].to(device)
    
    with torch.no_grad():
        if hasattr(model, 'num_classes'):  # Conditional VAE
            # Create dummy labels for visualization
            c = torch.zeros(n_examples, model.num_classes).to(device)
            c[:, 0] = 1  # Use first class
            recon, _, _ = model(x, c)
        else:
            recon, _, _ = model(x)
    
    x = x.cpu().numpy()
    recon = recon.cpu().numpy()
    
    fig, axes = plt.subplots(2, n_examples, figsize=figsize)
    
    for i in range(n_examples):
        # Original
        axes[0, i].plot(x[i], alpha=0.7)
        axes[0, i].set_title(f'Original {i+1}')
        axes[0, i].grid(True, alpha=0.3)
        
        # Reconstructed
        axes[1, i].plot(recon[i], alpha=0.7, color='orange')
        axes[1, i].set_title(f'Reconstructed {i+1}')
        axes[1, i].grid(True, alpha=0.3)
    
    plt.suptitle('VAE Reconstruction Examples', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()


def plot_metrics_comparison(metrics_df, 
                           save_path: Optional[str] = None,
                           figsize: Tuple[int, int] = (12, 8)):
    """
    Plot bar charts comparing metrics across methods
    
    Args:
        metrics_df: DataFrame with metrics (from comparison results)
        save_path: Path to save figure
    """
    import pandas as pd
    
    if isinstance(metrics_df, dict):
        metrics_df = pd.DataFrame(metrics_df).T
    
    # Select important metrics
    metric_cols = [col for col in metrics_df.columns if col != 'n_clusters']
    
    n_metrics = len(metric_cols)
    n_cols = 2
    n_rows = (n_metrics + 1) // 2
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()
    
    for idx, metric in enumerate(metric_cols):
        ax = axes[idx]
        metrics_df[metric].plot(kind='bar', ax=ax, color='steelblue', alpha=0.7)
        ax.set_title(metric.replace('_', ' ').title(), fontsize=11, fontweight='bold')
        ax.set_xlabel('Method', fontsize=10)
        ax.set_ylabel('Score', fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        ax.tick_params(axis='x', rotation=45)
    
    # Hide extra subplots
    for idx in range(n_metrics, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Clustering Metrics Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()


def plot_training_history(history: dict,
                          save_path: Optional[str] = None,
                          figsize: Tuple[int, int] = (12, 4)):
    """
    Plot training history (loss curves)
    
    Args:
        history: Dict with 'loss', 'recon_loss', 'kl_loss' lists
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    metrics = ['loss', 'recon_loss', 'kl_loss']
    titles = ['Total Loss', 'Reconstruction Loss', 'KL Divergence']
    
    for ax, metric, title in zip(axes, metrics, titles):
        if metric in history:
            ax.plot(history[metric], linewidth=2)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.set_xlabel('Epoch', fontsize=10)
            ax.set_ylabel('Loss', fontsize=10)
            ax.grid(True, alpha=0.3)
    
    plt.suptitle('VAE Training History', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()


def plot_cluster_distribution(labels: np.ndarray,
                             true_labels: Optional[np.ndarray] = None,
                             save_path: Optional[str] = None,
                             figsize: Tuple[int, int] = (12, 5)):
    """
    Plot distribution of samples across clusters
    
    Args:
        labels: Predicted cluster labels
        true_labels: True labels for comparison
        save_path: Path to save figure
    """
    if true_labels is not None:
        fig, axes = plt.subplots(1, 2, figsize=figsize)
    else:
        fig, axes = plt.subplots(1, 1, figsize=(6, 5))
        axes = [axes]
    
    # Predicted clusters
    unique, counts = np.unique(labels, return_counts=True)
    axes[0].bar(unique, counts, color='steelblue', alpha=0.7)
    axes[0].set_title('Predicted Cluster Distribution', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Cluster ID', fontsize=10)
    axes[0].set_ylabel('Number of Samples', fontsize=10)
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # True labels
    if true_labels is not None:
        unique_true, counts_true = np.unique(true_labels, return_counts=True)
        axes[1].bar(unique_true, counts_true, color='coral', alpha=0.7)
        axes[1].set_title('True Label Distribution', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('True Label ID', fontsize=10)
        axes[1].set_ylabel('Number of Samples', fontsize=10)
        axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()


def plot_confusion_matrix(true_labels: np.ndarray, 
                         pred_labels: np.ndarray,
                         save_path: Optional[str] = None,
                         figsize: Tuple[int, int] = (10, 8)):
    """
    Plot confusion matrix between true and predicted labels
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(true_labels, pred_labels)
    
    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', square=True)
    plt.title('Confusion Matrix: True vs Predicted Clusters', 
             fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Cluster', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()


def create_visualization_report(latent_features: np.ndarray,
                               clustering_results: dict,
                               metrics_comparison: dict,
                               true_labels: Optional[np.ndarray] = None,
                               output_dir: str = 'results/latent_visualization'):
    """
    Create a comprehensive visualization report
    
    Args:
        latent_features: Latent representations
        clustering_results: Dict of clustering results
        metrics_comparison: Dict of metrics
        true_labels: Ground truth labels
        output_dir: Directory to save visualizations
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("Generating visualization report...")
    
    # 1. Latent space visualizations (both t-SNE and UMAP)
    for method_name, labels in clustering_results.items():
        for reduction in ['tsne', 'umap']:
            save_path = os.path.join(output_dir, f'{method_name}_{reduction}.png')
            plot_latent_space_2d(
                latent_features, labels, 
                method=reduction,
                title=f'{method_name} Clustering',
                save_path=save_path
            )
    
    # 2. Clustering comparison
    save_path = os.path.join(output_dir, 'clustering_comparison.png')
    plot_clustering_comparison(latent_features, clustering_results, 
                              method='tsne', save_path=save_path)
    
    # 3. Metrics comparison
    save_path = os.path.join(output_dir, 'metrics_comparison.png')
    plot_metrics_comparison(metrics_comparison, save_path=save_path)
    
    # 4. Cluster distributions
    for method_name, labels in clustering_results.items():
        save_path = os.path.join(output_dir, f'{method_name}_distribution.png')
        plot_cluster_distribution(labels, true_labels, save_path=save_path)
    
    print(f"Visualization report saved to {output_dir}")
