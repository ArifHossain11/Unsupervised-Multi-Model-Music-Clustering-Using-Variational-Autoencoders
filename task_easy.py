"""
EASY TASK (20 Marks)
====================
Requirements:
✓ Basic VAE for feature extraction
✓ K-Means clustering on latent features
✓ t-SNE/UMAP visualization
✓ Compare with PCA + K-Means baseline
✓ Silhouette Score + Calinski-Harabasz Index
"""

import argparse
import random
import sys
import numpy as np
import torch
import torch.optim as optim
from pathlib import Path
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).parent / 'src'))

from vae import VAE, train_vae, extract_latent_features
from dataset import MusicDataset
from clustering import ClusteringPipeline, BaselinePCAKMeans
from evaluation import ClusteringEvaluator
from visualization import plot_latent_space_2d, plot_training_history


def parse_hidden_dims(value: str):
    dims = []
    for part in value.split(','):
        token = part.strip()
        if token:
            dims.append(int(token))
    if not dims:
        raise ValueError("hidden_dims must include at least one integer")
    return dims


def easy_task(
    latent_dim=32,
    hidden_dims=(256, 128, 64),
    epochs=30,
    batch_size=32,
    n_clusters=10,
    pca_components=32,
    learning_rate=0.001,
    seed=42,
):
    print("="*80)
    print("EASY TASK: Basic VAE + K-Means Clustering")
    print("="*80)
    
    # Load pre-extracted features
    print("\n[1] Loading data...")
    data = np.load('data/extracted_features.npz')
    X_features = data['features']
    y_labels = data['labels']
    
    print(f"  Dataset: {len(X_features)} samples, {X_features.shape[1]} features")
    
    # Create dataset
    dataset = MusicDataset(X_features, y_labels)
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Train Basic VAE
    print("\n[2] Training Basic VAE...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    hidden_dims = list(hidden_dims)
    print(f"  Hyperparameters -> latent_dim: {latent_dim}, hidden_dims: {hidden_dims}, epochs: {epochs}, batch_size: {batch_size}")

    vae = VAE(
        input_dim=X_features.shape[1],
        latent_dim=latent_dim,
        hidden_dims=hidden_dims
    ).to(device)

    optimizer = optim.Adam(vae.parameters(), lr=learning_rate)

    history = {'total_loss': [], 'recon_loss': [], 'kl_loss': []}
    log_interval = max(epochs // 3, 1)
    for epoch in range(epochs):
        metrics = train_vae(vae, data_loader, optimizer, device)
        history['total_loss'].append(metrics['loss'])
        history['recon_loss'].append(metrics['recon_loss'])
        history['kl_loss'].append(metrics['kl_loss'])
        
        if ((epoch + 1) % log_interval == 0) or (epoch + 1 == epochs):
            print(f"  Epoch {epoch+1}/{epochs} - Loss: {metrics['loss']:.4f}")
    
    print("  ✓ VAE training complete")
    
    # Extract latent features
    print("\n[3] Extracting latent features...")
    latent_features, _ = extract_latent_features(vae, data_loader, device)
    print(f"  Latent features shape: {latent_features.shape}")
    
    # K-Means clustering on VAE latent space
    print("\n[4] Performing K-Means clustering...")
    kmeans_vae = ClusteringPipeline(method='kmeans', n_clusters=n_clusters)
    vae_labels = kmeans_vae.fit(latent_features)
    print("  ✓ VAE + K-Means complete")
    
    # Baseline: PCA + K-Means
    print("\n[5] Running baseline (PCA + K-Means)...")
    baseline = BaselinePCAKMeans(n_components=pca_components, n_clusters=n_clusters)
    baseline_labels = baseline.fit(X_features)
    print("  ✓ PCA + K-Means complete")
    
    # Evaluation
    print("\n[6] Evaluating clustering quality...")
    evaluator = ClusteringEvaluator()
    
    # VAE + K-Means metrics
    vae_metrics = evaluator.evaluate_unsupervised(latent_features, vae_labels)
    
    # PCA + K-Means metrics
    baseline_metrics = evaluator.evaluate_unsupervised(
        baseline.get_reduced_features(), 
        baseline_labels
    )
    
    print("\n" + "="*80)
    print("EASY TASK RESULTS")
    print("="*80)
    print("\nVAE + K-Means:")
    print(f"  Silhouette Score:       {vae_metrics['silhouette_score']:.4f}")
    print(f"  Calinski-Harabasz:      {vae_metrics['calinski_harabasz_score']:.2f}")
    print(f"  Davies-Bouldin Index:   {vae_metrics['davies_bouldin_score']:.4f}")
    
    print("\nPCA + K-Means (Baseline):")
    print(f"  Silhouette Score:       {baseline_metrics['silhouette_score']:.4f}")
    print(f"  Calinski-Harabasz:      {baseline_metrics['calinski_harabasz_score']:.2f}")
    print(f"  Davies-Bouldin Index:   {baseline_metrics['davies_bouldin_score']:.4f}")
    
    baseline_sil = baseline_metrics['silhouette_score']
    improvement = ((vae_metrics['silhouette_score'] - baseline_sil) / baseline_sil * 100
                   if baseline_sil != 0 else 0.0)
    print(f"\n✓ VAE improvement over baseline: {improvement:+.1f}%")
    
    # Visualizations
    print("\n[7] Creating visualizations...")
    results_dir = Path('results/easy_task')
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Training history
    plot_training_history(history, save_path=str(results_dir / 'training_history.png'))
    print(f"  ✓ Saved: {results_dir}/training_history.png")
    
    # t-SNE visualization
    plot_latent_space_2d(
        latent_features, vae_labels, method='tsne',
        title='EASY TASK: VAE Latent Space (t-SNE)',
        save_path=str(results_dir / 'tsne_vae_kmeans.png')
    )
    print(f"  ✓ Saved: {results_dir}/tsne_vae_kmeans.png")
    
    # UMAP visualization
    plot_latent_space_2d(
        latent_features, vae_labels, method='umap',
        title='EASY TASK: VAE Latent Space (UMAP)',
        save_path=str(results_dir / 'umap_vae_kmeans.png')
    )
    print(f"  ✓ Saved: {results_dir}/umap_vae_kmeans.png")
    
    print("\n" + "="*80)
    print("✅ EASY TASK COMPLETE (20 Marks)")
    print("="*80)
    print(f"\nResults saved to: {results_dir}")
    print("\nDeliverables:")
    print("  ✓ Basic VAE implementation")
    print("  ✓ K-Means clustering")
    print("  ✓ t-SNE + UMAP visualizations")
    print("  ✓ PCA baseline comparison")
    print("  ✓ Silhouette + Calinski-Harabasz metrics")


def parse_args():
    parser = argparse.ArgumentParser(description="Run the easy VAE clustering task with custom hyperparameters.")
    parser.add_argument('--latent-dim', type=int, default=32, help='Latent dimension for the VAE.')
    parser.add_argument('--hidden-dims', type=str, default='256,128,64', help='Comma separated hidden layer sizes for the encoder and decoder.')
    parser.add_argument('--epochs', type=int, default=30, help='Number of training epochs.')
    parser.add_argument('--batch-size', type=int, default=32, help='Mini-batch size for the data loader.')
    parser.add_argument('--n-clusters', type=int, default=10, help='Number of clusters for K-Means.')
    parser.add_argument('--pca-components', type=int, default=32, help='Number of PCA components for the baseline.')
    parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate for the optimizer.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility.')
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    easy_task(
        latent_dim=args.latent_dim,
        hidden_dims=parse_hidden_dims(args.hidden_dims),
        epochs=args.epochs,
        batch_size=args.batch_size,
        n_clusters=args.n_clusters,
        pca_components=args.pca_components,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
