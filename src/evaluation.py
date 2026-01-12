"""
Evaluation metrics for clustering quality
"""

import numpy as np
from sklearn.metrics import (
    silhouette_score, 
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)
from typing import Dict, Optional


class ClusteringEvaluator:
    """
    Comprehensive evaluation of clustering results
    """
    
    def evaluate_unsupervised(self, features: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """
        Evaluate clustering using unsupervised metrics (no ground truth needed)
        
        Args:
            features: Feature matrix (n_samples, n_features)
            labels: Predicted cluster labels (n_samples,)
        
        Returns:
            Dictionary of metric scores
        """
        metrics = {}
        
        # Check if we have enough clusters and samples
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        
        if n_clusters < 2:
            print(f"Warning: Only {n_clusters} cluster(s) found. Metrics may be invalid.")
            return {
                'silhouette_score': 0.0,
                'calinski_harabasz_score': 0.0,
                'davies_bouldin_score': np.inf,
                'n_clusters': n_clusters
            }
        
        try:
            # Silhouette Score: [-1, 1], higher is better
            # Measures how similar objects are to their own cluster vs other clusters
            metrics['silhouette_score'] = silhouette_score(features, labels)
        except Exception as e:
            print(f"Error computing silhouette score: {e}")
            metrics['silhouette_score'] = 0.0
        
        try:
            # Calinski-Harabasz Index: [0, inf), higher is better
            # Ratio of between-cluster to within-cluster variance
            metrics['calinski_harabasz_score'] = calinski_harabasz_score(features, labels)
        except Exception as e:
            print(f"Error computing Calinski-Harabasz score: {e}")
            metrics['calinski_harabasz_score'] = 0.0
        
        try:
            # Davies-Bouldin Index: [0, inf), lower is better
            # Average similarity between each cluster and its most similar cluster
            metrics['davies_bouldin_score'] = davies_bouldin_score(features, labels)
        except Exception as e:
            print(f"Error computing Davies-Bouldin score: {e}")
            metrics['davies_bouldin_score'] = np.inf
        
        metrics['n_clusters'] = n_clusters
        
        return metrics
    
    def evaluate_supervised(self, true_labels: np.ndarray, 
                          pred_labels: np.ndarray) -> Dict[str, float]:
        """
        Evaluate clustering using supervised metrics (ground truth available)
        
        Args:
            true_labels: Ground truth labels
            pred_labels: Predicted cluster labels
        
        Returns:
            Dictionary of metric scores
        """
        metrics = {}
        
        try:
            # Adjusted Rand Index: [-1, 1], higher is better
            # Measures similarity between predicted and true labels
            metrics['adjusted_rand_score'] = adjusted_rand_score(true_labels, pred_labels)
        except Exception as e:
            print(f"Error computing ARI: {e}")
            metrics['adjusted_rand_score'] = 0.0
        
        try:
            # Normalized Mutual Information: [0, 1], higher is better
            # Measures mutual information between clusterings
            metrics['normalized_mutual_info'] = normalized_mutual_info_score(
                true_labels, pred_labels, average_method='arithmetic'
            )
        except Exception as e:
            print(f"Error computing NMI: {e}")
            metrics['normalized_mutual_info'] = 0.0
        
        try:
            # Cluster Purity: [0, 1], higher is better
            metrics['cluster_purity'] = self.compute_purity(true_labels, pred_labels)
        except Exception as e:
            print(f"Error computing purity: {e}")
            metrics['cluster_purity'] = 0.0
        
        return metrics
    
    def evaluate_all(self, features: np.ndarray, pred_labels: np.ndarray,
                    true_labels: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Compute all available metrics
        """
        metrics = self.evaluate_unsupervised(features, pred_labels)
        
        if true_labels is not None:
            supervised_metrics = self.evaluate_supervised(true_labels, pred_labels)
            metrics.update(supervised_metrics)
        
        return metrics
    
    @staticmethod
    def compute_purity(true_labels: np.ndarray, pred_labels: np.ndarray) -> float:
        """
        Compute cluster purity score
        
        Purity = (1/N) * sum of max count of true labels in each cluster
        """
        # Get confusion matrix
        contingency_matrix = np.zeros((len(set(true_labels)), len(set(pred_labels))))
        
        for true_label in set(true_labels):
            for pred_label in set(pred_labels):
                contingency_matrix[true_label, pred_label] = np.sum(
                    (true_labels == true_label) & (pred_labels == pred_label)
                )
        
        # Purity is sum of max values in each predicted cluster
        purity = np.sum(np.max(contingency_matrix, axis=0)) / len(true_labels)
        
        return purity
    
    @staticmethod
    def compute_cluster_distribution(labels: np.ndarray) -> Dict:
        """
        Compute distribution statistics of clusters
        """
        unique_labels, counts = np.unique(labels, return_counts=True)
        
        return {
            'cluster_sizes': dict(zip(unique_labels.tolist(), counts.tolist())),
            'n_clusters': len(unique_labels),
            'mean_cluster_size': np.mean(counts),
            'std_cluster_size': np.std(counts),
            'min_cluster_size': np.min(counts),
            'max_cluster_size': np.max(counts)
        }


def compare_clustering_methods(features: np.ndarray, 
                              clustering_results: Dict[str, np.ndarray],
                              true_labels: Optional[np.ndarray] = None) -> Dict[str, Dict]:
    """
    Compare multiple clustering methods using all metrics
    
    Args:
        features: Feature matrix
        clustering_results: Dict mapping method name to predicted labels
        true_labels: Ground truth labels (optional)
    
    Returns:
        Dictionary mapping method names to their metrics
    """
    evaluator = ClusteringEvaluator()
    comparison = {}
    
    for method_name, pred_labels in clustering_results.items():
        metrics = evaluator.evaluate_all(features, pred_labels, true_labels)
        comparison[method_name] = metrics
    
    return comparison


def print_metrics_comparison(comparison: Dict[str, Dict], latex: bool = False):
    """
    Pretty print comparison of clustering methods
    
    Args:
        comparison: Output from compare_clustering_methods
        latex: If True, print in LaTeX table format
    """
    import pandas as pd
    
    df = pd.DataFrame(comparison).T
    
    if latex:
        print(df.to_latex(float_format="%.3f"))
    else:
        print("\n" + "="*80)
        print("CLUSTERING METHODS COMPARISON")
        print("="*80)
        print(df.to_string())
        print("="*80)
        
        # Print best method for each metric
        print("\nBest performing methods:")
        for metric in df.columns:
            if metric == 'n_clusters':
                continue
            
            # Determine if higher or lower is better
            if metric in ['davies_bouldin_score']:
                best_method = df[metric].idxmin()
                best_value = df[metric].min()
                direction = "(lower is better)"
            else:
                best_method = df[metric].idxmax()
                best_value = df[metric].max()
                direction = "(higher is better)"
            
            print(f"  {metric}: {best_method} = {best_value:.4f} {direction}")
        print("="*80 + "\n")


def save_metrics_to_csv(comparison: Dict[str, Dict], filepath: str):
    """
    Save clustering metrics comparison to CSV file
    """
    import pandas as pd
    
    df = pd.DataFrame(comparison).T
    df.to_csv(filepath)
    print(f"Metrics saved to {filepath}")


def compute_clustering_stability(features: np.ndarray, 
                                clustering_func,
                                n_iterations: int = 10,
                                subsample_ratio: float = 0.8) -> Dict:
    """
    Evaluate clustering stability using subsampling
    
    Args:
        features: Feature matrix
        clustering_func: Function that takes features and returns labels
        n_iterations: Number of subsampling iterations
        subsample_ratio: Fraction of data to subsample
    
    Returns:
        Dictionary with stability metrics
    """
    from sklearn.metrics import adjusted_rand_score
    
    n_samples = len(features)
    subsample_size = int(n_samples * subsample_ratio)
    
    all_labels = []
    ari_scores = []
    
    # First clustering on full data
    full_labels = clustering_func(features)
    
    for i in range(n_iterations):
        # Subsample
        idx = np.random.choice(n_samples, subsample_size, replace=False)
        subset_features = features[idx]
        
        # Cluster subset
        subset_labels = clustering_func(subset_features)
        all_labels.append(subset_labels)
        
        # Compare with full clustering (for overlapping samples)
        # This is a simplified stability measure
    
    # Compute pairwise ARI between iterations
    pairwise_ari = []
    for i in range(len(all_labels)):
        for j in range(i+1, len(all_labels)):
            # This is simplified - in practice you'd need to match samples
            if len(all_labels[i]) == len(all_labels[j]):
                ari = adjusted_rand_score(all_labels[i], all_labels[j])
                pairwise_ari.append(ari)
    
    return {
        'mean_pairwise_ari': np.mean(pairwise_ari) if pairwise_ari else 0.0,
        'std_pairwise_ari': np.std(pairwise_ari) if pairwise_ari else 0.0,
        'n_iterations': n_iterations
    }
