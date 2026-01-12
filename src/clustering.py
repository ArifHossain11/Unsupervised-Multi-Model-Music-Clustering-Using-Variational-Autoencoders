"""
Clustering algorithms for latent space analysis
"""

import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from typing import Tuple, Dict, Optional


class ClusteringPipeline:
    """
    Wrapper for different clustering algorithms
    """
    
    def __init__(self, method: str = 'kmeans', n_clusters: int = 5, **kwargs):
        """
        Args:
            method: 'kmeans', 'agglomerative', or 'dbscan'
            n_clusters: Number of clusters (not used for DBSCAN)
            **kwargs: Additional parameters for clustering algorithm
        """
        self.method = method
        self.n_clusters = n_clusters
        self.kwargs = kwargs
        self.model = None
        self.labels_ = None
    
    def fit(self, X: np.ndarray) -> np.ndarray:
        """
        Fit clustering model and return cluster labels
        """
        if self.method == 'kmeans':
            self.model = KMeans(
                n_clusters=self.n_clusters,
                random_state=self.kwargs.get('random_state', 42),
                n_init=self.kwargs.get('n_init', 10),
                max_iter=self.kwargs.get('max_iter', 300)
            )
            self.labels_ = self.model.fit_predict(X)
        
        elif self.method == 'agglomerative':
            self.model = AgglomerativeClustering(
                n_clusters=self.n_clusters,
                linkage=self.kwargs.get('linkage', 'ward'),
                metric=self.kwargs.get('metric', 'euclidean')
            )
            self.labels_ = self.model.fit_predict(X)
        
        elif self.method == 'dbscan':
            self.model = DBSCAN(
                eps=self.kwargs.get('eps', 0.5),
                min_samples=self.kwargs.get('min_samples', 5),
                metric=self.kwargs.get('metric', 'euclidean')
            )
            self.labels_ = self.model.fit_predict(X)
            # Count actual clusters (excluding noise points labeled -1)
            self.n_clusters = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
        
        else:
            raise ValueError(f"Unknown clustering method: {self.method}")
        
        return self.labels_
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster labels for new data
        Only works for KMeans
        """
        if self.method == 'kmeans':
            return self.model.predict(X)
        else:
            raise NotImplementedError(f"Predict not implemented for {self.method}")


class BaselinePCAKMeans:
    """
    Baseline method: PCA for dimensionality reduction + K-Means clustering
    """
    
    def __init__(self, n_components: int = 32, n_clusters: int = 5, random_state: int = 42):
        self.n_components = n_components
        self.n_clusters = n_clusters
        self.random_state = random_state
        
        self.pca = PCA(n_components=n_components, random_state=random_state)
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        
        self.labels_ = None
        self.pca_features_ = None
    
    def fit(self, X: np.ndarray) -> np.ndarray:
        """
        Fit PCA and K-Means
        """
        # PCA transformation
        self.pca_features_ = self.pca.fit_transform(X)
        
        # K-Means clustering
        self.labels_ = self.kmeans.fit_predict(self.pca_features_)
        
        return self.labels_
    
    def get_reduced_features(self) -> np.ndarray:
        """Get PCA-reduced features"""
        return self.pca_features_


def perform_clustering_comparison(features: np.ndarray, 
                                 n_clusters: int = 5,
                                 methods: Optional[list] = None) -> Dict[str, np.ndarray]:
    """
    Compare multiple clustering methods on the same features
    
    Returns:
        Dictionary mapping method names to cluster labels
    """
    if methods is None:
        methods = ['kmeans', 'agglomerative', 'dbscan']
    
    results = {}
    
    for method in methods:
        if method == 'dbscan':
            # Use adaptive eps based on data scale
            from sklearn.neighbors import NearestNeighbors
            neighbors = NearestNeighbors(n_neighbors=5)
            neighbors_fit = neighbors.fit(features)
            distances, _ = neighbors_fit.kneighbors(features)
            eps = np.median(distances[:, -1]) * 1.5
            
            clusterer = ClusteringPipeline(
                method=method,
                eps=eps,
                min_samples=5
            )
        else:
            clusterer = ClusteringPipeline(method=method, n_clusters=n_clusters)
        
        labels = clusterer.fit(features)
        results[method] = labels
    
    # Add baseline PCA + KMeans
    baseline = BaselinePCAKMeans(n_components=min(32, features.shape[1]), n_clusters=n_clusters)
    baseline_labels = baseline.fit(features)
    results['pca_kmeans'] = baseline_labels
    
    return results


def grid_search_kmeans(features: np.ndarray, 
                       k_range: Tuple[int, int] = (2, 10)) -> Dict[int, Dict]:
    """
    Grid search for optimal number of clusters using K-Means
    
    Returns:
        Dictionary with results for each k value
    """
    from .evaluation import ClusteringEvaluator
    
    results = {}
    
    for k in range(k_range[0], k_range[1] + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(features)
        
        evaluator = ClusteringEvaluator()
        metrics = evaluator.evaluate_unsupervised(features, labels)
        
        results[k] = {
            'labels': labels,
            'metrics': metrics,
            'inertia': kmeans.inertia_
        }
    
    return results


def find_optimal_clusters(features: np.ndarray, 
                         max_clusters: int = 10,
                         metric: str = 'silhouette') -> int:
    """
    Find optimal number of clusters using elbow method or silhouette score
    
    Args:
        features: Feature matrix
        max_clusters: Maximum number of clusters to try
        metric: 'silhouette' or 'inertia' (elbow method)
    
    Returns:
        Optimal number of clusters
    """
    from .evaluation import ClusteringEvaluator
    
    scores = []
    k_range = range(2, max_clusters + 1)
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(features)
        
        if metric == 'silhouette':
            evaluator = ClusteringEvaluator()
            metrics = evaluator.evaluate_unsupervised(features, labels)
            score = metrics['silhouette_score']
        else:  # inertia
            score = -kmeans.inertia_  # Negative because we want to maximize
        
        scores.append(score)
    
    # Find elbow or maximum
    if metric == 'silhouette':
        optimal_k = k_range[np.argmax(scores)]
    else:
        # Simple elbow detection: largest decrease
        differences = np.diff(scores)
        optimal_k = k_range[np.argmax(differences)]
    
    return optimal_k


def hierarchical_clustering_dendrogram(features: np.ndarray, 
                                      max_samples: int = 100) -> dict:
    """
    Compute hierarchical clustering and return dendrogram data
    Useful for visualization
    """
    from scipy.cluster.hierarchy import dendrogram, linkage
    
    # Subsample if too many samples
    if len(features) > max_samples:
        idx = np.random.choice(len(features), max_samples, replace=False)
        features_subset = features[idx]
    else:
        features_subset = features
    
    # Compute linkage
    Z = linkage(features_subset, method='ward')
    
    # Compute dendrogram
    dend = dendrogram(Z, no_plot=True)
    
    return {
        'linkage_matrix': Z,
        'dendrogram': dend,
        'features_used': features_subset
    }
