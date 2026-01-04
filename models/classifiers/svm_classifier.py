"""
svm_classifier.py
SVM Classifier for NFT Forgery Detection

Uses sklearn's SVM with RBF kernel for binary classification.
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
from pathlib import Path
from typing import Optional, Dict, Any


class SVMClassifier:
    """
    SVM Classifier wrapper for feature-based NFT forgery detection
    
    Uses RBF kernel SVM with optional hyperparameter tuning.
    """
    
    def __init__(
        self,
        C: float = 1.0,
        kernel: str = 'rbf',
        gamma: str = 'scale',
        probability: bool = True,
        scale_features: bool = True,
        random_state: int = 42
    ):
        """
        Initialize SVM classifier
        
        Args:
            C: Regularization parameter
            kernel: Kernel type ('rbf', 'linear', 'poly')
            gamma: Kernel coefficient
            probability: Enable probability estimates
            scale_features: Whether to standardize features
            random_state: Random seed
        """
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.probability = probability
        self.scale_features = scale_features
        self.random_state = random_state
        
        self.scaler = StandardScaler() if scale_features else None
        self.model = SVC(
            C=C,
            kernel=kernel,
            gamma=gamma,
            probability=probability,
            random_state=random_state,
            class_weight='balanced'  # Handle class imbalance
        )
        
        self.is_fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'SVMClassifier':
        """
        Train the SVM classifier
        
        Args:
            X: Feature array of shape (N, D)
            y: Label array of shape (N,)
        
        Returns:
            self
        """
        if self.scale_features:
            X = self.scaler.fit_transform(X)
        
        print(f"Training SVM (kernel={self.kernel}, C={self.C})...")
        print(f"  Training samples: {len(y)}")
        print(f"  Feature dim: {X.shape[1]}")
        print(f"  Class distribution: {np.bincount(y.astype(int))}")
        
        self.model.fit(X, y)
        self.is_fitted = True
        
        # Training accuracy
        train_acc = self.model.score(X, y)
        print(f"  Training accuracy: {train_acc:.4f}")
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels"""
        if not self.is_fitted:
            raise RuntimeError("Classifier not fitted yet")
        
        if self.scale_features:
            X = self.scaler.transform(X)
        
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities"""
        if not self.is_fitted:
            raise RuntimeError("Classifier not fitted yet")
        
        if not self.probability:
            raise RuntimeError("Probability estimates not enabled")
        
        if self.scale_features:
            X = self.scaler.transform(X)
        
        return self.model.predict_proba(X)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Evaluate classifier performance
        
        Args:
            X: Feature array
            y: True labels
        
        Returns:
            Dictionary with metrics
        """
        y_pred = self.predict(X)
        
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, average='binary'),
            'recall': recall_score(y, y_pred, average='binary'),
            'f1': f1_score(y, y_pred, average='binary'),
        }
        
        # Per-class accuracy
        for cls in [0, 1]:
            mask = y == cls
            cls_acc = accuracy_score(y[mask], y_pred[mask])
            cls_name = 'real' if cls == 0 else 'fake'
            metrics[f'{cls_name}_acc'] = cls_acc
        
        return metrics
    
    def grid_search(
        self,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: Optional[Dict] = None,
        cv: int = 5
    ) -> Dict[str, Any]:
        """
        Perform grid search for hyperparameter tuning
        
        Args:
            X: Feature array
            y: Labels
            param_grid: Parameter grid (default: search over C and gamma)
            cv: Cross-validation folds
        
        Returns:
            Best parameters and scores
        """
        if param_grid is None:
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
            }
        
        if self.scale_features:
            X = self.scaler.fit_transform(X)
        
        print(f"Running grid search with {cv}-fold CV...")
        
        grid_search = GridSearchCV(
            SVC(kernel=self.kernel, probability=self.probability, random_state=self.random_state),
            param_grid,
            cv=cv,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X, y)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        
        # Update model with best parameters
        self.model = grid_search.best_estimator_
        self.C = grid_search.best_params_.get('C', self.C)
        self.gamma = grid_search.best_params_.get('gamma', self.gamma)
        self.is_fitted = True
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }
    
    def save(self, path: str):
        """Save classifier to file"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        state = {
            'model': self.model,
            'scaler': self.scaler,
            'params': {
                'C': self.C,
                'kernel': self.kernel,
                'gamma': self.gamma,
                'probability': self.probability,
                'scale_features': self.scale_features,
            },
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(state, path)
        print(f"SVM classifier saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'SVMClassifier':
        """Load classifier from file"""
        state = joblib.load(path)
        
        classifier = cls(**state['params'])
        classifier.model = state['model']
        classifier.scaler = state['scaler']
        classifier.is_fitted = state['is_fitted']
        
        return classifier


if __name__ == "__main__":
    # Quick test
    print("Testing SVM Classifier...")
    
    # Generate synthetic data
    np.random.seed(42)
    X_train = np.random.randn(200, 512)  # 200 samples, 512 features
    y_train = np.random.randint(0, 2, 200)
    X_test = np.random.randn(50, 512)
    y_test = np.random.randint(0, 2, 50)
    
    # Train
    clf = SVMClassifier()
    clf.fit(X_train, y_train)
    
    # Evaluate
    metrics = clf.evaluate(X_test, y_test)
    print("\nTest metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    print("\nSVM Classifier test passed!")
