"""
lr_classifier.py
Logistic Regression Classifier for NFT Forgery Detection

Uses sklearn's LogisticRegression for binary classification.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
from pathlib import Path
from typing import Optional, Dict, Any


class LogisticRegressionClassifier:
    """
    Logistic Regression Classifier wrapper for feature-based NFT forgery detection
    """
    
    def __init__(
        self,
        C: float = 1.0,
        solver: str = 'lbfgs',
        max_iter: int = 1000,
        scale_features: bool = True,
        random_state: int = 42
    ):
        """
        Initialize Logistic Regression classifier
        
        Args:
            C: Inverse of regularization strength
            solver: Algorithm for optimization
            max_iter: Maximum iterations
            scale_features: Whether to standardize features
            random_state: Random seed
        """
        self.C = C
        self.solver = solver
        self.max_iter = max_iter
        self.scale_features = scale_features
        self.random_state = random_state
        
        self.scaler = StandardScaler() if scale_features else None
        self.model = LogisticRegression(
            C=C,
            solver=solver,
            max_iter=max_iter,
            random_state=random_state,
            class_weight='balanced',
            n_jobs=-1
        )
        
        self.is_fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LogisticRegressionClassifier':
        """
        Train the Logistic Regression classifier
        
        Args:
            X: Feature array of shape (N, D)
            y: Label array of shape (N,)
        
        Returns:
            self
        """
        if self.scale_features:
            X = self.scaler.fit_transform(X)
        
        print(f"Training Logistic Regression (C={self.C})...")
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
            param_grid: Parameter grid
            cv: Cross-validation folds
        
        Returns:
            Best parameters and scores
        """
        if param_grid is None:
            param_grid = {
                'C': [0.001, 0.01, 0.1, 1, 10, 100],
            }
        
        if self.scale_features:
            X = self.scaler.fit_transform(X)
        
        print(f"Running grid search with {cv}-fold CV...")
        
        grid_search = GridSearchCV(
            LogisticRegression(
                solver=self.solver,
                max_iter=self.max_iter,
                random_state=self.random_state,
                class_weight='balanced'
            ),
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
                'solver': self.solver,
                'max_iter': self.max_iter,
                'scale_features': self.scale_features,
            },
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(state, path)
        print(f"Logistic Regression classifier saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'LogisticRegressionClassifier':
        """Load classifier from file"""
        state = joblib.load(path)
        
        classifier = cls(**state['params'])
        classifier.model = state['model']
        classifier.scaler = state['scaler']
        classifier.is_fitted = state['is_fitted']
        
        return classifier


if __name__ == "__main__":
    # Quick test
    print("Testing Logistic Regression Classifier...")
    
    # Generate synthetic data
    np.random.seed(42)
    X_train = np.random.randn(200, 512)
    y_train = np.random.randint(0, 2, 200)
    X_test = np.random.randn(50, 512)
    y_test = np.random.randint(0, 2, 50)
    
    # Train
    clf = LogisticRegressionClassifier()
    clf.fit(X_train, y_train)
    
    # Evaluate
    metrics = clf.evaluate(X_test, y_test)
    print("\nTest metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    print("\nLogistic Regression Classifier test passed!")
