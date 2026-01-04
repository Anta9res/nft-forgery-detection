"""
mlp_classifier.py
MLP Classifier for NFT Forgery Detection

Uses PyTorch MLP for binary classification with feature vectors.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm
from pathlib import Path
from typing import Optional, Dict, List


class MLPNetwork(nn.Module):
    """MLP Network for binary classification"""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = [256, 128],
        dropout: float = 0.3
    ):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # Output layer (binary classification)
        layers.append(nn.Linear(prev_dim, 2))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class MLPClassifier:
    """
    MLP Classifier wrapper for feature-based NFT forgery detection
    """
    
    def __init__(
        self,
        input_dim: int = 512,
        hidden_dims: List[int] = [256, 128],
        dropout: float = 0.3,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
        epochs: int = 50,
        early_stop_patience: int = 10,
        scale_features: bool = True,
        device: str = "cuda"
    ):
        """
        Initialize MLP classifier
        
        Args:
            input_dim: Input feature dimension
            hidden_dims: Hidden layer dimensions
            dropout: Dropout rate
            learning_rate: Learning rate
            weight_decay: L2 regularization
            batch_size: Training batch size
            epochs: Maximum epochs
            early_stop_patience: Early stopping patience
            scale_features: Whether to standardize features
            device: Device to use
        """
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.early_stop_patience = early_stop_patience
        self.scale_features = scale_features
        self.device = device if torch.cuda.is_available() else "cpu"
        
        self.scaler = StandardScaler() if scale_features else None
        self.model = None
        self.is_fitted = False
        self.train_losses = []
        self.val_losses = []
    
    def _create_model(self, input_dim: int):
        """Create MLP model"""
        self.model = MLPNetwork(
            input_dim=input_dim,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout
        ).to(self.device)
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        verbose: bool = True
    ) -> 'MLPClassifier':
        """
        Train the MLP classifier
        
        Args:
            X: Feature array of shape (N, D)
            y: Label array of shape (N,)
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            verbose: Print progress
        
        Returns:
            self
        """
        # Scale features
        if self.scale_features:
            X = self.scaler.fit_transform(X)
            if X_val is not None:
                X_val = self.scaler.transform(X_val)
        
        # Update input dimension
        self.input_dim = X.shape[1]
        self._create_model(self.input_dim)
        
        print(f"Training MLP (hidden={self.hidden_dims}, lr={self.learning_rate})...")
        print(f"  Training samples: {len(y)}")
        print(f"  Feature dim: {X.shape[1]}")
        print(f"  Class distribution: {np.bincount(y.astype(int))}")
        print(f"  Device: {self.device}")
        
        # Create DataLoaders
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.LongTensor(y)
        train_dataset = TensorDataset(X_tensor, y_tensor)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        
        val_loader = None
        if X_val is not None and y_val is not None:
            X_val_tensor = torch.FloatTensor(X_val)
            y_val_tensor = torch.LongTensor(y_val)
            val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        
        # Loss and optimizer
        # Class weights for imbalanced data
        class_counts = np.bincount(y.astype(int))
        weights = torch.FloatTensor([1.0 / c for c in class_counts]).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        
        # Training loop
        best_val_loss = float('inf')
        best_model_state = None
        patience_counter = 0
        
        for epoch in range(self.epochs):
            # Train
            self.model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss = train_loss
            if val_loader is not None:
                self.model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        batch_X = batch_X.to(self.device)
                        batch_y = batch_y.to(self.device)
                        outputs = self.model(batch_X)
                        loss = criterion(outputs, batch_y)
                        val_loss += loss.item()
                val_loss /= len(val_loader)
            
            self.val_losses.append(val_loss)
            scheduler.step(val_loss)
            
            if verbose and (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch+1}/{self.epochs}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = self.model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.early_stop_patience:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break
        
        # Restore best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        self.is_fitted = True
        
        # Training accuracy
        train_acc = self._accuracy(X_tensor.to(self.device), y_tensor.to(self.device))
        print(f"  Final training accuracy: {train_acc:.4f}")
        
        return self
    
    def _accuracy(self, X: torch.Tensor, y: torch.Tensor) -> float:
        """Calculate accuracy"""
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X)
            _, preds = outputs.max(1)
            acc = (preds == y).float().mean().item()
        return acc
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels"""
        if not self.is_fitted:
            raise RuntimeError("Classifier not fitted yet")
        
        if self.scale_features:
            X = self.scaler.transform(X)
        
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(X_tensor)
            _, preds = outputs.max(1)
        
        return preds.cpu().numpy()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities"""
        if not self.is_fitted:
            raise RuntimeError("Classifier not fitted yet")
        
        if self.scale_features:
            X = self.scaler.transform(X)
        
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(X_tensor)
            probs = torch.softmax(outputs, dim=1)
        
        return probs.cpu().numpy()
    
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
            if mask.sum() > 0:
                cls_acc = accuracy_score(y[mask], y_pred[mask])
                cls_name = 'real' if cls == 0 else 'fake'
                metrics[f'{cls_name}_acc'] = cls_acc
        
        return metrics
    
    def save(self, path: str):
        """Save classifier to file"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        state = {
            'model_state': self.model.state_dict(),
            'scaler': self.scaler,
            'params': {
                'input_dim': self.input_dim,
                'hidden_dims': self.hidden_dims,
                'dropout': self.dropout,
                'learning_rate': self.learning_rate,
                'weight_decay': self.weight_decay,
                'batch_size': self.batch_size,
                'epochs': self.epochs,
                'early_stop_patience': self.early_stop_patience,
                'scale_features': self.scale_features,
            },
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'is_fitted': self.is_fitted
        }
        
        torch.save(state, path)
        print(f"MLP classifier saved to {path}")
    
    @classmethod
    def load(cls, path: str, device: str = "cuda") -> 'MLPClassifier':
        """Load classifier from file"""
        state = torch.load(path, map_location=device)
        
        params = state['params']
        params['device'] = device
        
        classifier = cls(**params)
        classifier._create_model(params['input_dim'])
        classifier.model.load_state_dict(state['model_state'])
        classifier.scaler = state['scaler']
        classifier.train_losses = state['train_losses']
        classifier.val_losses = state['val_losses']
        classifier.is_fitted = state['is_fitted']
        
        return classifier


if __name__ == "__main__":
    # Quick test
    print("Testing MLP Classifier...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    # Generate synthetic data
    np.random.seed(42)
    X_train = np.random.randn(200, 512).astype(np.float32)
    y_train = np.random.randint(0, 2, 200)
    X_val = np.random.randn(50, 512).astype(np.float32)
    y_val = np.random.randint(0, 2, 50)
    X_test = np.random.randn(50, 512).astype(np.float32)
    y_test = np.random.randint(0, 2, 50)
    
    # Train
    clf = MLPClassifier(input_dim=512, epochs=20, device=device)
    clf.fit(X_train, y_train, X_val, y_val)
    
    # Evaluate
    metrics = clf.evaluate(X_test, y_test)
    print("\nTest metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    print("\nMLP Classifier test passed!")
