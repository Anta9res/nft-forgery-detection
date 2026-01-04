"""
baseline_models.py
Baseline model wrappers for Demo
"""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.serialization
from PIL import Image
import joblib

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.classifiers.lr_classifier import LogisticRegressionClassifier
from models.classifiers.mlp_classifier import MLPClassifier
from models.baselines.clip_extractor import CLIPFeatureExtractor


class BaselineModel:
    """Logistic Regression baseline model"""
    
    def __init__(self, model_path: str, device: str = "cpu"):
        self.device = device
        self.model = LogisticRegressionClassifier.load(model_path)
        self.clip_extractor = CLIPFeatureExtractor(device=device)
        
    def predict(self, image_path: str):
        """
        Predict single image
        
        Returns:
            dict: {
                'prediction': 0 or 1 (0=real, 1=fake),
                'confidence': float,
                'label': 'Real' or 'Fake'
            }
        """
        from PIL import Image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.clip_extractor.preprocess(image).unsqueeze(0)
        
        features = self.clip_extractor.extract(image_tensor).cpu().numpy()
        features = features.reshape(1, -1)
        
        proba = self.model.predict_proba(features)[0]
        pred = int(self.model.predict(features)[0])
        
        return {
            'prediction': pred,
            'confidence': float(proba[pred]),
            'label': 'Fake' if pred == 1 else 'Real',
            'proba_real': float(proba[0]),
            'proba_fake': float(proba[1])
        }
    
    def predict_batch(self, image_paths: list):
        """Predict batch of images"""
        results = []
        for img_path in image_paths:
            results.append(self.predict(img_path))
        return results


class CLIPMLPModel:
    """CLIP + MLP baseline model"""
    
    def __init__(self, model_path: str, device: str = "cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        
        torch.serialization.add_safe_globals([type(None)])
        try:
            from sklearn.preprocessing._data import StandardScaler
            torch.serialization.add_safe_globals([StandardScaler])
        except:
            pass
        
        state = torch.load(model_path, map_location=self.device, weights_only=False)
        
        params = state['params']
        params['device'] = self.device
        
        self.model = MLPClassifier(**params)
        self.model._create_model(params['input_dim'])
        self.model.model.load_state_dict(state['model_state'])
        self.model.scaler = state['scaler']
        self.model.is_fitted = state['is_fitted']
        
        self.clip_extractor = CLIPFeatureExtractor(device=self.device)
        
    def predict(self, image_path: str):
        """
        Predict single image
        
        Returns:
            dict: {
                'prediction': 0 or 1 (0=real, 1=fake),
                'confidence': float,
                'label': 'Real' or 'Fake'
            }
        """
        from PIL import Image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.clip_extractor.preprocess(image).unsqueeze(0)
        
        features = self.clip_extractor.extract(image_tensor).cpu().numpy()
        features = features.reshape(1, -1)
        
        proba = self.model.predict_proba(features)[0]
        pred = int(self.model.predict(features)[0])
        
        return {
            'prediction': pred,
            'confidence': float(proba[pred]),
            'label': 'Fake' if pred == 1 else 'Real',
            'proba_real': float(proba[0]),
            'proba_fake': float(proba[1])
        }
    
    def predict_batch(self, image_paths: list):
        """Predict batch of images"""
        results = []
        for img_path in image_paths:
            results.append(self.predict(img_path))
        return results
