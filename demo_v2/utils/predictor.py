"""
predictor.py
Multi-model predictor for Demo
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class MultiModelPredictor:
    """Manages multiple models and provides unified prediction interface"""
    
    def __init__(self):
        self.models = {}
        
    def add_model(self, name: str, model):
        """Add a model to the predictor"""
        self.models[name] = model
        
    def predict_single(self, image_path: str):
        """
        Predict single image with all models
        
        Returns:
            dict: {
                'model_name': {
                    'prediction': 0 or 1,
                    'confidence': float,
                    'label': 'Real' or 'Fake'
                }
            }
        """
        results = {}
        for name, model in self.models.items():
            try:
                results[name] = model.predict(image_path)
            except Exception as e:
                print(f"Error predicting with {name}: {e}")
                results[name] = {
                    'prediction': -1,
                    'confidence': 0.0,
                    'label': 'Error',
                    'error': str(e)
                }
        return results
    
    def predict_batch(self, image_paths: list):
        """
        Predict batch of images with all models
        
        Returns:
            list of dicts, each containing predictions from all models
        """
        results = []
        for img_path in image_paths:
            results.append(self.predict_single(img_path))
        return results
    
    def get_model_names(self):
        """Get list of model names"""
        return list(self.models.keys())
