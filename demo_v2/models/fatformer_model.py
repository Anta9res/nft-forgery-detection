"""
fatformer_model.py
FatFormer model wrapper for Demo
"""
import sys
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.fatformer_wrapper import create_fatformer


class FatFormerModel:
    """FatFormer model for NFT forgery detection"""
    
    def __init__(self, model_path: str, device: str = "cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model = create_fatformer(
            backbone="ViT-B/16",
            pretrained_path=model_path,
            device=self.device
        )
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]
            )
        ])
    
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
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logits = self.model(image_tensor)
            proba = torch.softmax(logits, dim=1)[0]
            pred = int(torch.argmax(proba).item())
        
        return {
            'prediction': pred,
            'confidence': float(proba[pred].item()),
            'label': 'Fake' if pred == 1 else 'Real',
            'proba_real': float(proba[0].item()),
            'proba_fake': float(proba[1].item())
        }
    
    def predict_batch(self, image_paths: list):
        """Predict batch of images"""
        images = []
        for img_path in image_paths:
            image = Image.open(img_path).convert('RGB')
            image_tensor = self.transform(image)
            images.append(image_tensor)
        
        batch = torch.stack(images).to(self.device)
        
        with torch.no_grad():
            logits = self.model(batch)
            proba = torch.softmax(logits, dim=1)
            preds = torch.argmax(proba, dim=1)
        
        results = []
        for i in range(len(image_paths)):
            pred = int(preds[i].item())
            results.append({
                'prediction': pred,
                'confidence': float(proba[i, pred].item()),
                'label': 'Fake' if pred == 1 else 'Real',
                'proba_real': float(proba[i, 0].item()),
                'proba_fake': float(proba[i, 1].item())
            })
        
        return results
