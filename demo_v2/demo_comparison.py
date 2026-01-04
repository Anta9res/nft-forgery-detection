"""
demo_comparison.py
NFT Forgery Detection Demo - Model Comparison
"""
import sys
from pathlib import Path
import json
import argparse
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from demo_v2.models.baseline_models import BaselineModel, CLIPMLPModel
from demo_v2.models.fatformer_model import FatFormerModel
from demo_v2.utils.predictor import MultiModelPredictor
from demo_v2.utils.visualizer import DemoVisualizer


def load_models(device='cuda'):
    """Load all models"""
    print("=" * 60)
    print("Loading Models...")
    print("=" * 60)
    
    demo_dir = Path(__file__).parent
    saved_models_dir = demo_dir / "saved_models"
    
    predictor = MultiModelPredictor()
    
    print("\n[1/3] Loading Logistic Regression baseline...")
    lr_model = BaselineModel(
        model_path=str(saved_models_dir / "lr_model.pkl"),
        device=device
    )
    predictor.add_model("Logistic Regression", lr_model)
    print("✓ Logistic Regression loaded")
    
    print("\n[2/3] Loading CLIP+MLP baseline...")
    clip_mlp_model = CLIPMLPModel(
        model_path=str(saved_models_dir / "clip_mlp_model.pth"),
        device=device
    )
    predictor.add_model("CLIP+MLP", clip_mlp_model)
    print("✓ CLIP+MLP loaded")
    
    print("\n[3/3] Loading FatFormer model...")
    fatformer_model = FatFormerModel(
        model_path=str(saved_models_dir / "fatformer_best.pth"),
        device=device
    )
    predictor.add_model("FatFormer", fatformer_model)
    print("✓ FatFormer loaded")
    
    print("\n" + "=" * 60)
    print("All models loaded successfully!")
    print("=" * 60)
    
    return predictor


def load_sample_images():
    """Load sample images and labels"""
    demo_dir = Path(__file__).parent
    sample_dir = demo_dir / "sample_images"
    labels_file = sample_dir / "labels.json"
    
    with open(labels_file, 'r', encoding='utf-8') as f:
        labels_data = json.load(f)
    
    image_paths = []
    true_labels = []
    
    for filename, info in sorted(labels_data.items()):
        img_path = sample_dir / filename
        if img_path.exists():
            image_paths.append(str(img_path))
            true_labels.append(info['label'])
    
    return image_paths, true_labels


def run_demo(device='cuda', save_results=True, show_popup=True):
    """Run the complete demo"""
    print("\n" + "=" * 60)
    print("NFT Forgery Detection Demo - Model Comparison")
    print("=" * 60)
    
    predictor = load_models(device)
    
    demo_dir = Path(__file__).parent
    results_dir = demo_dir / "results"
    visualizer = DemoVisualizer(save_dir=str(results_dir))
    
    print("\n" + "=" * 60)
    print("Loading Sample Images...")
    print("=" * 60)
    image_paths, true_labels = load_sample_images()
    print(f"Loaded {len(image_paths)} sample images")
    for img_path, label in zip(image_paths, true_labels):
        print(f"  - {Path(img_path).name}: {label}")
    
    print("\n" + "=" * 60)
    print("Running Predictions...")
    print("=" * 60)
    
    all_predictions = []
    for idx, (img_path, true_label) in enumerate(zip(image_paths, true_labels)):
        print(f"\n[{idx+1}/{len(image_paths)}] Processing {Path(img_path).name}...")
        predictions = predictor.predict_single(img_path)
        all_predictions.append(predictions)
        
        print(f"  True label: {true_label.upper()}")
        for model_name, pred_info in predictions.items():
            if 'error' not in pred_info:
                pred_label = pred_info['label']
                confidence = pred_info['confidence']
                is_correct = pred_label.lower() == true_label.lower()
                status = '✓' if is_correct else '✗'
                print(f"  {model_name:20s}: {pred_label:4s} ({confidence:5.1%}) {status}")
        
        if show_popup:
            visualizer.show_single_comparison_popup(
                img_path, true_label, predictions,
                auto_close=True, duration=4.0
            )
    
    if show_popup:
        print("\n" + "=" * 60)
        print("Showing Performance Comparison Popup...")
        print("=" * 60)
        metrics = calculate_metrics(all_predictions, true_labels)
        visualizer.show_performance_comparison_popup(metrics)
    
    if save_results:
        print("\n" + "=" * 60)
        print("Generating Visualizations...")
        print("=" * 60)
        
        print("\n[1/3] Creating single image comparisons...")
        for idx, (img_path, true_label, predictions) in enumerate(zip(image_paths, true_labels, all_predictions)):
            save_name = f"comparison_{Path(img_path).stem}.png"
            visualizer.visualize_single_comparison(
                img_path, true_label, predictions, save_name
            )
        
        print("\n[2/3] Creating performance comparison chart...")
        metrics = calculate_metrics(all_predictions, true_labels)
        visualizer.visualize_performance_comparison(
            metrics, save_name="performance_comparison.png"
        )
        
        print("\n[3/3] Creating batch results grid...")
        visualizer.visualize_batch_results(
            image_paths, true_labels, all_predictions,
            save_name="batch_results.png"
        )
        
        print("\n" + "=" * 60)
        print(f"Results saved to: {results_dir}")
        print("=" * 60)
    
    print("\n" + "=" * 60)
    print("Demo Completed Successfully!")
    print("=" * 60)
    
    return all_predictions, true_labels


def calculate_metrics(all_predictions, true_labels):
    """Calculate performance metrics for each model"""
    model_names = list(all_predictions[0].keys())
    metrics = {name: {'correct': 0, 'total': 0, 'real_correct': 0, 'real_total': 0,
                      'fake_correct': 0, 'fake_total': 0} for name in model_names}
    
    for predictions, true_label in zip(all_predictions, true_labels):
        for model_name, pred_info in predictions.items():
            if 'error' in pred_info:
                continue
            
            pred_label = pred_info['label'].lower()
            true_label_lower = true_label.lower()
            
            metrics[model_name]['total'] += 1
            if pred_label == true_label_lower:
                metrics[model_name]['correct'] += 1
            
            if true_label_lower == 'real':
                metrics[model_name]['real_total'] += 1
                if pred_label == 'real':
                    metrics[model_name]['real_correct'] += 1
            else:
                metrics[model_name]['fake_total'] += 1
                if pred_label == 'fake':
                    metrics[model_name]['fake_correct'] += 1
    
    result = {}
    for model_name, m in metrics.items():
        result[model_name] = {
            'accuracy': m['correct'] / m['total'] if m['total'] > 0 else 0,
            'real_acc': m['real_correct'] / m['real_total'] if m['real_total'] > 0 else 0,
            'fake_acc': m['fake_correct'] / m['fake_total'] if m['fake_total'] > 0 else 0,
        }
    
    return result


def main():
    parser = argparse.ArgumentParser(description='NFT Forgery Detection Demo')
    parser.add_argument('--device', type=str, default='cuda', 
                       choices=['cuda', 'cpu'],
                       help='Device to use for inference')
    parser.add_argument('--no-save', action='store_true',
                       help='Do not save visualization results')
    parser.add_argument('--no-popup', action='store_true',
                       help='Do not show popup windows')
    
    args = parser.parse_args()
    
    run_demo(device=args.device, save_results=not args.no_save, 
             show_popup=not args.no_popup)


if __name__ == "__main__":
    main()
