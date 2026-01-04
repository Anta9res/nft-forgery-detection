"""
visualizer.py
Visualization tools for Demo
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
import numpy as np
from pathlib import Path
import platform


class DemoVisualizer:
    """Visualization tools for model comparison demo"""
    
    def __init__(self, save_dir: str = "results"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self._setup_chinese_font()
        plt.rcParams['font.size'] = 10
    
    def _setup_chinese_font(self):
        """Setup Chinese font support"""
        system = platform.system()
        if system == 'Windows':
            plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
        elif system == 'Darwin':
            plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC', 'DejaVu Sans']
        else:
            plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
    def visualize_single_comparison(self, image_path: str, true_label: str, 
                                   predictions: dict, save_name: str = None):
        """
        Visualize single image comparison across models
        
        Args:
            image_path: Path to image
            true_label: True label ('real' or 'fake')
            predictions: Dict of {model_name: prediction_dict}
            save_name: Optional save filename
        """
        fig = plt.figure(figsize=(14, 4))
        
        gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1], wspace=0.3)
        
        ax_img = fig.add_subplot(gs[0])
        image = Image.open(image_path)
        ax_img.imshow(image, interpolation='nearest')
        ax_img.set_title(f'Input Image\nTrue: {true_label.upper()}', 
                        fontsize=12, fontweight='bold')
        ax_img.axis('off')
        
        model_names = ['Logistic Regression', 'CLIP+MLP', 'FatFormer']
        colors = ['#3498db', '#e74c3c', '#2ecc71']
        
        for idx, (model_name, color) in enumerate(zip(model_names, colors)):
            ax = fig.add_subplot(gs[idx + 1])
            
            if model_name in predictions:
                pred_info = predictions[model_name]
                pred_label = pred_info['label']
                confidence = pred_info['confidence']
                is_correct = pred_label.lower() == true_label.lower()
                
                status = '✓' if is_correct else '✗'
                status_color = 'green' if is_correct else 'red'
                
                ax.text(0.5, 0.7, f"{model_name}", 
                       ha='center', va='center', fontsize=11, fontweight='bold')
                ax.text(0.5, 0.5, f"Prediction: {pred_label}", 
                       ha='center', va='center', fontsize=10)
                ax.text(0.5, 0.3, f"Confidence: {confidence:.2%}", 
                       ha='center', va='center', fontsize=10)
                ax.text(0.5, 0.1, status, 
                       ha='center', va='center', fontsize=20, 
                       color=status_color, fontweight='bold')
            else:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center')
            
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            
            rect = mpatches.Rectangle((0.05, 0.05), 0.9, 0.9, 
                                     linewidth=2, edgecolor=color, 
                                     facecolor='none')
            ax.add_patch(rect)
        
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        
        return fig
    
    def visualize_performance_comparison(self, metrics: dict, save_name: str = None):
        """
        Visualize performance comparison across models
        
        Args:
            metrics: Dict of {model_name: {'accuracy': float, 'real_acc': float, 'fake_acc': float}}
            save_name: Optional save filename
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        model_names = list(metrics.keys())
        colors = ['#3498db', '#e74c3c', '#2ecc71']
        
        metric_names = ['Accuracy', 'Real Recognition', 'Fake Recognition']
        metric_keys = ['accuracy', 'real_acc', 'fake_acc']
        
        for idx, (ax, metric_name, metric_key) in enumerate(zip(axes, metric_names, metric_keys)):
            values = [metrics[name][metric_key] * 100 for name in model_names]
            
            bars = ax.bar(range(len(model_names)), values, color=colors, alpha=0.8, edgecolor='black')
            
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{value:.1f}%',
                       ha='center', va='bottom', fontsize=10, fontweight='bold')
            
            ax.set_ylabel('Percentage (%)', fontsize=11)
            ax.set_title(metric_name, fontsize=12, fontweight='bold')
            ax.set_xticks(range(len(model_names)))
            ax.set_xticklabels(model_names, rotation=15, ha='right')
            ax.set_ylim(0, 105)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        
        return fig
    
    def visualize_batch_results(self, image_paths: list, true_labels: list,
                               all_predictions: list, save_name: str = None):
        """
        Visualize batch results in a grid
        
        Args:
            image_paths: List of image paths
            true_labels: List of true labels
            all_predictions: List of prediction dicts
            save_name: Optional save filename
        """
        n_images = len(image_paths)
        n_cols = min(3, n_images)
        n_rows = (n_images + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 6*n_rows))
        if n_images == 1:
            axes = np.array([axes])
        axes = axes.flatten()
        
        for idx, (img_path, true_label, predictions) in enumerate(zip(image_paths, true_labels, all_predictions)):
            ax = axes[idx]
            
            image = Image.open(img_path)
            ax.imshow(image, interpolation='nearest')
            
            title_lines = [f"True: {true_label.upper()}"]
            
            for model_name in ['Logistic Regression', 'CLIP+MLP', 'FatFormer']:
                if model_name in predictions:
                    pred_info = predictions[model_name]
                    pred_label = pred_info['label']
                    confidence = pred_info['confidence']
                    is_correct = pred_label.lower() == true_label.lower()
                    status = '✓' if is_correct else '✗'
                    
                    short_name = model_name.split('+')[0] if '+' in model_name else model_name[:3]
                    title_lines.append(f"{short_name}: {pred_label} ({confidence:.0%}) {status}")
            
            ax.set_title('\n'.join(title_lines), fontsize=9, ha='left', loc='left')
            ax.axis('off')
        
        for idx in range(n_images, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")
        
        return fig
    
    def show_single_comparison_popup(self, image_path: str, true_label: str,
                                    predictions: dict, auto_close: bool = True,
                                    duration: float = 4.0):
        """
        Show single image comparison popup window
        
        Args:
            image_path: Path to image
            true_label: True label ('real' or 'fake')
            predictions: Dict of {model_name: prediction_dict}
            auto_close: Whether to auto close the popup
            duration: Duration to display before auto close (seconds)
        """
        fig = plt.figure(figsize=(12, 6))
        
        gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.5], height_ratios=[1, 0.8], 
                             hspace=0.3, wspace=0.3)
        
        ax_img = fig.add_subplot(gs[:, 0])
        image = Image.open(image_path)
        ax_img.imshow(image, interpolation='nearest')
        
        true_label_cn = '真实' if true_label.lower() == 'real' else '伪造'
        ax_img.set_title(f'输入图片\n真实标签: {true_label_cn} ({true_label.upper()})', 
                        fontsize=14, fontweight='bold', pad=10)
        ax_img.axis('off')
        
        ax_results = fig.add_subplot(gs[0, 1])
        ax_results.axis('off')
        
        model_names = ['Logistic Regression', 'CLIP+MLP', 'FatFormer']
        model_names_cn = ['逻辑回归', 'CLIP+MLP', 'FatFormer']
        colors = ['#3498db', '#e74c3c', '#2ecc71']
        
        ax_results.text(0.5, 1.0, '模型预测结果对比', 
                       ha='center', va='top', fontsize=13, fontweight='bold')
        
        y_pos = 0.85
        
        for model_name, model_name_cn, color in zip(model_names, model_names_cn, colors):
            if model_name in predictions:
                pred_info = predictions[model_name]
                pred_label = pred_info['label']
                confidence = pred_info['confidence']
                is_correct = pred_label.lower() == true_label.lower()
                
                pred_label_cn = '真实' if pred_label.lower() == 'real' else '伪造'
                status = '✓ 正确' if is_correct else '✗ 错误'
                status_color = 'green' if is_correct else 'red'
                
                ax_results.text(0.05, y_pos, f'● {model_name_cn}:', 
                              fontsize=11, fontweight='bold', color=color)
                ax_results.text(0.35, y_pos, f'预测: {pred_label_cn} ({pred_label})', 
                              fontsize=10)
                ax_results.text(0.65, y_pos, f'置信度: {confidence:.1%}', 
                              fontsize=10)
                ax_results.text(0.85, y_pos, status, 
                              fontsize=10, color=status_color, fontweight='bold')
                
                y_pos -= 0.15
        
        ax_results.set_xlim(0, 1)
        ax_results.set_ylim(0, 1)
        
        ax_info = fig.add_subplot(gs[1, 1])
        ax_info.axis('off')
        
        info_text = f'图片: {Path(image_path).name}\n'
        if auto_close:
            info_text += f'窗口将在 {duration} 秒后自动关闭...'
        else:
            info_text += '请关闭窗口继续...'
        
        ax_info.text(0.5, 0.5, info_text, 
                    ha='center', va='center', fontsize=10, 
                    style='italic', color='gray')
        
        plt.suptitle('NFT伪造检测 - 单图预测结果', fontsize=16, fontweight='bold', y=0.98)
        
        if auto_close:
            plt.show(block=False)
            plt.pause(duration)
            plt.close(fig)
        else:
            plt.show(block=True)
    
    def show_performance_comparison_popup(self, metrics: dict, 
                                         all_predictions: list = None,
                                         true_labels: list = None):
        """
        Show performance comparison popup window
        
        Args:
            metrics: Dict of {model_name: {'accuracy': float, 'real_acc': float, 'fake_acc': float}}
            all_predictions: Optional list of all predictions
            true_labels: Optional list of true labels
        """
        fig = plt.figure(figsize=(16, 8))
        
        gs = fig.add_gridspec(2, 3, height_ratios=[2, 1], hspace=0.3, wspace=0.3)
        
        model_names = list(metrics.keys())
        model_names_cn = ['逻辑回归', 'CLIP+MLP', 'FatFormer']
        colors = ['#3498db', '#e74c3c', '#2ecc71']
        
        metric_names = ['总体准确率', '真实识别率', '伪造识别率']
        metric_names_en = ['Accuracy', 'Real Recognition', 'Fake Recognition']
        metric_keys = ['accuracy', 'real_acc', 'fake_acc']
        
        for idx, (metric_name, metric_name_en, metric_key) in enumerate(zip(metric_names, metric_names_en, metric_keys)):
            ax = fig.add_subplot(gs[0, idx])
            values = [metrics[name][metric_key] * 100 for name in model_names]
            
            bars = ax.bar(range(len(model_names)), values, color=colors, alpha=0.8, 
                         edgecolor='black', linewidth=1.5)
            
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                       f'{value:.1f}%',
                       ha='center', va='bottom', fontsize=11, fontweight='bold')
            
            ax.set_ylabel('百分比 (%)', fontsize=11)
            ax.set_title(f'{metric_name}\n({metric_name_en})', 
                        fontsize=12, fontweight='bold', pad=10)
            ax.set_xticks(range(len(model_names)))
            ax.set_xticklabels(model_names_cn, fontsize=10)
            ax.set_ylim(0, 110)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        
        ax_table = fig.add_subplot(gs[1, :])
        ax_table.axis('off')
        
        table_data = []
        headers = ['模型\nModel', '准确率\nAccuracy', '真实识别率\nReal Acc', 
                  '伪造识别率\nFake Acc']
        
        for model_name, model_name_cn in zip(model_names, model_names_cn):
            row = [
                f'{model_name_cn}\n({model_name})',
                f'{metrics[model_name]["accuracy"]*100:.1f}%',
                f'{metrics[model_name]["real_acc"]*100:.1f}%',
                f'{metrics[model_name]["fake_acc"]*100:.1f}%'
            ]
            table_data.append(row)
        
        table = ax_table.table(cellText=table_data, colLabels=headers,
                              cellLoc='center', loc='center',
                              colWidths=[0.3, 0.2, 0.25, 0.25])
        
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2.5)
        
        for i in range(len(headers)):
            table[(0, i)].set_facecolor('#34495e')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        for i in range(len(table_data)):
            for j in range(len(headers)):
                cell = table[(i+1, j)]
                cell.set_facecolor(colors[i] if j == 0 else '#ecf0f1')
                if j == 0:
                    cell.set_text_props(weight='bold')
        
        best_model_idx = max(range(len(model_names)), 
                            key=lambda i: metrics[model_names[i]]['accuracy'])
        best_model_cn = model_names_cn[best_model_idx]
        best_acc = metrics[model_names[best_model_idx]]['accuracy'] * 100
        
        summary_text = f'最佳模型: {best_model_cn} (准确率: {best_acc:.1f}%)'
        ax_table.text(0.5, -0.15, summary_text, 
                     ha='center', va='top', fontsize=12, 
                     fontweight='bold', color='#2ecc71',
                     transform=ax_table.transAxes)
        
        plt.suptitle('NFT伪造检测 - 模型性能对比', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        plt.show(block=True)
