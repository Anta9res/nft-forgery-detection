"""
02_train_fatformer.py
Train FatFormer model for NFT Forgery Detection

Usage:
    D:\\anaconda3\\python.exe scripts/02_train_fatformer.py
"""

import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
import time
import shutil
import random
from datetime import datetime

from config.config import (
    TRAIN_DIR, VAL_DIR, TEST_DIR,
    FATFORMER_SAVED_DIR, LOGS_DIR,
    FATFORMER_CONFIG, DEVICE, RANDOM_SEED,
    IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
)
from utils.data_loader import get_train_val_test_loaders
from models.fatformer_wrapper import create_fatformer, FatFormerConfig

# Training hyperparameters from reference code
TRAINING_CONFIG = {
    'batch_size': 256,           # Gradient accumulation total batch
    'mini_batch_size': 8,        # Actual forward batch size (adjust based on GPU memory)
    'learning_rate': 2e-5,       # From reference
    'epochs': 50,
    'step_lr_size': 5,           # StepLR step size
    'step_lr_gamma': 0.9,        # StepLR gamma
    'save_freq': 5,              # Save checkpoint every N epochs
    'early_stop_patience': 15,
}


class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
        return self.early_stop


class Trainer:
    """FatFormer Trainer with gradient accumulation and TensorBoard"""
    
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        device: str = "cuda",
        learning_rate: float = 2e-5,
        batch_size: int = 256,
        mini_batch_size: int = 8,
        epochs: int = 50,
        early_stop_patience: int = 15,
        save_freq: int = 5,
        save_dir: str = None,
        log_dir: str = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.epochs = epochs
        self.batch_size = batch_size
        self.mini_batch_size = mini_batch_size
        self.save_freq = save_freq
        self.save_dir = Path(save_dir) if save_dir else FATFORMER_SAVED_DIR
        self.log_dir = Path(log_dir) if log_dir else LOGS_DIR
        
        # Gradient accumulation steps
        self.accum_steps = max(1, batch_size // mini_batch_size)
        
        # Create directories
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # TensorBoard writer
        tb_dir = self.log_dir / "tensorboard"
        if tb_dir.exists():
            shutil.rmtree(tb_dir)
        tb_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(tb_dir))
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer (Adam as in reference code)
        self.optimizer = optim.Adam(
            model.parameters(),  # Train all parameters
            lr=learning_rate,
            betas=(0.9, 0.999),
        )
        
        # Learning rate scheduler (StepLR as in reference)
        self.scheduler = StepLR(
            self.optimizer,
            step_size=TRAINING_CONFIG['step_lr_size'],
            gamma=TRAINING_CONFIG['step_lr_gamma'],
        )
        
        # Early stopping
        self.early_stopping = EarlyStopping(patience=early_stop_patience)
        
        # Training state
        self.best_acc = 0.0
        self.best_epoch = 0
        self.best_model_path = ""
        self.train_losses = []
        self.val_losses = []
        self.val_accs = []
        
        # Log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.log_dir / f"fatformer_train_{timestamp}.log"
    
    def log(self, message: str):
        """Log message to console and file"""
        print(message)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(message + "\n")
    
    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch with gradient accumulation"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        batch_correct = 0
        batch_total = 0
        
        self.optimizer.zero_grad()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.epochs} [Train]")
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Scale loss for gradient accumulation
            scaled_loss = loss / self.accum_steps
            scaled_loss.backward()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            batch_correct += predicted.eq(labels).sum().item()
            batch_total += labels.size(0)
            
            # Gradient accumulation: update weights every accum_steps
            if (batch_idx + 1) % self.accum_steps == 0 or (batch_idx + 1) == len(self.train_loader):
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()
                
                # Reset batch stats for next accumulation
                batch_correct = 0
                batch_total = 0
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{total_loss/(batch_idx+1):.3f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * correct / total
        
        # Log to TensorBoard
        self.writer.add_scalar('train/loss', avg_loss, epoch + 1)
        self.writer.add_scalar('train/accuracy', accuracy, epoch + 1)
        
        return avg_loss, accuracy
    
    @torch.no_grad()
    def validate(self, epoch: int) -> tuple:
        """Validate model"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch+1}/{self.epochs} [Val]")
        
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100. * correct / total
        
        # Calculate per-class accuracy
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        real_acc = 100. * np.mean(all_preds[all_labels == 0] == 0) if np.sum(all_labels == 0) > 0 else 0
        fake_acc = 100. * np.mean(all_preds[all_labels == 1] == 1) if np.sum(all_labels == 1) > 0 else 0
        
        # Log to TensorBoard
        self.writer.add_scalar('val/loss', avg_loss, self.current_epoch + 1)
        self.writer.add_scalar('val/accuracy', accuracy, self.current_epoch + 1)
        self.writer.add_scalar('val/real_acc', real_acc, self.current_epoch + 1)
        self.writer.add_scalar('val/fake_acc', fake_acc, self.current_epoch + 1)
        
        return avg_loss, accuracy, real_acc, fake_acc
    
    def train(self):
        """Full training loop"""
        self.log("=" * 60)
        self.log("FatFormer Training Started")
        self.log("=" * 60)
        self.log(f"Total parameters: {self.model.get_num_total_params():,}")
        self.log(f"Trainable parameters: {self.model.get_num_trainable_params():,}")
        self.log(f"Device: {self.device}")
        self.log(f"Epochs: {self.epochs}")
        self.log(f"Effective batch size: {self.batch_size} (mini_batch={self.mini_batch_size}, accum={self.accum_steps})")
        self.log(f"Train batches: {len(self.train_loader)}")
        self.log(f"Val batches: {len(self.val_loader)}")
        self.log(f"TensorBoard: {self.log_dir / 'tensorboard'}")
        self.log("=" * 60)
        
        self.current_epoch = 0
        
        start_time = time.time()
        
        for epoch in range(self.epochs):
            self.current_epoch = epoch
            epoch_start = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch(epoch)
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss, val_acc, real_acc, fake_acc = self.validate(epoch)
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)
            
            # Update learning rate
            self.scheduler.step()
            current_lr = self.scheduler.get_last_lr()[0]
            self.writer.add_scalar('train/lr', current_lr, epoch + 1)
            
            epoch_time = time.time() - epoch_start
            
            # Log
            self.log(f"\nEpoch {epoch+1}/{self.epochs} (Time: {epoch_time:.1f}s)")
            self.log(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            self.log(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            self.log(f"  Real Acc: {real_acc:.2f}%, Fake Acc: {fake_acc:.2f}%")
            self.log(f"  Learning Rate: {current_lr:.2e}")
            
            # Save best model (with auto-cleanup like reference code)
            if val_acc > self.best_acc:
                # Remove previous best model
                if self.best_model_path and os.path.exists(self.best_model_path):
                    os.remove(self.best_model_path)
                
                self.best_acc = val_acc
                self.best_epoch = epoch + 1
                self.best_model_path = str(self.save_dir / f"best_acc{val_acc:.2f}_epoch{epoch+1}.pth")
                
                state = {
                    'model': self.model.model.state_dict(),
                    'acc': val_acc,
                    'epoch': epoch + 1,
                }
                torch.save(state, self.best_model_path)
                self.log(f"  Best model saved: {self.best_model_path}")
            
            # Save periodic checkpoint
            if (epoch + 1) % self.save_freq == 0:
                checkpoint_path = self.save_dir / f"epoch{epoch+1}_acc{val_acc:.2f}.pth"
                state = {
                    'model': self.model.model.state_dict(),
                    'acc': val_acc,
                    'epoch': epoch + 1,
                }
                torch.save(state, checkpoint_path)
                self.log(f"  Checkpoint saved: {checkpoint_path}")
            
            # Early stopping
            if self.early_stopping(val_acc):
                self.log(f"\nEarly stopping triggered at epoch {epoch+1}")
                break
        
        total_time = time.time() - start_time
        
        # Training summary
        self.log("\n" + "=" * 60)
        self.log("Training Completed!")
        self.log("=" * 60)
        self.log(f"Total time: {total_time/60:.1f} minutes")
        self.log(f"Best accuracy: {self.best_acc:.2f}% at epoch {self.best_epoch}")
        self.log(f"Best model saved to: {self.save_dir / 'fatformer_best.pth'}")
        
        # Close TensorBoard writer
        self.writer.close()
        
        # Save training history
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accs': self.val_accs,
            'best_acc': self.best_acc,
            'best_epoch': self.best_epoch,
        }
        torch.save(history, self.save_dir / "training_history.pth")
        
        return self.best_acc, self.best_epoch


def main():
    print("=" * 60)
    print("NFT Forgery Detection - FatFormer Training")
    print("=" * 60)
    
    # Set random seed
    seed = RANDOM_SEED
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Check pytorch_wavelets
    try:
        import pytorch_wavelets
        print("pytorch_wavelets: OK")
    except ImportError:
        print("ERROR: pytorch_wavelets not installed!")
        print("Please install with: pip install pytorch_wavelets")
        return
    
    # Training config
    print("\nTraining Configuration:")
    for k, v in TRAINING_CONFIG.items():
        print(f"  {k}: {v}")
    
    # Load data with mini_batch_size for actual forward pass
    print("\nLoading data...")
    train_loader, val_loader, test_loader = get_train_val_test_loaders(
        model_type='fatformer',  # Uses ImageNet normalization
        batch_size=TRAINING_CONFIG['mini_batch_size'],  # Mini batch for forward pass
        image_size=IMAGE_SIZE,
        augment=True
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Create model
    print("\nCreating FatFormer model...")
    model = create_fatformer(
        backbone=FATFORMER_CONFIG['backbone'].replace("CLIP:", ""),
        device=device
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=TRAINING_CONFIG['learning_rate'],
        batch_size=TRAINING_CONFIG['batch_size'],
        mini_batch_size=TRAINING_CONFIG['mini_batch_size'],
        epochs=TRAINING_CONFIG['epochs'],
        early_stop_patience=TRAINING_CONFIG['early_stop_patience'],
        save_freq=TRAINING_CONFIG['save_freq'],
    )
    
    # Train
    best_acc, best_epoch = trainer.train()
    
    print("\n" + "=" * 60)
    print(f"Training completed! Best accuracy: {best_acc:.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
