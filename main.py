import os
from utils import train_and_save, ensure_dirs

if __name__ == '__main__':
    ensure_dirs()
    # Train with defaults; change hyperparameters inside utils.train_and_save if needed
    train_and_save(num_epochs=5, batch_size=16, lr=1e-3, save_path="models/best_model.pth")