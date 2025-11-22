import os
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report
from model import CNNRNNClassifier

# Config defaults
DATASET_NAME = "prithivMLmods/AI-vs-Deepfake-vs-Real"
IMAGE_SIZE = 128

def ensure_dirs():
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

class HFDatasetWrapper(Dataset):
    def __init__(self, hf_dataset, transform=None):
        self.ds = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        img = item["image"]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img = img.convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = int(item["label"])
        return img, label

def get_dataloaders(batch_size=16):
    print("Loading dataset:", DATASET_NAME)
    hf = load_dataset(DATASET_NAME)
    # dataset has only 'train' split
    ds = hf["train"]
    # transforms
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])
    # wrap
    full = HFDatasetWrapper(ds, transform=transform)
    # 80/20 split
    n = len(full)
    val_n = int(0.2 * n)
    train_n = n - val_n
    train_ds, val_ds = random_split(full, [train_n, val_n])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader

def train_and_save(num_epochs=5, batch_size=16, lr=1e-3, save_path="models/best_model.pth", device=None, progress_callback=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensure_dirs()
    train_loader, val_loader = get_dataloaders(batch_size=batch_size)
    # infer number of classes from dataset labels
    # we know 3 classes but ensure dynamically
    num_classes = 3
    model = CNNRNNClassifier(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0
    for epoch in range(num_epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} - Train", leave=False)
        train_losses = []
        train_preds = []
        train_targets = []
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
            preds = outputs.argmax(dim=1).cpu().numpy()
            train_preds.extend(preds.tolist())
            train_targets.extend(labels.cpu().numpy().tolist())
            pbar.set_postfix(loss=loss.item())

        train_acc = accuracy_score(train_targets, train_preds)
        # validation
        model.eval()
        val_losses = []
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} - Val", leave=False):
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_losses.append(loss.item())
                val_preds.extend(outputs.argmax(dim=1).cpu().numpy().tolist())
                val_targets.extend(labels.cpu().numpy().tolist())
        val_acc = accuracy_score(val_targets, val_preds)
        if progress_callback:
            progress_callback(epoch+1, num_epochs, train_acc, val_acc, sum(train_losses)/max(1,len(train_losses)), sum(val_losses)/max(1,len(val_losses)))
        print(f"Epoch {epoch+1}/{num_epochs}  Train Acc: {train_acc:.4f}  Val Acc: {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"Saved best model to {save_path}")
    # final report
    print("Training complete. Best val acc:", best_val_acc)
    return save_path

def load_model(path="models/best_model.pth", device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNRNNClassifier(num_classes=3).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model

def predict_image(model, image_path, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])
    img = Image.open(image_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(x)
        probs = torch.nn.functional.softmax(out, dim=1)[0].cpu().numpy().tolist()
        pred = int(torch.argmax(out, dim=1).cpu().item())
    return pred, probs
