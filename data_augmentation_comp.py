import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import ImageFolder
from PIL import Image
import random

# Assume HueFocus is defined elsewhere
from huefocus import FocusOnHue
from pixmix import PixMix

PATH_TO_TRAIN_DATASET = "./images/train/"
PATH_TO_TEST_DATASET = "./images/train/"

class TripletDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.dataset = ImageFolder(root_dir)
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        
        # Get positive sample (same class)
        positive_idx = random.choice([i for i in range(len(self.dataset)) if self.dataset.targets[i] == label and i != idx])
        positive_img, _ = self.dataset[positive_idx]
        
        # Get negative sample (different class)
        negative_idx = random.choice([i for i in range(len(self.dataset)) if self.dataset.targets[i] != label])
        negative_img, _ = self.dataset[negative_idx]
        
        if self.transform:
            img = self.transform(img)
            positive_img = self.transform(positive_img)
            negative_img = self.transform(negative_img)
        
        return img, positive_img, negative_img, label

import torch.nn.functional as F
from torchvision.models import vit_b_16, ViT_B_16_Weights

class TripletLoss(nn.Module):
    def __init__(self, margin=1.0):
        super(TripletLoss, self).__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        distance_positive = (anchor - positive).pow(2).sum(1)
        distance_negative = (anchor - negative).pow(2).sum(1)
        losses = F.relu(distance_positive - distance_negative + self.margin)
        return losses.mean()

class ViTForTriplet(nn.Module):
    def __init__(self, embedding_dim=128):
        super(ViTForTriplet, self).__init__()
        self.vit = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
        
        # Replace the classification head with an embedding layer
        self.vit.heads = nn.Linear(self.vit.hidden_dim, embedding_dim)
        
        # Normalize the output
        self.l2_norm = lambda x: F.normalize(x, p=2, dim=1)

    def forward(self, x):
        x = self.vit(x)
        return self.l2_norm(x)

# Create the model and loss function
model = ViTForTriplet()
criterion = TripletLoss()

# Define transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Create two datasets: one with HueFocus and one without
transform_with_huefocus = transforms.Compose([
    FocusOnHue(target_height=224, target_width=224, p=0.8),  # Your custom augmentation
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

dataset_original = TripletDataset(root_dir=PATH_TO_TRAIN_DATASET, transform=transform)
dataset_huefocus = TripletDataset(root_dir=PATH_TO_TRAIN_DATASET, transform=transform_with_huefocus)

# Create dataloaders
dataloader_original = DataLoader(dataset_original, batch_size=8, shuffle=True)
dataloader_huefocus = DataLoader(dataset_huefocus, batch_size=8, shuffle=True)

import torch.optim as optim
from tqdm import tqdm
import numpy as np
from sklearn.metrics import roc_auc_score

def train(model, dataloader, criterion, optimizer, device, num_epochs=10):
    model.to(device)
    model.train()
    
    for epoch in range(num_epochs):
        running_loss = 0.0
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            anchor, positive, negative, _ = [img.to(device) for img in batch]
            
            optimizer.zero_grad()
            
            anchor_embed = model(anchor)
            positive_embed = model(positive)
            negative_embed = model(negative)
            
            loss = criterion(anchor_embed, positive_embed, negative_embed)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        epoch_loss = running_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}")

def evaluate(model, dataloader, device):
    model.to(device)
    model.eval()
    
    all_labels = []
    all_distances = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            anchor, positive, negative, labels = [img.to(device) for img in batch]
            
            anchor_embed = model(anchor)
            positive_embed = model(positive)
            negative_embed = model(negative)
            
            positive_distances = F.pairwise_distance(anchor_embed, positive_embed)
            negative_distances = F.pairwise_distance(anchor_embed, negative_embed)
            
            all_labels.extend([1] * len(positive_distances) + [0] * len(negative_distances))
            all_distances.extend(positive_distances.cpu().numpy().tolist() + negative_distances.cpu().numpy().tolist())
    
    # Compute AUC-ROC
    auc_roc = roc_auc_score(all_labels, [-d for d in all_distances])  # Negative distances because smaller distances are better
    return auc_roc

# Set up device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Training for original dataset
# model_original = ViTForTriplet()
# optimizer_original = optim.Adam(model_original.parameters(), lr=0.0001)
# train(model_original, dataloader_original, criterion, optimizer_original, device)

# Training for HueFocus dataset
model_huefocus = ViTForTriplet()
optimizer_huefocus = optim.Adam(model_huefocus.parameters(), lr=0.0001)
train(model_huefocus, dataloader_huefocus, criterion, optimizer_huefocus, device)

# Evaluation
dataset_original = TripletDataset(root_dir=PATH_TO_TEST_DATASET, transform=transform)
dataset_huefocus = TripletDataset(root_dir=PATH_TO_TEST_DATASET, transform=transform_with_huefocus)
dataloader_original = DataLoader(dataset_original, batch_size=8, shuffle=True)
dataloader_huefocus = DataLoader(dataset_huefocus, batch_size=8, shuffle=True)
# auc_roc_original = evaluate(model_original, dataloader_original, device)
auc_roc_huefocus = evaluate(model_huefocus, dataloader_huefocus, device)

# print(f"AUC-ROC (Original): {auc_roc_original:.4f}")
print(f"AUC-ROC (HueFocus): {auc_roc_huefocus:.4f}")
# print(f"Performance increase: {(auc_roc_huefocus - auc_roc_original) / auc_roc_original * 100:.2f}%")