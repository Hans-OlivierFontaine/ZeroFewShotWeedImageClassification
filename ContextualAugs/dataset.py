import os
import torch
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict
import random

class FewShotWeedDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

def _load_data_by_class(root_dir):
    data_by_class = defaultdict(list)
    
    # Traverse the dataset folder and load images grouped by class
    for class_name in os.listdir(root_dir):
        class_folder = os.path.join(root_dir, class_name)
        if os.path.isdir(class_folder):
            for image_file in os.listdir(class_folder):
                data_by_class[class_name].append(os.path.join(class_folder, image_file))
    
    return data_by_class

def get_dataloaders(root_dir, batch_size, num_train_images_per_class, num_way):
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])

    # Load data by class
    data_by_class = _load_data_by_class(root_dir)

    train_image_paths = []
    train_labels = []
    eval_image_paths = []
    eval_labels = []

    # Select a specific number of images per class for training
    for class_name, image_paths in data_by_class.items():
        random.shuffle(image_paths)  # Shuffle to ensure randomness

        # Select the first 'num_train_images_per_class' for training
        train_images = image_paths[:num_train_images_per_class]
        eval_images = image_paths[num_train_images_per_class:]  # Rest for evaluation

        train_image_paths.extend(train_images)
        train_labels.extend([class_name] * len(train_images))
        
        eval_image_paths.extend(eval_images)
        eval_labels.extend([class_name] * len(eval_images))

    # Create Dataset objects for training and evaluation
    train_dataset = FewShotWeedDataset(train_image_paths, train_labels, transform=transform)
    eval_dataset = FewShotWeedDataset(eval_image_paths, eval_labels, transform=transform)

    # Create DataLoader objects
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    eval_loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, eval_loader
