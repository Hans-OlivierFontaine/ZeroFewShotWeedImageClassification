import torch
from dataset import get_dataloaders
from model import PrototypicalNetwork, prototypical_loss
from augmentations import get_augmentations
from utils import compute_metrics, log_metrics

def main():
    # Experiment settings
    root_dir = './data/weed_images/'
    batch_size = 16
    num_way = 5
    num_train_images_per_class = 20  # Use 20 images per class for training
    epochs = 10

    # Load the dataset (returns both train and eval dataloaders)
    train_loader, eval_loader = get_dataloaders(root_dir, batch_size, num_train_images_per_class, num_way)

    # Define the model
    model = PrototypicalNetwork()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Get the list of augmentations
    augmentations = get_augmentations()

    # Training loop for each augmentation
    for i, (name, augmentation) in enumerate(augmentations.items()):
        print(f"Training with augmentation {i+1}/{len(augmentations)}...")

        # Training the model
        for epoch in range(epochs):
            model.train()
            for images, labels in train_loader:
                optimizer.zero_grad()

                # Apply the current augmentation
                if name in ["cutmix", "mixup"]:
                    images, labels = augmentation(images, labels)
                else:
                    images = torch.stack([augmentation(img) for img in images])

                # Forward pass
                embeddings = model(images)

                # Compute prototypes and loss
                loss = prototypical_loss(embeddings, embeddings, labels, num_way)

                # Backward and optimize
                loss.backward()
                optimizer.step()

        print(f"Training with augmentation {i+1} completed.")

        # Evaluation Phase
        all_preds = []
        all_labels = []
        model.eval()
        with torch.no_grad():
            for images, labels in eval_loader:
                # Apply the same augmentation to the evaluation set (if necessary)
                if name in ["cutmix", "mixup"]:
                    images, labels = augmentation(images, labels)
                else:
                    images = torch.stack([augmentation(img) for img in images])
                
                embeddings = model(images)
                
                # Get predictions
                all_preds.append(embeddings)
                all_labels.append(labels)

        # Concatenate all the predictions and labels
        all_preds = torch.cat(all_preds, dim=0)
        all_labels = torch.cat(all_labels, dim=0)

        # Compute metrics for the current augmentation
        acc, f1, mAP = compute_metrics(all_preds, all_labels)

        # Log metrics
        log_metrics(f"Augmentation {i+1}", acc, f1, mAP)

if __name__ == "__main__":
    main()
