import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_curve, average_precision_score

def compute_metrics(predictions, labels):
    """Computes accuracy, F1-score, and mAP for the given predictions and labels."""
    # Convert tensors to numpy arrays
    predictions = predictions.argmax(dim=1).cpu().numpy()
    labels = labels.cpu().numpy()

    # Accuracy
    acc = accuracy_score(labels, predictions)

    # F1-score (macro to average over all classes)
    f1 = f1_score(labels, predictions, average='macro')

    # mAP (use precision-recall curve)
    precision, recall, _ = precision_recall_curve(labels, predictions, pos_label=1)
    mAP = average_precision_score(labels, predictions)

    return acc, f1, mAP, precision, recall

def log_metrics(augmentation_name, acc, f1, mAP):
    print(f"Results for {augmentation_name}:")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"mAP: {mAP:.4f}")


def accuracy(predictions, labels):
    pred_labels = predictions.argmax(dim=1)
    return (pred_labels == labels).float().mean()

def visualize_embeddings(embeddings, labels):
    # Use a library like matplotlib to visualize embeddings
    pass
