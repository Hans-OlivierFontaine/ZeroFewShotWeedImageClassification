import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def create_confusion_matrix_plot(matrix: np.ndarray, labels: list,
                                 output_path: Path = Path("./outputs/confusion_matrix.png"),
                                 title: str = "Confusion Matrix"):
    assert len(matrix.shape) == 2, f"Input is not a 2D array, has {len(matrix.shape)} dimensions"
    assert matrix.shape[0] == matrix.shape[1], f"Array is not square, dims=({matrix.shape[0]}, {matrix.shape[1]})"
    assert matrix.shape[0] == labels.__len__(), "Array and labels are not the same dim"

    row_sums = np.sum(matrix, axis=1)
    matrix = matrix / row_sums[:, np.newaxis]

    fig, ax = plt.subplots()
    im = ax.imshow(matrix, cmap='Blues')

    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax)

    # Set tick labels
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    # Rotate the tick labels and set alignment
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Loop over data dimensions and create text annotations
    for i in range(len(labels)):
        for j in range(len(labels)):
            text = ax.text(j, i, round(matrix[i, j], 3), ha="center", va="center", color="w")

    # Set plot title and labels
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    # Save the plot as PNG file
    plt.savefig(output_path.__str__())
    plt.close()


if __name__ == "__main__":
    labels = ["AMARE", "AMATU", "CHEAL", "ECHCG", "SETFA"]
    matrix = np.array([[20, 4, 2, 1, 0],
                       [4, 8, 1, 1, 0],
                       [7, 4, 34, 2, 3],
                       [2, 1, 4, 19, 18],
                       [2, 1, 4, 22, 23]])

    # Call the function to create the confusion matrix plot
    create_confusion_matrix_plot(matrix, labels, Path("./outputs/confusion_matrix_siam.png"), "Confusion matrix for Siamese ViT")
