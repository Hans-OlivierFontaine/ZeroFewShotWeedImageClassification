import imgaug.augmenters as iaa
from PIL import Image
import os
import numpy as np
import matplotlib.pyplot as plt


def create_image_grid(image_folder, output_path, grid_size=(5, 6), image_size=(500, 500)):
    images = []
    image_names = []

    # Get a list of image file names in the folder
    for filename in sorted(os.listdir(image_folder)):
        if filename.endswith(".jpg") or filename.endswith(".png"):
            image_path = os.path.join(image_folder, filename)
            image = Image.open(image_path).resize(image_size)
            images.append(image)
            image_names.append(filename)

    # Create a grid of images with their names
    fig, axes = plt.subplots(grid_size[0], grid_size[1], figsize=(12, 10))

    for i, ax in enumerate(axes.flat):
        # If there are more images than grid cells, break the loop
        if i >= len(images):
            break
        ax.imshow(images[i])
        ax.axis("off")
        ax.set_title(image_names[i].replace("corrupted_Unnamed", "").replace(".jpg", ""), fontsize=8)

    # Save the image grid
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def generate_corrupted_images(image_path, save_dir):
    # Load the original image
    original_image = Image.open(image_path)
    original_image = np.array(original_image)

    # Create the save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)

    # Define the augmentation sequence with different corruptions
    augmentation_seq = iaa.Sequential([
        iaa.MotionBlur(k=15),
        iaa.Rotate(45),
        iaa.GaussianBlur(sigma=(2.0, 4.0)),
        iaa.PiecewiseAffine(scale=(0.01, 0.05)),
        iaa.Convolve(matrix=np.array([[1, -1, 1], [1, 4, 1], [1, -1, 1]])),
        iaa.Emboss(alpha=(0.0, 1.0), strength=(0.5, 1.5)),
        iaa.Sharpen(alpha=(0.0, 1.0)),
        iaa.AddToBrightness((-30, 30)),
        iaa.AddToHue((-50, 50)),
        iaa.AddToHueAndSaturation((-50, 50), per_channel=True),

        iaa.AddToSaturation((-50, 50)),
        iaa.ChangeColorTemperature((1100, 10000)),
        iaa.MultiplyAndAddToBrightness(mul=(0.5, 1.5), add=(-30, 30)),
        iaa.AllChannelsCLAHE(),
        iaa.GammaContrast((0.5, 2.0)),
        iaa.HistogramEqualization(),
        iaa.LinearContrast((0.4, 1.6)),
        iaa.LogContrast(gain=(0.6, 1.4)),
        iaa.Fliplr(0.5),
        iaa.Flipud(0.5),

        iaa.Affine(scale=2.0),
        iaa.ElasticTransformation(alpha=50.0, sigma=5.0),
        iaa.Jigsaw(nb_rows=10, nb_cols=10),
        iaa.PerspectiveTransform(scale=(0.01, 0.15)),
        iaa.ScaleX((0.5, 1.5)),
        iaa.ScaleY((0.5, 1.5)),
        iaa.ShearX((-20, 20)),
        iaa.ShearY((-20, 20)),
        iaa.TranslateX(px=(-50, 50)),
        iaa.TranslateY(px=(-50, 50))
    ])

    # Generate and save 30 corrupted versions of the original image
    for i, augmenter in enumerate(augmentation_seq):
        augmented_image = augmenter.augment_image(original_image)
        augmented_image = Image.fromarray(augmented_image)
        save_path = os.path.join(save_dir, f"corrupted_{augmenter.name}.jpg")
        augmented_image.save(save_path)

    print("Corrupted images saved successfully!")


if __name__ == "__main__":
    image_path = "C:/Users/fontaineha/OneDrive - AGR-AGR/Documents/data/WeedPhenologicalDataset2/GASCI/WIN_20230228_09_51_08_Pro.jpg"
    save_dir = "C:/Users/fontaineha/OneDrive - AGR-AGR/Documents/PresentationsMasters/corruptions"
    grid_path = "C:/Users/fontaineha/OneDrive - AGR-AGR/Documents/PresentationsMasters/CorruptionGrid.png"
    generate_corrupted_images(image_path, save_dir)
    create_image_grid(save_dir, output_path=grid_path)
