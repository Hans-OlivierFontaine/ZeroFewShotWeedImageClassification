import torch
from abc import ABC, abstractmethod
from pathlib import Path, PosixPath


CUDA = torch.cuda.is_available()


def get_interpolation(interpolation: str):
    if interpolation == "average":
        return torch.mean
    elif interpolation == "closest":
        return torch.min
    else:
        raise NotImplementedError(f"{interpolation} interpolation not implemented")


def get_metric(metric: str, loaded_data: dict, comparator: str = "average", taxon=None):
    if taxon is None:
        taxon = {}
    if metric == "Euclidian":
        return Euclidian(loaded_data, get_interpolation(comparator))
    elif metric == "EffectiveEuclidian":
        return EffectiveEuclidian(loaded_data, get_interpolation(comparator), taxon=taxon)
    elif metric == "Cosine":
        return Cosine(loaded_data, get_interpolation(comparator))
    else:
        raise NotImplementedError(f"{metric} metric not implemented")


class Similarity(ABC):
    """
    Abstract base class for finding the closest class in the feature space based on the output tensor from a neural network.
    """
    def __init__(self, class_dict, interpolation):
        """
        Initialize the ClosestClassFinder with a dictionary of classes and their corresponding feature tensors.

        Args:
            class_dict (dict): Dictionary of classes as keys and lists of feature tensors as values.
        """
        self._class_dict = class_dict
        self.correct = 0
        self.count = 0
        self.y_true = []
        self.y_pred = []
        self.interpolation = interpolation

    @abstractmethod
    def predict(self, output_tensor, true_cls):
        """
        Abstract method to find the closest class in the feature space based on the output tensor from the neural network.

        Args:
            output_tensor (torch.Tensor): Output tensor from the neural network of shape (batch_size, feature_dim).
            true_cls (str): name of the real class

        Returns:
            str: Class key of the closest class in the feature space.
        """
        pass

    def _comp(self, prediction, true_cls):
        self.count += 1
        if prediction == true_cls:
            self.correct += 1
        prediction = self._get_cls(prediction)
        self.y_true.append(true_cls)
        self.y_pred.append(prediction)

    def _get_cls(self, true_cls):
        if isinstance(true_cls, torch.Tensor):
            true_cls = true_cls.item()
            classes = list(self._class_dict.keys())
            classes.sort()
            true_cls = classes[true_cls]
        elif isinstance(true_cls, str) or isinstance(true_cls, PosixPath):
            if isinstance(true_cls, PosixPath):
                true_cls = true_cls.name
            elif isinstance(true_cls, str) and ("\'" in true_cls or "(" in true_cls or ")" in true_cls or "," in true_cls):
                true_cls = true_cls[0].replace("\'", "").replace("(", "").replace(")", "").replace(",", "")
        elif isinstance(true_cls, int):
            classes = list(self._class_dict.keys())
            classes.sort()
            true_cls = classes[true_cls]
        elif isinstance(true_cls, tuple):
            true_cls = true_cls[0]
        else:
            raise NotImplementedError(f"{type(true_cls)} not implemented with value: {true_cls}")
        return true_cls


class Euclidian(Similarity):
    """
    Class to find the closest class in the feature space based on the average distance.
    """
    def predict(self, output_tensor, true_cls):
        """
        Find the class in the feature space with the smallest average distance based on the output tensor from the neural network.

        Args:
            output_tensor (torch.Tensor): Output tensor from the neural network of shape (batch_size, feature_dim).
            true_cls (str): name of the real class

        Returns:
            str: Class key of the class with the smallest average distance in the feature space.
        """
        closest_class = None
        closest_avg_distance = float('inf')
        true_cls = self._get_cls(true_cls)

        for class_key, feature_tensors in self._class_dict.items():
            # Convert the list of feature tensors to a torch.Tensor of shape (num_features, feature_dim)
            feature_tensors = torch.stack(feature_tensors, dim=0)

            # Compute the distances between the output tensor and all feature tensors
            distances = torch.norm(output_tensor - feature_tensors, dim=1)

            # Compute the average distance for all feature tensors in the class
            cls_dist = self.interpolation(distances)

            # Update the closest class and average distance if a class with smaller average distance is found
            if cls_dist < closest_avg_distance:
                closest_class = class_key
                closest_avg_distance = cls_dist
        if closest_avg_distance != float("inf"):
            self._comp(closest_class, true_cls)


class EffectiveEuclidian(Similarity):
    """
    Class to find the closest class in the feature space based on the average distance.
    """
    def __init__(self, class_dict, interpolation, taxon):
        super().__init__(class_dict, interpolation)
        self.effective_corrects = 0
        self.taxon = taxon

    def _effective_comp(self, prediction, true_cls):
        self.count += 1
        if prediction == true_cls:
            self.correct += 1
        if self.taxon[prediction] == self.taxon[true_cls]:
            self.effective_corrects += 1
        prediction = self._get_cls(prediction)
        self.y_true.append(true_cls)
        self.y_pred.append(prediction)

    def predict(self, output_tensor, true_cls):
        """
        Find the class in the feature space with the smallest average distance based on the output tensor from the neural network.

        Args:
            output_tensor (torch.Tensor): Output tensor from the neural network of shape (batch_size, feature_dim).
            true_cls (str): name of the real class

        Returns:
            str: Class key of the class with the smallest average distance in the feature space.
        """
        closest_class = None
        closest_avg_distance = float('inf')
        true_cls = self._get_cls(true_cls)

        for class_key, feature_tensors in self._class_dict.items():
            # Convert the list of feature tensors to a torch.Tensor of shape (num_features, feature_dim)
            feature_tensors = torch.stack(feature_tensors, dim=0)

            # Compute the distances between the output tensor and all feature tensors
            distances = torch.norm(output_tensor - feature_tensors, dim=1)

            # Compute the average distance for all feature tensors in the class
            cls_dist = self.interpolation(distances)

            # Update the closest class and average distance if a class with smaller average distance is found
            if cls_dist < closest_avg_distance:
                closest_class = class_key
                closest_avg_distance = cls_dist
        if closest_avg_distance != float("inf"):
            self._effective_comp(closest_class, true_cls)


class Cosine(Similarity):
    """
    Class to find the closest class in the feature space based on the best cosine similarity.
    """
    def predict(self, output_tensor, true_cls):
        """
        Find the class in the feature space with the best cosine similarity based on the output tensor from the neural network.

        Args:
            output_tensor (torch.Tensor): Output tensor from the neural network of shape (batch_size, feature_dim).
            true_cls (str): name of the real class

        Returns:
            str: Class key of the class with the best cosine similarity in the feature space.
        """
        closest_class = None
        best_cosine_similarity = float('-inf')
        true_cls = self._get_cls(true_cls)

        for class_key, feature_tensors in self._class_dict.items():
            # Convert the list of feature tensors to a torch.Tensor of shape (num_features, feature_dim)
            feature_tensors = torch.stack(feature_tensors, dim=0)

            # Compute the cosine similarity between the output tensor and all feature tensors
            cosine_similarities = torch.cosine_similarity(output_tensor.unsqueeze(0), feature_tensors, dim=1)

            # Compute the best cosine similarity for all feature tensors in the class
            max_cosine_similarity = self.interpolation(cosine_similarities)

            # Update the closest class and best cosine similarity if a class with higher cosine similarity is found
            if max_cosine_similarity > best_cosine_similarity:
                closest_class = class_key
                best_cosine_similarity = max_cosine_similarity
        if best_cosine_similarity != float("-inf"):
            self._comp(closest_class, true_cls)
