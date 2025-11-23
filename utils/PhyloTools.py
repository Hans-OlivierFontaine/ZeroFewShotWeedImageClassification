from Bio import Phylo
import numpy as np
from pathlib import Path


def taxonomic_distance(tree, node1, node2) -> int:
    for clade in tree.find_clades(order="preorder"):
        if clade.branch_length is not None:
            clade.branch_length = 1
    mrca = tree.common_ancestor(node1, node2)
    dist1 = tree.distance(mrca, node1)
    dist2 = tree.distance(mrca, node2)
    return dist1 + dist2


def get_tree_leaves(tree) -> list:
    leaves = []
    for clade in tree.find_clades(order="preorder"):
        if clade.is_terminal():
            leaves.append(clade.name)
    leaves.sort()
    return leaves


def create_matrix(tree) -> (np.ndarray, dict[str, dict[str, int]]):
    leaves = get_tree_leaves(tree)
    matrix = {key: {} for key in leaves}
    matrix_array = np.array([[0 for _ in leaves] for _ in leaves])
    for i, leave_a in enumerate(leaves):
        for j, leave_b in enumerate(leaves):
            dist = taxonomic_distance(tree, leave_a, leave_b)
            matrix[leave_a][leave_b] = dist
            matrix_array[i][j] = dist
    return matrix, matrix_array


def infer_matrix(cls2idx: dict, tree) -> np.ndarray:
    leaves = get_tree_leaves(tree)
    matrix, _ = create_matrix(tree)
    matrix_array = np.array([[0 for _ in leaves] for _ in leaves])
    for cls1, dists in matrix.items():
        for cls2, val in dists.items():
            matrix_array[cls2idx[cls1]][cls2idx[cls2]] = val
    return matrix_array


def get_matrix(cls2idx: dict, path_to_tree: Path, matrix_type: str = "nexus"):
    tree = Phylo.read(path_to_tree.absolute().__str__(), matrix_type)
    matrix = infer_matrix(cls2idx, tree)
    return matrix


if __name__ == "__main__":
    my_tree = Phylo.read("C:/Users/fontaineha/Downloads/OPPDNexusFull.txt", "nexus")
    # leaf1 = tree.find_any("Setaria_faberi")
    # leaf2 = tree.find_any("Amaranthus_retroflexus")
    # distance = taxonomic_distance(tree, leaf1, leaf2)
    # print(f"Taxonomic Distance: {distance}")
    print(create_matrix(my_tree)[0])
    print(create_matrix(my_tree)[1])
