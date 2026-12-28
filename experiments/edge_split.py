import torch
from torch_geometric.utils import train_test_split_edges
from dataset_loader import load_deezer


# ============================================================
# EDGE SPLITTING
# ============================================================

def create_edge_split(data):
    """
    Split graph edges into:
    - Training edges
    - Validation edges
    - Test edges

    Negative edges are also generated for validation and testing.
    """

    print("\n========================================")
    print("        CREATING EDGE SPLIT")
    print("========================================")

    # Make a copy so the original dataset remains untouched
    data = data.clone()

    # Split edges
    data = train_test_split_edges(
        data,
        val_ratio=0.10,
        test_ratio=0.10
    )

    print("\nEdge split completed successfully! ✅")

    print("\n----------- EDGE SUMMARY -----------")

    print(f"Training edges   : {data.train_pos_edge_index.size(1)}")
    print(f"Validation edges : {data.val_pos_edge_index.size(1)}")
    print(f"Test edges       : {data.test_pos_edge_index.size(1)}")

    print(f"Validation negative edges : "
          f"{data.val_neg_edge_index.size(1)}")

    print(f"Test negative edges       : "
          f"{data.test_neg_edge_index.size(1)}")

    print("-----------------------------------")

    return data


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    data = load_deezer()

    split_data = create_edge_split(data)

    print("\nDataset is ready for link prediction! 🚀")