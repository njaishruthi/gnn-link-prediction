import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from dataset_loader import load_deezer


# ============================================================
# SPARSE FEATURE PROJECTOR
# ============================================================

class SparseFeatureProjector(nn.Module):
    """
    Projects high-dimensional sparse node features
    into a smaller dense feature space.
    """

    def __init__(self, input_dim, output_dim):
        super().__init__()

        self.weight = nn.Parameter(
            torch.randn(input_dim, output_dim) * 0.01
        )

    def forward(self, x):
        return torch.sparse.mm(x, self.weight)


# ============================================================
# GCN ENCODER
# ============================================================

class GCNEncoder(nn.Module):
    """
    Two-layer Graph Convolutional Network.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        embedding_dim=128
    ):
        super().__init__()

        self.conv1 = GCNConv(
            input_dim,
            hidden_dim
        )

        self.conv2 = GCNConv(
            hidden_dim,
            embedding_dim
        )

    def forward(self, x, edge_index):

        x = self.conv1(
            x,
            edge_index
        )

        x = F.relu(x)

        x = self.conv2(
            x,
            edge_index
        )

        return x


# ============================================================
# TEST GCN FORWARD PASS
# ============================================================

if __name__ == "__main__":

    print("\n========================================")
    print("       GCN FORWARD PASS TEST")
    print("========================================")

    # --------------------------------------------------------
    # 1. LOAD DEEZER
    # --------------------------------------------------------

    data = load_deezer()

    print("\nDataset loaded successfully! ✅")

    # --------------------------------------------------------
    # 2. GET FEATURE DIMENSION
    # --------------------------------------------------------

    input_dim = data.x.size(1)

    print(f"\nInput feature dimension : {input_dim}")
    print(f"Number of nodes        : {data.num_nodes}")
    print(f"Number of edges        : {data.edge_index.size(1)}")

    # --------------------------------------------------------
    # 3. CREATE FEATURE PROJECTOR
    # --------------------------------------------------------

    projected_dim = 128

    projector = SparseFeatureProjector(
        input_dim,
        projected_dim
    )

    print(f"\nProjecting features:")
    print(f"{input_dim} → {projected_dim}")

    # --------------------------------------------------------
    # 4. PROJECT SPARSE FEATURES
    # --------------------------------------------------------

    projected_x = projector(data.x)

    print(
        f"Projected feature shape : "
        f"{tuple(projected_x.shape)}"
    )

    # --------------------------------------------------------
    # 5. CREATE GCN
    # --------------------------------------------------------

    gcn = GCNEncoder(
        input_dim=projected_dim,
        hidden_dim=128,
        embedding_dim=128
    )

    print("\nGCN encoder created! ✅")

    # --------------------------------------------------------
    # 6. GCN FORWARD PASS
    # --------------------------------------------------------

    print("\nRunning GCN forward pass...")

    embeddings = gcn(
        projected_x,
        data.edge_index
    )

    # --------------------------------------------------------
    # 7. RESULTS
    # --------------------------------------------------------

    print("\n----------- GCN OUTPUT -----------")

    print(
        f"Node embedding shape : "
        f"{tuple(embeddings.shape)}"
    )

    print(
        f"Embedding dimension  : "
        f"{embeddings.size(1)}"
    )

    print("----------------------------------")

    print("\nGCN forward pass completed successfully! ✅")