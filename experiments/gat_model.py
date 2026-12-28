import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from dataset_loader import load_deezer


# ============================================================
# SPARSE FEATURE PROJECTOR
# ============================================================

class SparseFeatureProjector(nn.Module):

    def __init__(self, input_dim, output_dim):
        super().__init__()

        self.weight = nn.Parameter(
            torch.randn(input_dim, output_dim) * 0.01
        )

    def forward(self, x):

        return torch.sparse.mm(
            x,
            self.weight
        )


# ============================================================
# GAT ENCODER
# ============================================================

class GATEncoder(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        embedding_dim=128,
        heads=4
    ):
        super().__init__()

        self.conv1 = GATConv(
            input_dim,
            hidden_dim,
            heads=heads,
            concat=False
        )

        self.conv2 = GATConv(
            hidden_dim,
            embedding_dim,
            heads=1,
            concat=False
        )

    def forward(self, x, edge_index):

        x = self.conv1(
            x,
            edge_index
        )

        x = F.elu(x)

        x = self.conv2(
            x,
            edge_index
        )

        return x


# ============================================================
# GAT FORWARD PASS TEST
# ============================================================

if __name__ == "__main__":

    print("\n========================================")
    print("        GAT FORWARD PASS TEST")
    print("========================================")

    # --------------------------------------------------------
    # 1. LOAD DEEZER
    # --------------------------------------------------------

    data = load_deezer()

    print("\nDataset loaded successfully! ✅")

    # --------------------------------------------------------
    # 2. DATASET INFORMATION
    # --------------------------------------------------------

    input_dim = data.x.size(1)

    print(
        f"\nInput feature dimension : "
        f"{input_dim}"
    )

    print(
        f"Number of nodes        : "
        f"{data.num_nodes}"
    )

    print(
        f"Number of edges        : "
        f"{data.edge_index.size(1)}"
    )

    # --------------------------------------------------------
    # 3. FEATURE PROJECTION
    # --------------------------------------------------------

    projected_dim = 128

    projector = SparseFeatureProjector(
        input_dim,
        projected_dim
    )

    print("\nProjecting features:")
    print(
        f"{input_dim} → {projected_dim}"
    )

    projected_x = projector(data.x)

    print(
        f"Projected feature shape : "
        f"{tuple(projected_x.shape)}"
    )

    # --------------------------------------------------------
    # 4. CREATE GAT
    # --------------------------------------------------------

    gat = GATEncoder(
        input_dim=projected_dim,
        hidden_dim=128,
        embedding_dim=128,
        heads=4
    )

    print("\nGAT encoder created! ✅")

    # --------------------------------------------------------
    # 5. FORWARD PASS
    # --------------------------------------------------------

    print("\nRunning GAT forward pass...")

    embeddings = gat(
        projected_x,
        data.edge_index
    )

    # --------------------------------------------------------
    # 6. OUTPUT
    # --------------------------------------------------------

    print("\n----------- GAT OUTPUT -----------")

    print(
        f"Node embedding shape : "
        f"{tuple(embeddings.shape)}"
    )

    print(
        f"Embedding dimension  : "
        f"{embeddings.size(1)}"
    )

    print("----------------------------------")

    print(
        "\nGAT forward pass "
        "completed successfully! ✅"
    )