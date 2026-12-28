import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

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
# GRAPHSAGE ENCODER
# ============================================================

class GraphSAGEEncoder(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        embedding_dim=128
    ):
        super().__init__()

        self.conv1 = SAGEConv(
            input_dim,
            hidden_dim
        )

        self.conv2 = SAGEConv(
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
# FORWARD PASS TEST
# ============================================================

if __name__ == "__main__":

    print("\n========================================")
    print("    GRAPHSAGE FORWARD PASS TEST")
    print("========================================")

    # --------------------------------------------------------
    # 1. LOAD DEEZER
    # --------------------------------------------------------

    data = load_deezer()

    print("\nDataset loaded successfully! ✅")

    # --------------------------------------------------------
    # 2. FEATURE DIMENSION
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
    # 3. FEATURE PROJECTOR
    # --------------------------------------------------------

    projected_dim = 128

    projector = SparseFeatureProjector(
        input_dim,
        projected_dim
    )

    print(
        f"\nProjecting features:"
    )

    print(
        f"{input_dim} → {projected_dim}"
    )

    projected_x = projector(data.x)

    print(
        f"Projected feature shape : "
        f"{tuple(projected_x.shape)}"
    )

    # --------------------------------------------------------
    # 4. GRAPHSAGE
    # --------------------------------------------------------

    graphsage = GraphSAGEEncoder(
        input_dim=projected_dim,
        hidden_dim=128,
        embedding_dim=128
    )

    print("\nGraphSAGE encoder created! ✅")

    # --------------------------------------------------------
    # 5. FORWARD PASS
    # --------------------------------------------------------

    print("\nRunning GraphSAGE forward pass...")

    embeddings = graphsage(
        projected_x,
        data.edge_index
    )

    # --------------------------------------------------------
    # 6. RESULTS
    # --------------------------------------------------------

    print("\n----------- GRAPHSAGE OUTPUT -----------")

    print(
        f"Node embedding shape : "
        f"{tuple(embeddings.shape)}"
    )

    print(
        f"Embedding dimension  : "
        f"{embeddings.size(1)}"
    )

    print("----------------------------------------")

    print(
        "\nGraphSAGE forward pass "
        "completed successfully! ✅"
    )