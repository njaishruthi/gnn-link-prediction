import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GCNConv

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
# VGAE ENCODER
# ============================================================

class VGAEEncoder(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        latent_dim=128
    ):
        super().__init__()

        self.conv = GCNConv(
            input_dim,
            hidden_dim
        )

        self.conv_mu = GCNConv(
            hidden_dim,
            latent_dim
        )

        self.conv_logstd = GCNConv(
            hidden_dim,
            latent_dim
        )

    def forward(
        self,
        x,
        edge_index
    ):

        x = self.conv(
            x,
            edge_index
        )

        x = F.relu(x)

        mu = self.conv_mu(
            x,
            edge_index
        )

        logstd = self.conv_logstd(
            x,
            edge_index
        )

        return mu, logstd


# ============================================================
# VGAE FORWARD PASS TEST
# ============================================================

if __name__ == "__main__":

    print("\n========================================")
    print("        VGAE FORWARD PASS TEST")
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
    # 4. CREATE VGAE ENCODER
    # --------------------------------------------------------

    encoder = VGAEEncoder(
        input_dim=projected_dim,
        hidden_dim=128,
        latent_dim=128
    )

    print("\nVGAE encoder created! ✅")

    # --------------------------------------------------------
    # 5. FORWARD PASS
    # --------------------------------------------------------

    print("\nRunning VGAE forward pass...")

    mu, logstd = encoder(
        projected_x,
        data.edge_index
    )

    # --------------------------------------------------------
    # 6. OUTPUT
    # --------------------------------------------------------

    print("\n----------- VGAE OUTPUT -----------")

    print(
        f"Mean (μ) shape       : "
        f"{tuple(mu.shape)}"
    )

    print(
        f"LogStd shape         : "
        f"{tuple(logstd.shape)}"
    )

    print(
        f"Latent dimension     : "
        f"{mu.size(1)}"
    )

    print("-----------------------------------")

    print(
        "\nVGAE forward pass "
        "completed successfully! ✅"
    )