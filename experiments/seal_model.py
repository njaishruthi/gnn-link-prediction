import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GCNConv


# ============================================================
# SEAL-STYLE SUBGRAPH MODEL
# ============================================================

class SEALModel(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim=64,
        output_dim=1
    ):

        super().__init__()

        # ----------------------------------------------------
        # GNN layers
        # ----------------------------------------------------

        self.conv1 = GCNConv(
            input_dim,
            hidden_dim
        )

        self.conv2 = GCNConv(
            hidden_dim,
            hidden_dim
        )

        # ----------------------------------------------------
        # Link prediction classifier
        # ----------------------------------------------------

        self.classifier = nn.Sequential(

            nn.Linear(
                hidden_dim * 2,
                hidden_dim
            ),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(
                hidden_dim,
                output_dim
            )
        )

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(
        self,
        x,
        edge_index,
        edge_pairs
    ):

        # ----------------------------------------------------
        # Generate node embeddings
        # ----------------------------------------------------

        x = self.conv1(
            x,
            edge_index
        )

        x = F.relu(x)

        x = self.conv2(
            x,
            edge_index
        )

        # ----------------------------------------------------
        # Extract embeddings for link endpoints
        # ----------------------------------------------------

        src = x[
            edge_pairs[0]
        ]

        dst = x[
            edge_pairs[1]
        ]

        # ----------------------------------------------------
        # Combine endpoint representations
        # ----------------------------------------------------

        pair_embedding = torch.cat(
            [src, dst],
            dim=1
        )

        # ----------------------------------------------------
        # Predict link
        # ----------------------------------------------------

        return self.classifier(
            pair_embedding
        )


# ============================================================
# MODEL CHECK
# ============================================================

if __name__ == "__main__":

    print("\n========================================")
    print("          SEAL MODEL CHECK")
    print("========================================")

    # --------------------------------------------------------
    # Test dimensions
    # --------------------------------------------------------

    input_dim = 128
    hidden_dim = 64

    print(
        f"\nInput dimension  : {input_dim}"
    )

    print(
        f"Hidden dimension : {hidden_dim}"
    )

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = SEALModel(
        input_dim=input_dim,
        hidden_dim=hidden_dim
    )

    print(
        "\nSEAL-style GNN model created! ✅"
    )

    # --------------------------------------------------------
    # Architecture
    # --------------------------------------------------------

    print("\nSEAL architecture:")

    print(
        "Node features"
        " → GCN"
        " → GCN"
        " → Node embeddings"
    )

    print(
        "Source + Target embeddings"
        " → MLP"
        " → Link prediction"
    )

    print(
        "\nSEAL model check completed successfully! ✅"
    )