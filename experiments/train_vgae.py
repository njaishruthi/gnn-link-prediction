import torch
import torch.nn.functional as F

from torch_geometric.utils import (
    train_test_split_edges,
    negative_sampling
)

from dataset_loader import load_deezer

from vgae_model import (
    SparseFeatureProjector,
    VGAEEncoder
)


# ============================================================
# LINK DECODER
# ============================================================

def decode(z, edge_index):

    source = z[edge_index[0]]
    target = z[edge_index[1]]

    return (source * target).sum(dim=1)


# ============================================================
# VGAE KL DIVERGENCE
# ============================================================

def kl_loss(mu, logstd):

    # Prevent numerical instability
    logstd = torch.clamp(
        logstd,
        min=-2.0,
        max=2.0
    )

    return -0.5 * torch.mean(
        torch.sum(
            1
            + 2 * logstd
            - mu.pow(2)
            - torch.exp(2 * logstd),
            dim=1
        )
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("\n========================================")
    print("       STABLE VGAE LINK PREDICTION")
    print("========================================")

    # --------------------------------------------------------
    # 1. LOAD DATASET
    # --------------------------------------------------------

    data = load_deezer()

    # --------------------------------------------------------
    # 2. EDGE SPLIT
    # --------------------------------------------------------

    data = train_test_split_edges(
        data,
        val_ratio=0.10,
        test_ratio=0.10
    )

    print("\nEdge split completed! ✅")

    print(
        f"Training edges   : "
        f"{data.train_pos_edge_index.shape[1]}"
    )

    print(
        f"Validation edges : "
        f"{data.val_pos_edge_index.shape[1]}"
    )

    print(
        f"Test edges       : "
        f"{data.test_pos_edge_index.shape[1]}"
    )

    # --------------------------------------------------------
    # 3. MODEL PARAMETERS
    # --------------------------------------------------------

    input_dim = data.x.size(1)

    projected_dim = 128
    hidden_dim = 128
    latent_dim = 128

    # --------------------------------------------------------
    # 4. CREATE MODELS
    # --------------------------------------------------------

    projector = SparseFeatureProjector(
        input_dim,
        projected_dim
    )

    encoder = VGAEEncoder(
        input_dim=projected_dim,
        hidden_dim=hidden_dim,
        latent_dim=latent_dim
    )

    # --------------------------------------------------------
    # 5. OPTIMIZER
    # --------------------------------------------------------

    optimizer = torch.optim.Adam(
        list(projector.parameters())
        + list(encoder.parameters()),
        lr=0.0005
    )

    # --------------------------------------------------------
    # 6. TRAINING SETTINGS
    # --------------------------------------------------------

    epochs = 30

    # Smaller KL contribution
    kl_weight = 0.0001

    print("\n========================================")
    print("          TRAINING STABLE VGAE")
    print("========================================")

    print(
        f"\nLatent dimension : {latent_dim}"
    )

    print(
        f"Learning rate    : 0.0005"
    )

    print(
        f"KL weight        : {kl_weight}"
    )

    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for epoch in range(1, epochs + 1):

        projector.train()
        encoder.train()

        optimizer.zero_grad()

        # ----------------------------------------------------
        # Feature projection
        # ----------------------------------------------------

        x = projector(data.x)

        # ----------------------------------------------------
        # VGAE encoder
        # ----------------------------------------------------

        mu, logstd = encoder(
            x,
            data.train_pos_edge_index
        )

        # ----------------------------------------------------
        # Clamp logstd for stability
        # ----------------------------------------------------

        logstd = torch.clamp(
            logstd,
            min=-2.0,
            max=2.0
        )

        # ----------------------------------------------------
        # Reparameterization trick
        # ----------------------------------------------------

        noise = torch.randn_like(mu)

        z = (
            mu
            + noise * torch.exp(logstd)
        )

        # ----------------------------------------------------
        # Positive edges
        # ----------------------------------------------------

        pos_edge = data.train_pos_edge_index

        # ----------------------------------------------------
        # Negative sampling
        # ----------------------------------------------------

        neg_edge = negative_sampling(
            edge_index=data.train_pos_edge_index,
            num_nodes=data.num_nodes,
            num_neg_samples=pos_edge.size(1),
            method="sparse"
        )

        # ----------------------------------------------------
        # Link scores
        # ----------------------------------------------------

        pos_score = decode(
            z,
            pos_edge
        )

        neg_score = decode(
            z,
            neg_edge
        )

        # ----------------------------------------------------
        # Labels
        # ----------------------------------------------------

        scores = torch.cat([
            pos_score,
            neg_score
        ])

        labels = torch.cat([
            torch.ones_like(pos_score),
            torch.zeros_like(neg_score)
        ])

        # ----------------------------------------------------
        # Reconstruction loss
        # ----------------------------------------------------

        reconstruction_loss = (
            F.binary_cross_entropy_with_logits(
                scores,
                labels
            )
        )

        # ----------------------------------------------------
        # KL loss
        # ----------------------------------------------------

        kl = kl_loss(
            mu,
            logstd
        )

        # ----------------------------------------------------
        # Total loss
        # ----------------------------------------------------

        loss = (
            reconstruction_loss
            + kl_weight * kl
        )

        # ----------------------------------------------------
        # Backpropagation
        # ----------------------------------------------------

        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            list(projector.parameters())
            + list(encoder.parameters()),
            max_norm=1.0
        )

        optimizer.step()

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if epoch == 1 or epoch % 5 == 0:

            print(
                f"Epoch {epoch:02d}/{epochs} "
                f"| Loss: {loss.item():.4f} "
                f"| Recon: {reconstruction_loss.item():.4f} "
                f"| KL: {kl.item():.4f}"
            )

    # ========================================================
    # TRAINING COMPLETE
    # ========================================================

    print("\n========================================")
    print("      STABLE VGAE TRAINING COMPLETED")
    print("========================================")

    # --------------------------------------------------------
    # Final embeddings
    # --------------------------------------------------------

    projector.eval()
    encoder.eval()

    with torch.no_grad():

        x = projector(data.x)

        mu, logstd = encoder(
            x,
            data.train_pos_edge_index
        )

        z = mu

    print(
        f"\nFinal node embedding shape: "
        f"{tuple(z.shape)}"
    )

    print(
        "\nStable VGAE model training "
        "completed successfully! ✅"
    )