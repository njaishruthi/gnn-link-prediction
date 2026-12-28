
import os
import json
import random

import numpy as np
import torch
import torch.nn.functional as F

from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.utils import train_test_split_edges, negative_sampling

from dataset_loader import load_deezer
from gat_model import SparseFeatureProjector, GATEncoder


def decode(z, edge_index):
    source = z[edge_index[0]]
    target = z[edge_index[1]]
    return (source * target).sum(dim=1)


if __name__ == "__main__":

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    epochs = 30
    projected_dim = 128
    hidden_dim = 128
    embedding_dim = 128
    attention_heads = 2

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    print("\nLoading Deezer dataset...")
    data = load_deezer()

    data = train_test_split_edges(
        data,
        val_ratio=0.10,
        test_ratio=0.10
    )

    print(f"Nodes: {data.num_nodes}")
    print(f"Training positive edges: {data.train_pos_edge_index.size(1)}")
    print(f"Test positive edges: {data.test_pos_edge_index.size(1)}")
    print(f"Attention heads: {attention_heads}")

    projector = SparseFeatureProjector(
        data.x.size(1),
        projected_dim
    )

    gat = GATEncoder(
        input_dim=projected_dim,
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        heads=attention_heads
    )

    optimizer = torch.optim.Adam(
        list(projector.parameters()) + list(gat.parameters()),
        lr=0.001
    )

    print("\nTraining GAT...")

    for epoch in range(1, epochs + 1):

        projector.train()
        gat.train()
        optimizer.zero_grad()

        x = projector(data.x)
        z = gat(x, data.train_pos_edge_index)

        pos_edge = data.train_pos_edge_index

        neg_edge = negative_sampling(
            edge_index=data.train_pos_edge_index,
            num_nodes=data.num_nodes,
            num_neg_samples=pos_edge.size(1),
            method="sparse"
        )

        pos_score = decode(z, pos_edge)
        neg_score = decode(z, neg_edge)

        scores = torch.cat([pos_score, neg_score])
        labels = torch.cat([
            torch.ones_like(pos_score),
            torch.zeros_like(neg_score)
        ])

        loss = F.binary_cross_entropy_with_logits(scores, labels)
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch:02d}/{epochs} | Loss: {loss.item():.4f}")

    # Evaluate using held-out test edges
    projector.eval()
    gat.eval()

    with torch.no_grad():
        x = projector(data.x)
        z = gat(x, data.train_pos_edge_index)

        pos_test_edges = data.test_pos_edge_index
        neg_test_edges = data.test_neg_edge_index

        pos_scores = decode(z, pos_test_edges)
        neg_scores = decode(z, neg_test_edges)

        y_true = torch.cat([
            torch.ones(pos_scores.numel()),
            torch.zeros(neg_scores.numel())
        ]).cpu().numpy()

        y_scores = torch.cat([
            pos_scores,
            neg_scores
        ]).cpu().numpy()

        roc_auc = float(roc_auc_score(y_true, y_scores))
        average_precision = float(
            average_precision_score(y_true, y_scores)
        )

    checkpoint_path = "models/gat_deezer.pt"
    metrics_path = "results/gat_metrics.json"

    torch.save({
        "projector_state_dict": projector.state_dict(),
        "gat_state_dict": gat.state_dict(),
        "input_dim": data.x.size(1),
        "projected_dim": projected_dim,
        "hidden_dim": hidden_dim,
        "embedding_dim": embedding_dim,
        "attention_heads": attention_heads,
        "seed": seed,
        "epochs": epochs
    }, checkpoint_path)

    metrics = {
        "model": "GAT",
        "dataset": "Deezer Europe",
        "seed": seed,
        "epochs": epochs,
        "attention_heads": attention_heads,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "test_positive_edges": int(pos_test_edges.size(1)),
        "test_negative_edges": int(neg_test_edges.size(1)),
        "final_training_loss": float(loss.item())
    }

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\n========== GAT RESULTS ==========")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Average Precision: {average_precision:.4f}")
    print(f"Checkpoint saved: {checkpoint_path}")
    print(f"Metrics saved: {metrics_path}")