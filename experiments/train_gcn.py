
import os
import json
import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.utils import train_test_split_edges, negative_sampling

from dataset_loader import load_deezer
from gcn_model import SparseFeatureProjector, GCNEncoder


SEED = 42
EPOCHS = 30
PROJECTED_DIM = 128
HIDDEN_DIM = 128
EMBEDDING_DIM = 128
LEARNING_RATE = 0.001

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models")
RESULT_DIR = os.path.join(ROOT, "results")


def decode(z, edge_index):
    return (z[edge_index[0]] * z[edge_index[1]]).sum(dim=1)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    print("Loading Deezer dataset...")
    data = load_deezer()

    # Split positive edges into train, validation and test.
    data = train_test_split_edges(
        data,
        val_ratio=0.10,
        test_ratio=0.10
    )

    print(f"Nodes: {data.num_nodes}")
    print(f"Training positive edges: {data.train_pos_edge_index.size(1)}")
    print(f"Validation positive edges: {data.val_pos_edge_index.size(1)}")
    print(f"Test positive edges: {data.test_pos_edge_index.size(1)}")

    # Use the training graph for message passing.
    train_edges = data.train_pos_edge_index
    input_dim = data.x.size(1)

    projector = SparseFeatureProjector(input_dim, PROJECTED_DIM)
    model = GCNEncoder(
        input_dim=PROJECTED_DIM,
        hidden_dim=HIDDEN_DIM,
        embedding_dim=EMBEDDING_DIM
    )

    optimizer = torch.optim.Adam(
        list(projector.parameters()) + list(model.parameters()),
        lr=LEARNING_RATE
    )

    print("\nTraining GCN...")
    for epoch in range(1, EPOCHS + 1):
        projector.train()
        model.train()
        optimizer.zero_grad()

        x = projector(data.x)
        z = model(x, train_edges)

        positive_edges = train_edges
        negative_edges = negative_sampling(
            edge_index=train_edges,
            num_nodes=data.num_nodes,
            num_neg_samples=positive_edges.size(1),
            method="sparse"
        )

        positive_scores = decode(z, positive_edges)
        negative_scores = decode(z, negative_edges)

        scores = torch.cat([positive_scores, negative_scores])
        labels = torch.cat([
            torch.ones_like(positive_scores),
            torch.zeros_like(negative_scores)
        ])

        loss = F.binary_cross_entropy_with_logits(scores, labels)
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch:02d}/{EPOCHS} | Loss: {loss.item():.4f}")

    # Evaluate on held-out positive and negative test edges.
    projector.eval()
    model.eval()

    test_positive = data.test_pos_edge_index
    test_negative = data.test_neg_edge_index

    with torch.no_grad():
        x = projector(data.x)
        z = model(x, train_edges)

        pos_scores = decode(z, test_positive).cpu().numpy()
        neg_scores = decode(z, test_negative).cpu().numpy()

    y_true = np.concatenate([
        np.ones(len(pos_scores)),
        np.zeros(len(neg_scores))
    ])
    y_scores = np.concatenate([pos_scores, neg_scores])

    metrics = {
        "model": "GCN",
        "dataset": "Deezer Europe",
        "seed": SEED,
        "epochs": EPOCHS,
        "roc_auc": float(roc_auc_score(y_true, y_scores)),
        "average_precision": float(average_precision_score(y_true, y_scores)),
        "test_positive_edges": int(len(pos_scores)),
        "test_negative_edges": int(len(neg_scores)),
        "final_training_loss": float(loss.item())
    }

    checkpoint_path = os.path.join(MODEL_DIR, "gcn_deezer.pt")
    metrics_path = os.path.join(RESULT_DIR, "gcn_metrics.json")

    torch.save({
        "projector_state_dict": projector.state_dict(),
        "model_state_dict": model.state_dict(),
        "input_dim": input_dim,
        "projected_dim": PROJECTED_DIM,
        "hidden_dim": HIDDEN_DIM,
        "embedding_dim": EMBEDDING_DIM,
        "seed": SEED
    }, checkpoint_path)

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nGCN evaluation results")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"Average Precision: {metrics['average_precision']:.4f}")
    print(f"Checkpoint saved: {checkpoint_path}")
    print(f"Metrics saved: {metrics_path}")


if __name__ == "__main__":
    main()