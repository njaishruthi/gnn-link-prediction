# ============================================================
# SEAL LINK PREDICTION - DEEZER EUROPE
# ============================================================
#
# Pipeline:
#
# Deezer sparse features
#        ↓
# SEAL k-hop subgraph extraction
#        ↓
# Feature projection: 31241 → 128
#        ↓
# GCN
#        ↓
# GCN
#        ↓
# Source + Target embeddings
#        ↓
# MLP
#        ↓
# Link prediction
#
# ============================================================

import os
import sys
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from torch_geometric.utils import (
    k_hop_subgraph,
    to_undirected,
    train_test_split_edges
)

# ------------------------------------------------------------
# IMPORT DATASET LOADER
# ------------------------------------------------------------

try:
    from dataset_loader import load_deezer
except ImportError:
    from experiments.dataset_loader import load_deezer


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

NUM_HOPS = 2

INPUT_DIM = 31241
PROJECTED_DIM = 128

HIDDEN_DIM = 64

NUM_TRAIN_POS = 200
NUM_TRAIN_NEG = 200

NUM_TEST_POS = 100
NUM_TEST_NEG = 100

EPOCHS = 20

LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# RANDOM SEED
# ============================================================

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# FEATURE PROJECTOR
# ============================================================

class FeatureProjector(nn.Module):

    def __init__(
        self,
        input_dim,
        output_dim
    ):

        super().__init__()

        self.linear = nn.Linear(
            input_dim,
            output_dim
        )

    def forward(self, x):

        return self.linear(x)


# ============================================================
# SEAL GNN
# ============================================================

class SEALGNN(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim
    ):

        super().__init__()

        self.conv1 = GCNConv(
            input_dim,
            hidden_dim
        )

        self.conv2 = GCNConv(
            hidden_dim,
            output_dim
        )

        # Source + target
        # 128 + 128 = 256

        self.mlp = nn.Sequential(

            nn.Linear(
                output_dim * 2,
                128
            ),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(
                128,
                1
            )
        )

    def encode(
        self,
        x,
        edge_index
    ):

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

    def predict_link(
        self,
        z,
        source,
        target
    ):

        source_z = z[source]

        target_z = z[target]

        pair = torch.cat(
            [
                source_z,
                target_z
            ],
            dim=-1
        )

        return self.mlp(pair).view(-1)

    def forward(
        self,
        x,
        edge_index,
        source,
        target
    ):

        z = self.encode(
            x,
            edge_index
        )

        return self.predict_link(
            z,
            source,
            target
        )


# ============================================================
# SPARSE FEATURE EXTRACTION
# ============================================================

def extract_sparse_features(
    data,
    subset
):

    """
    Extract only the selected nodes from
    Deezer sparse feature matrix.

    Converts ONLY the small SEAL subgraph
    feature matrix to dense.
    """

    x_sparse = data.x.coalesce()

    indices = x_sparse.indices()

    values = x_sparse.values()

    global_rows = indices[0]

    feature_columns = indices[1]

    subset_list = subset.tolist()

    node_mapping = {
        int(global_node): local_node
        for local_node, global_node
        in enumerate(subset_list)
    }

    selected_positions = []

    for i, node_id in enumerate(
        global_rows.tolist()
    ):

        if int(node_id) in node_mapping:

            selected_positions.append(i)

    # --------------------------------------------------------
    # No features
    # --------------------------------------------------------

    if len(selected_positions) == 0:

        return torch.zeros(
            (
                len(subset),
                data.x.size(1)
            ),
            dtype=torch.float
        )

    selected_positions = torch.tensor(
        selected_positions,
        dtype=torch.long
    )

    selected_rows = global_rows[
        selected_positions
    ]

    selected_columns = feature_columns[
        selected_positions
    ]

    selected_values = values[
        selected_positions
    ]

    local_rows = torch.tensor(
        [
            node_mapping[int(node_id)]
            for node_id
            in selected_rows.tolist()
        ],
        dtype=torch.long
    )

    x = torch.sparse_coo_tensor(
        torch.stack(
            [
                local_rows,
                selected_columns
            ]
        ),
        selected_values,
        size=(
            len(subset),
            data.x.size(1)
        )
    ).coalesce()

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Only the small SEAL subgraph becomes dense.
    # --------------------------------------------------------

    return x.to_dense()


# ============================================================
# EXTRACT SEAL SUBGRAPH
# ============================================================

def extract_seal_subgraph(
    data,
    src,
    dst,
    label,
    num_hops=2
):

    # --------------------------------------------------------
    # TRAINING GRAPH ONLY
    # --------------------------------------------------------

    train_edge_index = data.train_pos_edge_index

    train_edge_index = to_undirected(
        train_edge_index
    )

    # --------------------------------------------------------
    # K-HOP SUBGRAPH
    # --------------------------------------------------------

    (
        subset,
        subgraph_edge_index,
        mapping,
        edge_mask
    ) = k_hop_subgraph(

        node_idx=torch.tensor(
            [src, dst],
            dtype=torch.long
        ),

        num_hops=num_hops,

        edge_index=train_edge_index,

        relabel_nodes=True,

        num_nodes=data.num_nodes
    )

    # --------------------------------------------------------
    # UNDIRECTED
    # --------------------------------------------------------

    subgraph_edge_index = to_undirected(
        subgraph_edge_index
    )

    # --------------------------------------------------------
    # FEATURES
    # --------------------------------------------------------

    if data.x.is_sparse:

        x = extract_sparse_features(
            data,
            subset
        )

    else:

        x = data.x[
            subset
        ]

    # --------------------------------------------------------
    # CREATE DATA OBJECT
    # --------------------------------------------------------

    subgraph = Data(

        x=x,

        edge_index=subgraph_edge_index,

        num_nodes=len(subset)
    )

    # --------------------------------------------------------
    # SOURCE / TARGET LOCAL IDS
    # --------------------------------------------------------

    subgraph.source = int(
        mapping[0].item()
    )

    subgraph.target = int(
        mapping[1].item()
    )

    # --------------------------------------------------------
    # LABEL
    # --------------------------------------------------------

    subgraph.y = torch.tensor(
        float(label),
        dtype=torch.float
    )

    return subgraph


# ============================================================
# GENERATE EDGE LIST
# ============================================================

def generate_negative_edges(
    data,
    number
):

    """
    Generate random negative edges that
    do not exist in the original graph.
    """

    existing_edges = set()

    edge_index = data.edge_index

    if edge_index is not None:

        for i in range(
            edge_index.shape[1]
        ):

            u = int(
                edge_index[0, i]
            )

            v = int(
                edge_index[1, i]
            )

            existing_edges.add(
                (u, v)
            )

            existing_edges.add(
                (v, u)
            )

    negatives = []

    attempts = 0

    max_attempts = number * 100

    while (
        len(negatives) < number
        and attempts < max_attempts
    ):

        attempts += 1

        src = random.randrange(
            data.num_nodes
        )

        dst = random.randrange(
            data.num_nodes
        )

        if src == dst:

            continue

        if (
            src,
            dst
        ) in existing_edges:

            continue

        if (
            src,
            dst
        ) in negatives:

            continue

        negatives.append(
            (
                src,
                dst
            )
        )

    return negatives


# ============================================================
# CREATE SUBGRAPHS
# ============================================================

def create_subgraphs(
    data,
    positive_edges,
    negative_edges
):

    subgraphs = []

    # --------------------------------------------------------
    # POSITIVE
    # --------------------------------------------------------

    print(
        f"Extracting "
        f"{len(positive_edges)} "
        f"positive SEAL subgraphs..."
    )

    for src, dst in positive_edges:

        try:

            subgraph = extract_seal_subgraph(
                data=data,
                src=src,
                dst=dst,
                label=1,
                num_hops=NUM_HOPS
            )

            subgraphs.append(
                subgraph
            )

        except Exception as e:

            print(
                f"Skipping positive edge "
                f"{src}-{dst}: {e}"
            )

    print(
        f"Positive subgraphs created : "
        f"{len(subgraphs)}"
    )

    # --------------------------------------------------------
    # NEGATIVE
    # --------------------------------------------------------

    positive_count = len(subgraphs)

    print(
        f"Extracting "
        f"{len(negative_edges)} "
        f"negative SEAL subgraphs..."
    )

    for src, dst in negative_edges:

        try:

            subgraph = extract_seal_subgraph(
                data=data,
                src=src,
                dst=dst,
                label=0,
                num_hops=NUM_HOPS
            )

            subgraphs.append(
                subgraph
            )

        except Exception as e:

            print(
                f"Skipping negative edge "
                f"{src}-{dst}: {e}"
            )

    print(
        f"Negative subgraphs created : "
        f"{len(subgraphs) - positive_count}"
    )

    return subgraphs


# ============================================================
# PREPARE BATCH
# ============================================================

def prepare_batch(
    subgraphs,
    projector,
    device
):

    xs = []

    edge_indices = []

    sources = []

    targets = []

    labels = []

    node_offset = 0

    for subgraph in subgraphs:

        # ----------------------------------------------------
        # CRITICAL FIX
        #
        # Features must ALWAYS enter the projector
        # with dimension 31241.
        #
        # Projection happens ONLY here.
        # ----------------------------------------------------

        x = subgraph.x.float()

        if x.shape[1] != INPUT_DIM:

            raise RuntimeError(
                "\nSEAL FEATURE DIMENSION ERROR\n"
                f"Expected : {INPUT_DIM}\n"
                f"Received : {x.shape[1]}\n"
                "The subgraph has already been "
                "projected before reaching prepare_batch."
            )

        x = projector(
            x.to(device)
        )

        xs.append(
            x
        )

        edge_indices.append(
            subgraph.edge_index.to(device)
            + node_offset
        )

        sources.append(
            subgraph.source
            + node_offset
        )

        targets.append(
            subgraph.target
            + node_offset
        )

        labels.append(
            float(
                subgraph.y.item()
            )
        )

        node_offset += (
            subgraph.num_nodes
        )

    # --------------------------------------------------------
    # CONCATENATE
    # --------------------------------------------------------

    x = torch.cat(
        xs,
        dim=0
    )

    edge_index = torch.cat(
        edge_indices,
        dim=1
    )

    source = torch.tensor(
        sources,
        dtype=torch.long,
        device=device
    )

    target = torch.tensor(
        targets,
        dtype=torch.long,
        device=device
    )

    labels = torch.tensor(
        labels,
        dtype=torch.float,
        device=device
    )

    return (
        x,
        edge_index,
        source,
        target,
        labels
    )


# ============================================================
# TRAINING
# ============================================================

def train_model(
    model,
    projector,
    train_subgraphs,
    optimizer,
    criterion
):

    model.train()

    projector.train()

    (
        x,
        edge_index,
        source,
        target,
        labels
    ) = prepare_batch(

        train_subgraphs,

        projector,

        DEVICE
    )

    optimizer.zero_grad()

    logits = model(
        x,
        edge_index,
        source,
        target
    )

    loss = criterion(
        logits,
        labels
    )

    loss.backward()

    optimizer.step()

    predictions = (
        torch.sigmoid(
            logits
        ) >= 0.5
    ).float()

    accuracy = (
        predictions == labels
    ).float().mean()

    return (
        loss.item(),
        accuracy.item()
    )


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate_model(
    model,
    projector,
    subgraphs
):

    model.eval()

    projector.eval()

    (
        x,
        edge_index,
        source,
        target,
        labels
    ) = prepare_batch(

        subgraphs,

        projector,

        DEVICE
    )

    logits = model(
        x,
        edge_index,
        source,
        target
    )

    predictions = (
        torch.sigmoid(
            logits
        ) >= 0.5
    ).float()

    accuracy = (
        predictions == labels
    ).float().mean()

    return accuracy.item()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print(
        "\n========================================"
    )

    print(
        "          SEAL LINK PREDICTION"
    )

    print(
        "========================================"
    )

    print(
        f"\nDevice : {DEVICE}"
    )

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    print(
        "\nLoading Deezer dataset..."
    )

    data = load_deezer()

    print(
        "\nDataset loaded successfully! ✅"
    )

    # --------------------------------------------------------
    # EDGE SPLIT
    # --------------------------------------------------------

    data = train_test_split_edges(
        data,
        val_ratio=0.10,
        test_ratio=0.10
    )

    print(
        "\nEdge split completed! ✅"
    )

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
    # POSITIVE TRAINING EDGES
    # --------------------------------------------------------

    train_pos = data.train_pos_edge_index

    train_pos = train_pos[
        :,
        :NUM_TRAIN_POS
    ]

    train_positive_edges = [

        (
            int(train_pos[0, i]),
            int(train_pos[1, i])
        )

        for i in range(
            train_pos.shape[1]
        )
    ]

    # --------------------------------------------------------
    # NEGATIVE TRAINING EDGES
    # --------------------------------------------------------

    print(
        "\nGenerating negative training edges..."
    )

    train_negative_edges = generate_negative_edges(
        data,
        NUM_TRAIN_NEG
    )

    print(
        f"Negative training edges : "
        f"{len(train_negative_edges)}"
    )

    # --------------------------------------------------------
    # POSITIVE TEST EDGES
    # --------------------------------------------------------

    test_pos = data.test_pos_edge_index

    test_pos = test_pos[
        :,
        :NUM_TEST_POS
    ]

    test_positive_edges = [

        (
            int(test_pos[0, i]),
            int(test_pos[1, i])
        )

        for i in range(
            test_pos.shape[1]
        )
    ]

    # --------------------------------------------------------
    # NEGATIVE TEST EDGES
    # --------------------------------------------------------

    print(
        "\nPreparing negative test edges..."
    )

    test_negative_edges = generate_negative_edges(
        data,
        NUM_TEST_NEG
    )

    print(
        f"Negative test edges : "
        f"{len(test_negative_edges)}"
    )

    # ========================================================
    # TRAIN SUBGRAPHS
    # ========================================================

    print(
        "\n========================================"
    )

    print(
        "      CREATING TRAINING SUBGRAPHS"
    )

    print(
        "========================================"
    )

    train_subgraphs = create_subgraphs(

        data,

        train_positive_edges,

        train_negative_edges
    )

    print(
        f"\nTotal training subgraphs : "
        f"{len(train_subgraphs)}"
    )

    # ========================================================
    # TEST SUBGRAPHS
    # ========================================================

    print(
        "\n========================================"
    )

    print(
        "        CREATING TEST SUBGRAPHS"
    )

    print(
        "========================================"
    )

    test_subgraphs = create_subgraphs(

        data,

        test_positive_edges,

        test_negative_edges
    )

    print(
        f"\nTotal test subgraphs : "
        f"{len(test_subgraphs)}"
    )

    # ========================================================
    # FEATURE PROJECTOR
    # ========================================================

    print(
        "\n========================================"
    )

    print(
        "       CREATING FEATURE PROJECTOR"
    )

    print(
        "========================================"
    )

    print(
        f"Original feature dimension : "
        f"{INPUT_DIM}"
    )

    print(
        f"Projected feature dimension : "
        f"{PROJECTED_DIM}"
    )

    projector = FeatureProjector(
        INPUT_DIM,
        PROJECTED_DIM
    ).to(DEVICE)

    # ========================================================
    # MODEL
    # ========================================================

    model = SEALGNN(

        input_dim=PROJECTED_DIM,

        hidden_dim=HIDDEN_DIM,

        output_dim=PROJECTED_DIM

    ).to(DEVICE)

    print(
        "\nSEAL GNN created successfully! ✅"
    )

    print(
        "\nSEAL architecture:"
    )

    print(
        "31241 features → Linear → 128 "
        "→ GCN → GCN "
        "→ Source + Target "
        "→ MLP → Link prediction"
    )

    # ========================================================
    # OPTIMIZER
    # ========================================================

    optimizer = torch.optim.Adam(

        list(
            model.parameters()
        )
        +
        list(
            projector.parameters()
        ),

        lr=LEARNING_RATE
    )

    criterion = nn.BCEWithLogitsLoss()

    # ========================================================
    # TRAINING
    # ========================================================

    print(
        "\n========================================"
    )

    print(
        "             TRAINING SEAL"
    )

    print(
        "========================================"
    )

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        loss, accuracy = train_model(

            model,

            projector,

            train_subgraphs,

            optimizer,

            criterion
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} "
            f"| Loss: {loss:.4f} "
            f"| Accuracy: {accuracy:.4f}"
        )

    # ========================================================
    # FINAL TEST
    # ========================================================

    print(
        "\n========================================"
    )

    print(
        "             TESTING SEAL"
    )

    print(
        "========================================"
    )

    test_accuracy = evaluate_model(

        model,

        projector,

        test_subgraphs
    )

    print(
        f"\nTest Accuracy : "
        f"{test_accuracy:.4f}"
    )

    # ========================================================
    # SUCCESS
    # ========================================================

    print(
        "\n========================================"
    )

    print(
        "       SEAL TRAINING COMPLETED"
    )

    print(
        "========================================"
    )

    print(
        f"Training subgraphs : "
        f"{len(train_subgraphs)}"
    )

    print(
        f"Testing subgraphs  : "
        f"{len(test_subgraphs)}"
    )

    print(
        f"Feature projection : "
        f"{INPUT_DIM} → {PROJECTED_DIM}"
    )

    print(
        f"Test accuracy      : "
        f"{test_accuracy:.4f}"
    )

    print(
        "\nSEAL model training "
        "completed successfully! ✅"
    )