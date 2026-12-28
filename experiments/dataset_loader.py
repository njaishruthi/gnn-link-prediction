
import json
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import Data


# ============================================================
# PROJECT PATH
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DEEZER_PATH = (
    ROOT_DIR / "data" / "Deezer" / "deezer_europe"
)


# ============================================================
# LOAD DEEZER EUROPE DATASET
# ============================================================

def load_deezer():

    # --------------------------------------------------------
    # 1. LOAD EDGES
    # --------------------------------------------------------

    edge_file = DEEZER_PATH / "deezer_europe_edges.csv"

    if not edge_file.exists():
        raise FileNotFoundError(
            f"Edge file not found: {edge_file}"
        )

    edges = pd.read_csv(edge_file)

    # Remove leading/trailing spaces from column names
    edges.columns = edges.columns.str.strip()

    edge_index = torch.tensor(
        edges[["node_1", "node_2"]].values.T,
        dtype=torch.long
    )

    # --------------------------------------------------------
    # 2. LOAD NODE FEATURES
    # --------------------------------------------------------

    feature_file = DEEZER_PATH / "deezer_europe_features.json"

    if not feature_file.exists():
        raise FileNotFoundError(
            f"Feature file not found: {feature_file}"
        )

    with open(feature_file, "r", encoding="utf-8") as file:
        feature_dict = json.load(file)

    num_nodes = len(feature_dict)

    max_feature_id = max(
        feature_id
        for features in feature_dict.values()
        for feature_id in features
    )

    num_features = max_feature_id + 1

    rows = []
    cols = []

    for node_id, features in feature_dict.items():

        node_id = int(node_id)

        for feature_id in features:
            rows.append(node_id)
            cols.append(feature_id)

    indices = torch.tensor(
        [rows, cols],
        dtype=torch.long
    )

    values = torch.ones(
        len(rows),
        dtype=torch.float
    )

    # Sparse feature matrix
    x = torch.sparse_coo_tensor(
        indices,
        values,
        size=(num_nodes, num_features)
    ).coalesce()

    # --------------------------------------------------------
    # 3. LOAD TARGET LABELS
    # --------------------------------------------------------

    target_file = DEEZER_PATH / "deezer_europe_target.csv"

    if not target_file.exists():
        raise FileNotFoundError(
            f"Target file not found: {target_file}"
        )

    targets = pd.read_csv(target_file)

    y = torch.tensor(
        targets["target"].values,
        dtype=torch.long
    )

    # --------------------------------------------------------
    # 4. CREATE PYTORCH GEOMETRIC DATA
    # --------------------------------------------------------

    data = Data(
        x=x,
        edge_index=edge_index,
        y=y,
        num_nodes=num_nodes
    )

    # --------------------------------------------------------
    # 5. DISPLAY DATASET INFORMATION
    # --------------------------------------------------------

    print("\n===================================")
    print("       DEEZER EUROPE DATASET")
    print("===================================")

    print(f"Number of nodes    : {data.num_nodes}")
    print(f"Number of edges    : {data.edge_index.size(1)}")
    print(f"Number of features : {data.x.size(1)}")
    print(f"Target labels      : {data.y.size(0)}")

    print("===================================\n")

    return data


# ============================================================
# TEST DATASET LOADING
# ============================================================

if __name__ == "__main__":

    data = load_deezer()

    print("Dataset loaded successfully!")

    print(data)
