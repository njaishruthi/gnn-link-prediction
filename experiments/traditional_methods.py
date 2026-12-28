import math
import torch
from torch_geometric.utils import train_test_split_edges

from dataset_loader import load_deezer


# ============================================================
# COMMON NEIGHBORS
# ============================================================

def common_neighbors(edge_index, num_nodes, edge_pairs):
    """
    Calculate the Common Neighbors score for each node pair.

    Score = number of neighbors shared by both nodes.
    """

    neighbors = [set() for _ in range(num_nodes)]

    for source, target in edge_index.t().tolist():
        neighbors[source].add(target)
        neighbors[target].add(source)

    scores = []

    for source, target in edge_pairs.t().tolist():

        common = neighbors[source].intersection(
            neighbors[target]
        )

        scores.append(len(common))

    return torch.tensor(scores, dtype=torch.float)


# ============================================================
# JACCARD COEFFICIENT
# ============================================================

def jaccard_coefficient(edge_index, num_nodes, edge_pairs):
    """
    Calculate the Jaccard similarity for each node pair.

    Jaccard(u,v) =
        |N(u) ∩ N(v)| / |N(u) ∪ N(v)|
    """

    neighbors = [set() for _ in range(num_nodes)]

    for source, target in edge_index.t().tolist():
        neighbors[source].add(target)
        neighbors[target].add(source)

    scores = []

    for source, target in edge_pairs.t().tolist():

        intersection = neighbors[source].intersection(
            neighbors[target]
        )

        union = neighbors[source].union(
            neighbors[target]
        )

        if len(union) == 0:
            score = 0.0
        else:
            score = len(intersection) / len(union)

        scores.append(score)

    return torch.tensor(scores, dtype=torch.float)


# ============================================================
# ADAMIC-ADAR
# ============================================================

def adamic_adar(edge_index, num_nodes, edge_pairs):
    """
    Calculate the Adamic-Adar score for each node pair.

    AA(u,v) =
        sum over common neighbors w of:
        1 / log(degree(w))
    """

    neighbors = [set() for _ in range(num_nodes)]

    for source, target in edge_index.t().tolist():
        neighbors[source].add(target)
        neighbors[target].add(source)

    scores = []

    for source, target in edge_pairs.t().tolist():

        common = neighbors[source].intersection(
            neighbors[target]
        )

        score = 0.0

        for node in common:

            degree = len(neighbors[node])

            if degree > 1:
                score += 1.0 / math.log(degree)

        scores.append(score)

    return torch.tensor(scores, dtype=torch.float)


# ============================================================
# PREFERENTIAL ATTACHMENT
# ============================================================

def preferential_attachment(edge_index, num_nodes, edge_pairs):
    """
    Calculate the Preferential Attachment score.

    PA(u,v) = degree(u) * degree(v)

    Nodes with higher degree are more likely
    to form new connections.
    """

    # Calculate degree of every node
    degrees = torch.zeros(
        num_nodes,
        dtype=torch.long
    )

    for source, target in edge_index.t().tolist():

        degrees[source] += 1
        degrees[target] += 1

    scores = []

    for source, target in edge_pairs.t().tolist():

        score = degrees[source] * degrees[target]

        scores.append(score.item())

    return torch.tensor(scores, dtype=torch.float)


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("\n========================================")
    print("      TRADITIONAL LINK PREDICTION")
    print("========================================")

    # --------------------------------------------------------
    # 1. LOAD DEEZER
    # --------------------------------------------------------

    data = load_deezer()

    # --------------------------------------------------------
    # 2. CREATE TRAIN / VALIDATION / TEST SPLIT
    # --------------------------------------------------------

    data = train_test_split_edges(
        data,
        val_ratio=0.10,
        test_ratio=0.10
    )

    positive_edges = data.test_pos_edge_index
    negative_edges = data.test_neg_edge_index

    # ========================================================
    # 3. COMMON NEIGHBORS
    # ========================================================

    print("\nCalculating Common Neighbors...")

    positive_cn = common_neighbors(
        data.train_pos_edge_index,
        data.num_nodes,
        positive_edges
    )

    negative_cn = common_neighbors(
        data.train_pos_edge_index,
        data.num_nodes,
        negative_edges
    )

    print("\n----------- COMMON NEIGHBORS -----------")

    print(f"Positive test pairs : {len(positive_cn)}")
    print(f"Negative test pairs : {len(negative_cn)}")

    print(
        f"Average positive score : "
        f"{positive_cn.mean():.4f}"
    )

    print(
        f"Average negative score : "
        f"{negative_cn.mean():.4f}"
    )

    print("----------------------------------------")

    # ========================================================
    # 4. JACCARD COEFFICIENT
    # ========================================================

    print("\nCalculating Jaccard Coefficient...")

    positive_jaccard = jaccard_coefficient(
        data.train_pos_edge_index,
        data.num_nodes,
        positive_edges
    )

    negative_jaccard = jaccard_coefficient(
        data.train_pos_edge_index,
        data.num_nodes,
        negative_edges
    )

    print("\n----------- JACCARD COEFFICIENT -----------")

    print(f"Positive test pairs : {len(positive_jaccard)}")
    print(f"Negative test pairs : {len(negative_jaccard)}")

    print(
        f"Average positive score : "
        f"{positive_jaccard.mean():.4f}"
    )

    print(
        f"Average negative score : "
        f"{negative_jaccard.mean():.4f}"
    )

    print("-------------------------------------------")

    # ========================================================
    # 5. ADAMIC-ADAR
    # ========================================================

    print("\nCalculating Adamic-Adar...")

    positive_aa = adamic_adar(
        data.train_pos_edge_index,
        data.num_nodes,
        positive_edges
    )

    negative_aa = adamic_adar(
        data.train_pos_edge_index,
        data.num_nodes,
        negative_edges
    )

    print("\n----------- ADAMIC-ADAR -----------")

    print(f"Positive test pairs : {len(positive_aa)}")
    print(f"Negative test pairs : {len(negative_aa)}")

    print(
        f"Average positive score : "
        f"{positive_aa.mean():.4f}"
    )

    print(
        f"Average negative score : "
        f"{negative_aa.mean():.4f}"
    )

    print("-----------------------------------")

    # ========================================================
    # 6. PREFERENTIAL ATTACHMENT
    # ========================================================

    print("\nCalculating Preferential Attachment...")

    positive_pa = preferential_attachment(
        data.train_pos_edge_index,
        data.num_nodes,
        positive_edges
    )

    negative_pa = preferential_attachment(
        data.train_pos_edge_index,
        data.num_nodes,
        negative_edges
    )

    print("\n----------- PREFERENTIAL ATTACHMENT -----------")

    print(f"Positive test pairs : {len(positive_pa)}")
    print(f"Negative test pairs : {len(negative_pa)}")

    print(
        f"Average positive score : "
        f"{positive_pa.mean():.4f}"
    )

    print(
        f"Average negative score : "
        f"{negative_pa.mean():.4f}"
    )

    print("-----------------------------------------------")

    # ========================================================
    # FINAL
    # ========================================================

    print("\nAll traditional baselines completed! ✅")