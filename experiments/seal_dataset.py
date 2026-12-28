# ============================================================
# SEAL SUBGRAPH EXTRACTION - DEEZER EUROPE
# ============================================================

import torch

from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph
from torch_geometric.utils import to_undirected
from torch_geometric.utils import train_test_split_edges

from dataset_loader import load_deezer


# ============================================================
# EXTRACT SEAL SUBGRAPH
# ============================================================

def extract_seal_subgraph(
    data,
    src,
    dst,
    num_hops=2
):
    """
    Extract a k-hop enclosing subgraph around
    a source-target node pair.

    Uses ONLY training edges to avoid test-edge leakage.

    Handles sparse Deezer node features safely.
    """

    print("\nTesting edge:")
    print(f"Source : {src}")
    print(f"Target : {dst}")

    print(
        f"\nExtracting {num_hops}-hop "
        f"enclosing subgraph..."
    )

    # --------------------------------------------------------
    # 1. USE TRAINING GRAPH
    #
    # train_test_split_edges() removes the original
    # data.edge_index.
    #
    # Therefore we MUST use train_pos_edge_index.
    # --------------------------------------------------------

    train_edge_index = data.train_pos_edge_index

    # Make training graph undirected
    train_edge_index = to_undirected(
        train_edge_index
    )

    # --------------------------------------------------------
    # 2. EXTRACT K-HOP SUBGRAPH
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
    # 3. MAKE SUBGRAPH UNDIRECTED
    # --------------------------------------------------------

    subgraph_edge_index = to_undirected(
        subgraph_edge_index
    )

    # --------------------------------------------------------
    # 4. EXTRACT FEATURES
    #
    # Deezer X is SparseCPU.
    #
    # Direct operation:
    #
    #     data.x[subset]
    #
    # does not work.
    #
    # We manually extract only the selected nodes.
    # --------------------------------------------------------

    if data.x.is_sparse:

        x_sparse = data.x.coalesce()

        indices = x_sparse.indices()
        values = x_sparse.values()

        global_rows = indices[0]
        feature_columns = indices[1]

        # ----------------------------------------------------
        # Global node -> local node mapping
        # ----------------------------------------------------

        subset_list = subset.tolist()

        node_mapping = {
            int(global_node): local_node
            for local_node, global_node
            in enumerate(subset_list)
        }

        # ----------------------------------------------------
        # Find sparse entries belonging to subgraph
        # ----------------------------------------------------

        selected_positions = []

        for i, node_id in enumerate(
            global_rows.tolist()
        ):

            if int(node_id) in node_mapping:
                selected_positions.append(i)

        # ----------------------------------------------------
        # No features case
        # ----------------------------------------------------

        if len(selected_positions) == 0:

            x = torch.zeros(
                (
                    len(subset),
                    data.x.size(1)
                ),
                dtype=data.x.dtype
            )

        else:

            selected_positions = torch.tensor(
                selected_positions,
                dtype=torch.long
            )

            selected_global_rows = (
                global_rows[selected_positions]
            )

            selected_columns = (
                feature_columns[selected_positions]
            )

            selected_values = (
                values[selected_positions]
            )

            # ------------------------------------------------
            # Convert global IDs to local IDs
            # ------------------------------------------------

            local_rows = torch.tensor(
                [
                    node_mapping[int(node_id)]
                    for node_id
                    in selected_global_rows.tolist()
                ],
                dtype=torch.long
            )

            # ------------------------------------------------
            # Build small sparse matrix
            # ------------------------------------------------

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

            # ------------------------------------------------
            # Convert ONLY small SEAL subgraph to dense
            # ------------------------------------------------

            x = x.to_dense()

    else:

        x = data.x[subset]

    # --------------------------------------------------------
    # 5. CREATE SUBGRAPH DATA OBJECT
    # --------------------------------------------------------

    subgraph = Data(
        x=x,
        edge_index=subgraph_edge_index,
        num_nodes=len(subset)
    )

    # --------------------------------------------------------
    # 6. SOURCE / TARGET LOCAL IDs
    # --------------------------------------------------------

    subgraph.source = int(
        mapping[0].item()
    )

    subgraph.target = int(
        mapping[1].item()
    )

    # --------------------------------------------------------
    # 7. DETERMINE WHETHER EDGE EXISTS
    #
    # Since this is a positive test edge, it was removed
    # from the training graph.
    #
    # Therefore the source-target edge should NOT appear
    # inside the extracted training subgraph.
    # --------------------------------------------------------

    edge_exists = False

    src_local = subgraph.source
    dst_local = subgraph.target

    for i in range(
        subgraph_edge_index.shape[1]
    ):

        u = int(
            subgraph_edge_index[0, i].item()
        )

        v = int(
            subgraph_edge_index[1, i].item()
        )

        if (
            (u == src_local and v == dst_local)
            or
            (u == dst_local and v == src_local)
        ):

            edge_exists = True
            break

    # --------------------------------------------------------
    # 8. SEAL LABEL
    #
    # This test edge is a positive link.
    # --------------------------------------------------------

    subgraph.y = torch.tensor(
        [1],
        dtype=torch.float
    )

    # --------------------------------------------------------
    # 9. PRINT SUMMARY
    # --------------------------------------------------------

    print("\n----------- SEAL SUBGRAPH -----------")

    print(
        f"Number of subgraph nodes : "
        f"{subgraph.num_nodes}"
    )

    print(
        f"Number of subgraph edges : "
        f"{subgraph.edge_index.shape[1]}"
    )

    print(
        f"Feature dimension        : "
        f"{subgraph.x.shape[1]}"
    )

    print(
        f"Feature shape            : "
        f"{tuple(subgraph.x.shape)}"
    )

    print(
        f"Source local ID          : "
        f"{subgraph.source}"
    )

    print(
        f"Target local ID          : "
        f"{subgraph.target}"
    )

    print(
        f"Edge present in training "
        f"subgraph : {edge_exists}"
    )

    print(
        f"SEAL label               : "
        f"{int(subgraph.y.item())}"
    )

    print("-------------------------------------")

    return subgraph


# ============================================================
# MAIN TEST
# ============================================================

if __name__ == "__main__":

    print("\n========================================")
    print("        SEAL SUBGRAPH EXTRACTION")
    print("========================================")

    # --------------------------------------------------------
    # 1. LOAD DEEZER
    # --------------------------------------------------------

    data = load_deezer()

    print("\nDataset loaded successfully! ✅")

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
        f"Training edges : "
        f"{data.train_pos_edge_index.shape[1]}"
    )

    print(
        f"Validation edges : "
        f"{data.val_pos_edge_index.shape[1]}"
    )

    print(
        f"Test edges : "
        f"{data.test_pos_edge_index.shape[1]}"
    )

    # --------------------------------------------------------
    # 3. SELECT FIRST POSITIVE TEST EDGE
    # --------------------------------------------------------

    src = int(
        data.test_pos_edge_index[0, 0].item()
    )

    dst = int(
        data.test_pos_edge_index[1, 0].item()
    )

    # --------------------------------------------------------
    # 4. EXTRACT 2-HOP SEAL SUBGRAPH
    # --------------------------------------------------------

    subgraph = extract_seal_subgraph(
        data=data,
        src=src,
        dst=dst,
        num_hops=2
    )

    # --------------------------------------------------------
    # 5. FINAL SUCCESS
    # --------------------------------------------------------

    print("\n========================================")
    print("       SEAL EXTRACTION COMPLETED")
    print("========================================")

    print(
        f"Subgraph nodes    : "
        f"{subgraph.num_nodes}"
    )

    print(
        f"Subgraph edges    : "
        f"{subgraph.edge_index.shape[1]}"
    )

    print(
        f"Subgraph features : "
        f"{tuple(subgraph.x.shape)}"
    )

    print(
        "\nSEAL subgraph extraction "
        "completed successfully! ✅"
    )