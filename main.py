import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import VGAE, GCNConv
from torch_geometric.utils import train_test_split_edges

import pandas as pd
import networkx as nx

# =========================
# PART 1: GNN MODEL (VGAE)
# =========================

print("\n=== TRAINING GNN MODEL (VGAE) ===\n")

# Load dataset
dataset = Planetoid(root='data/Cora', name='Cora')
data = dataset[0]

# Split edges
data = train_test_split_edges(data)

# Encoder
class Encoder(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, 2 * out_channels)
        self.conv_mu = GCNConv(2 * out_channels, out_channels)
        self.conv_logstd = GCNConv(2 * out_channels, out_channels)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        return self.conv_mu(x, edge_index), self.conv_logstd(x, edge_index)

# Model
model = VGAE(Encoder(dataset.num_features, 16))
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# Train
def train():
    model.train()
    optimizer.zero_grad()
    z = model.encode(data.x, data.train_pos_edge_index)
    loss = model.recon_loss(z, data.train_pos_edge_index)
    loss += (1 / data.num_nodes) * model.kl_loss()
    loss.backward()
    optimizer.step()
    return loss.item()

# Test
def test():
    model.eval()
    with torch.no_grad():
        z = model.encode(data.x, data.train_pos_edge_index)
    auc, ap = model.test(z, data.test_pos_edge_index, data.test_neg_edge_index)
    return auc, ap

# Training loop
for epoch in range(1, 51):
    loss = train()
    if epoch % 10 == 0:
        auc, ap = test()
        print(f"Epoch {epoch}, Loss: {loss:.4f}, AUC: {auc:.4f}, AP: {ap:.4f}")

print("\nGNN Training Complete!\n")

# =========================
# PART 2: FRIEND RECOMMENDATION (CUSTOM DATA)
# =========================

print("=== REAL-TIME FRIEND RECOMMENDATION ===\n")

# Load custom dataset
df = pd.read_csv("data/edges.csv")

# Create graph
G = nx.from_pandas_edgelist(df, 'source', 'target')

# Convert to adjacency matrix
adj_matrix = nx.to_numpy_array(G)

# Recommendation using adjacency
def recommend_friends(node, top_k=3):
    scores = adj_matrix[node]
    recommended = scores.argsort()[::-1]

    final = []
    for r in recommended:
        if r != node and adj_matrix[node][r] == 0:
            final.append(int(r))
        if len(final) == top_k:
            break
    return final

user = 1
print(f"User {user} current connections: {list(G.neighbors(user))}")
print(f"VGAE-style recommendations for User {user}: {recommend_friends(user)}")

# =========================
# PART 3: SEAL-STYLE STRUCTURAL METHOD
# =========================

print("\n=== SEAL-STYLE STRUCTURAL PREDICTION ===\n")

def seal_score(G, node, top_k=3):
    scores = {}
    for other in G.nodes():
        if other != node and not G.has_edge(node, other):
            # Common neighbors
            common = len(list(nx.common_neighbors(G, node, other)))
            scores[other] = common

    # Sort by score
    sorted_nodes = sorted(scores, key=scores.get, reverse=True)
    return sorted_nodes[:top_k]

print(f"SEAL-style recommendations for User {user}: {seal_score(G, user)}")