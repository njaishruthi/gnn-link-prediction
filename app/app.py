
import sys
import json
import random
from pathlib import Path

import torch
import networkx as nx
from flask import Flask, render_template, request, redirect, url_for
from torch_geometric.utils import train_test_split_edges
from pyvis.network import Network


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = BASE_DIR / "app"
EXPERIMENTS_DIR = BASE_DIR / "experiments"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
STATIC_DIR = APP_DIR / "static"

STATIC_DIR.mkdir(parents=True, exist_ok=True)

# IMPORTANT: Add both paths for Python imports
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(EXPERIMENTS_DIR))

app = Flask(
    __name__,
    template_folder=str(APP_DIR / "templates"),
    static_folder=str(STATIC_DIR)
)

DEVICE = torch.device("cpu")
TOP_K = 5

torch.manual_seed(42)
random.seed(42)


# ============================================================
# IMPORT DATASET LOADER AND MODEL ARCHITECTURES
# ============================================================

from experiments.dataset_loader import load_deezer
from experiments.gcn_model import SparseFeatureProjector, GCNEncoder
from experiments.graphsage_model import GraphSAGEEncoder
from experiments.gat_model import GATEncoder


# ============================================================
# GLOBAL VARIABLES
# ============================================================

DATA = None
NUM_NODES = 0
TRAIN_EDGE_INDEX = None

G = nx.Graph()

MODEL_EMBEDDINGS = {}
MODEL_METRICS = {}


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset():

    global DATA
    global NUM_NODES
    global TRAIN_EDGE_INDEX
    global G

    print("\nLoading Deezer Europe dataset...")

    torch.manual_seed(42)

    DATA = load_deezer()

    NUM_NODES = DATA.num_nodes

    split_data = DATA.clone()

    train_test_split_edges(
        split_data,
        val_ratio=0.10,
        test_ratio=0.10
    )

    TRAIN_EDGE_INDEX = split_data.train_pos_edge_index

    G = nx.Graph()
    G.add_nodes_from(range(NUM_NODES))

    edges = TRAIN_EDGE_INDEX.t().tolist()
    G.add_edges_from(edges)

    print("Dataset loaded successfully.")
    print("Number of nodes:", NUM_NODES)
    print("Training graph edges:", G.number_of_edges())


# ============================================================
# LOAD TRAINED GNN MODELS
# ============================================================

def load_trained_models():

    global MODEL_EMBEDDINGS

    print("\nLoading trained GNN models...")

    checkpoint_files = {
        "GCN": MODELS_DIR / "gcn_deezer.pt",
        "GraphSAGE": MODELS_DIR / "graphsage_deezer.pt",
        "GAT": MODELS_DIR / "gat_deezer.pt"
    }

    for model_name, checkpoint_path in checkpoint_files.items():

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=True
        )

        input_dim = checkpoint["input_dim"]
        projected_dim = checkpoint["projected_dim"]
        hidden_dim = checkpoint["hidden_dim"]
        embedding_dim = checkpoint["embedding_dim"]

        projector = SparseFeatureProjector(
            input_dim,
            projected_dim
        ).to(DEVICE)

        projector.load_state_dict(
            checkpoint["projector_state_dict"]
        )

        if model_name == "GCN":

            model = GCNEncoder(
                input_dim=projected_dim,
                hidden_dim=hidden_dim,
                embedding_dim=embedding_dim
            ).to(DEVICE)

            model.load_state_dict(
                checkpoint["model_state_dict"]
            )

        elif model_name == "GraphSAGE":

            model = GraphSAGEEncoder(
                input_dim=projected_dim,
                hidden_dim=hidden_dim,
                embedding_dim=embedding_dim
            ).to(DEVICE)

            model.load_state_dict(
                checkpoint["graphsage_state_dict"]
            )

        else:

            attention_heads = checkpoint.get(
                "attention_heads", 2
            )

            model = GATEncoder(
                input_dim=projected_dim,
                hidden_dim=hidden_dim,
                embedding_dim=embedding_dim,
                heads=attention_heads
            ).to(DEVICE)

            model.load_state_dict(
                checkpoint["gat_state_dict"]
            )

        projector.eval()
        model.eval()

        with torch.no_grad():

            features = DATA.x.to(DEVICE)
            edge_index = TRAIN_EDGE_INDEX.to(DEVICE)

            projected_features = projector(features)

            embeddings = model(
                projected_features,
                edge_index
            )

        MODEL_EMBEDDINGS[model_name] = embeddings.cpu()

        print(
            f"{model_name} loaded successfully. "
            f"Embedding shape: {tuple(embeddings.shape)}"
        )

        del projector
        del model
        del checkpoint

    print("\nAll three trained models loaded successfully.")


# ============================================================
# LOAD MODEL EVALUATION METRICS
# ============================================================

def load_model_metrics():

    metrics = {}

    metric_files = {
        "GCN": RESULTS_DIR / "gcn_metrics.json",
        "GraphSAGE": RESULTS_DIR / "graphsage_metrics.json",
        "GAT": RESULTS_DIR / "gat_metrics.json"
    }

    for model_name, metric_path in metric_files.items():

        if metric_path.exists():

            with open(metric_path, "r", encoding="utf-8") as file:
                metrics[model_name] = json.load(file)

        else:
            print("Metric file not found:", metric_path)

    return metrics


# ============================================================
# GENERATE LINK RECOMMENDATIONS
# ============================================================

def recommend_links(user_id, model_name):

    embeddings = MODEL_EMBEDDINGS[model_name]

    user_embedding = embeddings[user_id]

    scores = torch.matmul(
        embeddings,
        user_embedding
    )

    scores = torch.sigmoid(scores)

    scores[user_id] = -1

    existing_neighbors = set(G.neighbors(user_id))

    for neighbor in existing_neighbors:
        scores[neighbor] = -1

    k = min(TOP_K, NUM_NODES)

    top_scores, top_nodes = torch.topk(
        scores,
        k=k
    )

    recommendations = []

    for node, score in zip(
        top_nodes.tolist(),
        top_scores.tolist()
    ):

        if score < 0:
            continue

        recommendations.append({
            "node": int(node),
            "score": round(float(score) * 100, 2)
        })

    return recommendations


# ============================================================
# GENERATE GRAPH HTML
# ============================================================

def create_graph(user_id, recommendations):

    graph_path = STATIC_DIR / "graph.html"

    net = Network(
        height="650px",
        width="100%",
        bgcolor="#0f172a",
        font_color="white",
        directed=False
    )

    net.barnes_hut(
        gravity=-3000,
        central_gravity=0.3,
        spring_length=100,
        spring_strength=0.04,
        damping=0.09
    )

    net.add_node(
        user_id,
        label=f"User {user_id}",
        color="#ef4444",
        size=30
    )

    existing_neighbors = list(G.neighbors(user_id))[:35]

    for neighbor in existing_neighbors:

        net.add_node(
            neighbor,
            label=f"User {neighbor}",
            color="#9ca3af",
            size=15
        )

        net.add_edge(
            user_id,
            neighbor,
            color="#ffffff"
        )

    model_colors = {
        "GCN": "#22d3ee",
        "GraphSAGE": "#22c55e",
        "GAT": "#f97316"
    }

    for model_name, rec_list in recommendations.items():

        for rec in rec_list:

            recommended_node = rec["node"]

            if recommended_node == user_id:
                continue

            net.add_node(
                recommended_node,
                label=f"User {recommended_node}",
                color=model_colors[model_name],
                size=22
            )

            if not G.has_edge(user_id, recommended_node):

                net.add_edge(
                    user_id,
                    recommended_node,
                    color=model_colors[model_name],
                    width=3,
                    dashes=True
                )

    net.save_graph(str(graph_path))

    return graph_path


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    error = None

    if request.method == "POST":

        try:

            entered_id = (
                request.form.get("node_id")
                or request.form.get("user_id")
                or request.form.get("user")
            )

            if entered_id is None or entered_id.strip() == "":
                raise ValueError("Please enter a node ID.")

            user_id = int(entered_id)

            if user_id < 0 or user_id >= NUM_NODES:

                raise ValueError(
                    f"Enter a node ID between 0 and {NUM_NODES - 1}."
                )

            connections = sorted(
                list(G.neighbors(user_id))
            )

            recommendations = {}

            for model_name in ["GCN", "GraphSAGE", "GAT"]:

                recommendations[model_name] = recommend_links(
                    user_id,
                    model_name
                )

            result = {
                "user": user_id,
                "connections": connections,
                "recommendations": recommendations
            }

            create_graph(
                user_id,
                recommendations
            )

        except ValueError as exc:

            error = str(exc)

        except Exception as exc:

            print("Recommendation error:", exc)
            error = "Something went wrong while generating recommendations."

    return render_template(
        "index.html",
        num_nodes=NUM_NODES,
        result=result,
        error=error,
        model_metrics=MODEL_METRICS
    )


# ============================================================
# MODEL COMPARISON PAGE
# ============================================================

@app.route("/model-comparison")
def model_comparison():

    return render_template(
        "model_comparison.html",
        model_metrics=MODEL_METRICS
    )


# ============================================================
# GRAPH PAGE
# ============================================================

@app.route("/graph")
def graph():

    graph_path = STATIC_DIR / "graph.html"

    if not graph_path.exists():
        return redirect(url_for("home"))

    return render_template("graph_page.html")


# ============================================================
# APPLICATION STARTUP
# ============================================================

if __name__ == "__main__":

    print("========================================")
    print(" GNN-BASED LINK PREDICTION SYSTEM")
    print("========================================")

    load_dataset()

    load_trained_models()

    MODEL_METRICS = load_model_metrics()

    print("\nApplication is ready.")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False
    )
