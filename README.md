# GNN-Based Link Prediction in Social Networks

## 1. Project Overview

Social networking platforms allow users to connect and interact with one another. These platforms can be represented as graphs, where users are represented as nodes and their relationships are represented as edges.

**Link Prediction** is the task of identifying potential future connections between nodes in a graph.

This project implements a Graph Neural Network (GNN)-based approach to predict potential links in social networks. It uses three deep learning models: Graph Convolutional Network (GCN), GraphSAGE, and Graph Attention Network (GAT).

The project also provides an interactive web application that allows users to explore link predictions, visualize network connections, and compare model performance.

## 2. Project Objectives

- Predict potential relationships between users in social networks.
- Apply Graph Neural Networks to link prediction.
- Implement and compare GCN, GraphSAGE, and GAT models.
- Generate node embeddings to represent graph structures.
- Recommend potential connections using trained models.
- Develop an interactive web application for visualization and evaluation.

## 3. Models Implemented

### Graph Convolutional Network (GCN)

GCN learns node representations by aggregating information from neighboring nodes in a graph.

### GraphSAGE

GraphSAGE generates node embeddings by sampling and aggregating information from neighboring nodes.

### Graph Attention Network (GAT)

GAT uses an attention mechanism to assign different importance to neighboring nodes while learning node representations.

## 4. Dataset

The project uses the **Deezer Europe Social Network Dataset**.

- Number of nodes: 28,281
- Number of edges: 92,752
- Number of node features: 31,241

The dataset represents a social network in which nodes correspond to users and edges represent their relationships.

The project also includes the Cora dataset for graph-based experiments.

## 5. Model Performance

The trained models were evaluated using ROC-AUC and Average Precision.

| Model | ROC-AUC | Average Precision |
|---|---:|---:|
| GCN | 0.8918 | 0.8896 |
| GraphSAGE | 0.8615 | 0.8531 |
| GAT | 0.8620 | 0.8504 |

**Observation:** GCN achieved the highest ROC-AUC and Average Precision among the three evaluated models.

The models were trained for 30 epochs using a fixed random seed.

## 6. Key Features

- Interactive Flask-based web application.
- Link prediction using trained GNN models.
- Top-five potential connection recommendations.
- Comparison of GCN, GraphSAGE, and GAT.
- Model performance visualization.
- Interactive graph visualization.
- Pre-trained model checkpoints for prediction.

## 7. Technologies Used

**Programming Language**
- Python

**Deep Learning and Machine Learning**
- PyTorch
- PyTorch Geometric
- Scikit-learn

**Backend**
- Flask

**Data Processing**
- NumPy
- Pandas
- NetworkX

**Visualization**
- PyVis
- HTML
- CSS
- JavaScript

## 8. Project Structure

```text
gnn-link-prediction/
│
├── app/
│   ├── app.py
│   ├── static/
│   └── templates/
│
├── data/
│   ├── Cora/
│   ├── Deezer/
│   └── edges.csv
│
├── experiments/
│   ├── dataset_loader.py
│   ├── edge_split.py
│   ├── evaluate_models.py
│   ├── gcn_model.py
│   ├── graphsage_model.py
│   ├── gat_model.py
│   ├── train_gcn.py
│   ├── train_graphsage.py
│   ├── train_gat.py
│   ├── train_seal.py
│   └── train_vgae.py
│
├── lib/
│
├── models/
│   ├── gcn_deezer.pt
│   ├── graphsage_deezer.pt
│   └── gat_deezer.pt
│
├── results/
│   ├── gcn_metrics.json
│   ├── graphsage_metrics.json
│   └── gat_metrics.json
│
├── main.py
├── requirements.txt
└── README.md
```

## 9. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/njaishruthi/gnn-link-prediction.git
cd gnn-link-prediction
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate
```

### Step 4: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
python app/app.py
```

### Step 6: Open in Browser

Visit:

http://127.0.0.1:5000/

## 10. Application Modules

- **Home:** Explore the link prediction application and potential user connections.
- **Model Comparison:** Compare the performance of GCN, GraphSAGE, and GAT.
- **Graph Visualization:** Explore the social network graph and its connections.

## 11. Future Enhancements

- Explore additional Graph Neural Network architectures.
- Improve link prediction performance.
- Support larger social network datasets.
- Enhance interactive graph visualization.
- Deploy the application for online access.

## 12. Conclusion

This project demonstrates the application of Graph Neural Networks to link prediction in social networks. By implementing and comparing GCN, GraphSAGE, and GAT, the system explores different graph representation learning techniques to identify potential relationships between users.

The interactive web application makes it easier to explore predictions, visualize graph connections, and understand model performance.

---

**Project Domain:** Deep Learning | Graph Neural Networks | Social Network Analysis | Link Prediction