"""Hidden-edge recovery: hide a fraction of edges, score with Adamic-Adar, plot ROC curves.

Input: subgraph.gpickle. Output: link_prediction_roc.png.
"""

import pickle
import random

import matplotlib.pyplot as plt
import networkx as nx
from sklearn.metrics import auc, roc_curve
from tqdm import tqdm

# ===============================
# STEP 1 — LOAD DATA
# ===============================

with open("subgraph.gpickle", "rb") as f:
    G = pickle.load(f)

print(f"✅ Loaded graph: {len(G.nodes())} nodes, {len(G.edges())} edges")

# Define the True Negative set (Edges that NEVER exist in the real graph)
# We calculate this ONCE using the full graph G.
# These are the "Wrong Answers" the model must avoid.
true_non_edges = list(nx.non_edges(G))

# For speed, if graph is huge, we might sample.
# But for 526 nodes (~100k non-edges), we use ALL of them for accuracy.
neg_samples = true_non_edges

print(f"✅ defined {len(neg_samples)} negative samples (True Non-Edges)")

# ===============================
# STEP 2 — DEFINE FUNCTION TO GET SCORES
# ===============================


def get_scores(graph, pairs, method="adamic"):
    if method == "adamic":
        preds = nx.adamic_adar_index(graph, pairs)
    else:
        preds = nx.jaccard_coefficient(graph, pairs)

    # preds yields (u, v, score), we just want the score
    return [p[2] for p in preds]


# ===============================
# STEP 3 — RUN LOOP FOR FRACTIONS
# ===============================

fractions = [0.2, 0.5, 0.7]
plt.figure(figsize=(10, 8))

print("\n🚀 Starting AUC-ROC calculation...")

for frac in fractions:
    # --- A. Hide Edges ---
    edges = list(G.edges())
    random.seed(42)  # specific seed for reproducibility
    num_hide = int(len(edges) * frac)

    hidden_edges = random.sample(edges, num_hide)

    G_train = G.copy()
    G_train.remove_edges_from(hidden_edges)

    # --- B. Calculate Scores ---
    # 1. Score the POSITIVE samples (The edges we hid)
    #    We hope these get HIGH scores.
    pos_scores = get_scores(G_train, hidden_edges, method="adamic")

    # 2. Score the NEGATIVE samples (The edges that don't exist)
    #    We hope these get LOW scores.
    neg_scores = get_scores(G_train, neg_samples, method="adamic")

    # --- C. Prepare Data for ROC ---
    # Labels: 1 for Real Edge, 0 for Non-Edge
    y_true = [1] * len(pos_scores) + [0] * len(neg_scores)
    y_scores = pos_scores + neg_scores

    # --- D. Calculate ROC ---
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    print(f"   Fraction {frac}: AUC = {roc_auc:.4f}")

    # --- E. Add to Plot ---
    plt.plot(fpr, tpr, lw=2, label=f"Hide {int(frac*100)}% (AUC = {roc_auc:.4f})")

# ===============================
# STEP 4 — FINALIZE PLOT
# ===============================

plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random Guess (0.50)")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Link Prediction ROC Curves (Adamic-Adar)")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)

plt.savefig("link_prediction_roc.png")
print("\n✅ Plot saved to 'link_prediction_roc.png'")
plt.show()
