"""Seed-based re-identification: propagate matches outward from a few known identities.

Inputs: subgraph.gpickle, subgraph_anonymized.gpickle, sub_true_mapping.pkl.
Output: seed_reid_results.csv.
"""

import pickle
import random

import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm

# =========================================================
# LOAD GRAPHS + TRUE MAPPING
# =========================================================

with open("subgraph.gpickle", "rb") as f:
    G_orig = pickle.load(f)

with open("subgraph_anonymized.gpickle", "rb") as f:
    G_anon = pickle.load(f)

with open("sub_true_mapping.pkl", "rb") as f:
    mapping_real_to_anon = pickle.load(f)

# invert mapping: anon → real
mapping_anon_to_real = {v: k for k, v in mapping_real_to_anon.items()}

orig_nodes = list(G_orig.nodes())
anon_nodes = list(G_anon.nodes())

print(f"✅ Loaded {len(orig_nodes)} nodes")


# =========================================================
# HELPERS
# =========================================================


def pick_seed_nodes(fraction):
    """Pick fraction of nodes as known seeds."""
    k = int(len(anon_nodes) * fraction)
    seeds_anon = random.sample(anon_nodes, k)
    # map to real IDs
    seeds_real = [mapping_anon_to_real[a] for a in seeds_anon]
    return set(seeds_anon), dict(zip(seeds_anon, seeds_real))


def compute_best_match(a, matched, G_orig, G_anon):
    """
    For anonymized node a:
    find original node with max overlap of already-matched neighbors.
    """
    a_neigh = set(G_anon.neighbors(a))

    # count how many neighbors are already matched
    scores = {}

    for o in G_orig.nodes():
        o_neigh = set(G_orig.neighbors(o))

        # matched neighbor pairs:
        overlap = 0
        for nb in a_neigh:
            if nb in matched:
                mapped_original = matched[nb]
                if mapped_original in o_neigh:
                    overlap += 1

        scores[o] = overlap

    # pick original node with highest score
    best = max(scores, key=scores.get)
    return best


def run_seed_attack(seed_fraction):
    """Run propagation attack for one seed size."""
    print(f"\n🚀 Running with seed fraction = {seed_fraction*100:.0f}%")

    seeds_anon, initial_matches = pick_seed_nodes(seed_fraction)

    matched = dict(initial_matches)  # anon → real
    unmatched = [a for a in anon_nodes if a not in matched]

    # propagate until no change
    progress = True
    while progress and unmatched:
        progress = False
        newly_matched = []

        for a in unmatched:
            best_o = compute_best_match(a, matched, G_orig, G_anon)

            # assign if not already taken
            if best_o not in matched.values():
                matched[a] = best_o
                newly_matched.append(a)
                progress = True

        # remove assigned nodes
        unmatched = [a for a in unmatched if a not in newly_matched]

    # evaluate Top-1 accuracy
    correct = 0
    total = len(anon_nodes)

    for a in anon_nodes:
        if a in matched:
            if matched[a] == mapping_anon_to_real[a]:
                correct += 1

    acc = correct / total
    print(f"✅ Accuracy: {acc:.4f} ({correct}/{total})")

    return acc


# =========================================================
# RUN EXPERIMENT
# =========================================================

seed_fracs = [0.05, 0.10, 0.15]
results = []

for frac in seed_fracs:
    acc = run_seed_attack(frac)
    results.append({"seed_fraction": frac, "accuracy": acc})

df = pd.DataFrame(results)
df.to_csv("seed_reid_results.csv", index=False)

print("\n🎉 DONE — saved to seed_reid_results.csv")
print(df)
