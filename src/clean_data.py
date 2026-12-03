"""Merge the raw SNAP Google+ files into clean_edges.csv and clean_features.csv.

Run from the folder that contains the .edges and .feat files.
"""

import glob

import pandas as pd

# ====== 1) LOAD ALL EDGES FILES ======

edge_files = glob.glob("**/*.edges", recursive=True)
edges_list = []

for f in edge_files:
    print(f"Loading edges from: {f}")
    df = pd.read_csv(f, sep=r"\s+", header=None, names=["source", "target"])
    edges_list.append(df)

edges = pd.concat(edges_list, ignore_index=True)

# remove duplicate edges
edges = edges.drop_duplicates()

print(f"Total edges: {len(edges)}")


# ====== 2) LOAD ALL FEATURE FILES ======


feat_files = glob.glob("**/*.feat", recursive=True)
feat_list = []

for f in feat_files:
    print(f"Loading features from: {f}")
    df = pd.read_csv(f, sep=r"\s+", header=None)
    df = df.rename(columns={0: "node_id"})  # first column = node id
    feat_list.append(df)

features = pd.concat(feat_list, ignore_index=True)

# remove duplicate nodes
features = features.drop_duplicates(subset="node_id")

print(f"Total unique nodes: {len(features)}")


# ====== 3) REMOVE USELESS FEATURE COLUMNS ======

# drop columns that are all zeros (except node_id)
feature_cols = features.columns[1:]

non_zero_cols = [c for c in feature_cols if features[c].sum() != 0]

features = features[["node_id"] + non_zero_cols]

print(f"Remaining feature columns: {len(non_zero_cols)}")


# ====== 4) SAVE CLEANED OUTPUT ======

edges.to_csv("clean_edges.csv", index=False)
features.to_csv("clean_features.csv", index=False)

print("\n✅ DONE!")
print("Saved: clean_edges.csv")
print("Saved: clean_features.csv")
