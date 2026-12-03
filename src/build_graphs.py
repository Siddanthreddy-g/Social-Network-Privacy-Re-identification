"""Build the attributed NetworkX graph, then save an anonymized copy and a partial copy.

Inputs: clean_edges.csv, clean_features.csv.
Outputs: graph_original.gpickle, graph_anonymized.gpickle, graph_partial.gpickle.
"""

import pickle

import networkx as nx
import pandas as pd
import tqdm

edges = pd.read_csv("clean_edges.csv")
print(f"Loaded edges: {len(edges)}")
features = pd.read_csv("clean_features.csv")
print(f"Loaded features: {len(features)}")

G_original = nx.from_pandas_edgelist(edges, "source", "target")
print(f"Original graph nodes: {len(G_original.nodes())}, edges: {len(G_original.edges())}")

# add attributes - more efficient method
print("Adding node attributes...")
features_dict = features.set_index("node_id").to_dict("index")
# Only add attributes for nodes that exist in the graph
graph_nodes = set(G_original.nodes())
filtered_features = {node: attrs for node, attrs in features_dict.items() if node in graph_nodes}
nx.set_node_attributes(G_original, filtered_features)
print(f"Original graph built with {len(filtered_features)} nodes having attributes")

# Save original graph first, then we can work in-place
print("\nSaving original graph...")
with open("graph_original.gpickle", "wb") as f:
    pickle.dump(G_original, f)
print("Saved: graph_original.gpickle")

# anonymous
import random

print("\nCreating anonymized graph...")
nodes = list(G_original.nodes())
random_ids = list(range(len(nodes)))
random.shuffle(random_ids)

mapping = dict(zip(nodes, random_ids))

# Relabel in place to save memory
nx.relabel_nodes(G_original, mapping, copy=False)
print("Anonymized graph created")

# Save anonymized graph
with open("graph_anonymized.gpickle", "wb") as f:
    pickle.dump(G_original, f)
print("Saved: graph_anonymized.gpickle")

# Now modify for partial graph (working on same object)
print("\nCreating partially reduced graph...")
remove_fraction = 0.3  # remove 30% randomly

edges_to_remove = int(len(G_original.edges()) * remove_fraction)
edges_list = list(G_original.edges())

print(f"Removing {edges_to_remove} edges...")
for edge in random.sample(edges_list, edges_to_remove):
    G_original.remove_edge(*edge)
print("Edges removed")

# remove attributes partially
print("Removing attributes...")
for node in G_original.nodes():
    attrs = G_original.nodes[node]
    keys_to_remove = list(attrs.keys())[:5]
    for key in keys_to_remove:
        del attrs[key]
print("Attributes reduced")

# Save partial graph
with open("graph_partial.gpickle", "wb") as f:
    pickle.dump(G_original, f)
print("Saved: graph_partial.gpickle")

print("\nAll graphs saved successfully!")
