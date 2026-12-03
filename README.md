# Social Network Privacy & Re-identification

How much can an *anonymized* social graph still reveal? This project measures three kinds of leakage on a 526-node
Google+ ego-network subgraph: hidden **friendships**, hidden **attributes**, and hidden **identities**.

Course project for Social Computing (team "404 Social Not Found").

| Question | Method | Result |
|---|---|---|
| Can hidden friendships be recovered? | Jaccard and Adamic-Adar link prediction | 32-53% of hidden edges recovered (top-K), ROC-AUC 0.82-0.86 |
| Can a hidden attribute be inferred from friends? | Neighbour majority vote | 74.5-80.8% accuracy, even with 70% of values masked |
| Can anonymous users be re-identified with a few known seeds? | Seed propagation on neighbour overlap | 93.5-94.9% top-1 with 5-15% seeds |
| Can they be re-identified with no seeds? | Structural fingerprint vs. independent embeddings | 99.2% top-1 vs. 0.38% top-1 |

## Data

Google+ ego-networks from the [Stanford SNAP circles dataset](https://snap.stanford.edu/data/ego-Gplus.html)
(`.edges`, `.feat`, `.featnames`). The raw files are not in this repository.

1. **Clean** (`src/clean_data.py`): merge every `.edges` file into `clean_edges.csv` and every `.feat` file into
   `clean_features.csv`; drop duplicate edges and nodes, and feature columns that are all zero.
2. **Build graphs** (`src/build_graphs.py`): build the full NetworkX graph with node attributes, then write an
   anonymized copy (node IDs replaced by a random permutation of `0..N-1`) and a partial copy with 30% of edges removed.
3. **Subgraph**: a 2-hop BFS expansion from a seed node, stopped at about 500-550 nodes, gives the **526-node,
   35,410-edge** graph used in every experiment below. It is anonymized the same way, and the true mapping is kept
   (`sub_true_mapping.pkl`) so results can be scored. The extraction script is not included in this repository.

The clustering coefficients of the subgraph are high (mostly 0.4-0.7):

![Clustering coefficient distribution](figures/clustering_coefficient.jpg)

## 1. Hidden friendship inference

Hide 20%, 50% or 70% of edges, score every non-edge of the remaining graph, and take the top K pairs, where K is the
number of hidden edges. Accuracy is the share of those K pairs that are real hidden edges (precision = recall = TP / K).

![Link prediction accuracy](figures/link_prediction_accuracy.png)

| Hidden | Jaccard | Adamic-Adar | ROC-AUC (Adamic-Adar) |
|---|---|---|---|
| 20% | 0.323 | 0.388 | 0.855 |
| 50% | 0.448 | 0.515 | 0.845 |
| 70% | 0.438 | 0.533 | 0.819 |

The 50% row is the mean of two runs (`results/link_prediction_results.csv` has both).

Top-K accuracy rises with the hidden fraction because K grows with it, so the three columns are not directly
comparable. The ROC curves (positives against all true non-edges) are the like-for-like view and decline steadily as
more edges are hidden:

![Link prediction ROC](figures/link_prediction_roc.jpg)

Code: `src/link_prediction.py`.

## 2. Attribute inference (shadow profiling)

Pick one attribute, hide it for 10-70% of the nodes that have it, and predict each hidden value as the majority value
among that node's visible neighbours (global majority if it has none).

![Attribute inference accuracy](figures/feature_inference_accuracy.png)

| Hidden | 10% | 30% | 50% | 70% |
|---|---|---|---|---|
| Accuracy | 0.8077 | 0.7452 | 0.7605 | 0.7853 |

The result is for a single attribute and a single random mask per level, so differences of a few points between
levels are within noise. The script for this experiment is not included in this repository.

## 3. Identity re-identification

### Seed-based propagation

The attacker knows the true identity of 5%, 10% or 15% of the anonymized nodes. Each unmatched node is then assigned
to the original node whose neighbourhood contains the most of its already-matched neighbours, repeating until no
more matches are made.

![Seed-based re-identification](figures/seed_reid_accuracy.png)

| Seeds | 5% | 10% | 15% |
|---|---|---|---|
| Top-1 accuracy | 0.9354 | 0.9468 | 0.9487 |

Accuracy is over all 526 nodes, so the seeds themselves count as correct. Code: `src/seed_reid.py`.

### Structural fingerprint vs. embeddings

Without seeds, each anonymized node is matched against every original node, either by structural features (degree,
clustering coefficient, neighbour Jaccard) or by cosine similarity between random-walk embeddings (uniform walks
plus Word2Vec, i.e. DeepWalk-style) trained separately on each graph.

![Structural vs embedding re-identification](figures/reid_method_comparison.png)

| | Top-1 | Top-3 | Top-5 |
|---|---|---|---|
| Structural | 99.24% | 99.81% | 100.00% |
| Embeddings | 0.38% | 0.95% | 1.33% |

Embeddings trained independently on the two graphs live in unrelated vector spaces, so their cosine similarity says
nothing about identity; that is why they sit at chance level (1/526 is 0.19%).

The same pipeline on a larger Facebook ego network (1,247 nodes, 20,668 edges) is much less successful:

| Dataset | Nodes | Edges | Structural top-1 / top-3 / top-5 | Embedding top-1 |
|---|---|---|---|---|
| Google+ subgraph | 526 | 35,410 | 99.24% / 99.81% / 100.00% | 0.38% |
| Facebook ego network | 1,247 | 20,668 | 75.06% / 86.85% / 90.06% | about 0.1% |

Code: `notebooks/reid_pipeline.ipynb` (written for the Facebook table; the reports describe the same method for the
Google+ subgraph). Reports: `reports/`.

## Reading the re-identification numbers

* **The anonymized graph is an exact relabelling of the original.** No noise, no missing edges, no extra nodes.
  The structural and seed attacks therefore measure how identifying structure is when the attacker holds the
  original graph, an upper bound rather than what a realistic release would give.
* **In the notebook, the Jaccard term is always zero.** It compares neighbour sets from the anonymized graph
  (`x1`, `x2`, ...) with neighbour sets from the original graph (real IDs); the two label spaces never overlap, so the
  intersection is empty. The structural score is therefore driven by degree and clustering coefficient. On a synthetic
  526-node graph of similar density the same code gives identical accuracy with and without the Jaccard term.
  Making Jaccard useful needs an alignment between the graphs, which is what the seed attack provides.
* The earlier blind baselines (plain degree matching, neighbour Jaccard, embeddings) were exploratory; only the
  numbers above are reported.

## Repository layout

```
src/
  clean_data.py        merge and clean the raw SNAP files
  build_graphs.py      graph construction, anonymized and partial copies
  link_prediction.py   hidden-edge recovery and ROC curves
  seed_reid.py         seed-based propagation attack
  plot_results.py      redraws the charts in figures/ from results/
notebooks/reid_pipeline.ipynb   structural vs embedding re-identification
results/                        CSVs behind every number and chart
figures/                        charts
reports/                        written reports (PDF)
```

## Running

```bash
pip install -r requirements.txt
python src/clean_data.py          # run from the folder holding the SNAP files
python src/build_graphs.py
python src/link_prediction.py     # needs subgraph.gpickle
python src/seed_reid.py           # needs subgraph.gpickle, subgraph_anonymized.gpickle, sub_true_mapping.pkl
python src/plot_results.py        # redraws figures/ from results/
```

## Takeaways

* Hiding a friendship, an attribute or a name is not enough: the surrounding network gives each of them away.
* In a dense, highly clustered neighbourhood, structure alone is nearly a unique fingerprint.
* Defences have to work on the graph itself (edge perturbation, differential privacy for graphs, limiting what is released).
