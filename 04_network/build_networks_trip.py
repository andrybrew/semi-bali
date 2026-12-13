"""Step 4 (revision). Quarterly trip-based co-visitation networks, 2019-2024 (Table 2).
Node = destination. Two destinations are linked when at least one reviewer reviewed both within
the same trip (consecutive reviews <= 7 days apart). Edge weight = number of trips in which the
pair is co-visited. Louvain (resolution 1.0, weighted): partition with the highest weighted
modularity over 100 initialisations. ARI between consecutive quarters on shared destinations."""
import os, sys, itertools
import pandas as pd, networkx as nx
from networkx.algorithms.community import louvain_communities, modularity
from sklearn.metrics import adjusted_rand_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from common_trips import load_records
REC = sys.argv[1]
os.makedirs(os.path.join(HERE, "edges_trip"), exist_ok=True)
r = load_records(REC)
r["q"] = r.date.dt.year.astype(str) + "Q" + r.date.dt.quarter.astype(str)
rows, nodes, parts = [], [], {}
for q, g in sorted(r.groupby("q")):
    G = nx.Graph(); multi = 0
    for _, h in g.groupby("trip"):
        d = sorted(h.dest.unique())
        if len(d) > 1:
            multi += 1
            for a, b in itertools.combinations(d, 2):
                G.add_edge(a, b, weight=G[a][b]["weight"] + 1 if G.has_edge(a, b) else 1)
    best = max((louvain_communities(G, weight="weight", resolution=1.0, seed=s) for s in range(100)),
               key=lambda c: modularity(G, c, weight="weight"))
    parts[q] = {n: i for i, c in enumerate(best) for n in c}
    bet = nx.betweenness_centrality(G)
    rows.append(dict(quarter=q, multi_dest_trips=multi, nodes=G.number_of_nodes(),
                     avg_degree=2 * G.number_of_edges() / G.number_of_nodes(), density=nx.density(G),
                     avg_clustering=nx.average_clustering(G), modularity_w=modularity(G, best, weight="weight"),
                     communities=len(best), max_betweenness=max(bet.values())))
    for n in G:
        nodes.append(dict(quarter=q, dest=n, degree=G.degree(n), strength=G.degree(n, weight="weight"),
                          betweenness=bet[n], community=parts[q][n]))
    nx.to_pandas_edgelist(G).rename(columns={"source": "Source", "target": "Target"}) \
      .to_csv(os.path.join(HERE, "edges_trip", f"edges_{q}.csv"), index=False)
T = pd.DataFrame(rows); qs = list(T.quarter); ari = [None]
for a, b in zip(qs, qs[1:]):
    c = sorted(set(parts[a]) & set(parts[b]))
    ari.append(adjusted_rand_score([parts[a][n] for n in c], [parts[b][n] for n in c]))
T["ari_prev"] = ari
T.round(3).to_csv(os.path.join(HERE, "table2_trip_quarterly_metrics.csv"), index=False)
pd.DataFrame(nodes).round(3).to_csv(os.path.join(HERE, "node_metrics_trip_quarterly.csv"), index=False)
print(T.round(3).to_string(index=False))
print("mean ARI 2020Q1-2024Q4:", round(T[T.quarter >= "2020Q1"].ari_prev.mean(), 3))
