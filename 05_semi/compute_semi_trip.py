"""Step 5 (revision). SEMI with trip-based structural embeddedness (Table 3, Table S1, Table S5).

S_i  = mean number of OTHER study destinations reviewed in the SAME TRIP (consecutive reviews of
       one reviewer <= 7 days apart) by visitors of destination i, calendar year 2024.
       Equivalently: node strength of i in the weighted trip co-visitation network divided by the
       number of trip-visits to i.
HV_i = share (%) of destination i's classified reviews labelled Cultural Immersion (5) or
       Adventure & Exploration (3), all years.
SEMI_i = z(HV_i) - z(S_i) (population SD). Quadrants: sign of z(HV) and z(S), i.e. split at the mean,
       consistent with the standardisation of the index. Destinations with >= 100 classified reviews.
Bootstrap: 1,000 draws (seed 42), reviews resampled within destination (HV), trip-visits resampled
       within destination (S); z and quadrant recomputed in every draw.
Usage: python compute_semi_trip.py <network_records.csv> <corpus_for_inference.csv> <corpus_predictions_v2.csv>
"""
import os, sys, itertools
import numpy as np, pandas as pd, networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from common_trips import assign_trips
REC, TXT, PRED = sys.argv[1:4]
HV_SET, MIN_N, B, SEED = (3, 5), 100, 1000, 42
QN = {"HH": "Distinctive and embedded", "HL": "Distinctive, weakly embedded",
      "LH": "Generic, embedded", "LL": "Generic, weakly embedded"}
OLD = {"HL": "Hidden gem", "HH": "Iconic anchor", "LH": "Generic hub", "LL": "Marginal"}

net = pd.read_csv(REC).dropna(subset=["reviewer_id"])
net["date"] = pd.to_datetime(net.date, utc=True, format="ISO8601")
pred = pd.read_csv(PRED).merge(pd.read_csv(TXT, usecols=["doc_id", "publishedAtDate"]), on="doc_id", validate="1:1")
pred["date"] = pd.to_datetime(pred.publishedAtDate, utc=True, format="ISO8601")
assert len(pred) == 82035

def trips_in(a, b, W=7):
    r = net[(net.date >= pd.Timestamp(a, tz="UTC")) & (net.date < pd.Timestamp(b, tz="UTC"))]
    return assign_trips(r, W).drop_duplicates(["trip", "dest"])
def k_table(t):
    return t.assign(k=t.trip.map(t.groupby("trip").dest.nunique() - 1))
S_of = lambda t: k_table(t).groupby("dest").k.mean()
HV_of = lambda p, hv=HV_SET: p.assign(h=p.pred.isin(hv)).groupby("dest").h.mean() * 100
z = lambda s: (s - s.mean()) / s.std(ddof=0)
def semi(HV, S, n, min_n=MIN_N, w=1.0, split="mean"):
    d = pd.DataFrame({"n": n, "HV": HV, "S": S}).dropna()
    d = d[d.n >= min_n].copy()
    d["zHV"], d["zS"] = z(d.HV), z(d.S)
    d["SEMI"] = w * d.zHV - d.zS
    if split == "mean": hiH, hiS = d.zHV >= 0, d.zS >= 0
    else: hiH, hiS = d.HV >= d.HV.median(), d.S >= d.S.median()
    d["qcode"] = np.where(hiH, "H", "L") + pd.Series(np.where(hiS, "H", "L"), index=d.index)
    return d
rho = lambda a, b: a.rank().corr(b.rank())

n_all = pred.groupby("dest").size()
t24 = trips_in("2024-01-01", "2025-01-01")
M = semi(HV_of(pred), S_of(t24), n_all)

# bootstrap
rng = np.random.default_rng(SEED)
kv = {d: g.k.to_numpy() for d, g in k_table(t24).groupby("dest") if d in M.index}
hv = {d: g.pred.isin(HV_SET).to_numpy() for d, g in pred.groupby("dest") if d in M.index}
sims, quads = [], []
for _ in range(B):
    HVb = pd.Series({d: rng.choice(a, a.size).mean() * 100 for d, a in hv.items()})
    Sb = pd.Series({d: rng.choice(a, a.size).mean() for d, a in kv.items()})
    Db = semi(HVb, Sb, M.n, min_n=0)
    sims.append(Db.SEMI); quads.append(Db.qcode == M.qcode)
sims, quads = pd.DataFrame(sims), pd.DataFrame(quads)
M["SEMI_lo90"], M["SEMI_hi90"] = sims.quantile(0.05), sims.quantile(0.95)
M["quadrant_stability"] = quads.mean() * 100
M["quadrant"] = M.qcode.map(QN); M["label_v1"] = M.qcode.map(OLD)
order = ["HL", "HH", "LH", "LL"]
M = M.assign(o=M.qcode.map(order.index)).sort_values(["o", "SEMI"], ascending=[True, False]).drop(columns="o")
M.round({"HV": 1, "S": 3, "zHV": 2, "zS": 2, "SEMI": 2, "SEMI_lo90": 2, "SEMI_hi90": 2, "quadrant_stability": 0}) \
 .to_csv(os.path.join(HERE, "table3_semi_trip.csv"))
print(f"destinations {len(M)}; mean HV {M.HV.mean():.1f}; mean S {M.S.mean():.3f}; Spearman(HV,S) {rho(M.HV, M.S):.2f}; "
      f"Spearman(S, 2024 trip-visits) {rho(M.S, k_table(t24).groupby('dest').size().reindex(M.index)):.2f}")
print(M[["n", "HV", "S", "SEMI", "SEMI_lo90", "SEMI_hi90", "quadrant", "label_v1", "quadrant_stability"]].round(2).to_string())

# ---------- Table S1 robustness
def compare(name, D):
    c = D.index.intersection(M.index)
    return dict(specification=name, destinations=len(D), spearman_vs_main=round(rho(D.SEMI[c], M.SEMI[c]), 2),
                same_quadrant_pct=round((D.qcode[c] == M.qcode[c]).mean() * 100), spearman_HV_S=round(rho(D.HV, D.S), 2))
def weighted_net(t):
    G = nx.Graph()
    for _, h in t.groupby("trip"):
        for a, b in itertools.combinations(sorted(h.dest.unique()), 2):
            G.add_edge(a, b, weight=G[a][b]["weight"] + 1 if G.has_edge(a, b) else 1)
    return G
G24 = weighted_net(t24)
pr = nx.pagerank(G24, weight="weight")
tsum = t24.assign(p=t24.dest.map(pr)).groupby("trip").p.sum()
S_prom = t24.assign(k=t24.trip.map(tsum) - t24.dest.map(pr)).groupby("dest").k.mean()
# reviewer-level calendar-year S (version 1 definition)
r24 = net[net.date.dt.year == 2024].drop_duplicates(["dest", "reviewer_id"])
S_year = r24.assign(k=r24.reviewer_id.map(r24.groupby("reviewer_id").dest.nunique() - 1)).groupby("dest").k.mean()
p23 = pred[pred.date >= pd.Timestamp("2023-01-01", tz="UTC")]
pal = pred[(pred.date >= pd.Timestamp("2024-01-01", tz="UTC")) & (pred.date < pd.Timestamp("2025-02-01", tz="UTC"))]
HVa = HV_of(pred)
from scipy.spatial.distance import jensenshannon
prof = pd.crosstab(pred.dest, pred.pred, normalize="index").reindex(M.index)
JS = prof.apply(lambda q: jensenshannon(q, prof.mean(), base=2), axis=1)
rows = [compare("Main: trip window 7 days, S 2024, HV all years, split at mean", M),
        compare("Quadrants split at medians", semi(HVa, S_of(t24), n_all, split="median")),
        compare("Trip window 3 days", semi(HVa, S_of(trips_in("2024-01-01", "2025-01-01", 3)), n_all)),
        compare("Trip window 14 days", semi(HVa, S_of(trips_in("2024-01-01", "2025-01-01", 14)), n_all)),
        compare("No trip window: S over calendar year 2024 (version 1)", semi(HVa, S_year, n_all)),
        compare("S weighted by PageRank of co-visited destinations", semi(HVa, S_prom, n_all)),
        compare("S = raw node strength (weighted degree)", semi(HVa, pd.Series(dict(G24.degree(weight='weight'))), n_all)),
        compare("S = weighted eigenvector centrality", semi(HVa, pd.Series(nx.eigenvector_centrality_numpy(G24, weight='weight')), n_all)),
        compare("S = weighted PageRank", semi(HVa, pd.Series(pr), n_all)),
        compare("S 2023-2024", semi(HVa, S_of(trips_in("2023-01-01", "2025-01-01")), n_all)),
        compare("HV from 2023 onwards", semi(HV_of(p23), S_of(t24), p23.groupby("dest").size())),
        compare("Aligned window: S and HV Jan 2024-Jan 2025", semi(HV_of(pal), S_of(trips_in("2024-01-01", "2025-02-01")), pal.groupby("dest").size())),
        compare("HV = Cultural Immersion only", semi(HV_of(pred, (5,)), S_of(t24), n_all)),
        compare("HV = Adventure & Exploration only", semi(HV_of(pred, (3,)), S_of(t24), n_all)),
        compare("HV adds Budget & Backpacking", semi(HV_of(pred, (3, 4, 5)), S_of(t24), n_all)),
        compare("HV excludes Uncategorized from denominator", semi(HV_of(pred[pred.pred != 0]), S_of(t24), pred[pred.pred != 0].groupby("dest").size())),
        compare("Weight on z(HV) = 0.5", semi(HVa, S_of(t24), n_all, w=0.5)),
        compare("Weight on z(HV) = 2", semi(HVa, S_of(t24), n_all, w=2.0)),
        compare("Minimum 50 classified reviews", semi(HVa, S_of(t24), n_all, min_n=50)),
        compare("HV replaced by Jensen-Shannon divergence from the mean category profile", semi(JS, S_of(t24), n_all))]
S1 = pd.DataFrame(rows)
vol = k_table(t24).groupby("dest").size()
S1.to_csv(os.path.join(HERE, "tableS1_robustness_trip.csv"), index=False)
print(S1.to_string(index=False))
print("Spearman with 2024 trip-visit volume:", {k: round(rho(v.reindex(M.index), vol.reindex(M.index)), 2) for k, v in
      {"S main": M.S, "strength": pd.Series(dict(G24.degree(weight='weight'))), "PageRank": pd.Series(pr), "S_prom": S_prom}.items()})

# ---------- Table S5: S by period
per = {"2019": ("2019-01-01", "2020-01-01"), "2020-2021": ("2020-01-01", "2022-01-01"),
       "2022-2023": ("2022-01-01", "2024-01-01"), "2024": ("2024-01-01", "2025-01-01")}
K = {p: k_table(trips_in(a, b)) for p, (a, b) in per.items()}
SP = pd.DataFrame({p: K[p].groupby("dest").k.mean() for p in per}).reindex(M.index)
summ = []
for p in per:
    arr = {d: g.k.to_numpy() for d, g in K[p].groupby("dest") if d in M.index}
    bs = pd.DataFrame([pd.Series({d: rng.choice(a, a.size).mean() for d, a in arr.items()}) for _ in range(500)])
    rel = np.median([rho(bs.iloc[i], bs.iloc[i + 1]) for i in range(0, 499, 2)])
    c = SP[[p, "2024"]].dropna().index
    summ.append(dict(period=p, destinations=int(SP[p].notna().sum()),
                     multi_destination_trip_share=round((K[p].groupby("trip").dest.nunique() > 1).mean() * 100, 1),
                     mean_S=round(SP[p].mean(), 3), sd_S=round(SP[p].std(), 3), reliability=round(rel, 2),
                     spearman_with_2024=round(rho(SP[p][c], SP["2024"][c]), 2)))
pd.DataFrame(summ).to_csv(os.path.join(HERE, "tableS5_S_by_period.csv"), index=False)
SP.round(3).to_csv(os.path.join(HERE, "tableS5b_S_by_period_destination.csv"))
print(pd.DataFrame(summ).to_string(index=False))
