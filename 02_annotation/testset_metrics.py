"""Independent test set (revision R1): agreement and classifier performance (Table 4, Table S4 panel C).

test_set_labels.csv: 300 reviews drawn from the classified corpus, 50 per predicted class, excluding
any text identical to a gold-standard review. A and B = independent labels of two annotators
(codebook v2); gold = A where A and B agree, otherwise the label chosen by a third adjudicator who
did not see the model's predictions; pred = RoBERTa prediction. Review text is not redistributed.
Precision is estimated within each predicted-class stratum; recall, F1, accuracy and kappa are
reweighted by the share of each predicted class in the full corpus.
Usage: python testset_metrics.py   (run from this folder)
"""
import os
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score as K
HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(HERE, "test_set_labels.csv"))
corp = pd.read_csv(os.path.join(HERE, "..", "03_classification", "corpus_predictions_v2.csv"))
hv = lambda s: s.isin([3, 5]).astype(int)
y, p = d.gold, d.pred
w = d.pred.map(corp.pred.value_counts(normalize=True) / d.pred.value_counts(normalize=True))
print(f"Annotators A-B: agree {(d.A == d.B).sum()}/{len(d)}, kappa {K(d.A, d.B):.2f}, index-distinction kappa {K(hv(d.A), hv(d.B)):.2f}")
names = ["Uncategorized", "Luxury & High-End", "Relaxation & Leisure", "Adventure & Exploration", "Budget & Backpacking", "Cultural Immersion"]
rows = []
for c in range(6):
    tp = np.average((y == c) & (p == c), weights=w); fp = np.average((y != c) & (p == c), weights=w); fn = np.average((y == c) & (p != c), weights=w)
    P, R = tp / (tp + fp), tp / (tp + fn); rows.append((names[c], P, R, 2 * P * R / (P + R)))
T = pd.DataFrame(rows, columns=["class", "precision", "recall", "f1"]).round(2)
print(T.to_string(index=False))
print("macro", T[["precision", "recall", "f1"]].mean().round(2).to_dict())
print(f"accuracy {np.average(y == p, weights=w):.2f}, kappa {K(y, p, sample_weight=w):.2f}")
tp = np.average((hv(y) == 1) & (hv(p) == 1), weights=w); fp = np.average((hv(y) == 0) & (hv(p) == 1), weights=w); fn = np.average((hv(y) == 1) & (hv(p) == 0), weights=w)
print(f"index distinction: precision {tp/(tp+fp):.2f}, recall {tp/(tp+fn):.2f}, F1 {2*tp/(2*tp+fp+fn):.2f}, kappa {K(hv(y), hv(p), sample_weight=w):.2f}")
print(f"index-relevant share: predicted {np.average(hv(p), weights=w)*100:.1f}%, adjudicated {np.average(hv(y), weights=w)*100:.1f}%")
print(pd.crosstab(y, p, rownames=["adjudicated"], colnames=["predicted"]))
