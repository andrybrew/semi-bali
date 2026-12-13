# SEMI Bali: reproducibility package

Code and derived data for "The Structural–Experiential Mismatch Index: A Computational
Instrument Linking Co-visitation Networks and Transformer-Based Classification of Visitor
Reviews". Every number in Tables 2–5, Figs. 1–4 and Online Resource 1 (Tables S1–S6, Figs. S1–S4)
of the revised manuscript (R1, December 2026) is produced by the scripts below. Run the steps in
order from the repository root; each script writes its outputs next to itself.

| Step | Folder | Script | Produces |
|---|---|---|---|
| 1a | `01_data` | `prepare_data.py` | `reviews_clean.csv.gz` (148,531 unique reviews), `corpus_for_inference.csv.gz` (82,035 text-bearing reviews), `coverage_by_destination.csv` (Table S2) |
| 1b | `01_data` | `prepare_network.py` | `network_records.csv.gz` (180,664 unique reviewer–destination records) |
| 2a | `02_annotation` | `agreement.py` | Cohen's κ for gold-standard rounds 1 and 2; gold standard of 582 reviews |
| 2b | `02_annotation` | `testset_metrics.py` | Independent test set of 300 reviews: agreement and classifier performance (Table 4, Table S4 panel C) |
| 3 | `03_classification` | `classifier_v2.ipynb` | `cv_metrics_v2.json` (Table 4, Table S4), `cv_predictions_v2.csv`, `corpus_predictions_v2.csv` |
| 4 | `04_network` | `build_networks_trip.py` | `table2_trip_quarterly_metrics.csv` (Table 2), `node_metrics_trip_quarterly.csv`, `edges_trip/` |
| 5 | `05_semi` | `compute_semi_trip.py` | `table3_semi_trip.csv` (Table 3, Fig. 4), `tableS1_robustness_trip.csv` (Table S1), `tableS5_S_by_period.csv` (Table 5), `tableS5b_S_by_period_destination.csv` (Table S5) |
| 6 | `06_figures` | `make_figures_trip.py`, `fig2b.py` | Figs. 1, 3, 4, Figs. S1–S4 and the lower panel of Fig. 2 |

Commands for steps 2b and 4–6:

    python 02_annotation/testset_metrics.py
    python 04_network/build_networks_trip.py 01_data/network_records.csv.gz
    python 05_semi/compute_semi_trip.py 01_data/network_records.csv.gz 01_data/corpus_for_inference.csv.gz 03_classification/corpus_predictions_v2.csv
    python 06_figures/make_figures_trip.py
    python 06_figures/fig2b.py

`common_trips.py` (repository root) holds the trip definition shared by steps 4 and 5.

### Version 1 files
`04_network/build_networks.py`, `05_semi/compute_semi.py`, `06_figures/make_figures.py` and their
outputs (`table2_quarterly_metrics.csv`, `node_metrics_quarterly.csv`, `edges/`, `table3_semi.csv`,
`tableS1_robustness.csv`) reproduce the originally submitted version, which used calendar-quarter
co-visitation, unweighted networks and median quadrant boundaries. They are kept for transparency;
the revised manuscript uses the `_trip` scripts above.

## Data
Two Google Maps extractions of 33 Bali destinations were collected with Apify: a network
extraction (185,585 reviewer–destination records with timestamps) and a text extraction
(173,814 records with review text and rating). Both raw exports contain reviewer display
names and are not distributed; they are available from the corresponding author on
reasonable request. Steps 1a and 1b replace names with a salted SHA-256 pseudonym
(`reviewer_id`); all later steps run from the pseudonymised files in this package. The platform
export contains no stable user ID, so reviewer identity is the display name; records
without a name (3) are excluded from the networks.

Processing: two listings of the same site are merged (Campuhan Ridge Walk into Bukit
Campuhan; Tirta Empul Temple Tour renamed Tirta Empul Temple); records with the same
destination, reviewer and timestamp are removed as duplicates; review text is the English
translation supplied by the platform.

### What is not in this repository
Review text is not redistributed, in line with the platform's terms of service:
`corpus_for_inference.csv.gz`, `gold_standard_582.csv` and `test_set_labels.csv` are provided
without review text. Steps 2, 4, 5 and 6 run fully from the files here; re-running step 3
(classifier training and inference) requires the review text, available from the corresponding
author on reasonable request. The pseudonymisation salt is not published (set `SEMI_SALT`).
`tableS2_coverage.csv` in `01_data` gives per-destination coverage of both extractions (Table S2).
The Bali boundary (`bali_adm1_geoboundaries.geojson`) is from geoBoundaries gbOpen IDN ADM1
(CC BY 4.0; Runfola et al. 2020, PLOS ONE 15(4): e0231866).

## Annotation (step 2)
Gold standard: two annotators labelled 582 reviews independently with codebook v1 (round 1). Each
then re-examined the 280 disagreements under codebook v2, seeing both round-1 labels (round 2).
The 161 remaining disagreements were decided by a third human adjudicator.

Independent test set: 300 reviews drawn from the classified corpus, 50 per predicted class,
excluding any text identical to a gold-standard review. Two annotators labelled them independently
with codebook v2, without seeing each other's labels or the model's predictions; a third
adjudicator, who also did not see the predictions, resolved the 84 disagreements. Precision is
estimated within each predicted-class stratum; recall, F1, accuracy and κ are reweighted by the
share of each predicted class in the corpus.

Label codes: 0 Uncategorized, 1 Luxury & High-End, 2 Relaxation & Leisure,
3 Adventure & Exploration, 4 Budget & Backpacking, 5 Cultural Immersion.

## Classification (step 3)
Stratified 5-fold cross-validation (seed 42) of TF-IDF + logistic regression,
bert-base-uncased and roberta-base; selection rule (highest mean macro-F1) fixed in
advance; 10 epochs, batch 16, learning rate 3e-5, max length 128, class-weighted
cross-entropy. Version 1 (4 epochs, unweighted loss) is included for transparency; it
failed on minority classes and was discarded.

## Networks (step 4)
Each reviewer's reviews are ordered in time and split into trips: a new trip starts whenever more
than seven days separate two consecutive reviews. One undirected, weighted network per calendar
quarter, 2019–2024. Node = destination; edge = at least one trip includes both destinations;
edge weight = number of such trips. Weighted Louvain (resolution 1.0): partition with the highest
weighted modularity over 100 random initialisations. Persistence: adjusted Rand index between
consecutive quarters on shared destinations.

## Index (step 5)
HV = share (%) of a destination's classified reviews labelled Cultural Immersion or
Adventure & Exploration. S = mean number of other study destinations in the same trip for
visitors of the destination in 2024, equivalently node strength in the trip network divided by
trip-visits. SEMI = z(HV) − z(S) (population SD), for destinations with at least 100 classified
reviews; quadrants are defined by the signs of z(HV) and z(S), that is, split at the means.
Uncertainty: 1,000 bootstrap draws (seed 42) resampling reviews (HV) and trip-visits (S) within
each destination. Table S1 reports nineteen alternative specifications; Table 5 and Table S5
report S by period (2019, 2020–2021, 2022–2023, 2024).

## Requirements
See `requirements.txt`. Steps 1, 2, 4, 5 and 6 run on a laptop in a few minutes;
step 3 needs a GPU.
