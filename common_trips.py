"""Shared helper: assign each reviewer-destination record to a trip.
A trip is a maximal sequence of one reviewer's reviews in which consecutive reviews are at most
W days apart (default 7). Destinations reviewed in the same trip are treated as co-visited."""
import pandas as pd
def load_records(path, y0=2019, y1=2024, W=7):
    r = pd.read_csv(path).dropna(subset=["reviewer_id"])
    r["date"] = pd.to_datetime(r.date, utc=True, format="ISO8601")
    r = r[r.date.dt.year.between(y0, y1)].sort_values(["reviewer_id", "date"]).copy()
    return assign_trips(r, W)
def assign_trips(r, W=7):
    r = r.sort_values(["reviewer_id", "date"]).copy()
    gap = r.groupby("reviewer_id").date.diff().dt.total_seconds() / 86400
    r["trip"] = ((gap.isna()) | (gap > W)).cumsum()
    return r
