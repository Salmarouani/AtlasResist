"""Unsupervised population grouping for review, not diagnosis or prescribing."""
from pathlib import Path
import json
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from model import load_data, ROOT, SEED

GROUPS = ["Fluoroquinolones", "Third-generation cephalosporins", "Aminoglycosides", "Carbapenems"]

def cluster_profiles(data=None):
    if data is None:
        data = load_data()
    wide = data.pivot(index=["country", "pathogen", "year"], columns="drug", values="rate").reset_index()
    wide = wide.dropna(subset=GROUPS)
    output, results = [], {}
    for pathogen, rows in wide.groupby("pathogen"):
        tr, te = rows[rows.year < 2020].copy(), rows[rows.year == 2020].copy()
        scaler = StandardScaler().fit(tr[GROUPS])
        xtr, xte = scaler.transform(tr[GROUPS]), scaler.transform(te[GROUPS])
        km = KMeans(n_clusters=3, n_init=30, random_state=SEED).fit(xtr)
        predicted = km.predict(xte)
        # Name clusters consistently by the unweighted mean of centroid rates.
        centroids = scaler.inverse_transform(km.cluster_centers_)
        order = sorted(range(3), key=lambda i: centroids[i].mean())
        mapper = {n: f"Pattern {chr(65+i)}" for i,n in enumerate(order)}
        te["pattern"] = [mapper[i] for i in predicted]
        results[pathogen] = {
            "train_profiles": len(tr), "test_profiles": len(te),
            "heldout_silhouette": float(silhouette_score(xte, predicted)) if len(set(predicted))>1 else None,
            "centroids": {mapper[i]: {g: float(centroids[i,j]) for j,g in enumerate(GROUPS)} for i in range(3)},
            "train_years": [2016,2017,2018,2019], "test_year": 2020,
            "k": 3
        }
        output.append(te)
    return results, pd.concat(output, ignore_index=True)

def save_clusters():
    report, rows = cluster_profiles()
    (ROOT / "data" / "cluster_report.json").write_text(json.dumps(report, indent=2))
    rows.to_csv(ROOT / "data" / "cluster_holdout.csv", index=False)
    return report

if __name__ == "__main__":
    print(json.dumps(save_clusters(), indent=2))
