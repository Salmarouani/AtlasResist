import json
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from model import ROOT, load_data, make_features, train
from clustering import cluster_profiles
from services import validate_upload, subscribe, cancel, get_subscription
from data_sources import age_data, specimen_data, map_boundaries
from maps import geo_map

class TestDataAndModels(unittest.TestCase):
    def test_real_data(self):
        df = load_data()
        self.assertEqual(len(df), 1153)
        self.assertEqual(df.country.nunique(),29)
        self.assertFalse(df.duplicated(["country","pathogen","drug","year"]).any())
        self.assertTrue(df.rate.between(0,100).all())
        self.assertTrue((df.n>0).all())
        row = df.query("country == 'France' and pathogen == 'E. coli' and drug == 'Fluoroquinolones' and year == 2020").iloc[0]
        self.assertEqual(row.n,18569)
        self.assertEqual(row.rate,15.9)
        self.assertEqual(len(age_data()),48)
        self.assertEqual(len(specimen_data()),75)
    def test_temporal_split(self):
        df=make_features(load_data())
        self.assertEqual(df.groupby("year").size().to_dict(),{2018:230,2019:230,2020:230})
        self.assertTrue((df.year-df.previous_year==1).all())
        self.assertTrue((df.year-df.previous2_year==2).all())
    def test_training(self):
        report,ledger=train()
        self.assertEqual(len(ledger),230)
        self.assertEqual(report["selected_by_validation"],"Persistence")
        self.assertAlmostEqual(report["test"]["Persistence"]["mae"],2.20826,places=4)
        self.assertTrue(ledger["Random forest"].between(0,100).all())
        self.assertFalse(report["ml_beats_baseline_on_test"])
    def test_clustering(self):
        report,rows=cluster_profiles()
        self.assertEqual(len(rows),58)
        self.assertTrue(rows.pattern.str.startswith("Pattern ").all())
        for v in report.values():
            self.assertGreater(v["heldout_silhouette"],0)
            self.assertEqual(v["test_profiles"],29)
    def test_map_data(self):
        self.assertGreater(len(map_boundaries()),50)
        df=load_data()
        rows=df.query("year == 2020 and pathogen == 'E. coli' and drug == 'Fluoroquinolones'")
        self.assertGreater(len(geo_map(rows).data),29)
        self.assertGreater(len(geo_map(morocco=True).data),8)

class TestServices(unittest.TestCase):
    def test_subscribe_and_cancel(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d)/"test.sqlite"
            self.assertIsNone(get_subscription("Judge demo",db))
            r=subscribe("Judge demo","Hospital",db)
            self.assertEqual(r["price_mad"],2000)
            self.assertEqual(r["status"],"DEMO ACTIVE")
            self.assertEqual(cancel("Judge demo",db)["status"],"DEMO CANCELLED")
    def test_csv(self):
        good=b"country,year,pathogen,drug,tested,resistant\nExample,2024,E. coli,Fluoroquinolones,100,25\nSmall,2024,K. pneumoniae,Carbapenems,20,4\n"
        rows=validate_upload(good)
        self.assertEqual(rows.resistance_pct.iloc[0],25)
        self.assertTrue(pd.isna(rows.resistance_pct.iloc[1]))
        self.assertNotIn("resistant",rows.columns)
        for bad in [good.replace(b",100,25",b",100,101"),good+good.split(b"\n")[1]+b"\n",good.replace(b"country",b"patient_id")]:
            with self.assertRaises(ValueError): validate_upload(bad)

if __name__ == "__main__":
    unittest.main()
