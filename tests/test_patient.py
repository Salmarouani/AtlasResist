import json
import unittest
from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest
from patient_model import (FEATURES, OUT, ROOT, prepare, check_profile, predict_export, HISTORY)
from synthetic_benchmark import simulate, split_groups

class TestPatientModel(unittest.TestCase):
    def setUp(self):
        self.p=json.loads(OUT.read_text(encoding='utf-8'))
    def test_source_groups(self):
        # Raw data are supplied separately; this test runs when both files are placed locally.
        raw=ROOT/'private_data'/'analytical.parquet'; dic=ROOT/'private_data'/'final_data_dictionary.csv'
        if not raw.exists() or not dic.exists():self.skipTest('Raw source files not bundled; place user-supplied inputs in private_data/')
        df,counts=prepare(raw,dic)
        self.assertEqual(counts['source_rows'],182487)
        self.assertEqual(counts['scope_rows'],124046)
        self.assertEqual(counts['scope_patients'],10119)
        self.assertEqual(int(df.groupby('patient_id').split.nunique().max()),1)
        self.assertTrue((df.resistant==1-df.label).all())
    def test_selection_and_inference(self):
        p=self.p
        self.assertEqual(p['source_mode'],'real_derived_clinical')
        self.assertEqual(p['selected'],min(p['validation'],key=lambda n:p['validation'][n]['brier']))
        self.assertLess(p['max_export_error'],1e-8)
        row={'age_group':'25-34 years','organism':'E. coli','candidate':'ciprofloxacin','ward_profile':'0100','prior_antibiotic':HISTORY[0],'prior_resistance':HISTORY[0]}
        self.assertTrue(0<check_profile(p,row)<1)
        self.assertAlmostEqual(check_profile(p,row),predict_export(p,row))
        self.assertNotAlmostEqual(check_profile(p,row),check_profile(p,{**row,'prior_antibiotic':HISTORY[1],'prior_resistance':HISTORY[1]}),places=5)
        with self.assertRaises(ValueError):check_profile(p,{**row,'candidate':'Unsupported option'})
        with self.assertRaises(ValueError):check_profile(p,{**row,'age_group':'Infant'})
    def test_synthetic_benchmark_preserved(self):
        self.assertEqual([d.case_id.nunique() for d in split_groups(simulate())],[1080,360,360])
    def test_patient_workflow(self):
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=45).run()
        self.assertEqual(len(app.exception),0)
        next(x for x in app.button if x.label=='Run research assessment').click().run()
        self.assertTrue(any('Confirm the fictional' in x.value for x in app.error))
        next(x for x in app.checkbox if x.label.startswith('I confirm')).check()
        next(x for x in app.checkbox if x.label.startswith('Scenario has')).check()
        next(x for x in app.button if x.label=='Run research assessment').click().run()
        self.assertTrue(any('withheld' in x.value for x in app.warning))
        next(x for x in app.checkbox if x.label.startswith('Scenario has')).uncheck()
        next(x for x in app.button if x.label=='Run research assessment').click().run()
        self.assertEqual(len(app.exception),0)
        frames=[x.value for x in app.dataframe if 'Model resistance estimate (%)' in x.value.columns]
        self.assertEqual(len(frames),1)
        self.assertTrue(frames[0]['Model resistance estimate (%)'].notna().any())
