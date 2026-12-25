# ResistAtlas V3 — real-data personalized AMR research MVP

A Python-first antimicrobial resistance research dashboard. V3 preserves the Resistance Atlas, Morocco populations, historical AI laboratory, Data Exchange, subscriptions and evidence pages. The default patient assessment now uses an independently fitted real-data model. This is a hackathon research prototype, not clinical decision support authorized for patient care.

## Run locally (Windows PowerShell)
Extract this archive and open the ResistAtlasV3 folder in VS Code, then run:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501. Python 3.12 is also supported. The bundled fitted model allows immediate offline inference without source data or API keys. Internet is required to install dependencies. All local app logic, maps, charts, data, ML and SQLite services are authored in Python (Streamlit/Plotly render the browser UI).

## Reproduce real-data training
The two supplied source files are deliberately separate from this archive and excluded from Git/hosting. Put your original `analytical.parquet` and `final_data_dictionary.csv` inside a `private_data/` folder at the project root.

```powershell
mkdir private_data
# Copy the two downloaded files into private_data/ using File Explorer
.\.venv\Scripts\python.exe patient_model.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The trainer validates the dictionary, checks patient partitions and source labels, trains models and recreates `data/patient_clinical_model.json` (learned tree values, aggregate evaluation and SHA-256 fingerprints only). If the source files are absent, the clinical-source verification test skips; all other tests can run on the saved model. The supplied files were used to fit and test this exact artifact. No raw patient records are published.

Linux/macOS: create `python3.12 -m venv .venv`, activate with `source .venv/bin/activate`, and run the commands with `python`.

## What changed
- Patient assessment: scope is adult urine specimen with already identified E. coli or K. pneumoniae before antimicrobial susceptibility results. Select age, organism, care setting, prior antibiotic exposure, candidates and candidate-specific prior recorded resistance history. Only hypothetical profiles; missing history is explicitly "Not recorded."
- Random Forest wins the validation Brier score against organism/candidate prevalence and Logistic Regression. The independent held-out patients show 0.8345 ROC-AUC, 0.1051 Brier and 0.6094 average precision. Not clinical accuracy or treatment success.
- Separate Morocco evidence: observed national resistance rates are provided alongside the model but never blended into a US patient prediction.
- Model evaluation: train/validation/test counts, calibration plot, performance by drug and organism, references and limits.
- Source data are real from a prepared Stanford ARMD subset, independently trained; no other project's model or predictions reused. Original source CC0 is confirmed in NLM metadata; prepared repo has no explicit separate license evident. Do not redistribute the supplied clinical data, and check reuse conditions before any broader publication.
- The V2 synthetic benchmark is preserved in `synthetic_benchmark.py` and `data/patient_demo_model.json`, not used in V3 predictions. The legacy page source is retained as `synthetic_patient_page.py`, not part of normal navigation.

## Existing features
1. **Resistance atlas:** Interactive geographic ECDC 2016–2020 surveillance for 29 reporting countries; drug group, time, country and denominator.
2. **Morocco populations:** 2024 national age and specimen strata; surveillance sentinel cities, not city-level rates.
3. **AI laboratory:** Existing Ridge Regression, Random Forest forecast vs persistence and K-means clustering with historical held-out evaluation. These are regional, not individual predictions.
4. **Data exchange:** Strictly aggregate CSV template/validation, no real clinical file upload, no automatic merge.
5. **Subscriptions:** Local SQLite demo subscription activation and cancellation, hypothetical pricing, no billing.
6. **Evidence:** Data provenance and study limitations.

To reproduce historical analytics (no clinical files needed):
```powershell
.\.venv\Scripts\python.exe model.py
.\.venv\Scripts\python.exe clustering.py
.\.venv\Scripts\python.exe data_sources.py
```

## Hosting
A private hosted browser companion runs the same Python-trained portable model; the full Python app runs locally and can be deployed separately from your authorized GitHub repo using Streamlit Community Cloud (https://share.streamlit.io/). On Community Cloud, select your repo, main branch and app.py. Use Python 3.12 or 3.13. Do not commit private_data/, clinical_data/, .venv/, secrets or runtime databases. For the hackathon's language requirement, submit the Python project.

Read PATIENT_MODEL.md for the workflow, dataset, models, metrics and limits. PITCH.md contains an updated presentation script and slide outline.
