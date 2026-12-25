# V3 real-data patient benchmark

The patient prediction model uses the user-supplied prepared Stanford ARMD clinical subset (DOI https://doi.org/10.5061/dryad.jq2bvq8kp), linked via https://github.com/Misha-17/Data_Intelligence_Project. Verified 182,487 rows, 15,952 patients; benchmark restricted to 124,046 urinary-isolate results spanning 10,119 distinct patients, with no patient overlap between source partitions. Original data listed CC0 by NLM; processed repository reuse terms not explicitly identified. No raw records redistributed. The actual file fingerprints are in the model JSON. See PATIENT_MODEL.md.

The older historical sources below remain separate from patient-model training.

# Source register and reproducible model design

## Training and testing: ECDC EARS-Net (real public historical aggregate data)

**Reference:** European Centre for Disease Prevention and Control (ECDC). *Antimicrobial resistance in the EU/EEA (EARS-Net), annual epidemiological report for 2020: trend tables for individual isolates.* [Source PDF](https://www.ecdc.europa.eu/sites/default/files/documents/EUEEA_trend_tables_for_individual_isolates_2020.pdf).

Transcribed reported country-specific annual cells for 2016–2020 from the E. coli and K. pneumoniae tables, for fluoroquinolones, third-generation cephalosporins, aminoglycosides and carbapenems. The dataset contains 1,153 available cells (29 reporting populations × 2 pathogens × 4 groups × 5 years = 1,160 possible; missing cells omitted). Each row contains the country, pathogen, group, year, number of tested invasive isolates, and published rounded resistance percentage. These data concern reported invasive isolates (blood/CSF), not all infections in the general population. Not all countries test the same populations, have equal sample sizes, or use identical systems. Comparison is descriptive only. Example spot-check: France, E. coli, fluoroquinolones, 2020: 18,569 tested; 15.9% resistance.

Bundled source transcription: `data/ecdc_2016_2020.json`. It is not a live API, nor a full extraction of every EARS-Net table. No fabricated rows or imputation are used for ML. Training and test values are real reported observations; generated predictions/assignments are explicitly described as such. The original PDF is the authoritative comparator. Public availability is not a blanket commercial redistribution authorization; confirm applicable terms before production distribution.

### Supervised ML experiment

- Unit: one country–pathogen–antimicrobial-group–year aggregate.
- Target: observed annual resistance percentage.
- Features: preceding two consecutive annual rates, their difference, country, pathogen and antimicrobial group. Drop missing/non-consecutive histories.
- Development targets: 2018 (230). Validate: 2019 (230). Refit each candidate on 2018–2019 (460). Final test: 2020 (230), with its 2018–2019 features.
- Preprocessing is fitted only on training data. Encoded categories, standardized numerical features. Ridge is regularized linear regression; Random Forest captures interactions/nonlinear patterns. Persistence simply predicts lag 1.
- Selection: lowest validation MAE (percentage points). Persistence won (2.2165). Ridge was best ML on validation (2.2590) but did not beat persistence on unseen 2020: 2.3474 vs 2.2083 pp. Random Forest 2.3557 pp. No clinical or forecast promotion.
- Model configurations and seeds are specified in model.py. Re-run to reproduce `model_report.json` and `model_holdout.csv`.
- MAE = average absolute difference between actual and predicted percentage. Equal weighting of aggregate rows; not patient-level prediction, calibration or confidence.
- Limitations: only a few years, selected drug groups, aggregate surveillance bias, historic data, no patient covariates, no Moroccan holdout, no independent external validation. A larger, more representative dataset is required before testing prospective models.

### Unsupervised ML experiment

Using the same ECDC source, pivot each country-year/pathogen into four reported rates. Complete profiles only. For each pathogen, standardize using 2016–2019 only, and fit K-means with k = 3 (predefined exploratory setting, seed 42). On 2020, assign observed four-variable profiles to the nearest training cluster. E. coli: 113 training, 29 held-out profiles, test silhouette 0.4615. K. pneumoniae: 112 training, 29 held-out profiles, test silhouette 0.5440. Silhouette measures the geometric cohesion and separation of cluster assignments (-1 to +1); no ground-truth clinical classes exist. This feature is an exploratory way to detect similar multi-drug surveillance profiles, not a risk prediction or proof of clinical performance. See clustering.py and cluster_report.json. All transformation/centroid fitting uses only earlier years.

## Moroccan dashboard (not used in ML training/test)

Moroccan Ministry of Health and Social Protection, *Rapport annuel de surveillance de la résistance aux antimicrobiens au Maroc, 2024*, May 2026. [Published report PDF mirror](https://www.echelle11.com/telechargements/1795826439877-Surveillance-resistance-antimicrobiens-Maroc-rapport-2024.pdf). [Report catalog](https://www.echelle11.com/documents/resistance-antimicrobiens-maroc-rapport-surveillance-2024).

- National age strata: Tables 2–3, E. coli and K. pneumoniae, six antimicrobial groups (48 aggregate observations). Four age groups: 0–14, 15–40, 41–60, over 60 years. All specimen types.
- Specimen data: Figures 7b and 9b (75 plotted aggregate rates); urine, blood culture, respiratory specimens. Counts are overall isolates in a specimen category, not antibiotic-specific denominators. Missing values omitted. Specimen categorization is not a diagnosis.
- Sentinel site cities: Table 1 (designated network sites; historical designation, not current participation). No city-specific rates. The report includes 15,124 isolates overall in 2024.
- Morocco national data is shown separately, without treating it as equivalent to European invasive-isolate data. Do not combine age and specimen strata or infer patient risk. No country-level ML extrapolation to Morocco.
- CSV transcriptions: `data/morocco_age_2024.csv`, `data/morocco_specimen_2024.csv`. See `data_sources.py`.

## Map geometry and context

- Natural Earth, 1:110m Admin 0 countries, [public-domain geographic boundaries](https://www.naturalearthdata.com/downloads/110m-cultural-vectors/110m-admin-0-countries/). Simplified geographic outlines are not a legal statement regarding boundaries. Sentinel coordinates are approximate city centers.
- WHO, [Global antibiotic resistance surveillance report 2025](https://www.who.int/publications/i/item/9789240116337) and [WHO announcement](https://www.who.int/news/item/13-10-2025-who-warns-of-widespread-resistance-to-common-antibiotics-worldwide): approximately one in six laboratory-confirmed common bacterial infections worldwide showed antibiotic resistance in 2023.
- [WHONET](https://whonet.org/): established microbiology laboratory data management/analysis software. Proposed integration/adjunct, not a claimed partnership, replacement or unique first-of-kind concept.

## Future data acquisition and trust

A production pilot would request approved aggregate exports of laboratory-confirmed organism–antimicrobial susceptibility results from a participating hospital/WHONET/LIS. Define harmonized S/I/R and breakpoint rules, deduplicate isolates, exclude unacceptable quality records and ensure denominators, population, time and specimen metadata. Start with existing published/approved antibiograms. Implement authenticated access, audit logs, secure storage, agreements and applicable privacy/regulatory review (including Morocco's Law 09-08 and CNDP guidance as relevant). Validate against reviewed hospital antibiograms and prospective data. An opt-in no-prescribing pilot would measure completeness, concordance, reporting time and user feedback. Do not make treatment recommendations based on the prototype.
