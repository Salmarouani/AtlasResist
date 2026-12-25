# Personalized patient intelligence — model card and reproduction

## Source, scope, and label
- Primary: Nateghi Haredasht et al. (2025), *Antibiotic Resistance Microbiology Dataset (ARMD): A resource for antimicrobial resistance from EHRs*, Dryad, DOI 10.5061/dryad.jq2bvq8kp, https://datadryad.org/dataset/doi:10.5061/dryad.jq2bvq8kp. NLM catalog https://datasetcatalog.nlm.nih.gov/dataset?q=0000027806 lists CC0-1.0.
- Prepared data: user supplied `analytical.parquet` and `final_data_dictionary.csv`, downloaded from https://github.com/Misha-17/Data_Intelligence_Project (README reports original Dryad version 403223, 22 Oct 2025). Repository documentation describes a patient sample and measured S/R outcomes. We verified shape, label contract, split, duplicates and source fields on the actual uploaded files; we cannot verify every record against the full raw archive or guarantee a representative sample.
- Source files: 182,487 observations, 15,952 distinct patients, 28,498 cultures, 22 columns. The urinary subset includes 153,770 rows. The V3 scope uses 124,046 urine observations from 10,119 patients and 16,433 cultures with E. coli or K. pneumoniae. Rows are patient × culture × organism × candidate. The choice to limit scope is intentional, not a claim that these organisms are the only causes of UTI.
- `label=0` means resistant; `label=1` means susceptible. We invert to `resistant=1-label`, so predicted probability is laboratory resistance. Intermediate, missing and conflicting labels were excluded by source preparation. Never interpret missing tests as susceptible. The 9 source candidates are actual drug names, not a recommended clinical treatment panel.
- A urine culture is not itself proof of a clinical infection. Workflow begins after organism identification and before candidate AST results. No diagnosis or cure prediction.

## Predictors
1. Source exact age band (not exact date of birth).
2. Current identified organism (after identification, never at pre-culture order).
3. Tested candidate antibiotic.
4. Recorded four-bit ward flag combination: inpatient/outpatient/emergency/ICU (may overlap; 0000 means no flag).
5. Time since most recent earlier recorded antibiotic exposure, discretized into 1–30, 31–90, 91–365, >365 days or Not recorded.
6. Time since most recent earlier recorded resistance to that specific candidate using the same bins. Missing does not mean no prior resistance.

Do not use anonymous gender code as a named sex, current AST label, patient/culture identifier, shifted culture time, or lab/vital summaries whose exact unit/availability is not established. Not trained on actual allergies, pregnancy, severity or renal function. The UI withholds when a scenario reports a scope/safety constraint. It withholds unsupported feature values, organism/drug cells with <100 refit results or <10 of either label, or ward combination with <100 refit observations. Count rules are basic support checks, not clinical confidence thresholds. No patient identities are requested or retained.

## Patient-disjoint split and training
Use unchanged source train/validation/test assignments, group by patient_id to verify zero overlap, and verify unique grain. Training only fits the one-hot categories and estimators; validation selects, then refit on train+validation. Test assessed once for final comparison. Split is internal, not temporal/external validation; shifted dates do not represent real calendar time.

| Partition | Patients | Measured observations | Resistant |
|---|---:|---:|---:|
| Train | 6,063 | 74,883 | 13,935 |
| Validation | 1,997 | 24,445 | 4,265 |
| Refit | 8,060 | 99,328 | 18,200 |
| Test | 2,059 | 24,718 | 4,419 |

- Baseline: organism/candidate prevalence with pseudo-count smoothing 20 toward global prevalence, fitted on training only. Represents aggregate evidence without patient characteristics.
- Logistic Regression: regularized C=1, one-hot inputs, reproducible seed 42, probability output.
- Random Forest: 64 trees, maximum depth 9, minimum leaf 40, seed 42. Learns nonlinear interactions with restrained complexity.
- Select **lowest validation Brier score** because probability quality is central, not threshold accuracy. No tuning on the test. Compare all refitted models on the same held-out test.

| Model | Validation Brier ↓ | Test Brier ↓ | Test ROC-AUC ↑ | Test AP ↑ | Test log loss ↓ | Balanced accuracy ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Prevalence baseline | .1146 | .1158 | .7894 | .4633 | .3727 | .5511 |
| Logistic Regression | .1083 | .1094 | .8273 | .5600 | .3546 | .6226 |
| Random Forest | .1040 | .1051 | .8345 | .6094 | .3482 | .6369 |

Brier = mean squared error of predicted probability against binary outcome; lower is better. ROC-AUC = probability that a randomly chosen resistant observation is ranked above a randomly chosen susceptible observation (with half credit for ties). AP summarizes precision-recall; the held-out positive prevalence is about 17.9%. Log loss penalizes confident wrong predictions. Balanced accuracy averages sensitivity and specificity at an arbitrary mathematical 0.5 threshold, not a clinical threshold. RF's test Brier is about 9.3% lower than the prevalence baseline. The fitted model is not necessarily calibrated for other hospitals.

The model asset includes per-drug and per-organism test metrics, class counts, calibration bins, source SHA-256 fingerprints and training support aggregates. It contains no patient-level records. The portable inference was verified against scikit-learn on 500 held-out rows; max error ~3.3e-16.

## Limitations and future path
No external or prospective validation, no Moroccan local cohort, uncertain selection bias from prepared subset, incomplete historical features, selection restricted to observed tested outcomes, no outcome on untested alternatives, and unknown safety constraints. The model's prediction must not be interpreted as antibiotic choice, dosing, treatment success or individual diagnosis. Maintain candidate order, no recommendation. Real facility integration needs governance, ethical/data agreements, temporal/external validation, calibration, subgroup assessment and medical oversight. Morocco surveillance stays separate.

## Reproduce
Place the two original files in private_data/ and run `python patient_model.py`. The model artifact and aggregate evaluation are saved to data/patient_clinical_model.json. All 12 automated tests passed with original inputs available in Python 3.12. The synthetic benchmark remains separate and is not used in clinical-data training.
