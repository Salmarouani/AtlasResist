# ResistAtlas V3 — judges pitch

Imagine a doctor facing an infection, before definitive susceptibility results arrive. Traditional guidance is essential, yet resistance patterns can vary across organisms, patients and settings. ResistAtlas aims to organize evidence before treatment decisions, while protecting clinician judgment.

Our MVP has two layers. The resistance atlas maps published European and Moroccan surveillance. The new research feature adds patient characteristics to a laboratory resistance model: age, known organism, care setting, previous antibiotic exposure and previous recorded resistance for each candidate.

Importantly, we no longer rely on simulated labels for the personalized model. We use an actual prepared clinical subset of Stanford's ARMD research database, cited and reproducible. It contains 182,487 measured observations from 15,952 patients. We narrow our demonstration to adult urine isolates with E. coli or K. pneumoniae: 124,046 tests from 10,119 patients.

We compare a statistical organism/drug prevalence baseline, Logistic Regression and Random Forest. All observations from one patient stay together. Random Forest achieved the lowest validation Brier score, and on 2,059 entirely held-out patients its ROC-AUC was 0.8345 and Brier score 0.1051 — approximately 9.3% lower Brier error than the non-personalized baseline. These are laboratory-label prediction metrics, not clinical success.

Our differentiator is the combination of a real-data patient workflow, geographic evidence, transparent evaluation and laboratory integration. We target hospitals, lab networks and stewardship teams. Hypothetical subscriptions and pilots are illustrated in the MVP; actual pricing needs customer discovery.

We do not claim to prescribe: a medication can be unsuitable even if an isolate is susceptible. Local Moroccan validation and clinical oversight are prerequisites before deployment into care. Our next milestone is a governed hospital-lab partnership, local independent validation and stewardship workflow testing.

## Demo sequence (2–3 minutes)
1. Open Patient assessment and choose a hypothetical adult urinary culture with known organism. Choose candidate options, care setting, age and histories. Confirm fictional scenario. Display unranked laboratory resistance probabilities and separate Morocco national evidence.
2. Change one history field and rerun. The model updates the estimate because the input changed; this is association, not causal benefit or treatment choice.
3. Show validation/test results and reliability chart. Emphasize patient-level rather than row-level split.
4. Switch to resistance atlas and Morocco demographic/sentinel surveillance. Explain the difference between individual model and regional evidence.
5. Show Data Exchange and subscriptions. Explain aggregate reporting pilot, consent and audit.

## Updated slide outline
1. Problem: resistance, uncertainty, local variation.
2. Solution: patient intelligence + population atlas.
3. Real clinical data: Stanford ARMD prepared subset, 182,487 observations; model scope 124,046.
4. Method: patient-disjoint split, encoded features, three model candidates.
5. Results: validation Brier 0.1146 baseline, 0.1083 logistic, 0.1040 forest; held-out RF AUC 0.8345, Brier 0.1051.
6. Live patient case and geographic data, no recommendation.
7. Business strategy: lab and hospital stewardship partners; demo subscription, validation milestones.
8. Trust: source attribution, missingness, patient privacy, no medical claims; external Moroccan validation roadmap.

## Visuals
Use the built-in patient evaluation charts and surveillance atlas for accurate live figures. Do not reuse V2 synthetic-model figures as V3 real clinical results.
