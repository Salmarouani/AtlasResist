"""Streamlit patient assessment workflow: fictional research scenarios only."""
import json
import pandas as pd
import streamlit as st
from pathlib import Path
from synthetic_benchmark import ROOT, FEATURES, check_profile
from data_sources import age_data, specimen_data, MOROCCO
DEMO=ROOT/"data"/"patient_demo_model.json"
PRIVATE=ROOT/"runtime"/"patient_research_model.json"

def load_payload(mode="demo"):
    path=DEMO if mode=="demo" else PRIVATE
    return json.loads(path.read_text(encoding="utf-8"))

def model_table(p):
    rows=[]
    for name,val in p["validation"].items():
        t=p["test"][name]
        rows.append({"Method":name,"Validation Brier":val["brier"],"Test Brier":t["brier"],
                     "Test ROC-AUC":t["roc_auc"],"Test AP":t["average_precision"],
                     "Test log loss":t["log_loss"],"Test balanced accuracy*":t["balanced_accuracy_at_0_5"]})
    return pd.DataFrame(rows)

def patient_assessment():
    st.caption("PATIENT INTELLIGENCE · RESEARCH SIMULATOR")
    st.title("Patient resistance assessment")
    st.markdown("Compare candidate susceptibility outcomes for a **fictional adult urinary-culture scenario**. An assessment uses the individual features learned by the model; population evidence is displayed separately.")
    st.warning("Fictional scenarios only. The bundled model was trained on generated data, not clinical records. It cannot choose, rank, recommend or dose medicines for a real patient.")
    mode="demo"
    if PRIVATE.exists():
        mode=st.radio("Research model",["demo","private"],format_func=lambda x:"Bundled fictional benchmark" if x=="demo" else "Locally trained authorized research benchmark",horizontal=True)
    p=load_payload(mode)
    simulated=p["source_mode"]=="synthetic"
    if not simulated:
        st.warning("Locally trained research model: not clinically validated or applicable to Moroccan patients. Enter only hypothetical cases. No prescribing, ranking or automated treatment selection.")
    st.caption(f"Model source: {p['source']}")
    st.caption(f"Outcome: {p['label_definition']}")
    a,b,c,d=st.columns(4)
    a.metric("Selected model",p["selected"])
    b.metric("Training cases (refit)",p["counts"]["refit"]["cases"])
    c.metric("Held-out cases",p["counts"]["test"]["cases"])
    d.metric("Holdout ROC-AUC",f"{p['test'][p['selected']]['roc_auc']:.3f}")
    st.divider()
    st.subheader("Create a fictional case")
    st.caption("No identity, birth date, free-text history, contact details or real clinical records. The form is not stored.")
    sup=p["supported"]
    with st.form("patient_assessment_form"):
        l,r=st.columns(2)
        with l:
            age=st.selectbox("Age group (years)",sup["age_group"],key="age_case")
            sex=st.selectbox("Recorded sex",sup["sex"])
            setting=st.selectbox("Care setting",sup["setting"])
            organism=st.selectbox("Known urinary-culture organism",sup["organism"])
        with r:
            prior=st.selectbox("Prior antibiotic exposure (fictional)",sup["prior_antibiotic"])
            history=st.selectbox("Prior recorded resistance (fictional)",sup["prior_resistance"])
            choices=st.multiselect("Candidate options to compare",sup["candidate"],default=sup["candidate"][:4])
            local=st.selectbox("Population evidence context",["Morocco (2024 national)","Not displayed"])
        st.caption("Scope: adult urine specimen with a known organism. Prior history is a coarse feature in the simulator; real training requires consistent time windows and definitions.")
        safety=st.checkbox("Scenario has pregnancy, severe/complicated infection, kidney impairment, relevant allergies, or an unknown safety constraint")
        acknowledged=st.checkbox("I confirm this is a fictional research case, not a real patient or a treatment decision.")
        submitted=st.form_submit_button("Run research assessment",type="primary",width="stretch")
    if submitted:
        if not acknowledged: st.error("Confirm the fictional-case requirement before generating results.")
        elif safety: st.warning("Assessment withheld: the model does not evaluate clinical safety constraints. No options are compared.")
        elif not choices: st.error("Select at least one candidate option.")
        else:
            profile={"age_group":age,"sex":sex,"setting":setting,"prior_antibiotic":prior,
                     "prior_resistance":history,"organism":organism}
            st.subheader("Research comparison — not an antibiotic recommendation")
            values=[]
            for choice in choices:
                try:
                    prob=check_profile(p,{**profile,"candidate":choice})
                    values.append({"Candidate":choice,"Fictional model score (%)" if simulated else "Estimated resistance (%)":round(prob*100,1)})
                except ValueError as e: values.append({"Candidate":choice,"Fictional model score (%)" if simulated else "Estimated resistance (%)":None,"Status":str(e)})
            result=pd.DataFrame(values)
            st.dataframe(result,hide_index=True,width="stretch")
            if simulated: st.info("Scores are probabilities of a generated binary outcome for invented options. They are not treatment effectiveness estimates or real resistance probabilities.")
            else: st.info("Probabilities describe the source study's laboratory target, not treatment success. No option is selected or endorsed.")
            st.caption("Shown in selection order, without a recommended treatment. No real-time facility data or patient-specific AST results are used.")
            if local=="Morocco (2024 national)":
                st.subheader("Separate real-world population context")
                raw=specimen_data()
                # Keep actual urinary isolate observations separate; no mapping from fictitious options.
                urinary=raw[(raw.pathogen==organism)&(raw.specimen=="Urinary isolates")]
                if urinary.empty:
                    st.caption("No matching published national data for this organism.")
                else:
                    st.dataframe(urinary[["antibiotic","resistance_pct","specimen_total_isolates"]].rename(
                        columns={"resistance_pct":"Observed national resistance (%)","specimen_total_isolates":"All isolates in specimen category"}),hide_index=True,width="stretch")
                    st.caption("Published national urinary isolate statistics from 2024, not the fictional case's probabilities. The denominator shown is the total specimen category, not a drug-specific test count; not used by the patient model.")
                    st.markdown(f"[Morocco national AMR report 2024]({MOROCCO})")
    st.divider()
    st.subheader("Model evaluation")
    st.write("The comparison uses a simple organism/candidate prevalence baseline, regularized Logistic Regression and Random Forest. Selection is based only on validation Brier score. A separate group holdout contains entirely different case identifiers.")
    st.dataframe(model_table(p).round(4),hide_index=True,width="stretch")
    st.caption("*Balanced accuracy at a mathematical threshold of 0.5 is an audit metric, not a clinical cutoff. Brier/log loss: lower is better; ROC-AUC and average precision: higher is better.")
    st.write(f"Selected by validation: **{p['selected']}**. The evaluation {'uses fictional generated outcomes only; it does not demonstrate clinical accuracy.' if simulated else 'is an internal benchmark, not external clinical validation.'}")
    with st.expander("Where clinical data would come from"):
        st.markdown("""
- [AMR-UTI (MIT / PhysioNet)](https://physionet.org/content/antimicrobial-resistance-uti/1.0.0/): historical urine-specimen data with patient and susceptibility labels; credentialing, training and a data-use agreement required.
- [ARMD-UTSW (Dryad)](https://doi.org/10.5061/dryad.0rxwdbsd5): de-identified culture/susceptibility and demographic data; login required for downloading.
- [Yemen UTI study (Mendeley Data)](https://doi.org/10.17632/r5rcn2cb6p.1): 317 culture-confirmed cases, CC BY 4.0; inspect actual labels before training.
        """)
        st.write("These are potential research sources, not the bundled training dataset. A locally authorized, de-identified, standardized CSV can be trained with patient_model.py; never place source clinical records in Git or a hosted demo.")
