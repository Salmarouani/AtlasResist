"""Patient resistance research benchmark.
Default is an explicitly fictional simulator; real de-identified records are optional
and must be supplied locally, with provenance. Never prescribe or infer treatment success.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (brier_score_loss, log_loss, roc_auc_score,
                             average_precision_score, balanced_accuracy_score)
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "patient_demo_model.json"
SEED = 42
FEATURES = ["age_group","sex","setting","prior_antibiotic","prior_resistance","organism","candidate"]
LABEL = "resistant"
AGE_GROUPS = ["18–34","35–49","50–64","65–79","80+"]
CATEGORIES = {"age_group":AGE_GROUPS,"sex":["Female","Male","Not recorded"],
              "setting":["Outpatient","Inpatient","Unknown"],
              "prior_antibiotic":["No","Yes","Unknown"],"prior_resistance":["No","Yes","Unknown"],
              "organism":["E. coli","K. pneumoniae"],
              "candidate":["Fictional option A","Fictional option B","Fictional option C","Fictional option D"]}
DEMO_SOURCE = "Generated fictional UTI-like cases (seed 42). NOT clinical records and NOT real antibiotic labels."
REAL_TEMPLATE = ["case_id"] + FEATURES + [LABEL]

def simulate(n=1800,seed=SEED):
    """Synthetic mechanism solely for demonstrating the workflow; not fitted to clinical data."""
    rng=np.random.default_rng(seed)
    rows=[]
    for i in range(n):
        age=int(rng.choice(5,p=[.28,.25,.23,.17,.07]))
        sex=str(rng.choice(CATEGORIES["sex"],p=[.59,.39,.02]))
        setting=str(rng.choice(CATEGORIES["setting"],p=[.69,.27,.04]))
        prior=str(rng.choice(CATEGORIES["prior_antibiotic"],p=[.62,.32,.06]))
        previous=str(rng.choice(CATEGORIES["prior_resistance"],p=[.71,.18,.11]))
        # This is a fictional latent signal, not a disease mechanism.
        pathogen=str(rng.choice(CATEGORIES["organism"],p=[.76,.24]))
        latent=rng.normal(0,.50)
        for j,ab in enumerate(CATEGORIES["candidate"]):
            logit=(-2.1 + [.0,.55,.20,.95][j]+.17*age
                   + .40*(setting=="Inpatient") + .65*(prior=="Yes")
                   + 1.0*(previous=="Yes") + .58*(pathogen=="K. pneumoniae")
                   + .35*(j==1 and prior=="Yes") + .5*(j==3 and pathogen=="K. pneumoniae")
                   + latent)
            prob=1/(1+np.exp(-logit))
            rows.append({"case_id":f"FICT-{i:04d}","age_group":AGE_GROUPS[age],"sex":sex,
                         "setting":setting,"prior_antibiotic":prior,"prior_resistance":previous,
                         "organism":pathogen,"candidate":ab,LABEL:int(rng.random()<prob)})
    return pd.DataFrame(rows)

def validate_training(frame, source_mode):
    if list(frame.columns)!=REAL_TEMPLATE:
        raise ValueError("Training columns must be exactly: "+", ".join(REAL_TEMPLATE))
    if frame.empty or frame[REAL_TEMPLATE].isna().any().any():
        raise ValueError("Do not silently impute missing fields; use the explicit supported Unknown category where appropriate.")
    df=frame.copy()
    for c in REAL_TEMPLATE[:-1]:
        df[c]=df[c].astype(str).str.strip()
        if df[c].eq("").any(): raise ValueError(f"Empty field: {c}")
    if not df.case_id.str.fullmatch(r"[A-Za-z0-9_-]{1,80}").all():
        raise ValueError("Use random de-identified case keys, not names, addresses or patient record numbers.")
    for c in FEATURES[:-1]:
        if not df[c].isin(CATEGORIES[c]).all(): raise ValueError(f"Unsupported category in {c}")
    if source_mode=="synthetic" and not df.candidate.isin(CATEGORIES["candidate"]).all():
        raise ValueError("Synthetic candidates must not be real antibiotic names.")
    if source_mode=="clinical" and df.candidate.str.startswith("Fictional").any():
        raise ValueError("Clinical labels must come from an authorized real study.")
    if df.candidate.nunique()>30: raise ValueError("Select up to 30 well-represented candidates for the research benchmark.")
    y=pd.to_numeric(df[LABEL],errors="raise")
    if not y.isin([0,1]).all(): raise ValueError("resistant must be numeric 0 or 1, with an explicit source label definition.")
    df[LABEL]=y.astype(int)
    if df.duplicated(["case_id","candidate"]).any(): raise ValueError("Duplicate case/candidate observations.")
    if df.case_id.nunique()<100 or df[LABEL].nunique()!=2:
        raise ValueError("At least 100 de-identified cases and both outcomes required. More data is strongly preferable.")
    if (df.groupby("case_id")[FEATURES[:-1]].nunique().max()>1).any():
        raise ValueError("All features must be consistent within a case.")
    return df

def split_groups(df):
    """60/20/20 group split. No case appears across partitions; not a temporal external test."""
    s=GroupShuffleSplit(n_splits=1,test_size=.4,random_state=SEED)
    a,b=next(s.split(df,groups=df.case_id))
    train,rest=df.iloc[a].copy(),df.iloc[b].copy()
    s=GroupShuffleSplit(n_splits=1,test_size=.5,random_state=SEED+1)
    v,t=next(s.split(rest,groups=rest.case_id))
    val,test=rest.iloc[v].copy(),rest.iloc[t].copy()
    assert not (set(train.case_id)&set(val.case_id) or set(train.case_id)&set(test.case_id) or set(val.case_id)&set(test.case_id))
    for x in (train,val,test):
        if x[LABEL].nunique()!=2: raise ValueError("A partition has only one outcome; cannot evaluate safely.")
    return train,val,test

def baseline_fit(df):
    overall=float(df[LABEL].mean())
    g=df.groupby(["organism","candidate"])[LABEL].agg(["sum","count"])
    # Shrink small cells to global prevalence, estimated on training only.
    return {"kind":"baseline","overall":overall,"cells":[{"organism":str(o),"candidate":str(c),"prob":float((r["sum"]+10*overall)/(r["count"]+10)),"n":int(r["count"])} for (o,c),r in g.iterrows()]}

def baseline_predict(payload,df):
    lookup={(r["organism"],r["candidate"]):r["prob"] for r in payload["cells"]}
    return np.array([lookup.get((o,c),payload["overall"]) for o,c in zip(df.organism,df.candidate)])

def candidates():
    return {"Logistic regression":LogisticRegression(C=1.0,max_iter=1000,random_state=SEED),
            "Random forest":RandomForestClassifier(n_estimators=80,max_depth=7,min_samples_leaf=15,random_state=SEED,n_jobs=1)}

def metrics(y,p):
    p=np.clip(np.asarray(p),1e-6,1-1e-6)
    z=(p>=.5).astype(int)
    return {"brier":float(brier_score_loss(y,p)),"log_loss":float(log_loss(y,p,labels=[0,1])),
            "roc_auc":float(roc_auc_score(y,p)),"average_precision":float(average_precision_score(y,p)),
            "balanced_accuracy_at_0_5":float(balanced_accuracy_score(y,z))}

def fit_set(df):
    enc=OneHotEncoder(handle_unknown="ignore",sparse_output=False)
    X=enc.fit_transform(df[FEATURES]); y=df[LABEL]
    result={name:est.fit(X,y) for name,est in candidates().items()}
    return enc,result

def evaluate(enc,ests,base,df):
    X=enc.transform(df[FEATURES]); y=df[LABEL]
    return {"Organism + candidate prevalence":metrics(y,baseline_predict(base,df)),
            **{name:metrics(y,est.predict_proba(X)[:,1]) for name,est in ests.items()}}

def export_estimator(name,enc,est,base):
    if name=="Organism + candidate prevalence": return base
    cats=[list(map(str,c)) for c in enc.categories_]
    if name=="Logistic regression":
        return {"kind":"logistic","categories":cats,"coef":est.coef_[0].tolist(),"intercept":float(est.intercept_[0])}
    forest=[]
    for estimator in est.estimators_:
        tr=estimator.tree_
        v=tr.value[:,0,:]
        probs=(v[:,1]/np.maximum(v.sum(axis=1),1e-12)).tolist()
        forest.append({"left":tr.children_left.tolist(),"right":tr.children_right.tolist(),
                       "feature":tr.feature.tolist(),"threshold":tr.threshold.tolist(),"prob":probs})
    return {"kind":"forest","categories":cats,"trees":forest}

def predict_export(payload, row):
    m=payload["model"] if "model" in payload else payload
    if m["kind"]=="baseline":
        return next((x["prob"] for x in m["cells"] if x["organism"]==row["organism"] and x["candidate"]==row["candidate"]),m["overall"])
    x=[int(str(row[f])==c) for f,cats in zip(FEATURES,m["categories"]) for c in cats]
    if m["kind"]=="logistic":
        z=m["intercept"]+sum(a*b for a,b in zip(x,m["coef"]))
        return 1/(1+math.exp(-z))
    ps=[]
    for tree in m["trees"]:
        node=0
        while tree["left"][node]!=tree["right"][node]:
            node=tree["left"][node] if x[tree["feature"][node]]<=tree["threshold"][node] else tree["right"][node]
        ps.append(tree["prob"][node])
    return sum(ps)/len(ps)

def check_profile(payload,row):
    """Reject unsupported combinations; missing context is never silently translated."""
    for f in FEATURES:
        if row.get(f) not in payload["supported"][f]: raise ValueError(f"Unsupported or missing feature: {f}")
    cell=next((c for c in payload["support_cells"] if c["organism"]==row["organism"] and c["candidate"]==row["candidate"]),None)
    if not cell or cell["n"]<30: raise ValueError("Insufficient training observations for this organism/candidate.")
    return predict_export(payload,row)

def train(df=None,source_mode="synthetic",source=DEMO_SOURCE,label_definition="Generated binary fictional outcome",output=OUT):
    if df is None: df=simulate()
    if source_mode not in ("synthetic","clinical"): raise ValueError("Unknown data provenance mode.")
    if source_mode=="clinical" and (not source or source==DEMO_SOURCE or not label_definition):
        raise ValueError("Clinical provenance and exact outcome definition are required.")
    df=validate_training(df,source_mode)
    tr,va,te=split_groups(df)
    enc,ests=fit_set(tr); base=baseline_fit(tr)
    validation=evaluate(enc,ests,base,va)
    # Minimize Brier score because the output is probabilistic. Never pick on holdout.
    selected=min(validation,key=lambda name:validation[name]["brier"])
    refit=pd.concat([tr,va],ignore_index=True)
    enc,ests=fit_set(refit); base=baseline_fit(refit)
    testing=evaluate(enc,ests,base,te)
    payload={"schema":1,"source_mode":source_mode,"source":source,"label_definition":label_definition,"scope":"Adult, urine culture research workflow; known organism; not a diagnosis or prescribing model.",
             "seed":SEED,"features":FEATURES,"selected":selected,"selected_by":"Lowest validation Brier score",
             "validation":validation,"test":testing,
             "counts":{k:{"rows":int(len(v)),"cases":int(v.case_id.nunique()),"prevalence":float(v[LABEL].mean())} for k,v in [("train",tr),("validation",va),("refit",refit),("test",te)]},
             "supported":{f:sorted(map(str,refit[f].unique())) for f in FEATURES},
             "support_cells":[{"organism":str(o),"candidate":str(c),"n":int(n)} for (o,c),n in refit.groupby(["organism","candidate"]).size().items()],
             "model":export_estimator(selected,enc,ests.get(selected),base)}
    # Confirm portable inference exactly reproduces the trained estimator on the held-out rows.
    reference=baseline_predict(base,te) if selected=="Organism + candidate prevalence" else ests[selected].predict_proba(enc.transform(te[FEATURES]))[:,1]
    portable=np.array([predict_export(payload,r) for r in te[FEATURES].to_dict("records")])
    assert np.max(np.abs(reference-portable))<1e-10
    payload["max_export_error"]=float(np.max(np.abs(reference-portable)))
    # Audit cases are fictional only. No patient-level rows are written in clinical mode.
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    return payload

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clinical-csv",type=Path,help="Authorized de-identified long-format CSV; never place raw records in Git.")
    parser.add_argument("--source",help="Exact study/provenance and data license")
    parser.add_argument("--label-definition",help="How resistant=1 and resistant=0 were determined")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.clinical_csv:
        if not args.source or not args.label_definition: parser.error("Clinical training requires --source and --label-definition.")
        dest=args.output or ROOT/"runtime"/"patient_research_model.json"
        # Clinical model export stays private and must not be bundled into the hosted demo.
        if dest.resolve()==OUT.resolve(): parser.error("Clinical exports cannot overwrite the public fictional demo.")
        p=train(pd.read_csv(args.clinical_csv), "clinical",args.source,args.label_definition,dest)
    else: p=train(output=args.output or OUT)
    print(json.dumps({k:v for k,v in p.items() if k!="model"},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
