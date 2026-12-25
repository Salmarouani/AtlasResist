"""ResistAtlas research model: patient-disjoint ARMD urinary isolate susceptibility.
No patient-level data or identifiers are exported. This is not clinical prescribing.
"""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (brier_score_loss, roc_auc_score, average_precision_score,
                             log_loss, balanced_accuracy_score)
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data'/'patient_clinical_model.json'
SEED=42
SOURCE="Stanford ARMD (Dryad 10.5061/dryad.jq2bvq8kp), user-supplied prepared subset from Misha-17/Data_Intelligence_Project"
ORGANISMS={'escherichia coli':'E. coli','klebsiella pneumoniae':'K. pneumoniae'}
HISTORY=['Not recorded','1–30 days','31–90 days','91–365 days','Over 365 days']
WARD_FIELDS=['ward_ip','ward_op','ward_er','ward_icu']
FEATURES=['age_group','organism','candidate','ward_profile','prior_antibiotic','prior_resistance']
REQUIRED=['patient_id','culture_id','organism','candidate_antibiotic','culture_type','label','age_group','split',*WARD_FIELDS,'prior_abx_days_ago','prior_candidate_resistance_days_ago']
BASE='Organism + candidate prevalence'
LR='Logistic regression'
RF='Random forest'

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def history_bin(values):
    s=pd.to_numeric(values,errors='coerce')
    if (s.dropna()<=0).any(): raise ValueError('History must occur strictly before culture order')
    return pd.cut(s,bins=[0,30,90,365,float('inf')],labels=HISTORY[1:]).astype('object').fillna(HISTORY[0])

def prepare(path, dictionary):
    raw=pd.read_parquet(path)
    if not set(REQUIRED)<=set(raw.columns): raise ValueError('Required clinical columns missing')
    d=pd.read_csv(dictionary)
    if 'canonical_field' not in d or not set(REQUIRED)<=set(d.canonical_field): raise ValueError('Dictionary does not cover required source fields')
    label=d.loc[d.canonical_field=='label','description'].iloc[0]
    if 'Susceptible is 1' not in label or 'resistant is 0' not in label: raise ValueError('Source label definition changed')
    if raw[REQUIRED[:7]+['age_group','split',*WARD_FIELDS]].isna().any().any(): raise ValueError('Missing required key, label, age or ward flag')
    if not raw.label.isin([0,1]).all() or set(raw.split)!={'train','validation','test'}: raise ValueError('Unknown label or split')
    if raw.groupby('patient_id').split.nunique().max()!=1: raise ValueError('Patient leakage across partitions')
    if raw.duplicated(['patient_id','culture_id','organism','candidate_antibiotic']).any(): raise ValueError('Duplicated observation grain')
    sub=raw[(raw.culture_type=='URINE')&raw.organism.isin(ORGANISMS)].copy()
    if not sub[WARD_FIELDS].isin([0,1]).all().all(): raise ValueError('Unknown ward flag')
    sub['organism']=sub.organism.map(ORGANISMS)
    sub['candidate']=sub.candidate_antibiotic.astype(str)
    sub['ward_profile']=sub[WARD_FIELDS].astype(str).agg(''.join,axis=1)
    sub['prior_antibiotic']=history_bin(sub.prior_abx_days_ago)
    sub['prior_resistance']=history_bin(sub.prior_candidate_resistance_days_ago)
    sub['resistant']=1-sub.label.astype(int)
    sub['age_group']=sub.age_group.astype(str)
    counts={'source_rows':len(raw),'source_patients':raw.patient_id.nunique(),'source_cultures':raw.culture_id.nunique(),'urine_rows':int((raw.culture_type=='URINE').sum()),'scope_rows':len(sub),'scope_patients':sub.patient_id.nunique(),'scope_cultures':sub.culture_id.nunique()}
    return sub, {k:int(v) for k,v in counts.items()}

def fit_baseline(df):
    overall=float(df.resistant.mean())
    cells=df.groupby(['organism','candidate']).resistant.agg(['sum','count'])
    return {'kind':'baseline','overall':overall,'cells':[{'organism':o,'candidate':c,'prob':float((r['sum']+20*overall)/(r['count']+20))} for (o,c),r in cells.iterrows()]}

def baseline_predict(m,df):
    lookup={(c['organism'],c['candidate']):c['prob'] for c in m['cells']}
    return np.array([lookup.get((o,c),m['overall']) for o,c in zip(df.organism,df.candidate)])

def fit_models(df):
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32)
    X=enc.fit_transform(df[FEATURES]); y=df.resistant
    models={LR:LogisticRegression(C=1.0,max_iter=500,random_state=SEED),
            RF:RandomForestClassifier(n_estimators=64,max_depth=9,min_samples_leaf=40,max_features='sqrt',n_jobs=2,random_state=SEED)}
    with threadpool_limits(limits=2):
        for name,model in models.items():
            model.fit(X,y)
    return enc,models,fit_baseline(df)

def scores(y,p):
    p=np.clip(np.asarray(p),1e-8,1-1e-8)
    return {'brier':float(brier_score_loss(y,p)), 'roc_auc':float(roc_auc_score(y,p)),
            'average_precision':float(average_precision_score(y,p)), 'log_loss':float(log_loss(y,p,labels=[0,1])),
            'balanced_accuracy_at_0_5':float(balanced_accuracy_score(y,p>=.5))}

def predictions(models,enc,base,df):
    X=enc.transform(df[FEATURES])
    return {BASE:baseline_predict(base,df),**{n:m.predict_proba(X)[:,1] for n,m in models.items()}}

def export_model(name,enc,models,base):
    if name==BASE:return base
    est=models[name]; cats=[list(map(str,a)) for a in enc.categories_]
    if name==LR:return {'kind':'logistic','categories':cats,'coef':est.coef_[0].tolist(),'intercept':float(est.intercept_[0])}
    trees=[]
    for e in est.estimators_:
        t=e.tree_; v=t.value[:,0,:]
        trees.append({'left':t.children_left.tolist(),'right':t.children_right.tolist(),'feature':t.feature.tolist(),'threshold':t.threshold.tolist(),'prob':(v[:,1]/v.sum(axis=1)).tolist()})
    return {'kind':'forest','categories':cats,'trees':trees}

def predict_export(payload,row):
    m=payload['model']
    if m['kind']=='baseline':
        return next((c['prob'] for c in m['cells'] if c['organism']==row['organism'] and c['candidate']==row['candidate']),m['overall'])
    x=[int(row[f]==cat) for f,cats in zip(payload['features'],m['categories']) for cat in cats]
    if m['kind']=='logistic':
        z=m['intercept']+sum(a*b for a,b in zip(x,m['coef']))
        return 1/(1+math.exp(-z))
    out=[]
    for t in m['trees']:
        i=0
        while t['left'][i]!=t['right'][i]:
            i=t['left'][i] if x[t['feature'][i]]<=t['threshold'][i] else t['right'][i]
        out.append(t['prob'][i])
    return sum(out)/len(out)

def check_profile(p,row):
    for f in p['features']:
        if row.get(f) not in p['supported'][f]:raise ValueError(f'Unsupported or missing feature: {f}')
    c=next((c for c in p['support_cells'] if c['organism']==row['organism'] and c['candidate']==row['candidate']),None)
    if not c or c['n']<100 or min(c['resistant'],c['n']-c['resistant'])<10:
        raise ValueError('Insufficient organism/candidate observations in refit data')
    w=next((c for c in p['ward_support'] if c['profile']==row['ward_profile']),None)
    if not w or w['n']<100:raise ValueError('Insufficient observations for this care-setting combination')
    return predict_export(p,row)

def partition_stats(parts):
    return {name:{'rows':len(d),'patients':d.patient_id.nunique(),'cultures':d.culture_id.nunique(),'resistant':int(d.resistant.sum()),'prevalence':float(d.resistant.mean())} for name,d in parts.items()}

def train(path,dictionary,output=OUT):
    df,counts=prepare(path,dictionary)
    tr=df[df.split=='train']; va=df[df.split=='validation']; te=df[df.split=='test']
    if set(tr.patient_id)&set(va.patient_id) or set(tr.patient_id)&set(te.patient_id) or set(va.patient_id)&set(te.patient_id):raise ValueError('Patient overlap')
    print('Scope:',counts,flush=True)
    print('Training candidates...',flush=True)
    enc,models,base=fit_models(tr)
    vp=predictions(models,enc,base,va)
    val={name:scores(va.resistant,p) for name,p in vp.items()}
    selected=min(val,key=lambda k:val[k]['brier'])
    print('Validation:',json.dumps(val),'Selected:',selected,flush=True)
    refit=pd.concat([tr,va],ignore_index=True)
    print('Refitting on train + validation...',flush=True)
    enc,models,base=fit_models(refit)
    tp=predictions(models,enc,base,te)
    test={name:scores(te.resistant,p) for name,p in tp.items()}
    p={'schema':3,'source':SOURCE,'source_mode':'real_derived_clinical','source_hashes':{'analytical.parquet':digest(path),'final_data_dictionary.csv':digest(dictionary)},
       'label_definition':'Resistance = 1 (source label 0); susceptibility = 0 (source label 1). Only measured binary outcomes; no imputation of untested drugs.',
       'scope':'Adult urine isolates; E. coli or K. pneumoniae identified, before candidate susceptibility result. Hypothetical research only.',
       'seed':SEED,'features':FEATURES,'selected':selected,'selected_by':'Lowest validation Brier score (resistance probability)',
       'validation':val,'test':test,'source_counts':counts,'counts':partition_stats({'train':tr,'validation':va,'refit':refit,'test':te}),
       'supported':{f:sorted(map(str,refit[f].unique())) for f in FEATURES},
       'support_cells':[{'organism':o,'candidate':c,'n':int(len(g)),'resistant':int(g.resistant.sum())} for (o,c),g in refit.groupby(['organism','candidate'])],
       'ward_support':[{'profile':str(k),'n':int(v)} for k,v in refit.ward_profile.value_counts().items()],
       'model':export_model(selected,enc,models,base)}
    # Aggregate performance by antibiotic and organism on the untouched provided test split.
    te=te.copy(); te['prob']=tp[selected]
    p['test_by_drug']=[{'candidate':str(c),'n':len(g),'resistant':int(g.resistant.sum()),**scores(g.resistant,g.prob)} for c,g in te.groupby('candidate') if g.resistant.nunique()==2]
    p['test_by_organism']=[{'organism':str(c),'n':len(g),'resistant':int(g.resistant.sum()),**scores(g.resistant,g.prob)} for c,g in te.groupby('organism') if g.resistant.nunique()==2]
    te['bin']=pd.cut(te.prob,bins=np.linspace(0,1,11),include_lowest=True)
    p['calibration']=[{'n':len(g),'mean_predicted':float(g.prob.mean()),'observed_rate':float(g.resistant.mean())} for _,g in te.groupby('bin',observed=True) if len(g)>=30]
    # Verify portable inference against fitted estimator on a deterministic sample.
    sample=te.sample(min(500,len(te)),random_state=SEED)
    err=max(abs(predict_export(p,r)-r['prob']) for r in sample.to_dict('records'))
    assert err<1e-8,err
    p['max_export_error']=float(err)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(p,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    if output.resolve()==OUT.resolve():
        (OUT.parent/'patient_model_report.json').write_text(json.dumps({k:v for k,v in p.items() if k!='model'},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Test:',json.dumps(test),flush=True)
    print('Counts:',json.dumps(p['counts']),flush=True)
    print('Portable error:',err,'Saved:',output,flush=True)
    return p

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=ROOT/'private_data'/'analytical.parquet')
    ap.add_argument('--dictionary',type=Path,default=ROOT/'private_data'/'final_data_dictionary.csv')
    ap.add_argument('--output',type=Path,default=OUT)
    args=ap.parse_args()
    train(args.data,args.dictionary,args.output)

if __name__=='__main__':main()
