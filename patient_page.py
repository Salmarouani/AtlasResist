"""Patient-characteristics research workflow using a fitted, real-data ARMD model."""
import json
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from patient_model import OUT, HISTORY, check_profile
from data_sources import specimen_data, MOROCCO

ARMD='https://doi.org/10.5061/dryad.jq2bvq8kp'
DERIVED='https://github.com/Misha-17/Data_Intelligence_Project'
@st.cache_data
def load_payload():
    return json.loads(OUT.read_text(encoding='utf-8'))

def ward_label(code):
    names=[n for bit,n in zip(code,['Inpatient','Outpatient','Emergency department','Intensive care']) if bit=='1']
    return ' + '.join(names) if names else 'No recorded ward flag'

def fmt_drug(drug):
    return drug[:1].upper()+drug[1:]

def model_table(p):
    return pd.DataFrame([{'Method':name,'Validation Brier':v['brier'],'Test Brier':p['test'][name]['brier'],
        'Test ROC-AUC':p['test'][name]['roc_auc'],'Test AP':p['test'][name]['average_precision'],
        'Test log loss':p['test'][name]['log_loss'],'Test balanced accuracy':p['test'][name]['balanced_accuracy_at_0_5']}
        for name,v in p['validation'].items()])

def patient_assessment():
    st.caption('PATIENT INTELLIGENCE · REAL-DATA RESEARCH MODEL')
    st.title('Personalized susceptibility assessment')
    st.write('Explore how age, care setting, organism and recorded antibiotic history affect estimated laboratory resistance to different tested candidates. Use hypothetical cases only.')
    st.warning('Research and hackathon demonstration only. The model is trained on a historical US dataset, not validated for Morocco or real patient treatment. It cannot select an antibiotic, determine safety, prescribe, dose, or predict clinical cure.')
    if not OUT.exists():
        st.error('Model artifact missing. Run python patient_model.py after placing both source files in private_data/.')
        return
    p=load_payload(); sup=p['supported']; m=p['test'][p['selected']]
    a,b,c,d=st.columns(4)
    a.metric('Selected model',p['selected'])
    b.metric('Scope patients',f"{p['source_counts']['scope_patients']:,}")
    c.metric('Held-out patients',f"{p['counts']['test']['patients']:,}")
    d.metric('Test ROC-AUC',f"{m['roc_auc']:.3f}")
    st.caption(f"Source: Stanford ARMD prepared subset · {p['source_counts']['scope_rows']:,} in-scope measured candidate results · patient-disjoint evaluation.")
    st.divider()
    st.subheader('1. Create a hypothetical patient profile')
    st.caption('Scope: adult urine culture with an already identified E. coli or K. pneumoniae organism, before candidate susceptibility results. No name, date of birth, ID or real patient records.')
    choices=st.multiselect('Select the candidate antibiotics to compare (not a treatment selection)',sup['candidate'],default=sup['candidate'][:3],format_func=fmt_drug)
    with st.form('clinical_research_form'):
        a,b=st.columns(2)
        age_order=sorted(sup['age_group'],key=lambda s:int(s.split('-')[0]) if s[0].isdigit() else 100)
        age=a.selectbox('Age group',age_order)
        org=b.selectbox('Known organism',sup['organism'])
        settings=[x['profile'] for x in p['ward_support'] if x['n']>=100]
        ward=a.selectbox('Recorded care setting',settings,index=settings.index('0100') if '0100' in settings else 0,format_func=ward_label)
        prior=b.selectbox('Time since last recorded antibiotic exposure',HISTORY)
        st.markdown('**Prior recorded resistance to each candidate**')
        st.caption('Not recorded is missing history, not a negative test or proof of no previous resistance.')
        history={}
        if choices:
            cols=st.columns(min(3,len(choices)))
            for i,drug in enumerate(choices):
                history[drug]=cols[i%len(cols)].selectbox(fmt_drug(drug),HISTORY,key='history_'+drug)
        safety=st.checkbox('Scenario has pregnancy, severe/complicated infection, kidney impairment, relevant allergies, or an unknown safety constraint')
        ack=st.checkbox('I confirm this is a fictional research scenario, not a real patient or treatment decision.')
        submitted=st.form_submit_button('Run research assessment',type='primary',width='stretch')
    if submitted:
        if not ack: st.error('Confirm the fictional-case requirement before generating estimates.')
        elif safety: st.warning('Assessment withheld: the model does not evaluate clinical safety constraints.')
        elif not choices: st.error('Select at least one candidate.')
        else:
            st.subheader('2. Estimated laboratory resistance — research comparison')
            values=[]; inputs={'age_group':age,'organism':org,'ward_profile':ward,'prior_antibiotic':prior}
            for drug in choices:
                cell=next((c for c in p['support_cells'] if c['organism']==org and c['candidate']==drug),None)
                try:
                    row={**inputs,'candidate':drug,'prior_resistance':history[drug]}
                    prob=check_profile(p,row)
                    values.append({'Candidate':fmt_drug(drug),'Model resistance estimate (%)':round(100*prob,1),'Refit organism/drug tests':cell['n'],'Status':'Research estimate only'})
                except ValueError as err:
                    values.append({'Candidate':fmt_drug(drug),'Model resistance estimate (%)':None,'Refit organism/drug tests':cell['n'] if cell else 0,'Status':str(err)})
            frame=pd.DataFrame(values)
            st.dataframe(frame,hide_index=True,width='stretch',column_config={'Model resistance estimate (%)':st.column_config.NumberColumn(format='%.1f%%')})
            st.info('These unranked probabilities estimate the laboratory resistance label for a hypothetical profile within the source cohort. Lower resistance does not establish a safe, appropriate or effective treatment. No candidate is endorsed.')
            st.caption('Counts describe training support, not an individual confidence interval. Missing history, different healthcare systems, untested drugs and local resistance can change validity.')
            st.subheader('3. Independent Morocco surveillance context')
            raw=specimen_data()
            urinary=raw[(raw.pathogen==org)&(raw.specimen=='Urinary isolates')]
            st.dataframe(urinary[['antibiotic','resistance_pct','specimen_total_isolates']].rename(columns={'resistance_pct':'Observed national resistance (%)','specimen_total_isolates':'All isolates in specimen category'}),hide_index=True,width='stretch')
            st.caption('2024 published national data; no city-level or patient-specific prediction. Total isolates are specimen totals, not drug-specific denominators. These data were not used to train or calibrate the individual model.')
            st.markdown(f'[Morocco national AMR report]({MOROCCO})')
    st.divider()
    st.subheader('Model comparison and evaluation')
    st.markdown('**Selection rule:** minimize Brier score on the validation partition; refit on training + validation; report the untouched patient-disjoint test once.')
    st.dataframe(model_table(p).round(4),hide_index=True,width='stretch')
    st.caption('*Brier score and log loss: lower is better. ROC-AUC and average precision: higher indicates better discrimination. Balanced accuracy uses a mathematical 0.5 threshold, not a clinical cutoff.')
    st.markdown(f"**Selected:** {p['selected']} — validation Brier {p['validation'][p['selected']]['brier']:.4f}, held-out Brier {m['brier']:.4f}.")
    l,r=st.columns(2)
    with l:
        st.subheader('Held-out patient partitions')
        rows=[{'Partition':k.title(),'Observations':v['rows'],'Unique patients':v['patients'],'Resistance prevalence (%)':round(v['prevalence']*100,1)} for k,v in p['counts'].items() if k!='refit']
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
        st.caption('All records belonging to a patient stay in one partition. These are source-provided partitions, not a prospective or independent-site test.')
    with r:
        st.subheader('Probability reliability')
        cal=p['calibration']
        fig=go.Figure([go.Scatter(x=[0,1],y=[0,1],mode='lines',line={'dash':'dash','color':'#9ca3af'},name='Ideal'),
             go.Scatter(x=[v['mean_predicted'] for v in cal],y=[v['observed_rate'] for v in cal],mode='lines+markers',name=p['selected'],line={'color':'#087C78'},text=[f"{v['n']:,} tests" for v in cal])])
        fig.update_layout(height=260,margin=dict(l=5,r=5,t=5,b=5),xaxis_title='Mean predicted resistance',yaxis_title='Observed resistance',xaxis=dict(range=[0,1]),yaxis=dict(range=[0,1]),legend=dict(orientation='h'))
        st.plotly_chart(fig,width='stretch',config={'displaylogo':False})
    with st.expander('Held-out performance by antibiotic and organism'):
        for key in ['test_by_drug','test_by_organism']:
            st.dataframe(pd.DataFrame(p[key]).round(4),hide_index=True,width='stretch')
    with st.expander('Data provenance, model rationale and exclusions'):
        st.markdown(f"""
- **Training source:** [Stanford ARMD dataset]({ARMD}); [prepared third-party subset]({DERIVED}), supplied by the project owner. The original ARMD dataset is listed under CC0. The processed repository has no clearly identified separate license; the raw supplied files are not redistributed.
- **Outcome:** source 0 = resistant, 1 = susceptible; recoded to 1 = resistant for probability estimation. Unrecorded tests are not labelled.
- **Inputs:** source age band, known organism, candidate antibiotic, ward flag combination and the two strictly pre-culture recorded history categories. The known-organism workflow occurs after identification, not before urine culture.
- **Exclusions:** anonymous gender coding, labs/vitals with undocumented units or exact timing, patient/culture identifiers, shifted dates, and current lab outcome. Allergies, pregnancy and clinical severity are not available to the model.
- **Baseline:** smoothed organism/drug prevalence. Logistic regression learns a regularized additive effect. Random forest learns nonlinear interactions using multiple trees.
- **Real-world limits:** the prepared source's sampling and coding could not be independently audited against the raw archive. No external validation, no prospective study, and no local facility validation in Morocco.
""")
