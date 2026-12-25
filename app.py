"""ResistAtlas — entire web application authored in Python with Streamlit."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_sources import ROOT, ECDC, MOROCCO, MOROCCO_INDEX, WHO, WHONET, NATURAL_EARTH, CITIES, AGES, FAMILIES, SPECIMENS, age_data, specimen_data
from model import load_data, save_results
from clustering import GROUPS, save_clusters
from maps import geo_map, PATTERNS
from services import PLANS, validate_upload, subscribe, get_subscription, cancel
from patient_page import patient_assessment

st.set_page_config(page_title="ResistAtlas | AMR intelligence", page_icon="🧬", layout="wide")
TEAL = "#087C78"
DARK = "#17333D"
COLORS = ["#087C78","#D6A446","#B45155"]

@st.cache_data
def data():
    return load_data()

@st.cache_data
def reports():
    return (json.loads((ROOT/"data/model_report.json").read_text()),
            pd.read_csv(ROOT/"data/model_holdout.csv"),
            json.loads((ROOT/"data/cluster_report.json").read_text()),
            pd.read_csv(ROOT/"data/cluster_holdout.csv"))

def title(kicker, heading, description):
    st.caption(kicker.upper())
    st.title(heading)
    st.write(description)

def source(text,url):
    st.caption(f"Source: [{text}]({url})")

def csv_download(df,name,label="Download CSV"):
    st.download_button(label,df.to_csv(index=False).encode("utf-8"),file_name=name,mime="text/csv",key=name)

def plot(fig):
    fig.update_layout(font={"family":"Arial","color":DARK}, paper_bgcolor="white",
                      legend_title_text="",margin={"l":10,"r":10,"t":15,"b":10})
    st.plotly_chart(fig,width="stretch",config={"displaylogo":False,"scrollZoom":True})

def rate_bars(frame,label,value="rate",height=310):
    fig=px.bar(frame,x=value,y=label,orientation="h",color_discrete_sequence=[TEAL],text_auto=".1f")
    fig.update_traces(texttemplate="%{x:.1f}%",textposition="outside",cliponaxis=False,
                      hovertemplate="%{y}<br>%{x:.1f}% resistance<extra></extra>")
    fig.update_xaxes(range=[0,110],title="Reported resistance (%)")
    fig.update_yaxes(title="",autorange="reversed")
    fig.update_layout(height=height)
    plot(fig)

def wilson(rate,n):
    if n<30: return "Withheld (n < 30)"
    p=rate/100; z=1.96
    den=1+z*z/n; center=(p+z*z/(2*n))/den; rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return f"{max(0,(center-rad)*100):.1f}–{min(100,(center+rad)*100):.1f}%"

def atlas():
    title("Geographic surveillance","Resistance atlas","Explore real European invasive bacterial isolate surveillance. Select a pathogen, antimicrobial family and historical year to compare reporting populations.")
    df=data()
    a,b,c,d=st.columns([1,1.5,1,1.3])
    pathogen=a.selectbox("Bacterial pathogen",sorted(df.pathogen.unique()))
    group=b.selectbox("Antimicrobial group",GROUPS)
    year=c.selectbox("Observation year",sorted(df.year.unique(),reverse=True))
    country=d.selectbox("Selected population",sorted(df.country.unique()),index=sorted(df.country.unique()).index("France"))
    rows=df[(df.pathogen==pathogen)&(df.drug==group)&(df.year==year)]
    chosen=rows[rows.country==country]
    m1,m2,m3,m4=st.columns(4)
    m1.metric("Reporting countries",rows.country.nunique())
    m2.metric("Tests reported",f"{rows.n.sum():,}")
    m3.metric("Unweighted country mean",f"{rows.rate.mean():.1f}%")
    m4.metric("Geographic spread",f"{rows.rate.max()-rows.rate.min():.1f} pp")
    left,right=st.columns([1.7,1])
    with left:
        st.subheader("Reported resistance by country")
        plot(geo_map(rows,selected=country))
        st.caption("Hover to inspect country rates. Drag or zoom to explore. Grey countries have no matching observation. Offline interactive map: Natural Earth 1:110m boundaries.")
    with right:
        st.subheader(country)
        if len(chosen):
            r=chosen.iloc[0]
            st.metric("Observed resistance",f"{r.rate:.1f}%")
            st.write(f"**{r.n:,}** tested invasive isolates")
            st.write("Approximate 95% Wilson interval:",wilson(r.rate,r.n))
            st.caption("Approximate interval uses the published rounded rate and tested count. It does not account for sampling bias.")
        else: st.warning("No matching observation. Missing data are not zero.")
        comp=df[(df.country==country)&(df.pathogen==pathogen)&(df.year==year)]
        rate_bars(comp,"drug",height=270)
    st.divider()
    left,right=st.columns([1,1])
    with left:
        st.subheader("Historical trend")
        hist=df[(df.country==country)&(df.pathogen==pathogen)&(df.drug==group)]
        fig=px.line(hist,x="year",y="rate",markers=True,color_discrete_sequence=[TEAL],labels={"rate":"Resistance (%)","year":"Year"})
        fig.update_xaxes(dtick=1)
        fig.update_yaxes(range=[0,max(10,float(hist.rate.max())*1.18)] if len(hist) else [0,100])
        plot(fig)
    with right:
        st.subheader("Observed population data")
        st.dataframe(rows[["country","rate","n"]].sort_values("country").rename(columns={"rate":"Resistance (%)","n":"Tested isolates"}),hide_index=True,height=330,width="stretch")
        csv_download(rows,"ecdc_filtered.csv")
    source("ECDC EARS-Net 2020 trend tables, 2016–2020; blood/CSF invasive isolates",ECDC)

def morocco():
    title("Morocco national surveillance","Population intelligence in Morocco","Explore 2024 published national age and specimen strata, plus cities designated in the sentinel network.")
    a,b,c=st.columns([1,1.5,1])
    pathogen=a.selectbox("Bacterial pathogen",["E. coli","K. pneumoniae"],key="mor_path")
    group=b.selectbox("Antimicrobial family",FAMILIES,index=4)
    city=c.selectbox("Designated sentinel city",[c[0] for c in CITIES],index=1)
    ages=age_data(); specs=specimen_data()
    m1,m2,m3=st.columns(3)
    m1.metric("Reported isolates (all pathogens)","15,124")
    m2.metric("Designated sentinel cities","8")
    m3.metric("City resistance data","Unavailable")
    l,r=st.columns([1.6,1])
    with l:
        st.subheader("Surveillance network")
        plot(geo_map(selected=city,morocco=True))
        site=next(x for x in CITIES if x[0]==city)
        st.write(f"**{city}:** {site[3]}")
        st.caption("Locations indicate designated surveillance sites, not city-level rates or current participation. Geographic boundaries supplied by Natural Earth; northern Morocco view.")
    with r:
        st.subheader("Resistance by age group")
        filt=ages[(ages.pathogen==pathogen)&(ages.group==group)]
        rate_bars(filt,"age","resistance_pct",height=350)
        st.info("Age groups describe national tested isolates across all specimen types; do not combine with specimen strata to infer individual risks.")
    st.divider()
    st.subheader("Resistance by specimen type")
    specimen=st.selectbox("Specimen context",SPECIMENS)
    f=specs[(specs.pathogen==pathogen)&(specs.specimen==specimen)]
    st.metric("Total isolates in this specimen category",f"{int(f.specimen_total_isolates.iloc[0]):,}")
    rate_bars(f,"antibiotic","resistance_pct",height=475)
    st.caption("Specimen category is not a clinical diagnosis. Total specimen isolates are not drug-specific tested denominators. Rates were transcribed from published figures; missing combinations are omitted.")
    a,b=st.columns(2)
    with a: csv_download(ages[ages.pathogen==pathogen],"morocco_age_profiles.csv")
    with b: csv_download(specs[specs.pathogen==pathogen],"morocco_specimen_profiles.csv")
    source("Moroccan Ministry of Health, national AMR annual report 2024 (May 2026), Table 1, Tables 2–3, Figs. 7b and 9b; mirrored PDF",MOROCCO)
    st.caption(f"[Report catalog]({MOROCCO_INDEX})")

def ai_lab():
    report,holdout,clusters,cluster_rows=reports()
    title("Artificial intelligence","AI laboratory","Two complementary ML experiments on real data: profile clustering for exploratory analysis and forecasting tested against an honest baseline.")
    st.subheader("1. Discover similar resistance profiles with K-means")
    pathogen=st.selectbox("Cluster pathogen",sorted(cluster_rows.pathogen.unique()))
    rows=cluster_rows[cluster_rows.pathogen==pathogen]
    stats=clusters[pathogen]
    a,b,c,d=st.columns(4)
    a.metric("Train profiles",stats["train_profiles"])
    b.metric("Held-out profiles",stats["test_profiles"])
    c.metric("Clusters",stats["k"])
    d.metric("2020 silhouette",f"{stats['heldout_silhouette']:.2f}")
    st.write("Each country's profile contains four observed resistance percentages. We standardize the variables on 2016–2019 data, train K-means separately for each pathogen, and assign unseen 2020 profiles to the learned centroids.")
    l,r=st.columns([1.55,1])
    with l: plot(geo_map(rows,clusters=True))
    with r:
        fig=px.scatter(rows,x=GROUPS[0],y=GROUPS[1],color="pattern",hover_name="country",
             color_discrete_map=PATTERNS,labels={GROUPS[0]:"Fluoroquinolones (%)",GROUPS[1]:"3rd-gen cephalosporins (%)"})
        fig.update_layout(height=365)
        plot(fig)
        cent=pd.DataFrame(stats["centroids"]).T.round(1)
        st.caption("Training centroids (% resistance), using all four groups.")
        st.dataframe(cent,width="stretch")
    st.info("Clusters are unsupervised, descriptive patterns, not clinical risk categories. Silhouette (−1 to 1) measures geometric cohesion/separation, not accuracy or health outcomes. The map uses actual held-out 2020 observations, not forecasts.")
    st.divider()
    st.subheader("2. Forecast annual aggregate resistance, audit before deploying")
    st.write("Ridge learns regularized linear relationships, while Random Forest learns nonlinear relationships across groups. Both use the previous two consecutive years and their change, plus country, pathogen and antimicrobial group. Both are research-only.")
    b1,b2,b3,b4=st.columns(4)
    b1.metric("Development targets (2018)",report["development_rows"])
    b2.metric("Validation targets (2019)",report["validation_rows"])
    b3.metric("Refit targets (2018–19)",report["refit_rows"])
    b4.metric("Test targets (2020)",report["test_rows"])
    results=pd.DataFrame([{"Method":k,"Validation MAE (pp)":v["mae"],"Test MAE (pp)":report["test"][k]["mae"],"Test RMSE (pp)":report["test"][k]["rmse"]} for k,v in report["validation"].items()])
    st.dataframe(results.round(2),hide_index=True,width="stretch")
    fig=px.bar(results,x="Method",y="Test MAE (pp)",color="Method",color_discrete_sequence=COLORS,text_auto=".2f")
    fig.update_layout(showlegend=False,height=300);fig.update_yaxes(rangemode="tozero")
    plot(fig)
    st.warning(f"2019 validation selected {report['selected_by_validation']}. On 2020 holdout, the best ML candidate by 2019 validation ({report['best_ml_by_validation']}) did not beat persistence. No forecasting model is promoted to clinical or current operational use.")
    st.write("Select a historical prediction to understand how models differ from observed resistance:")
    a,b,c=st.columns(3)
    hp=a.selectbox("Holdout pathogen",sorted(holdout.pathogen.unique()),key="hp")
    hd=b.selectbox("Holdout group",GROUPS,key="hd")
    subset=holdout[(holdout.pathogen==hp)&(holdout.drug==hd)]
    hc=c.selectbox("Holdout country",sorted(subset.country.unique()),key="hc")
    r=subset[subset.country==hc].iloc[0]
    comparison=pd.DataFrame({"Method":["Actual 2020","Persistence","Ridge regression","Random forest"],
                                 "rate":[r.rate,r.Persistence,r["Ridge regression"],r["Random forest"]]})
    rate_bars(comparison,"Method",height=250)
    left,right=st.columns(2)
    with left: csv_download(holdout,"heldout_forecasts_2020.csv")
    with right: csv_download(cluster_rows,"heldout_clusters_2020.csv")
    with st.expander("Reproduce training locally"):
        st.code("python model.py\npython clustering.py",language="powershell")
        st.write("All data, features, code, fixed seed, and output CSVs are bundled. The holdout year was not used for tuning. 2016–2020 is an archival demonstration, not a current clinical dataset.")
    source("ECDC EARS-Net trend tables, 2016–2020",ECDC)

def partner():
    title("Data exchange","Partner lab onboarding","Validate a strictly aggregate laboratory CSV before further human review. Upload remains in this running local app; never upload patient-level or identifiable data.")
    st.warning("No authorized hospital integration is connected. The example template is synthetic and never included in the real model training dataset.")
    template=pd.DataFrame([{"country":"Example population","year":2024,"pathogen":"E. coli","drug":"Fluoroquinolones","tested":100,"resistant":25},{"country":"Example population","year":2024,"pathogen":"K. pneumoniae","drug":"Carbapenems","tested":20,"resistant":4}])
    csv_download(template,"aggregate_template_SYNTHETIC.csv","Download example template")
    upload=st.file_uploader("Import aggregate CSV (max 2 MB)",type="csv")
    if upload:
        try:
            checked=validate_upload(upload.getvalue())
            a,b=st.columns(2);a.metric("Validated rows",len(checked));b.metric("Suppressed rates",int(checked.resistance_pct.isna().sum()))
            st.success("Schema and consistency checks passed. Authorized human quality review is still required.")
            st.dataframe(checked,hide_index=True,width="stretch")
            csv_download(checked,"validated_aggregate.csv")
        except Exception as e:
            st.error(str(e))
    st.subheader("Production data flow")
    st.write("Existing LIS/WHONET export → facility-side de-identification and deduplication → EUCAST/CLSI breakpoint version checks → aggregated S/I/R counts → quality gate → authorized central warehouse → steward-facing analytics.")
    st.caption("Minimum cell size of 30 is a conservative prototype display rule, not a legal or clinical standard. Public historic source retains published reported cells.")

def pricing():
    title("Business model","Subscription workspace","A hospital-first B2B SaaS model. The amounts are go-to-market hypotheses to test during customer discovery.")
    cols=st.columns(3)
    for (plan,(price,summary)),col in zip(PLANS.items(),cols):
        with col:
            with st.container(border=True):
                st.subheader(plan)
                st.metric("Proposed price",f"{price:,} MAD")
                st.caption("Per month" if plan=="Hospital" else ("One time / 90 days" if plan=="Pilot" else "Free"))
                st.write(summary)
    st.info("Demo subscription only. No payment, card details, external billing, login, or access control. A local SQLite record demonstrates the plan lifecycle.")
    with st.form("subscription"):
        org=st.text_input("Demo organization (use a fictional label)",value="Demo Hospital")
        plan=st.selectbox("Select plan",list(PLANS),index=2)
        confirm=st.form_submit_button("Activate demo plan",type="primary")
        if confirm:
            try:
                rec=subscribe(org,plan)
                st.session_state["active_org"]=rec["organization"]
            except ValueError as e: st.error(str(e))
    org=st.session_state.get("active_org",org.strip() or "Demo Hospital")
    record=get_subscription(org)
    if record:
        st.success(f"{record['organization']}: {record['plan']} · {record['status']}")
        st.write(f"Proposed listed price: {record['price_mad']:,} MAD. No amount charged.")
        if record["status"]=="DEMO ACTIVE" and st.button("Cancel demo plan"):
            cancel(org);st.rerun()
    st.divider()
    st.subheader("90-day pilot")
    st.write("Buyer: hospital medical director or stewardship lead. Partner: clinical microbiology laboratory. Measure reporting time, data completeness, concordance with local antibiograms, and workflow acceptance. Validate costs and willingness to pay before commercial launch.")
    st.metric("Illustrative annual recurring revenue", "240,000 MAD","10 hospital subscriptions × 2,000 MAD × 12 months")
    st.caption("Illustrative gross revenue only, excluding costs, churn, taxes, procurement and discounts.")

def about():
    title("Evidence and governance","What this MVP proves","All application features, charts, map geometry, machine learning, validation and SQLite services are authored in Python. Streamlit and Plotly provide the browser runtime.")
    st.markdown(f"""
### Data sources
- [Stanford ARMD patient-level archive](https://doi.org/10.5061/dryad.jq2bvq8kp) and [user-supplied prepared subset](https://github.com/Misha-17/Data_Intelligence_Project): real measured laboratory susceptibility outcomes; patient-disjoint modelling for adult urine isolates with two identified organisms.
- [ECDC EARS-Net country tables (2016–2020)]({ECDC}): 1,153 selected observations, 29 EU/EEA countries, two pathogens, four antimicrobial groups. Invasive isolates from blood/CSF.
- [Morocco national RAM report (2024 data, May 2026 publication)]({MOROCCO}): national age and specimen strata and designated sentinel cities. Not used for ECDC model training.
- [WHO GLASS 2025 global report]({WHO}): problem framing and future standardized source, not used for training.
- [Natural Earth country boundaries]({NATURAL_EARTH}): public-domain low-resolution geographic geometry bundled locally.
- [WHONET]({WHONET}): established free laboratory software and potential integration partner, not a claimed integration.
### Limitations
Historical observational data are subject to reporting, selection, testing and breakpoint differences.
Resistance percentages are measured among tested isolates, not individual therapeutic success.
No Moroccan city-level resistance data, no age-by-specimen cross-tabulation, no current patient data or clinical prescribing validation.
The prototype is not a medical device or a prescribing system.
Clinical deployment requires recent relevant data, facility-level external validation, governance and regulatory assessment, including [Moroccan Law 09-08](https://www.cndp.ma/wp-content/uploads/2023/11/Loi-09-08-Fr.pdf).
""")

with st.sidebar:
    st.title("ResistAtlas")
    st.caption("AMR intelligence")
    page=st.radio("Workspace",["Patient assessment","Resistance atlas","Morocco populations","AI laboratory","Data exchange","Subscriptions","Evidence & methodology"],label_visibility="collapsed")
    st.divider()
    st.caption("DATA: ARMD clinical subset · ECDC · Morocco 2024")
    st.caption("Python / Streamlit / scikit-learn")
    st.warning("Research prototype\n\nNo clinical prescribing or patient-specific treatment advice.")

st.info("**Research prototype, not a prescription.** Patient assessment uses a real-data model on fictional cases only; surveillance results are separate population-level evidence.")
{"Patient assessment":patient_assessment,"Resistance atlas":atlas,"Morocco populations":morocco,"AI laboratory":ai_lab,"Data exchange":partner,
 "Subscriptions":pricing,"Evidence & methodology":about}[page]()
