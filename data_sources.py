"""Source metadata and transcribed Morocco public surveillance aggregates."""
from pathlib import Path
import json
import pandas as pd
ROOT = Path(__file__).resolve().parent
WHO = "https://www.who.int/publications/i/item/9789240116337"
ECDC = "https://www.ecdc.europa.eu/sites/default/files/documents/EUEEA_trend_tables_for_individual_isolates_2020.pdf"
MOROCCO = "https://www.echelle11.com/telechargements/1795826439877-Surveillance-resistance-antimicrobiens-Maroc-rapport-2024.pdf"
MOROCCO_INDEX = "https://www.echelle11.com/documents/resistance-antimicrobiens-maroc-rapport-surveillance-2024"
NATURAL_EARTH = "https://www.naturalearthdata.com/downloads/110m-cultural-vectors/110m-admin-0-countries/"
WHONET = "https://whonet.org/"
AGES = ["0–14 years", "15–40 years", "41–60 years", "Over 60 years"]
FAMILIES = ["Penicillins", "Third-generation cephalosporins", "Aminoglycosides", "Carbapenems", "Fluoroquinolones", "Cotrimoxazole"]
MOROCCO_AGES = {
    "E. coli": [[75,72,74,74],[28,27,30,31],[19,17,20,21],[8,6,7,6],[32,37,46,53],[46,40,44,47]],
    "K. pneumoniae": [[97,96,95,94],[78,66,62,61],[65,54,50,49],[34,41,33,36],[67,66,63,64],[64,60,59,55]]
}
SPECIMENS = ["Urinary isolates", "Blood culture isolates", "Respiratory isolates"]
MOLECULES = ["Ampicillin", "Amoxicillin/clavulanate", "Cefotaxime", "Ceftriaxone", "Ceftazidime", "Cefepime", "Imipenem", "Ertapenem", "Ciprofloxacin", "Levofloxacin", "Gentamicin", "Amikacin", "Cotrimoxazole"]
MOROCCO_SPECIMENS = {
    "E. coli": [[5929,73,52,20,23,25,24,3,4,43,42,13,6,44],[350,86,65,57,52,53,51,10,17,56,54,31,8,58],[172,91,76,56,56,60,60,9,16,71,69,31,11,58]],
    "K. pneumoniae": [[2109,None,69,45,53,55,55,25,29,57,57,40,25,54],[643,None,87,81,81,81,77,38,43,75,75,66,31,67],[476,None,72,63,60,59,62,29,35,58,57,47,24,56]]
}
CITIES = [
    ("Casablanca",33.57,-7.59,"CHU, Institut Pasteur, Cheikh Khalifa Hospital"),
    ("Rabat",34.02,-6.84,"CHU, National Institute of Hygiene, Mohammed V Military Hospital, Cheikh Zayed Hospital"),
    ("Fès",34.03,-5.00,"CHU"),("Marrakech",31.63,-8.00,"CHU, Avicenne Military Hospital"),
    ("Oujda",34.68,-1.91,"CHU"),("Béni Mellal",32.34,-6.35,"Regional/provincial hospital"),
    ("Tétouan",35.57,-5.37,"Regional/provincial hospital"),("Meknès",33.89,-5.55,"Moulay Ismail Military Hospital")
]

def age_data():
    return pd.DataFrame([{"country":"Morocco","year":2024,"pathogen":p,"group":g,"age":a,"resistance_pct":arr[i][j],"source":"Tables 2–3, all specimen types", "scope":"Age stratum"}
                         for p,arr in MOROCCO_AGES.items() for i,g in enumerate(FAMILIES) for j,a in enumerate(AGES)])

def specimen_data():
    return pd.DataFrame([{"country":"Morocco","year":2024,"pathogen":p,"specimen":s,"antibiotic":a,"resistance_pct":arr[i][j+1],"specimen_total_isolates":arr[i][0],"source":"Figures 7b and 9b"}
                         for p,arr in MOROCCO_SPECIMENS.items() for i,s in enumerate(SPECIMENS) for j,a in enumerate(MOLECULES) if arr[i][j+1] is not None])

def map_boundaries():
    return json.loads((ROOT / "data" / "natural_earth_110m.json").read_text(encoding="utf-8"))

if __name__ == "__main__":
    age_data().to_csv(ROOT / "data" / "morocco_age_2024.csv",index=False)
    specimen_data().to_csv(ROOT / "data" / "morocco_specimen_2024.csv",index=False)
