"""Local, demonstrative business services and aggregate validation. No payment processor."""
from pathlib import Path
import sqlite3, re
from contextlib import closing
from datetime import datetime, timezone
from io import BytesIO
import pandas as pd
from data_sources import ROOT
from model import load_data

PLANS = {"Explorer":(0,"Public data, maps and model audit"),"Pilot":(5000,"90-day single-site pilot, one-time"),
         "Hospital":(2000,"Monthly facility subscription, proposed")}
SCHEMA = ["country","year","pathogen","drug","tested","resistant"]

def validate_upload(raw: bytes):
    if len(raw)>2_000_000: raise ValueError("Upload must be under 2 MB.")
    df=pd.read_csv(BytesIO(raw),dtype=str,keep_default_na=False)
    if list(df.columns)!=SCHEMA: raise ValueError("Use exactly the six template columns. No patient identifiers or additional columns.")
    if df.empty: raise ValueError("The file contains no observations.")
    if len(df)>20000: raise ValueError("Maximum 20,000 rows.")
    for column in SCHEMA:
        df[column]=df[column].str.strip()
    if not df.country.str.fullmatch(r"[\w .()–-]{1,64}",na=False).all():
        raise ValueError("Use short, human-readable population labels.")
    if not df.pathogen.isin(load_data().pathogen.unique()).all() or not df.drug.isin(load_data().drug.unique()).all():
        raise ValueError("Only the two demo pathogens and four antimicrobial groups are supported.")
    for col in ("year","tested","resistant"):
        if not df[col].str.fullmatch(r"[0-9]+",na=False).all(): raise ValueError(f"{col} must be a nonnegative integer.")
        df[col]=pd.to_numeric(df[col],errors="raise")
    if not df.year.between(2000, datetime.now().year).all(): raise ValueError("Invalid year.")
    if not ((df.tested>0)&(df.resistant<=df.tested)).all(): raise ValueError("Invalid counts: tested > 0 and resistant <= tested required.")
    if df.duplicated(["country","year","pathogen","drug"]).any(): raise ValueError("Duplicate population/year/pathogen/group rows.")
    df["resistance_pct"]=(100*df.resistant/df.tested).where(df.tested>=30).round(2)
    df["status"]=df.tested.map(lambda n:"Reviewable" if n>=30 else "Suppressed (n < 30)")
    return df.drop(columns=["resistant"])

def connect(db=None):
    path=Path(db) if db is not None else ROOT/"runtime"/"subscriptions.sqlite3"
    path.parent.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect(path)
    conn.execute("CREATE TABLE IF NOT EXISTS subscription (organization TEXT PRIMARY KEY, plan TEXT NOT NULL, price_mad INTEGER NOT NULL, status TEXT NOT NULL, updated_at TEXT NOT NULL)")
    return conn

def get_subscription(org,db=None):
    with closing(connect(db)) as c, c:
        r=c.execute("SELECT organization,plan,price_mad,status,updated_at FROM subscription WHERE organization=?",(org,)).fetchone()
    return dict(zip(("organization","plan","price_mad","status","updated_at"),r)) if r else None

def subscribe(org,plan,db=None):
    org=org.strip()
    if not org or len(org)>100 or plan not in PLANS: raise ValueError("A valid organization and plan are required.")
    with closing(connect(db)) as c, c:
        c.execute("INSERT INTO subscription VALUES(?,?,?,?,?) ON CONFLICT(organization) DO UPDATE SET plan=excluded.plan,price_mad=excluded.price_mad,status=excluded.status,updated_at=excluded.updated_at",
                  (org,plan,PLANS[plan][0],"DEMO ACTIVE",datetime.now(timezone.utc).isoformat(timespec="seconds")))
    return get_subscription(org,db)

def cancel(org,db=None):
    with closing(connect(db)) as c, c:
        c.execute("UPDATE subscription SET status='DEMO CANCELLED',updated_at=? WHERE organization=?",(datetime.now(timezone.utc).isoformat(timespec="seconds"),org.strip()))
    return get_subscription(org,db)
