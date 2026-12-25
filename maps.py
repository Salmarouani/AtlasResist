"""Offline interactive geographic map using real bundled Natural Earth boundaries."""
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from data_sources import map_boundaries, CITIES

SCALE = [[0,"#E4F7ED"],[.10,"#76BCA6"],[.25,"#E0B959"],[.50,"#DA8762"],[.75,"#B14C55"],[1,"#702942"]]
PATTERNS = {"Pattern A":"#168B8A","Pattern B":"#D1A446","Pattern C":"#A84963"}
# Natural Earth low-res omits a few microstates; markers supply their actual locations.
CENTRES = {"Malta":(14.4,35.9),"Luxembourg":(6.1,49.7),"Cyprus":(33.3,35.0),
           "Norway":(10,62),"Finland":(26,64),"Denmark":(10,56),"Iceland":(-19,65),
           "Netherlands":(5.5,52.3),"Sweden":(16,62),"Estonia":(25.2,58.6),
           "France":(2.4,46.6),"Germany":(10.4,51.1),"Austria":(14.1,47.6),
           "Belgium":(4.3,50.8),"Slovenia":(14.9,46.1),"Lithuania":(23.9,55.3),
           "Ireland":(-8,53.4),"Czechia":(15.5,49.8),"Portugal":(-8.1,39.6),
           "Romania":(24.9,45.8),"Latvia":(24.7,56.9),"Spain":(-3.7,40.4),
           "Croatia":(16.5,45.2),"Hungary":(19.4,47.1),"Greece":(22,39),
           "Poland":(19.2,52),"Slovakia":(19.7,48.7),"Italy":(12.5,42.8),"Bulgaria":(25.5,42.8)}

def polygons(geometry):
    if geometry["type"]=="Polygon":
        return [geometry["coordinates"][0]]
    if geometry["type"]=="MultiPolygon":
        return [p[0] for p in geometry["coordinates"]]
    return []

def fill_for(value):
    return sample_colorscale(SCALE, [max(0,min(1,value/100))])[0]

def geo_map(rows=None, selected=None, morocco=False, clusters=False):
    fig=go.Figure()
    values={} if rows is None else {r["country"]:r for r in rows.to_dict("records")}
    bounds = [-11,1,29.5,37] if morocco else [-25,40,34,72]
    lon0,lon1,lat0,lat1=bounds
    for feature in map_boundaries():
        name=feature["name"]
        if name=="Czech Rep.": name="Czechia"
        row=values.get(name)
        shade = "#F0F2EE" if row is None else (PATTERNS[row["pattern"]] if clusters else fill_for(row["rate"]))
        info=name if row is None else (f"{name}<br>{row['pattern']}" if clusters else f"{name}<br>Resistance: {row['rate']:.1f}%<br>Tested: {int(row['n']):,}")
        for ring in polygons(feature["geometry"]):
            xs,ys=zip(*ring)
            if max(xs)<lon0 or min(xs)>lon1 or max(ys)<lat0 or min(ys)>lat1: continue
            fig.add_trace(go.Scatter(x=xs,y=ys,mode="lines",line={"color":"#17333D" if name==selected else "#B1C2C0","width":2 if name==selected else .6},
                      fill="toself",fillcolor=shade,hoveron="fills",hoverinfo="text",text=info,showlegend=False,name=name))
    if morocco:
        for city,lat,lon,sites in CITIES:
            fig.add_trace(go.Scatter(x=[lon],y=[lat],mode="markers+text",text=[city],textposition="top center",textfont={"size":11},
                marker={"size":14 if city==selected else 10,"color":"#087C78","line":{"color":"#fff","width":1.5}},
                hovertemplate=f"<b>{city}</b><br>{sites}<extra>Designated site city</extra>",name=city,showlegend=False))
    else:
        # Markers make every reporting country discoverable even if low-resolution shape is absent.
        labels=[c for c in values if c in CENTRES]
        for name in labels:
            x,y=CENTRES[name]; row=values[name]
            txt=f"{name}<br>{row['pattern']}" if clusters else f"{name}<br>{row['rate']:.1f}% resistant<br>{int(row['n']):,} tested"
            fig.add_trace(go.Scatter(x=[x],y=[y],mode="markers",marker={"size":10 if name==selected else 6,
                    "color":PATTERNS[row["pattern"]] if clusters else fill_for(row["rate"]),
                    "line":{"width":2 if name==selected else 1,"color":"#17333D"}},
                hovertemplate=txt+"<extra></extra>",showlegend=False))
        if not clusters:
            fig.add_trace(go.Scatter(x=[None],y=[None],mode="markers",showlegend=False,
                marker={"colorscale":SCALE,"color":[0,100],"cmin":0,"cmax":100,"showscale":True,
                        "colorbar":{"title":"Resistance %","thickness":12,"len":.72}}))
        else:
            for label,col in PATTERNS.items():
                fig.add_trace(go.Scatter(x=[None],y=[None],mode="markers",name=label,marker={"color":col,"size":10}))
    fig.update_layout(height=470,margin={"l":5,"r":5,"t":5,"b":5},plot_bgcolor="#E2F1F4",
        paper_bgcolor="white",hoverlabel={"bgcolor":"white","font_size":13},
        xaxis={"range":[lon0,lon1],"showgrid":True,"gridcolor":"#C7DCDF","zeroline":False,"visible":False},
        yaxis={"range":[lat0,lat1],"showgrid":True,"gridcolor":"#C7DCDF","zeroline":False,"visible":False,
               "scaleanchor":"x","scaleratio":1.35 if not morocco else 1.17},
        legend={"orientation":"h","y":.01,"x":.02},dragmode="pan")
    return fig
