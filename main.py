import os
import math
import json
import urllib.request
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("images", exist_ok=True)
os.makedirs("tables", exist_ok=True)
os.makedirs("data_cache", exist_ok=True)

COORDS = {
    "20N035W": (20.0, -35.0),
    "24N030W": (24.0, -30.0),
    "43N020W": (43.0, -20.0),
    "46N030W": (46.0, -30.0),
    "4730N04000W": (47.5, -40.0),
    "48N050W": (48.0, -50.0),
    "60N019W": (60.0, -19.0),
    "ABALO": (32.331111, -18.130278),
    "AMDEP": (51.5667, -11.2167),
    "AMSEL": (35.966667, -7.883333),
    "ASDOT": (12.5358, -40.5422),
    "BAGBO": (30.3172, -5.65306),
    "BAKAB": (16.2379, -0.026506),
    "BATIA": (11.0, 1.455),
    "BAWER": (37.6352, -112.279),
    "BEGAS": (45.0, -9.0),
    "BEL": (-1.3843300342559814, -48.47850036621094),
    "BIKF": (63.985001, -22.6056),
    "CEFOU": (47.737221, -69.0),
    "CELLO": (62.238333, -20.468333),
    "DETOX": (41.0, -15.0),
    "ESP": (38.42430114746094, -9.185779571533203),
    "ESUTI": (37.86, -10.4303),
    "FNBJ": (-9.050734, 13.499078),
    "FPST": (0.378175, 6.71215),
    "INSAD": (28.0, -25.0),
    "KD60U": (40.0, -106.0),
    "KLAX": (33.942501, -118.407997),
    "KP84G": (44.0, -94.0),
    "KP90K": (45.0, -90.0),
    "KU51Q": (38.5, -110.0),
    "LAS": (36.0797004699707, -115.16000366210938),
    "LASNO": (48.598333, -9.0),
    "LAZET": (38.9239, -10.6711),
    "LIKAD": (-5.123333, 11.702778),
    "LIREX": (4.43735, 4.549231),
    "LIXON": (1.23533, -47.0542),
    "LPPR": (41.2481002808, -8.68138980865),
    "LPPT": (38.7813, -9.13592),
    "LV": (0.4798330068588257, 9.401969909667969),
    "MANIK": (40.691944, -8.616111),
    "MARJA": (34.7422, -7.77694),
    "MOGLO": (55.5, -14.0),
    "MUSAK": (48.0, -52.0),
    "N4600W03000": (46.0, -30.0),
    "N4800W05000": (48.0, -50.0),
    "N6000W01900": (60.0, -19.0),
    "NARPI": (1.46778, 6.13833),
    "NARTA": (36.056389, -12.558056),
    "ONL": (42.47050094604492, -98.68689727783205),
    "OSLEV": (30.0, -22.0),
    "OXASA": (46.3638, -79.425),
    "PECKY": (34.530278, -15.337778),
    "PELUS": (33.445278, -17.071111),
    "PIKIL": (56.0, -15.0),
    "PINEK": (41.8511, -8.59778),
    "POT": (5.035329818725586, 6.960179805755615),
    "RIMUM": (63.0758, -21.6894),
    "RINOR": (39.210278, -8.791111),
    "SABSO": (4.0, 4.78361),
    "SAPGO": (5.0, -45.0),
    "SBBE": (-1.379279, -48.476207),
    "SNY": (41.09669876098633, -102.98300170898438),
    "STM": (0.3784469962120056, 6.717060089111328),
    "TENTU": (9.066914, 2.932531),
    "TUTLO": (17.0, -37.5),
    "USRUT": (23.666667, -2.733333),
    "VATZI": (37.5978, -8.8631),
    "VNA": (-8.845479965209961, 13.2475004196167),
}

# Non-EUROCONTROL ERC regions billed via continuous EUROCONTROL-style service units (C_i = t_i * N_i)
CONTINUOUS_UNIT_RATE_ERC = {
    "MOROCCO",
    "ALGERIA",
    "OCEANIC FRENCH GUYANA",
}

# ERC regions billed via flat per-crossing or weight-banded fees
FLAT_OR_BANDED_ERC = {
    "GHANA",
    "SAO TOME PRINCIPE",
    "CANADA GANDER OCEANIC",
    "SHANWICK NAC TANGO ZONE CORE",
}

FLIGHTS = [
    {
        "id": "TP1", "dep": "LIS", "dest": "TMS", "acft": "CSTJO", "mtow_t": 89.0, "total_usd": 3080.73,
        "wpts": ["LPPT", "ESP", "VATZI", "AMSEL", "MARJA", "BAGBO", "USRUT", "BATIA", "TENTU", "LIREX", "SABSO", "NARPI", "STM", "FPST"],
        "charges": [
            ("EUROCONTROL/PORTUGAL", "LPPT", "AMSEL", "ERC", 173.66, "EUR", 202.31),
            ("MOROCCO", "AMSEL", "BAGBO", "ERC", 350.95, "EUR", 408.86),
            ("ALGERIA", "BAGBO", "USRUT", "ERC", 55492.92, "DZD", 417.30),
            ("ASECNA", "USRUT", "TENTU", "ERC", 811.30, "EUR", 945.16),
            ("NIGERIA", "TENTU", "LIREX", "ERC", 543.35, "USD", 543.35),
            ("GHANA", "LIREX", "STM", "ERC", 363.75, "USD", 363.75),
            ("SAO TOME PRINCIPE", "NARPI", "FPST", "ERC", 200.00, "USD", 200.00),
            ("ASECNA", "STM", "FPST", "ERC", 0.00, "EUR", 0.00),
        ],
    },
    {
        "id": "TP2", "dep": "LAX", "dest": "LIS", "acft": "CSTUA", "mtow_t": 242.0, "total_usd": 2792.82,
        "wpts": ["KLAX", "LAS", "BAWER", "KU51Q", "KD60U", "SNY", "ONL", "KP84G", "KP90K", "OXASA", "CEFOU", "MUSAK", "48N050W", "4730N04000W", "46N030W", "43N020W", "DETOX", "LAZET", "LPPT"],
        "charges": [
            ("CANADA DOM 0-999TO", "OXASA", "N4800W05000", "ERC", 1387.53, "CAD", 999.88),
            ("CANADA DOM BELOW 200TO", "OXASA", "N4800W05000", "ERC", 0.00, "CAD", 0.00),
            ("CANADA INTL COMMUNICATION", "N4800W05000", "N4600W03000", "COM", 27.78, "CAD", 20.02),
            ("DEN/ICE MET/COM WEST", "N4800W05000", "N4800W05000", "COM", 13.01, "GBP", 17.68),
            ("CANADA GANDER OCEANIC", "N4800W05000", "N4600W03000", "ERC", 195.18, "CAD", 140.65),
            ("DEN/ICE MET/COM 30W", "N4600W03000", "N4600W03000", "COM", 13.01, "GBP", 17.68),
            ("SHANWICK NAC TANGO ZONE CORE", "N4600W03000", "N4600W03000", "ERC", 60.07, "GBP", 81.64),
            ("SHANWICK IRELAND COMM", "N4600W03000", "N4600W03000", "COM", 42.75, "EUR", 49.80),
            ("SHANWICK NAC ZONE DATA", "N4600W03000", "N4600W03000", "COM", 39.70, "GBP", 53.95),
            ("DEN/ICE MET/COM EAST", "N4600W03000", "N4600W03000", "COM", 13.01, "GBP", 17.68),
            ("EUROCONTROL/SANTA MARIA", "N4600W03000", "DETOX", "ERC", 182.03, "EUR", 212.07),
            ("EUROCONTROL/PORTUGAL", "DETOX", "LPPT", "ERC", 496.26, "EUR", 578.14),
            ("PORTUGAL A/P", "LPPT", "LPPT", "TNC", 518.14, "EUR", 603.63),
        ],
    },
    {
        "id": "TP3", "dep": "BEL", "dest": "LIS", "acft": "CSTON", "mtow_t": 233.0, "total_usd": 4763.43,
        "wpts": ["SBBE", "BEL", "SAPGO", "ASDOT", "TUTLO", "20N035W", "24N030W", "INSAD", "OSLEV", "ABALO", "PELUS", "PECKY", "NARTA", "ESUTI", "LPPT"],
        "charges": [
            ("BRAZIL/CONTINENTAL", "SBBE", "LIXON", "ERC", 3105.13, "BRL", 602.79),
            ("BRAZIL/ATLANTICO", "LIXON", "SAPGO", "ERC", 1011.83, "BRL", 196.42),
            ("OCEANIC FRENCH GUYANA", "SAPGO", "ASDOT", "ERC", 751.98, "EUR", 876.06),
            ("TRINIDAD/TOBAGO PIARCO FIR", "ASDOT", "TUTLO", "ERC", 428.43, "USD", 428.43),
            ("EUROCONTROL/SANTA MARIA", "TUTLO", "INSAD", "ERC", 392.35, "EUR", 457.08),
            ("EUROCONTROL/CANARES", "INSAD", "OSLEV", "ERC", 424.47, "EUR", 494.50),
            ("EUROCONTROL/SANTA MARIA", "OSLEV", "ABALO", "ERC", 0.00, "EUR", 0.00),
            ("EUROCONTROL/PORTUGAL", "ABALO", "LPPT", "ERC", 961.81, "EUR", 1120.51),
            ("PORTUGAL A/P", "LPPT", "LPPT", "TNC", 504.42, "EUR", 587.64),
        ],
    },
    {
        "id": "TP4", "dep": "OPO", "dest": "NBJ", "acft": "CSTXA", "mtow_t": 97.0, "total_usd": 5187.51,
        "wpts": ["LPPR", "MANIK", "AMSEL", "MARJA", "BAGBO", "USRUT", "BAKAB", "POT", "LV", "VNA", "FNBJ"],
        "charges": [
            ("EUROCONTROL/PORTUGAL", "LPPR", "AMSEL", "ERC", 332.16, "EUR", 386.97),
            ("MOROCCO", "AMSEL", "BAGBO", "ERC", 366.78, "EUR", 427.30),
            ("ALGERIA", "BAGBO", "USRUT", "ERC", 57996.36, "DZD", 436.12),
            ("ASECNA", "USRUT", "POT", "ERC", 2225.28, "EUR", 2592.45),
            ("NIGERIA", "POT", "POT", "ERC", 885.82, "USD", 885.82),
            ("ASECNA", "POT", "LIKAD", "ERC", 0.00, "EUR", 0.00),
            ("ANGOLA", "LIKAD", "FNBJ", "ERC", 322.94, "USD", 322.94),
            ("ANGOLA", "LIKAD", "FNBJ", "TNC", 126.31, "USD", 126.31),
            ("VSAT ANGOLA", "LIKAD", "FNBJ", "COM", 9.60, "USD", 9.60),
        ],
    },
    {
        "id": "TP5", "dep": "KEF", "dest": "LIS", "acft": "CSTVA", "mtow_t": 77.0, "total_usd": 1572.32,
        "wpts": ["BIKF", "RIMUM", "CELLO", "60N019W", "PIKIL", "MOGLO", "AMDEP", "LASNO", "BEGAS", "PINEK", "RINOR", "LPPT"],
        "charges": [
            ("DEN/ICE ATC BI", "BIKF", "N6000W01900", "ERC", 25.61, "GBP", 34.80),
            ("ICELAND DOMESTIC", "BIKF", "N6000W01900", "ERC", 6527.66, "ISK", 54.08),
            ("SHANWICK IRELAND COMM", "N6000W01900", "MOGLO", "COM", 42.75, "EUR", 49.80),
            ("SHANWICK NAC ZONE DATA", "N6000W01900", "PIKIL", "COM", 39.70, "GBP", 53.95),
            ("SHANWICK NAC TANGO ZONE CORE", "N6000W01900", "PIKIL", "ERC", 60.07, "GBP", 81.64),
            ("DEN/ICE MET/COM EAST", "PIKIL", "PIKIL", "COM", 13.01, "GBP", 17.68),
            ("EUROCONTROL/IRELAND", "PIKIL", "LASNO", "ERC", 395.00, "EUR", 460.17),
            ("SHANWICK IRELAND COMM", "AMDEP", "BEGAS", "COM", 0.00, "EUR", 0.00),
            ("SHANWICK NAC TANGO ZONE CORE", "LASNO", "BEGAS", "ERC", 0.00, "GBP", 0.00),
            ("SHANWICK TANGO ZONE DATA", "LASNO", "BEGAS", "COM", 0.81, "GBP", 1.10),
            ("EUROCONTROL/SPAIN", "BEGAS", "PINEK", "ERC", 290.88, "EUR", 338.87),
            ("EUROCONTROL/PORTUGAL", "PINEK", "LPPT", "ERC", 180.59, "EUR", 210.39),
            ("PORTUGAL A/P", "LPPT", "LPPT", "TNC", 231.62, "EUR", 269.84),
        ],
    },
]


def dist_km(c1, c2):
    lat1, lon1, lat2, lon2 = map(math.radians, (*c1, *c2))
    cos_a = math.sin(lat1) * math.sin(lat2) + math.cos(lat1) * math.cos(lat2) * math.cos(lon2 - lon1)
    return 6371.0 * math.acos(max(-1.0, min(1.0, cos_a)))


def gc_arc(c1, c2, n=60):
    lat1, lon1, lat2, lon2 = map(math.radians, (*c1, *c2))
    d = 2 * math.asin(math.sqrt(
        math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    ))
    if d == 0:
        return [c1[0], c2[0]], [c1[1], c2[1]]
    lats, lons = [], []
    for i in range(n + 1):
        f = i / n
        a = math.sin((1 - f) * d) / math.sin(d)
        b = math.sin(f * d) / math.sin(d)
        x = a * math.cos(lat1) * math.cos(lon1) + b * math.cos(lat2) * math.cos(lon2)
        y = a * math.cos(lat1) * math.sin(lon1) + b * math.cos(lat2) * math.sin(lon2)
        z = a * math.sin(lat1) + b * math.sin(lat2)
        lats.append(math.degrees(math.atan2(z, math.sqrt(x ** 2 + y ** 2))))
        lons.append(math.degrees(math.atan2(y, x)))
    return lats, lons


def load_geojson_rings(filepath):
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)
    rings = []
    for feat in data.get("features", []):
        geom = feat.get("geometry")
        if not geom:
            continue
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for poly in polys:
            rings.append(poly[0])
    return rings


def get_land_rings():
    land_path = "data_cache/ne_50m_land.geojson"
    if not os.path.exists(land_path):
        url = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_land.geojson"
        urllib.request.urlretrieve(url, land_path)
    return load_geojson_rings(land_path)


land_rings = get_land_rings()
fir_rings = load_geojson_rings("data_cache/Boundaries.geojson")

summary_rows = []
with pd.ExcelWriter("atc_analysis.xlsx", engine="openpyxl") as writer:
    for flt in FLIGHTS:
        fid, dep, dest, acft, mtow_t, total_usd = (
            flt["id"], flt["dep"], flt["dest"], flt["acft"], flt["mtow_t"], flt["total_usd"]
        )
        wpts = flt["wpts"]
        p_fac = round(math.sqrt(mtow_t / 50.0), 2)
        coords = [COORDS[w] for w in wpts]
        direct_km = round(dist_km(coords[0], coords[-1]), 2)
        flown_km = round(sum(dist_km(coords[i], coords[i + 1]) for i in range(len(coords) - 1)), 2)

        zones = []
        for reg, ent, ext, ctype, loc_chg, curr, usd_chg in flt["charges"]:
            c_in, c_out = COORDS[ent], COORDS[ext]
            d_ortho = dist_km(c_in, c_out)
            ded = 20.0 if ("EUROCONTROL" in reg and (ent == wpts[0] or ext == wpts[-1]) and d_ortho > 20.0) else 0.0
            d_chg = max(0.0, d_ortho - ded)
            d_fac = d_chg / 100.0
            n_su = d_fac * p_fac

            is_unit_rate_erc = (ctype == "ERC") and ("EUROCONTROL" in reg or reg in CONTINUOUS_UNIT_RATE_ERC)
            if is_unit_rate_erc:
                tariff_basis = "Continuous Unit-Rate (ERC)"
            elif ctype == "ERC" and reg not in FLAT_OR_BANDED_ERC:
                tariff_basis = "Matrix / National-Formula ERC"
            else:
                tariff_basis = "Flat / Banded / Non-ERC"

            implied_rate = (
                round(loc_chg / n_su, 2)
                if (is_unit_rate_erc and n_su > 0 and loc_chg > 0)
                else float("nan")
            )

            zones.append({
                "Region": reg,
                "Type": ctype,
                "Tariff_Basis": tariff_basis,
                "Entry": ent,
                "Entry_Lat": round(c_in[0], 4),
                "Entry_Lon": round(c_in[1], 4),
                "Exit": ext,
                "Exit_Lat": round(c_out[0], 4),
                "Exit_Lon": round(c_out[1], 4),
                "Dist_Ortho_km": round(d_ortho, 2),
                "Term_Ded_km": ded,
                "Dist_Chg_km": round(d_chg, 2),
                "Dist_Factor_d": round(d_fac, 3),
                "Weight_Factor_p": p_fac,
                "Service_Units_N": round(n_su, 2),
                "Implied_Unit_Rate": implied_rate,
                "Local_Charge": loc_chg,
                "Currency": curr,
                "USD_Charge": usd_chg,
            })

        df_z = pd.DataFrame(zones)
        df_z.to_excel(writer, sheet_name=fid, index=False)

        lats, lons = [c[0] for c in coords], [c[1] for c in coords]
        gc_lats, gc_lons = gc_arc(coords[0], coords[-1])

        fig, ax = plt.subplots(figsize=(11, 7), dpi=300)
        ax.set_facecolor("#d9e8f5")

        ax.add_collection(PatchCollection(
            [Polygon(r, closed=True) for r in land_rings],
            facecolor="#f2efe9", edgecolor="#7f8c8d", linewidth=0.6, zorder=1
        ))

        ax.add_collection(PatchCollection(
            [Polygon(r, closed=True) for r in fir_rings],
            facecolor="none", edgecolor="#6c7a89", linestyle="--", linewidth=0.65, alpha=0.8, zorder=2
        ))

        ax.plot(gc_lons, gc_lats, color="#7f8c8d", linestyle=":", linewidth=1.4, label="Direct Great-Circle Path", zorder=2.5)
        ax.plot(lons, lats, color="#1f4e78", linewidth=2.2, label="Planned Route (Item 15)", zorder=3)
        ax.scatter(lons, lats, color="#2e75b6", s=22, zorder=4, label="Route Waypoints")

        b_pts = {r["Entry"]: (r["Entry_Lat"], r["Entry_Lon"]) for _, r in df_z.iterrows()}
        b_pts.update({r["Exit"]: (r["Exit_Lat"], r["Exit_Lon"]) for _, r in df_z.iterrows()})
        ax.scatter(
            [v[1] for v in b_pts.values()],
            [v[0] for v in b_pts.values()],
            color="#d9534f", edgecolor="black", s=55, zorder=5, label="Charging Zone Entry/Exit"
        )
        for i, (name, (lat, lon)) in enumerate(b_pts.items()):
            ax.annotate(
                name, (lon, lat), textcoords="offset points",
                xytext=(4, 6 if i % 2 == 0 else -11), fontsize=7.5, fontweight="bold", color="#7a1c1c",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8), zorder=6
            )

        ax.scatter([lons[0]], [lats[0]], color="#2ca02c", s=90, marker="^", edgecolor="black", zorder=7, label=f"Departure ({wpts[0]})")
        ax.scatter([lons[-1]], [lats[-1]], color="#ff7f0e", s=90, marker="s", edgecolor="black", zorder=7, label=f"Destination ({wpts[-1]})")

        ax.set_xlim(min(lons) - max(5.0, (max(lons) - min(lons)) * 0.15), max(lons) + max(5.0, (max(lons) - min(lons)) * 0.15))
        ax.set_ylim(min(lats) - max(4.0, (max(lats) - min(lats)) * 0.15), max(lats) + max(4.0, (max(lats) - min(lats)) * 0.15))
        ax.set_xlabel("Longitude [deg]")
        ax.set_ylabel("Latitude [deg]")
        ax.set_title(f"{fid} ({dep} -> {dest}) | Acft: {acft} | MTOW: {mtow_t:.1f} t (p = {p_fac:.2f}) | Total: {total_usd:.2f} USD", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35, zorder=0.5)

        handles, labels = ax.get_legend_handles_labels()
        handles.append(Line2D([0], [0], color="#6c7a89", linestyle="--", linewidth=0.9, label="FIR Boundaries"))
        ax.legend(handles=handles, loc="best", fontsize=8, framealpha=0.92)

        plt.tight_layout()
        plt.savefig(f"images/route_{fid}.png")
        plt.close(fig)

        disp = pd.DataFrame({
            "Region": df_z["Region"].map(lambda s: str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")),
            "Type": df_z["Type"],
            "Entry--Exit": df_z["Entry"] + " $\\rightarrow$ " + df_z["Exit"],
            "$D_i$ (km)": df_z["Dist_Chg_km"].map("{:.1f}".format),
            "$d_i$": df_z["Dist_Factor_d"].map("{:.2f}".format),
            "$N_i$": df_z["Service_Units_N"].map("{:.2f}".format),
            "$t_i$ (Local)": df_z["Implied_Unit_Rate"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "--"),
            "Local Chg": df_z.apply(lambda r: f"{r['Local_Charge']:.2f} {r['Currency']}", axis=1),
            "USD": df_z["USD_Charge"].map("{:.2f}".format),
        })
        with open(f"tables/charges_{fid}.tex", "w", encoding="utf-8") as fp:
            fp.write(
                f"\\begin{{table}}[H]\n\\centering\n\\scriptsize\n"
                f"\\caption{{ATC Route Charge Breakdown for {fid} ({dep} to {dest}, MTOW = {mtow_t:.1f} t, $p = {p_fac:.2f}$)}}\n"
                f"\\label{{tab:charges_{fid}}}\n\\resizebox{{\\textwidth}}{{!}}{{%\n"
                f"{disp.to_latex(index=False, escape=False)}}}\n\\end{{table}}\n"
            )

        summary_rows.append({
            "Flight": fid,
            "Route": f"{dep}--{dest}",
            "MTOW (t)": f"{mtow_t:.1f}",
            "Factor $p$": f"{p_fac:.2f}",
            "GC Dist (km)": f"{direct_km:.1f}",
            "Flown Dist (km)": f"{flown_km:.1f}",
            "ERC (USD)": f"{df_z.loc[df_z['Type'] == 'ERC', 'USD_Charge'].sum():.2f}",
            "COM/TNC (USD)": f"{df_z.loc[df_z['Type'] != 'ERC', 'USD_Charge'].sum():.2f}",
            "Total (USD)": f"{total_usd:.2f}",
        })

    pd.DataFrame(summary_rows).to_excel(writer, sheet_name="Batch_Summary", index=False)

with open("tables/summary_batch.tex", "w", encoding="utf-8") as fp:
    fp.write(
        "\\begin{table}[H]\n\\centering\n\\small\n"
        "\\caption{Summary of Analyzed TAP Flights, Orthodromic Distances, and ATC Charges}\n"
        "\\label{tab:batch_summary}\n\\resizebox{\\textwidth}{!}{%\n"
        + pd.DataFrame(summary_rows).to_latex(index=False, escape=False, column_format="llrrrrrrr")
        + "}\n\\end{table}\n"
    )

print(f"[OK] Done! Generated {len(summary_rows)} route plots, LaTeX tables, and atc_analysis.xlsx.")