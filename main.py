import os
import re
import math
import json
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection

# ==============================================================================
# CONFIGURATION
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "Aircraft_ATC_COSTS_2026.txt")
CACHE_DIR = os.path.join(BASE_DIR, "data_cache")
IMAGES_DIR = os.path.join(BASE_DIR, "images")
TABLES_DIR = os.path.join(BASE_DIR, "tables")
EXCEL_OUTPUT = os.path.join(BASE_DIR, "atc_analysis.xlsx")
CUSTOM_FIXES_FILE = os.path.join(BASE_DIR, "custom_waypoints.csv")
EARTH_RADIUS_KM = 6371.0

# Verified coordinates for newer AIRAC waypoints not in legacy navdata
BUILTIN_WAYPOINTS = {
    "LAZET": (38.9239, -10.6711),  # 385526N 0104016W (LPPT STAR)
    "ESUTI": (37.8600, -10.4303),  # 375136N 0102549W (LPPT STAR)
}

for folder in (CACHE_DIR, IMAGES_DIR, TABLES_DIR):
    os.makedirs(folder, exist_ok=True)


# ==============================================================================
# 1. AVIATION DATA LOADER & GEOCODER
# ==============================================================================
class AviationGeocoder:
    """
    Resolves ICAO airports, VOR/NDB navaids, 5-letter fixes, and coordinate
    strings into (lat, lon) decimal degrees, disambiguating duplicate fix
    names by proximity to the previous waypoint along the flight trajectory.
    """

    def __init__(self):
        self.db = {}  # code -> list of (lat, lon, source)
        self.fir_geojson = None
        self._load_sources()

    def _download_if_missing(self, url: str, local_name: str) -> str | None:
        path = os.path.join(CACHE_DIR, local_name)
        if os.path.exists(path) and os.path.getsize(path) > 1000:
            return path
        try:
            print(f"[INFO] Downloading {local_name}...")
            headers = {"User-Agent": "Mozilla/5.0 (Aviation-Route-Analysis)"}
            r = requests.get(url, headers=headers, timeout=30)
            r.raise_for_status()
            with open(path, "wb") as f:
                f.write(r.content)
            return path
        except Exception as e:
            print(f"[WARN] Could not download {local_name} ({e}). Continuing with available data.")
            return None

    def _add_entry(self, code: str, lat: float, lon: float, source: str):
        code = code.strip().upper()
        if not code or math.isnan(lat) or math.isnan(lon):
            return
        self.db.setdefault(code, []).append((float(lat), float(lon), source))

    def _load_sources(self):
        # 0. Built-in verified coordinates
        for ident, (lat, lon) in BUILTIN_WAYPOINTS.items():
            self._add_entry(ident, lat, lon, "CUSTOM")

        # 1. User's custom overrides (highest priority)
        if os.path.exists(CUSTOM_FIXES_FILE):
            df_cust = pd.read_csv(CUSTOM_FIXES_FILE)
            for _, row in df_cust.iterrows():
                if pd.notna(row.get("lat")) and pd.notna(row.get("lon")):
                    self._add_entry(str(row["ident"]), float(row["lat"]), float(row["lon"]), "CUSTOM")

        # 2. OurAirports via GitHub mirror (avoids local SSL cert issues)
        airports_path = self._download_if_missing(
            "https://raw.githubusercontent.com/davidmegginson/ourairports-data/main/airports.csv",
            "airports.csv",
        )
        if airports_path:
            df_ap = pd.read_csv(airports_path, usecols=["ident", "latitude_deg", "longitude_deg"])
            for _, r in df_ap.dropna().iterrows():
                self._add_entry(str(r["ident"]), r["latitude_deg"], r["longitude_deg"], "AIRPORT")

        # 3. OurAirports Navaids via GitHub mirror (VOR, DME, NDB)
        navaids_path = self._download_if_missing(
            "https://raw.githubusercontent.com/davidmegginson/ourairports-data/main/navaids.csv",
            "navaids.csv",
        )
        if navaids_path:
            df_nav = pd.read_csv(navaids_path, usecols=["ident", "latitude_deg", "longitude_deg"])
            for _, r in df_nav.dropna().iterrows():
                self._add_entry(str(r["ident"]), r["latitude_deg"], r["longitude_deg"], "NAVAID")

        # 4. Global 5-letter Waypoint Fixes (X-Plane earth_fix.dat)
        fix_mirrors = [
            "https://raw.githubusercontent.com/mcantsin/x-plane-navdata/master/earth_fix.dat",
            "https://raw.githubusercontent.com/rbarajas/xplane-navdata/master/earth_fix.dat",
        ]
        fix_path = None
        for url in fix_mirrors:
            fix_path = self._download_if_missing(url, "earth_fix.dat")
            if fix_path:
                break

        if fix_path:
            with open(fix_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        try:
                            lat, lon = float(parts[0]), float(parts[1])
                            ident = parts[2]
                            if -90 <= lat <= 90 and -180 <= lon <= 180 and ident.isalnum():
                                self._add_entry(ident, lat, lon, "FIX")
                        except ValueError:
                            continue

        # 5. FIR Boundaries GeoJSON
        fir_path = self._download_if_missing(
            "https://raw.githubusercontent.com/vatsimnetwork/vatspy-data-project/master/Boundaries.geojson",
            "Boundaries.geojson",
        )
        if fir_path:
            with open(fir_path, "r", encoding="utf-8") as f:
                self.fir_geojson = json.load(f)

        print(f"[INFO] Loaded {len(self.db)} unique aviation identifiers into geocoder.")

    @staticmethod
    def parse_coord_string(code: str) -> tuple[float, float] | None:
        """Parses ICAO/ARINC lat/lon waypoints: 48N050W, 4730N04000W, N4800W05000, 60N019W."""
        code = code.split("/")[0].strip().upper()

        m1 = re.fullmatch(r"(\d{2})(\d{2})?([NS])(\d{3})(\d{2})?([EW])", code)
        if m1:
            lat = int(m1.group(1)) + int(m1.group(2) or 0) / 60.0
            if m1.group(3) == "S":
                lat = -lat
            lon = int(m1.group(4)) + int(m1.group(5) or 0) / 60.0
            if m1.group(6) == "W":
                lon = -lon
            return (lat, lon)

        m2 = re.fullmatch(r"([NS])(\d{2})(\d{2})([EW])(\d{3})(\d{2})", code)
        if m2:
            lat = int(m2.group(2)) + int(m2.group(3)) / 60.0
            if m2.group(1) == "S":
                lat = -lat
            lon = int(m2.group(5)) + int(m2.group(6)) / 60.0
            if m2.group(4) == "W":
                lon = -lon
            return (lat, lon)

        return None

    def resolve(self, code: str, ref_coord: tuple[float, float] | None = None) -> tuple[float, float] | None:
        code = code.split("/")[0].strip().upper()

        coord = self.parse_coord_string(code)
        if coord is not None:
            return coord

        candidates = self.db.get(code, [])
        if not candidates:
            return None

        customs = [c for c in candidates if c[2] == "CUSTOM"]
        if customs:
            return (customs[0][0], customs[0][1])

        if len(candidates) == 1 or ref_coord is None:
            return (candidates[0][0], candidates[0][1])

        best = min(candidates, key=lambda c: orthodromic_km(ref_coord, (c[0], c[1])))
        return (best[0], best[1])


# ==============================================================================
# 2. ORTHODROMIC DISTANCE & FLIGHT PLAN PARSER
# ==============================================================================
def orthodromic_km(c1: tuple[float, float], c2: tuple[float, float], R: float = EARTH_RADIUS_KM) -> float:
    """Computes great-circle (orthodromic) distance in kilometers between two (lat, lon) pairs."""
    if c1 is None or c2 is None:
        return np.nan
    lat1, lon1 = map(math.radians, c1)
    lat2, lon2 = map(math.radians, c2)
    cos_sigma = (
        math.sin(lat1) * math.sin(lat2)
        + math.cos(lat1) * math.cos(lat2) * math.cos(lon2 - lon1)
    )
    cos_sigma = max(-1.0, min(1.0, cos_sigma))
    return R * math.acos(cos_sigma)


def extract_item15_waypoints(item15: str) -> list[str]:
    tokens = item15.split()
    waypoints = []
    for i, raw_tok in enumerate(tokens):
        tok = raw_tok.split("/")[0].strip().upper()
        if not tok or tok == "DCT":
            continue
        # Skip standalone speed/flight-level strings (both 4-digit knots N0455F330 and 3-digit Mach M078F370)
        if re.fullmatch(r"[NMK]\d{3,4}[FA]\d{3}", tok):
            continue
        if i == 0 or i == len(tokens) - 1:
            waypoints.append(tok)
            continue
        if AviationGeocoder.parse_coord_string(tok) is not None:
            waypoints.append(tok)
            continue
        # Skip airways (e.g., UM629, UR603, UZ54, UR526, N329C)
        if re.fullmatch(r"[A-Z]{1,2}\d{1,4}[A-Z]?", tok):
            continue
        # Skip SID/STAR designators (e.g., ESP6N, LAZET2A, ESUTI1A, MANIK2R)
        if re.fullmatch(r"[A-Z]{3,5}\d[A-Z]", tok):
            continue
        waypoints.append(tok)
    return waypoints


def parse_routes_file(filepath: str) -> list[dict]:
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    blocks = re.split(r"(?=Airline\s+Flight No\.)", content)
    flights = []

    header_re = re.compile(
        r"^([A-Z0-9]{2,3})\s+(\d+)\s+([A-Z]{3})\s+([A-Z]{3})\s+"
        r"(\d{2}/\d{2}/\d{4})\s+(\d{2}:\d{2})\s+(\d{2}:\d{2})\s+"
        r"([A-Z]+)\s+([A-Z0-9]+)\s+(\d+)\s+(\d{2}/\d{2}/\d{4})\s+(\d+)",
        re.MULTILINE,
    )

    for block in blocks:
        hm = header_re.search(block)
        if not hm:
            continue

        item15_match = re.search(r"Item15\s+(.*?)(?=\n\s*\n|\n\+--)", block, re.DOTALL)
        item15_raw = " ".join(item15_match.group(1).split()) if item15_match else ""

        charges = []
        for line in block.splitlines():
            ls = line.strip()
            if ls.startswith("|") and not ls.startswith("| ATC Charges Region"):
                cols = [c.strip() for c in ls.strip("|").split("|")]
                if len(cols) == 11:
                    charges.append({
                        "region": cols[0],
                        "entry_point": cols[1],
                        "entry_airway": cols[2],
                        "entry_utc": cols[3],
                        "exit_point": cols[4],
                        "exit_airway": cols[5],
                        "exit_utc": cols[6],
                        "charge_type": cols[7],
                        "local_charge": float(cols[8]),
                        "local_currency": cols[9],
                        "usd_charge": float(cols[10]),
                    })

        total_match = re.search(r"Total Charge:\s*([\d.]+)\s*([A-Z]{3})", block)

        flights.append({
            "airline": hm.group(1),
            "flight_no": int(hm.group(2)),
            "dep": hm.group(3),
            "dest": hm.group(4),
            "date": hm.group(5),
            "std": hm.group(6),
            "sta": hm.group(7),
            "opt_criteria": hm.group(8),
            "acft": hm.group(9),
            "mtow_kg": int(hm.group(10)),
            "mtow_t": int(hm.group(10)) / 1000.0,
            "item15": item15_raw,
            "charges": pd.DataFrame(charges),
            "total_usd": float(total_match.group(1)) if total_match else np.nan,
        })

    return flights


# ==============================================================================
# 3. ROUTE RECONSTRUCTION & ATC CHARGE CALCULATIONS
# ==============================================================================
def analyze_flight(flight: dict, geocoder: AviationGeocoder, missing_set: set):
    wpt_names = extract_item15_waypoints(flight["item15"])
    df_chg = flight["charges"].copy()

    resolved_route = []
    last_valid_coord = None

    for name in wpt_names:
        coord = geocoder.resolve(name, ref_coord=last_valid_coord)
        if coord is not None:
            last_valid_coord = coord
            resolved_route.append({"name": name, "lat": coord[0], "lon": coord[1], "interpolated": False})
        else:
            missing_set.add(name)
            resolved_route.append({"name": name, "lat": np.nan, "lon": np.nan, "interpolated": True})

    df_route = pd.DataFrame(resolved_route)
    if not df_route.empty and df_route["lat"].isna().any():
        df_route["lat"] = df_route["lat"].interpolate(method="linear").bfill().ffill()
        df_route["lon"] = df_route["lon"].interpolate(method="linear").bfill().ffill()

    route_lookup = {
        row["name"]: (row["lat"], row["lon"])
        for _, row in df_route.iterrows()
        if pd.notna(row["lat"]) and pd.notna(row["lon"])
    }

    def get_pt_coord(pt_name: str):
        pt_name = pt_name.strip().upper()
        if pt_name in route_lookup:
            return route_lookup[pt_name]
        mid_coord = None
        valid_df = df_route.dropna(subset=["lat", "lon"])
        if not valid_df.empty:
            mid_idx = len(valid_df) // 2
            mid_coord = (valid_df.iloc[mid_idx]["lat"], valid_df.iloc[mid_idx]["lon"])
        c = geocoder.resolve(pt_name, ref_coord=mid_coord)
        if c is None:
            missing_set.add(pt_name)
        return c

    mtow_t = flight["mtow_t"]
    weight_factor_p = round(math.sqrt(mtow_t / 50.0), 2)

    dep_icao = wpt_names[0] if wpt_names else ""
    dest_icao = wpt_names[-1] if wpt_names else ""

    zone_rows = []
    for _, row in df_chg.iterrows():
        c_in = get_pt_coord(row["entry_point"])
        c_out = get_pt_coord(row["exit_point"])
        dist_km = orthodromic_km(c_in, c_out)

        is_eurocontrol = "EUROCONTROL" in row["region"].upper()
        touches_terminal = (row["entry_point"] == dep_icao) or (row["exit_point"] == dest_icao)
        deduction_km = 20.0 if (is_eurocontrol and touches_terminal and pd.notna(dist_km) and dist_km > 20.0) else 0.0
        chargeable_dist_km = max(0.0, dist_km - deduction_km) if pd.notna(dist_km) else np.nan

        dist_factor_d = (chargeable_dist_km / 100.0) if pd.notna(chargeable_dist_km) else np.nan
        service_units_N = (dist_factor_d * weight_factor_p) if pd.notna(dist_factor_d) else np.nan

        if pd.notna(service_units_N) and service_units_N > 0 and row["local_charge"] > 0:
            implied_unit_rate = row["local_charge"] / service_units_N
        else:
            implied_unit_rate = np.nan

        zone_rows.append({
            "Region": row["region"],
            "Type": row["charge_type"],
            "Entry": row["entry_point"],
            "Entry_Lat": round(c_in[0], 4) if c_in else np.nan,
            "Entry_Lon": round(c_in[1], 4) if c_in else np.nan,
            "Exit": row["exit_point"],
            "Exit_Lat": round(c_out[0], 4) if c_out else np.nan,
            "Exit_Lon": round(c_out[1], 4) if c_out else np.nan,
            "Dist_Ortho_km": round(dist_km, 2) if pd.notna(dist_km) else np.nan,
            "Term_Ded_km": deduction_km,
            "Dist_Chg_km": round(chargeable_dist_km, 2) if pd.notna(chargeable_dist_km) else np.nan,
            "Dist_Factor_d": round(dist_factor_d, 3) if pd.notna(dist_factor_d) else np.nan,
            "Weight_Factor_p": weight_factor_p,
            "Service_Units_N": round(service_units_N, 2) if pd.notna(service_units_N) else np.nan,
            "Implied_Unit_Rate": round(implied_unit_rate, 2) if pd.notna(implied_unit_rate) else np.nan,
            "Local_Charge": row["local_charge"],
            "Currency": row["local_currency"],
            "USD_Charge": row["usd_charge"],
        })

    df_zones = pd.DataFrame(zone_rows)

    dep_coord = get_pt_coord(dep_icao)
    dest_coord = get_pt_coord(dest_icao)
    direct_gc_km = orthodromic_km(dep_coord, dest_coord)

    flown_gc_km = 0.0
    valid_route = df_route.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    for k in range(len(valid_route) - 1):
        p1 = (valid_route.loc[k, "lat"], valid_route.loc[k, "lon"])
        p2 = (valid_route.loc[k + 1, "lat"], valid_route.loc[k + 1, "lon"])
        d_leg = orthodromic_km(p1, p2)
        if pd.notna(d_leg):
            flown_gc_km += d_leg

    flight["route_df"] = valid_route
    flight["zones_df"] = df_zones
    flight["weight_factor_p"] = weight_factor_p
    flight["direct_gc_km"] = round(direct_gc_km, 2) if pd.notna(direct_gc_km) else np.nan
    flight["flown_gc_km"] = round(flown_gc_km, 2)

    return flight


# ==============================================================================
# 4. ROUTE PLOTTING (SAVES PNGS TO ./images/)
# ==============================================================================
def plot_flight_route(flight: dict, geocoder: AviationGeocoder):
    df_route = flight["route_df"]
    df_zones = flight["zones_df"]
    if df_route.empty or len(df_route) < 2:
        print(f"[WARN] Skipping plot for {flight['airline']}{flight['flight_no']} (insufficient coordinates).")
        return

    fig, ax = plt.subplots(figsize=(11, 7), dpi=300)

    min_lon, max_lon = df_route["lon"].min(), df_route["lon"].max()
    min_lat, max_lat = df_route["lat"].min(), df_route["lat"].max()
    if math.isnan(min_lon) or math.isnan(min_lat):
        plt.close(fig)
        return

    lon_pad = max(5.0, (max_lon - min_lon) * 0.15)
    lat_pad = max(4.0, (max_lat - min_lat) * 0.15)
    xlim = (min_lon - lon_pad, max_lon + lon_pad)
    ylim = (min_lat - lat_pad, max_lat + lat_pad)

    if geocoder.fir_geojson:
        patches = []
        for feat in geocoder.fir_geojson.get("features", []):
            geom = feat.get("geometry") or {}
            gtype = geom.get("type")
            coords_list = geom.get("coordinates", [])
            if gtype == "Polygon":
                for ring in coords_list:
                    patches.append(MplPolygon(ring, closed=True))
            elif gtype == "MultiPolygon":
                for poly in coords_list:
                    for ring in poly:
                        patches.append(MplPolygon(ring, closed=True))
        if patches:
            pc = PatchCollection(
                patches, facecolor="#f4f6f9", edgecolor="#9aa5b1", linewidth=0.7, zorder=1
            )
            ax.add_collection(pc)

    ax.plot(
        df_route["lon"], df_route["lat"],
        color="#1f4e78", linewidth=2.2, label="Planned Route (Item 15)", zorder=3
    )

    ax.scatter(
        df_route["lon"], df_route["lat"],
        color="#2e75b6", s=22, zorder=4, label="Route Waypoints"
    )

    boundary_pts = {}
    for _, r in df_zones.iterrows():
        if pd.notna(r["Entry_Lat"]) and pd.notna(r["Entry_Lon"]):
            boundary_pts[r["Entry"]] = (r["Entry_Lat"], r["Entry_Lon"])
        if pd.notna(r["Exit_Lat"]) and pd.notna(r["Exit_Lon"]):
            boundary_pts[r["Exit"]] = (r["Exit_Lat"], r["Exit_Lon"])

    b_lons = [v[1] for v in boundary_pts.values()]
    b_lats = [v[0] for v in boundary_pts.values()]
    ax.scatter(
        b_lons, b_lats,
        color="#d9534f", edgecolor="black", s=55, zorder=5,
        label="Charging Zone Entry/Exit Points"
    )

    for idx, (name, (lat, lon)) in enumerate(boundary_pts.items()):
        offset_y = 6 if idx % 2 == 0 else -11
        ax.annotate(
            name, (lon, lat),
            textcoords="offset points", xytext=(4, offset_y),
            fontsize=7.5, fontweight="bold", color="#7a1c1c",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
            zorder=6,
        )

    dep_row, dest_row = df_route.iloc[0], df_route.iloc[-1]
    ax.scatter([dep_row["lon"]], [dep_row["lat"]], color="#2ca02c", s=90, marker="^", edgecolor="black", zorder=7, label=f"Departure ({dep_row['name']})")
    ax.scatter([dest_row["lon"]], [dest_row["lat"]], color="#ff7f0e", s=90, marker="s", edgecolor="black", zorder=7, label=f"Destination ({dest_row['name']})")

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("Longitude [deg]", fontsize=10)
    ax.set_ylabel("Latitude [deg]", fontsize=10)
    ax.set_title(
        f"{flight['airline']}{flight['flight_no']} ({flight['dep']} -> {flight['dest']}) | "
        f"Acft: {flight['acft']} | MTOW: {flight['mtow_t']:.1f} t (p = {flight['weight_factor_p']}) | "
        f"Total: {flight['total_usd']:.2f} USD",
        fontsize=11, fontweight="bold"
    )
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="best", fontsize=8, framealpha=0.9)

    out_path = os.path.join(IMAGES_DIR, f"route_{flight['airline']}{flight['flight_no']}.png")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)
    print(f"[OK] Saved route plot: {out_path}")


# ==============================================================================
# 5. LATEX & EXCEL EXPORTERS
# ==============================================================================
def escape_latex(text: str) -> str:
    return (
        str(text)
        .replace("_", r"\_")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
    )


def export_latex_tables(flights: list[dict]):
    summary_rows = []
    for f in flights:
        dfz = f["zones_df"]
        erc_usd = dfz.loc[dfz["Type"] == "ERC", "USD_Charge"].sum()
        com_usd = dfz.loc[dfz["Type"] == "COM", "USD_Charge"].sum()
        tnc_usd = dfz.loc[dfz["Type"] == "TNC", "USD_Charge"].sum()
        summary_rows.append({
            "Flight": f"{f['airline']}{f['flight_no']}",
            "Route": f"{f['dep']}--{f['dest']}",
            "MTOW (t)": f"{f['mtow_t']:.1f}",
            "Factor $p$": f"{f['weight_factor_p']:.2f}",
            "GC Dist (km)": f"{f['direct_gc_km']:.1f}",
            "Flown Dist (km)": f"{f['flown_gc_km']:.1f}",
            "ERC (USD)": f"{erc_usd:.2f}",
            "COM/TNC (USD)": f"{(com_usd + tnc_usd):.2f}",
            "Total (USD)": f"{f['total_usd']:.2f}",
        })

    df_sum = pd.DataFrame(summary_rows)
    sum_tex_path = os.path.join(TABLES_DIR, "summary_batch.tex")
    with open(sum_tex_path, "w", encoding="utf-8") as fp:
        fp.write("\\begin{table}[H]\n\\centering\n\\small\n")
        fp.write("\\caption{Summary of Analyzed TAP Flights, Orthodromic Distances, and ATC Charges}\n")
        fp.write("\\label{tab:batch_summary}\n")
        fp.write(df_sum.to_latex(index=False, escape=False))
        fp.write("\\end{table}\n")

    for f in flights:
        dfz = f["zones_df"].copy()
        disp = pd.DataFrame({
            "Region": dfz["Region"].apply(escape_latex),
            "Type": dfz["Type"],
            "Entry--Exit": dfz["Entry"] + " $\\rightarrow$ " + dfz["Exit"],
            "$D_i$ (km)": dfz["Dist_Chg_km"].apply(lambda x: f"{x:.1f}" if pd.notna(x) else "--"),
            "$d_i$": dfz["Dist_Factor_d"].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "--"),
            "$N_i$": dfz["Service_Units_N"].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "--"),
            "$t_i$ (Local)": dfz["Implied_Unit_Rate"].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "--"),
            "Local Chg": dfz.apply(lambda r: f"{r['Local_Charge']:.2f} {r['Currency']}", axis=1),
            "USD": dfz["USD_Charge"].apply(lambda x: f"{x:.2f}"),
        })

        fid = f"{f['airline']}{f['flight_no']}"
        tex_path = os.path.join(TABLES_DIR, f"charges_{fid}.tex")
        with open(tex_path, "w", encoding="utf-8") as fp:
            fp.write("\\begin{table}[H]\n\\centering\n\\scriptsize\n")
            fp.write(f"\\caption{{ATC Route Charge Breakdown for {fid} ({f['dep']} to {f['dest']}, MTOW = {f['mtow_t']:.1f} t, $p = {f['weight_factor_p']:.2f}$)}}\n")
            fp.write(f"\\label{{tab:charges_{fid}}}\n")
            fp.write("\\resizebox{\\textwidth}{!}{%\n")
            fp.write(disp.to_latex(index=False, escape=False))
            fp.write("}\n\\end{table}\n")

    print(f"[OK] Exported LaTeX tables to {TABLES_DIR}")


def export_excel(flights: list[dict]):
    with pd.ExcelWriter(EXCEL_OUTPUT, engine="openpyxl") as writer:
        summary = []
        for f in flights:
            summary.append({
                "Flight": f"{f['airline']}{f['flight_no']}",
                "DEP": f["dep"],
                "DEST": f["dest"],
                "Date": f["date"],
                "Aircraft": f["acft"],
                "MTOW_kg": f["mtow_kg"],
                "Weight_Factor_p": f["weight_factor_p"],
                "Direct_Orthodromic_km": f["direct_gc_km"],
                "Flown_Orthodromic_km": f["flown_gc_km"],
                "Total_Charge_USD": f["total_usd"],
            })
            f["zones_df"].to_excel(writer, sheet_name=f"{f['airline']}{f['flight_no']}", index=False)
        pd.DataFrame(summary).to_excel(writer, sheet_name="Batch_Summary", index=False)
    print(f"[OK] Exported full Excel workbook: {EXCEL_OUTPUT}")


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    print("=== TAP Air Navigation Route Charges Pipeline ===")
    geocoder = AviationGeocoder()
    flights = parse_routes_file(INPUT_FILE)
    print(f"[INFO] Parsed {len(flights)} flights from {INPUT_FILE}.")

    missing_waypoints = set()
    analyzed_flights = []

    for flt in flights:
        res = analyze_flight(flt, geocoder, missing_waypoints)
        analyzed_flights.append(res)
        plot_flight_route(res, geocoder)

    export_latex_tables(analyzed_flights)
    export_excel(analyzed_flights)

    if missing_waypoints:
        print(f"\n[WARN] {len(missing_waypoints)} newer waypoints were not in the open databases and were interpolated:")
        print("       ", sorted(missing_waypoints))
        # Preserve any already-entered rows in custom_waypoints.csv while adding remaining missing ones
        existing = {}
        if os.path.exists(CUSTOM_FIXES_FILE):
            old_df = pd.read_csv(CUSTOM_FIXES_FILE)
            for _, r in old_df.iterrows():
                if pd.notna(r.get("lat")) and pd.notna(r.get("lon")):
                    existing[str(r["ident"]).strip().upper()] = (r["lat"], r["lon"])
        rows = [
            {"ident": w, "lat": existing.get(w, ("", ""))[0], "lon": existing.get(w, ("", ""))[1]}
            for w in sorted(missing_waypoints)
        ]
        pd.DataFrame(rows).to_csv(CUSTOM_FIXES_FILE, index=False)
        print(f"[INFO] Updated '{CUSTOM_FIXES_FILE}' with those {len(missing_waypoints)} fixes.")
    else:
        print("\n[OK] All waypoints resolved cleanly with zero missing fixes!")