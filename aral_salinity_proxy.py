import os
import glob
import argparse
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import rowcol
from sklearn.linear_model import LinearRegression

# ---------- USTAWIENIA DOMYŚLNE (możesz zostawić) ----------
DEFAULT_IN_DIR = r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake\Aral"
OUT_DIR = r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake\Aral_Salinity"
# -----------------------------------------------------------

def mndwi(green, swir, nodata=None, eps=1e-6):
    denom = (green + swir).astype(np.float32)
    numer = (green - swir).astype(np.float32)
    out = numer / np.where(np.abs(denom) < eps, np.nan, denom)
    if nodata is not None:
        out = np.where(nodata, np.nan, out)
    return out.astype(np.float32)

def ndti(red, green, eps=1e-6):
    denom = (red + green).astype(np.float32)
    return ((red - green) / np.where(np.abs(denom) < eps, np.nan, denom)).astype(np.float32)

def ratio(a, b, eps=1e-6):
    return (a / np.where(np.abs(b) < eps, np.nan, b)).astype(np.float32)

def redness_index(r, g, b, eps=1e-6):
    return ((r * r) / np.where((b * g) < eps, np.nan, (b * g))).astype(np.float32)

def rgb_to_hue(r, g, b, eps=1e-6):
    # Zakładamy r,g,b w [0,1]; zwracamy Hue w [0,1]
    cmax = np.nanmax(np.stack([r, g, b], axis=0), axis=0)
    cmin = np.nanmin(np.stack([r, g, b], axis=0), axis=0)
    delta = cmax - cmin
    hue = np.full(r.shape, np.nan, dtype=np.float32)

    mask = (delta > eps)
    # gdzie max == r
    mr = mask & (cmax == r)
    hue[mr] = ((g[mr] - b[mr]) / delta[mr]) % 6.0
    # gdzie max == g
    mg = mask & (cmax == g)
    hue[mg] = ((b[mg] - r[mg]) / delta[mg]) + 2.0
    # gdzie max == b
    mb = mask & (cmax == b)
    hue[mb] = ((r[mb] - g[mb]) / delta[mb]) + 4.0

    hue = hue / 6.0  # -> [0,1]
    return hue.astype(np.float32)

def standardize(x):
    mu = np.nanmean(x)
    sd = np.nanstd(x)
    if not np.isfinite(mu) or sd < 1e-9:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - mu) / sd).astype(np.float32)

def compute_features(src):
    # Wczytaj pasma
    B = src.read(1).astype(np.float32)
    G = src.read(2).astype(np.float32)
    R = src.read(3).astype(np.float32)
    NIR = src.read(4).astype(np.float32)
    SWIR = src.read(5).astype(np.float32)

    # Skala SR 0–10000 -> 0–1 (jeśli potrzeba)
    if np.nanmax(G) > 1.5:
        for arr in (B, G, R, NIR, SWIR):
            arr /= 10000.0

    # Heurystyka NoData: same zera w G i SWIR lub NaN
    nodata = ((G == 0) & (SWIR == 0)) | ~np.isfinite(G) | ~np.isfinite(SWIR)

    # Maska wody: MNDWI > 0
    MNDWI = mndwi(G, SWIR, nodata=nodata)
    water = (MNDWI > 0) & np.isfinite(MNDWI)

    # Cechy (tylko nad wodą)
    NDTI = ndti(R, G)
    R_over_G = ratio(R, G)
    R_over_NIR = ratio(R, NIR)
    SWIR_over_NIR = ratio(SWIR, NIR)
    RI = redness_index(R, G, B)

    # Hue z RGB (po normalizacji do [0,1] już jest)
    HUE = rgb_to_hue(R, G, B)

    # Ustaw NaN poza wodą, zostaw NaN tam gdzie brak danych
    def wmask(x):
        y = x.copy()
        y[~water] = np.nan
        return y.astype(np.float32)

    feats = {
        "MNDWI": MNDWI.astype(np.float32),
        "NDTI": wmask(NDTI),
        "R_over_G": wmask(R_over_G),
        "R_over_NIR": wmask(R_over_NIR),
        "SWIR_over_NIR": wmask(SWIR_over_NIR),
        "RI": wmask(RI),
        "HUE": wmask(HUE),
        "WATER": water.astype(np.uint8)
    }
    return feats

def heuristic_salinity_score(feats):
    """
    Heurystyczny, względny „salinity_score” (0–1) – NIE JEST PSU!
    Większy, gdy rosną: SWIR/NIR, R/G, NDTI, RI; mniejszy dla wyższej MNDWI (klarowna woda).
    Wagi dobrane zachowawczo; możesz je korygować.
    """
    # standaryzacja
    z_sw = standardize(feats["SWIR_over_NIR"])
    z_rg = standardize(feats["R_over_G"])
    z_ndti = standardize(feats["NDTI"])
    z_ri = standardize(feats["RI"])
    z_mndwi = standardize(feats["MNDWI"])

    score = (0.35 * z_sw +
             0.25 * z_rg +
             0.20 * z_ndti +
             0.10 * z_ri -
             0.10 * z_mndwi)

    # na [0,1]
    smin = np.nanpercentile(score, 2)
    smax = np.nanpercentile(score, 98)
    score01 = (score - smin) / (smax - smin + 1e-6)
    score01 = np.clip(score01, 0.0, 1.0).astype(np.float32)

    # poza wodą = NaN już mamy z cech
    score01[feats["WATER"] == 0] = np.nan
    return score01

def save_geotiff_like(src, arr, out_path, dtype, nodata):
    prof = src.profile.copy()
    prof.update(count=1, dtype=dtype, nodata=nodata)
    with rasterio.open(out_path, "w", **prof) as dst:
        dst.write(arr.astype(dtype), 1)

def fit_and_predict_from_points(src, feats, csv_points):
    """
    CSV: lon,lat,salinity
    Dopasowuje regresję liniową do cech i zwraca mapę prognozy (PSU lub jednostki z CSV).
    """
    import csv
    from pyproj import Transformer

    # stosuj tylko nad wodą
    water = feats["WATER"].astype(bool)

    # Stwórz stos cech (pikselowo)
    X_stack = np.stack([
        feats["SWIR_over_NIR"],
        feats["R_over_G"],
        feats["NDTI"],
        feats["RI"],
        feats["HUE"],
        feats["MNDWI"]
    ], axis=-1)  # (H, W, 6)

    # transform dla lon/lat -> raster CRS
    if src.crs is None:
        raise ValueError("Raster nie ma CRS.")
    transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)

    # Wczytaj punkty
    samples = []
    with open(csv_points, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                lon = float(row["lon"]); lat = float(row["lat"]); sal = float(row["salinity"])
            except Exception:
                continue
            x, y = transformer.transform(lon, lat)
            # znajdź piksel
            row_i, col_j = rasterio.transform.rowcol(src.transform, x, y)
            if 0 <= row_i < src.height and 0 <= col_j < src.width:
                if water[row_i, col_j]:
                    feats_pix = X_stack[row_i, col_j, :]
                    if np.all(np.isfinite(feats_pix)):
                        samples.append((feats_pix, sal))
    if len(samples) < 5:
        print("[UWAGA] Za mało dobrych próbek do regresji (min 5). Pominę prognozę.")
        return None

    X = np.vstack([s[0] for s in samples])  # [n, 6]
    y = np.array([s[1] for s in samples], dtype=np.float32)

    model = LinearRegression().fit(X, y)
    print(f"[INFO] Regresja dopasowana. R^2 = {model.score(X, y):.3f}")

    # Predykcja dla całej sceny nad wodą
    pred = np.full(water.shape, np.nan, dtype=np.float32)
    # wektorowo
    H, W = water.shape
    X2 = X_stack.reshape(-1, X_stack.shape[-1])
    mask_valid = np.isfinite(X2).all(axis=1) & water.reshape(-1)
    yhat = np.full(X2.shape[0], np.nan, dtype=np.float32)
    if np.any(mask_valid):
        yhat[mask_valid] = model.predict(X2[mask_valid]).astype(np.float32)
    pred = yhat.reshape(H, W)
    pred[~water] = np.nan
    return pred

def process_file(path, out_dir, csv_points=None):
    base = os.path.splitext(os.path.basename(path))[0]
    with rasterio.open(path) as src:
        feats = compute_features(src)
        score = heuristic_salinity_score(feats)

        os.makedirs(out_dir, exist_ok=True)
        out_score = os.path.join(out_dir, base + "_salinity_score.tif")
        save_geotiff_like(src, score, out_score, dtype=rasterio.float32, nodata=np.nan)
        print(f"[OK] Zapisano: {out_score}")

        if csv_points is not None and os.path.isfile(csv_points):
            pred = fit_and_predict_from_points(src, feats, csv_points)
            if pred is not None:
                out_pred = os.path.join(out_dir, base + "_salinity_pred.tif")
                save_geotiff_like(src, pred, out_pred, dtype=rasterio.float32, nodata=np.nan)
                print(f"[OK] Zapisano: {out_pred}")

def main():
    ap = argparse.ArgumentParser(description="Aral salinity proxy z optyki (B,G,R,NIR,SWIR).")
    ap.add_argument("--in_dir", default=DEFAULT_IN_DIR, help="Folder z rastrami (B,G,R,NIR,SWIR).")
    ap.add_argument("--csv_points", default=None, help="Opcjonalny CSV z kolumnami lon,lat,salinity do kalibracji.")
    args = ap.parse_args()

    tifs = sorted(glob.glob(os.path.join(args.in_dir, "*.tif")))
    if not tifs:
        print("[BŁĄD] Brak plików .tif w folderze:", args.in_dir)
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    for tif in tifs:
        process_file(tif, OUT_DIR, csv_points=args.csv_points)

    print("\n[ZAKOŃCZONO] Wyniki w:", OUT_DIR)

if __name__ == "__main__":
    main()
