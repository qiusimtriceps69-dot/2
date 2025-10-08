import os
import re
import glob
import numpy as np
import rasterio

ARAL_ROOT = r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake"
SAL_DIR   = os.path.join(ARAL_ROOT, "Aral_Salinity")
MASK_AOI  = os.path.join(ARAL_ROOT, "Aral_Mask_AOI")
MASK_DIR  = os.path.join(ARAL_ROOT, "Aral_Mask")
OUT_CSV   = os.path.join(ARAL_ROOT, "Aral_salinity_stats.csv")

def extract_year(path: str):
    m = re.search(r'(19|20)\d{2}', os.path.basename(path))
    return int(m.group(0)) if m else None

def find_mask(year: int):
    """Znajdź maskę wody (1=woda) dla danego roku (najpierw _AOI, potem zwykła)."""
    if year is None:
        return None
    patt_aoi = os.path.join(MASK_AOI, f"*{year}*AOI.tif")
    patt_std = os.path.join(MASK_DIR, f"*{year}*.tif")
    cand = sorted(glob.glob(patt_aoi))
    if cand:
        return cand[0]
    cand = sorted(glob.glob(patt_std))
    return cand[0] if cand else None

def pixel_area_km2(src):
    """Zwraca powierzchnię piksela w km² lub None (jeśli CRS geograficzny)."""
    dx = abs(src.transform.a)
    dy = abs(src.transform.e)
    if src.crs and src.crs.is_projected:
        return (dx * dy) / 1_000_000.0
    return None

def summarize_one(sal_path: str):
    year = extract_year(sal_path)
    kind = "score" if "_score" in os.path.basename(sal_path).lower() else ("pred" if "_pred" in os.path.basename(sal_path).lower() else "unknown")

    with rasterio.open(sal_path) as src:
        arr = src.read(1).astype(np.float32)
        pix_km2 = pixel_area_km2(src)

    mask_path = find_mask(year)
    if mask_path:
        with rasterio.open(mask_path) as msrc:
            mask = msrc.read(1)
            # dopasuj, jeśli rozmiary się różnią (nie powinny, ale na wszelki wypadek)
            if (msrc.width, msrc.height) != (src.width, src.height):
                raise ValueError(f"Rozmiar maski != rozmiarowi rastra salinity dla roku {year}.")
            water = (mask == 1)
    else:
        # brak maski – filtruj po finite
        water = np.isfinite(arr)

    valid = water & np.isfinite(arr)
    if not np.any(valid):
        return {
            "file": os.path.basename(sal_path),
            "year": year if year is not None else "",
            "type": kind,
            "mean": "",
            "median": "",
            "std": "",
            "count": 0,
            "water_km2": ""
        }

    vals = arr[valid]
    mean = float(np.nanmean(vals))
    median = float(np.nanmedian(vals))
    std = float(np.nanstd(vals))
    count = int(valid.sum())
    water_km2 = float(count * pix_km2) if (pix_km2 is not None) else ""

    return {
        "file": os.path.basename(sal_path),
        "year": year if year is not None else "",
        "type": kind,
        "mean": mean,
        "median": median,
        "std": std,
        "count": count,
        "water_km2": water_km2
    }

def main():
    tifs = sorted(glob.glob(os.path.join(SAL_DIR, "*.tif")))
    if not tifs:
        print(f"[BŁĄD] Brak plików .tif w {SAL_DIR}")
        return

    rows = ["file,year,type,mean,median,std,count,water_km2"]
    for p in tifs:
        s = summarize_one(p)
        rows.append("{file},{year},{type},{mean},{median},{std},{count},{water_km2}".format(**s))
        print(f"[OK] {os.path.basename(p)} -> mean={s['mean']} median={s['median']} count={s['count']}")

    with open(OUT_CSV, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    print(f"\n[ZAPISANO] {OUT_CSV}")

if __name__ == "__main__":
    main()
