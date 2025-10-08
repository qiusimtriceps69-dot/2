import os
import re
import glob
import numpy as np
import rasterio
from rasterio.transform import xy

def extract_year(fname: str) -> int | None:
    m = re.search(r'(19|20)\d{2}', os.path.basename(fname))
    return int(m.group(0)) if m else None

def pixel_area_km2(src) -> float | None:
    """
    Zwraca przybliżoną powierzchnię piksela w km².
    - Jeśli CRS metryczny: area = |a|*|e| / 1e6.
    - Jeśli CRS w stopniach: area ~ (111320*cos(phi) * 110574) * (dx_deg * dy_deg) / 1e6,
      gdzie phi to szerokość geogr. środka rastra.
    """
    transform = src.transform
    dx = abs(transform.a)
    dy = abs(transform.e)

    if src.crs and src.crs.is_projected:
        # metryczny
        return (dx * dy) / 1_000_000.0
    else:
        # geograficzny (stopnie) – przybliżenie zależne od szerokości geogr.
        # szerokość bierzemy w centrum obrazu
        h, w = src.height, src.width
        cy, cx = h // 2, w // 2
        lon, lat = xy(transform, cy, cx)
        # długość 1 stopnia: ~111.320 km * cos(phi) w poziomie, ~110.574 km w pionie
        km_per_deg_x = 111.320 * np.cos(np.deg2rad(lat))
        km_per_deg_y = 110.574
        return (dx * km_per_deg_x) * (dy * km_per_deg_y)

def process_folder(in_dir: str, out_csv: str):
    paths = sorted(glob.glob(os.path.join(in_dir, "*.tif")))
    if not paths:
        print(f"[BŁĄD] Brak plików .tif w: {in_dir}")
        return

    rows = ["year,area_km2"]
    for p in paths:
        year = extract_year(p)
        with rasterio.open(p) as src:
            arr = src.read(1)
            # piksele wody: wartość == 1
            water_pixels = int(np.sum(arr == 1))
            pix_km2 = pixel_area_km2(src)
            if pix_km2 is None:
                area_km2 = ""
            else:
                area_km2 = water_pixels * pix_km2

        year_str = "" if year is None else str(year)
        if area_km2 == "":
            print(f"[UWAGA] {os.path.basename(p)}: CRS geog. z nietypową geometrią – nie policzono km².")
            rows.append(f"{year_str},")
        else:
            print(f"[OK] {os.path.basename(p)} → woda: {area_km2:.3f} km²")
            rows.append(f"{year_str},{area_km2:.6f}")

    with open(out_csv, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    print(f"\n[ZAPISANO] {out_csv}")

def main():
    in_dir = r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake\Aral_Mask_AOI"
    out_csv = r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake\Aral_water_area_AOI.csv"
    process_folder(in_dir, out_csv)

if __name__ == "__main__":
    main()
