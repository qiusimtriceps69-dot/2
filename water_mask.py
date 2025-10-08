import os
import glob
import numpy as np
import rasterio

# =========================
# KONFIGURACJA (zmień, jeśli chcesz)
# =========================
USE_OTSU = True            # True = automatyczny próg Otsu; False = stały próg FIXED_THR
FIXED_THR = 0.10           # używane tylko gdy USE_OTSU=False
OTSU_RANGE = (-0.2, 0.4)   # zakres wartości MNDWI branych pod uwagę w Otsu (pomaga stabilizacji)

USE_SPECTRAL_GATES = True  # dodatkowe warunki, by zredukować fałszywe „zalania” brzegów
NDVI_MAX = 0.10            # przepuszczaj tylko piksele z NDVI < NDVI_MAX
NIR_MAX = 0.20             # oraz NIR < NIR_MAX (po ewent. skalowaniu 0–1)

REMOVE_SMALL_OBJECTS = True  # usuń „wysepki” < MIN_PIXELS (wymaga scipy; w przeciwnym razie pominie)
MIN_PIXELS = 100

# =========================
# FUNKCJE
# =========================
def compute_mndwi(green, swir, nodata_mask=None, eps=1e-6):
    """MNDWI = (G - SWIR) / (G + SWIR)."""
    denom = (green + swir).astype(np.float32)
    numer = (green - swir).astype(np.float32)
    mndwi = numer / np.where(np.abs(denom) < eps, np.nan, denom)
    if nodata_mask is not None:
        mndwi = np.where(nodata_mask, np.nan, mndwi)
    return mndwi.astype(np.float32)

def otsu_threshold(arr, valid_mask, value_range=None):
    """
    Prosty Otsu bez zewn. zależności.
    arr: macierz float
    valid_mask: maska pikseli branych pod uwagę
    value_range: tuple (vmin, vmax) – opcjonalne „okno” dla stabilizacji
    """
    data = arr[valid_mask]
    data = data[np.isfinite(data)]
    if data.size == 0:
        return 0.0
    if value_range is not None:
        vmin, vmax = value_range
        data = data[(data > vmin) & (data < vmax)]
        if data.size == 0:
            return 0.0

    hist, bin_edges = np.histogram(data, bins=512)
    bin_mids = (bin_edges[:-1] + bin_edges[1:]) / 2.0

    weight1 = np.cumsum(hist)
    weight2 = np.cumsum(hist[::-1])[::-1]
    mean1 = np.cumsum(hist * bin_mids)
    mean2 = np.cumsum((hist * bin_mids)[::-1])[::-1]

    # wariancja międzyklasowa
    denom1 = np.maximum(weight1[:-1], 1e-9)
    denom2 = np.maximum(weight2[1:], 1e-9)
    total = np.maximum(weight1[-1], 1e-9)

    crit = (mean1[:-1]/denom1 - mean2[1:]/denom2) ** 2 * (weight1[:-1] * weight2[1:]) / (total ** 2)
    if crit.size == 0:
        return 0.0
    t_idx = np.argmax(crit)
    return float(bin_mids[t_idx])

def process_image(filepath, out_mndwi_dir, out_mask_dir):
    """Przetwarza jeden plik GeoTIFF i zapisuje wyniki do odpowiednich folderów."""
    filename = os.path.basename(filepath)
    print(f"[INFO] Przetwarzanie: {filename}")

    with rasterio.open(filepath) as src:
        if src.count < 5:
            print(f"  [BŁĄD] {filename} ma mniej niż 5 pasm – pomijam.")
            return

        # Układ pasm: 1:B, 2:G, 3:R, 4:NIR, 5:SWIR (zgodnie z Twoim założeniem)
        green = src.read(2).astype(np.float32)
        red   = src.read(3).astype(np.float32)
        nir   = src.read(4).astype(np.float32)
        swir  = src.read(5).astype(np.float32)

        # Maska NoData
        if src.nodata is not None:
            nodata_mask = np.zeros(green.shape, dtype=bool)
            for b in range(1, min(6, src.count + 1)):
                nodata_mask |= (src.read(b) == src.nodata)
        else:
            # heurystyka: piksele z zerami w G i SWIR traktuj jako NoData
            nodata_mask = (green == 0) & (swir == 0)

        # Skalowanie (np. Landsat SR 0–10000 -> 0–1)
        if np.nanmax(green) > 1.5:
            green /= 10000.0
            red   /= 10000.0
            nir   /= 10000.0
            swir  /= 10000.0

        # --- MNDWI ---
        mndwi = compute_mndwi(green, swir, nodata_mask)

        # --- próg: Otsu lub stały ---
        if USE_OTSU:
            valid = ~nodata_mask & np.isfinite(mndwi)
            thr = otsu_threshold(mndwi, valid, value_range=OTSU_RANGE)
            print(f"  [INFO] Otsu próg MNDWI = {thr:.3f}")
        else:
            thr = float(FIXED_THR)
            print(f"  [INFO] Stały próg MNDWI = {thr:.3f}")

        # --- bramki spektralne (opcjonalnie) ---
        if USE_SPECTRAL_GATES:
            ndvi_denom = (nir + red).astype(np.float32)
            ndvi = (nir - red) / np.where(np.abs(ndvi_denom) < 1e-6, np.nan, ndvi_denom)
            ndvi_gate = ndvi < NDVI_MAX
            nir_gate  = nir  < NIR_MAX

            is_water = (mndwi > thr) & ndvi_gate & nir_gate & ~nodata_mask & np.isfinite(mndwi) & np.isfinite(ndvi)
        else:
            is_water = (mndwi > thr) & ~nodata_mask & np.isfinite(mndwi)

        # --- czyszczenie drobnicy (opcjonalnie) ---
        water = np.zeros(mndwi.shape, dtype=np.uint8)
        if REMOVE_SMALL_OBJECTS:
            try:
                from scipy import ndimage as ndi
                labeled, nlab = ndi.label(is_water)
                sizes = np.bincount(labeled.ravel())
                remove = sizes < MIN_PIXELS
                remove[0] = False  # tło
                cleaned = np.where(remove[labeled], False, True) & (labeled > 0)
                water[cleaned] = 1
                print(f"  [INFO] Czyszczenie obiektów < {MIN_PIXELS} px: OK (scipy)")
            except Exception:
                water[is_water] = 1
                print(f"  [INFO] Czyszczenie obiektów pominięte (brak scipy).")
        else:
            water[is_water] = 1

        # NoData = 255
        water[nodata_mask | ~np.isfinite(mndwi)] = 255

        # --- zapisy ---
        base_name = os.path.splitext(filename)[0]
        mndwi_out = os.path.join(out_mndwi_dir, base_name + "_MNDWI.tif")
        mask_out  = os.path.join(out_mask_dir,  base_name + "_MASK.tif")

        prof = src.profile.copy()
        # MNDWI (float32, nodata=NaN)
        prof.update(count=1, dtype=rasterio.float32, nodata=np.nan)
        with rasterio.open(mndwi_out, "w", **prof) as dst:
            dst.write(mndwi, 1)
        # MASK (uint8, nodata=255)
        prof.update(dtype=rasterio.uint8, nodata=255)
        with rasterio.open(mask_out, "w", **prof) as dst:
            dst.write(water, 1)

        print(f"  [OK] Zapisano -> MNDWI: {os.path.basename(mndwi_out)} ; MASK: {os.path.basename(mask_out)}")

def main():
    input_folder = r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake\Aral"
    out_mndwi_dir = r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake\Aral_MNDWI"
    out_mask_dir  = r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake\Aral_Mask"

    os.makedirs(out_mndwi_dir, exist_ok=True)
    os.makedirs(out_mask_dir,  exist_ok=True)

    tifs = glob.glob(os.path.join(input_folder, "*.tif"))
    if not tifs:
        print("[BŁĄD] Nie znaleziono plików .tif w folderze wejściowym.")
        return

    print(f"[INFO] Znaleziono {len(tifs)} plików GeoTIFF do przetworzenia.\n")
    for tif in sorted(tifs):
        process_image(tif, out_mndwi_dir, out_mask_dir)

    print("\n[ZAKOŃCZONO] Wszystkie pliki zostały przetworzone i zapisane w odpowiednich folderach.")

if __name__ == "__main__":
    main()
