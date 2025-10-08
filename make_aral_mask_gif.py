# make_aral_mask_gif.py
# -*- coding: utf-8 -*-
"""
Tworzy GIF z masek (0/1/NULL) dla Jeziora Aralskiego.
Kolory:
  1     -> niebieski
  0     -> szary
  NULL  -> czerwony
Każdy rok (klatka) wyświetlany przez 5 s.
"""

import os
import re
import glob
import numpy as np
import rasterio
import imageio.v2 as imageio
import matplotlib.pyplot as plt

# --- 1) POBIERANIE WSZYSTKICH PLIKÓW Z FOLDERU ---
FOLDER = r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake\Aral_Mask_AOI"
FILES = glob.glob(os.path.join(FOLDER, "*.tif"))

# --- 2) PARAMETRY WYJŚCIOWE ---
OUT_GIF = os.path.join(
    r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake",
    "Aral_mask_change.gif"
)
FRAME_DURATION_S = 5.0  # 5 sekund na klatkę
FIGSIZE = (8, 8)
DPI = 150


# --- 3) FUNKCJE POMOCNICZE ---

def extract_year(path):
    """Wyciągnij rok z nazwy pliku (pierwszy 4-cyfrowy ciąg)."""
    m = re.search(r"(19|20)\d{2}", os.path.basename(path))
    return int(m.group(0)) if m else None


def colorize_mask(mask, nodata):
    """Zamień maskę [0,1,NULL] na RGB."""
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    if nodata is not None and not np.isnan(nodata):
        is_null = (mask == nodata)
    else:
        is_null = ~np.isin(mask, [0, 1])

    is_one = (mask == 1) & (~is_null)
    is_zero = (mask == 0) & (~is_null)

    rgb[is_one]  = [0, 0, 255]
    rgb[is_zero] = [128, 128, 128]
    rgb[is_null] = [255, 0, 0]
    return rgb


def raster_to_rgb(path):
    """Wczytaj raster i zamień na RGB."""
    with rasterio.open(path) as ds:
        arr = ds.read(1)
        nodata = ds.nodata
    if arr.dtype.kind == "f" and np.isnan(arr).any():
        nodata = np.nan
    rgb = colorize_mask(arr, nodata)
    return rgb


def fig_to_numpy(fig):
    """Zamień figurę matplotlib na tablicę RGB."""
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    rgba = buf.reshape((h, w, 4))
    rgb = rgba[..., :3]
    return rgb.copy()


# --- 4) GŁÓWNY PRZEPŁYW ---

def main():
    # Sortowanie po roku
    items = []
    for p in FILES:
        y = extract_year(p)
        if y is not None:
            items.append((y, p))
    items.sort(key=lambda t: t[0])

    if not items:
        raise SystemExit("Brak plików .tif w folderze lub brak roku w nazwach.")

    frames = []
    for year, path in items:
        rgb = raster_to_rgb(path)
        plt.close("all")
        fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
        ax.imshow(rgb)
        ax.set_axis_off()
        ax.set_title(f"{year}", fontsize=24, weight="bold", pad=12)

        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=(0/255,0/255,255/255), edgecolor="black", label="1 (woda)"),
            Patch(facecolor=(128/255,128/255,128/255), edgecolor="black", label="0 (ląd)"),
            Patch(facecolor=(255/255,0/255,0/255), edgecolor="black", label="NULL (nodata)"),
        ]
        ax.legend(handles=legend_elements, loc="lower left", framealpha=0.7)

        frame = fig_to_numpy(fig)
        frames.append(frame)

    imageio.mimsave(OUT_GIF, frames, duration=FRAME_DURATION_S)
    print(f"[OK] Zapisano GIF: {OUT_GIF}")
    print(f"[OK] Liczba klatek: {len(frames)} (po {FRAME_DURATION_S} s każda)")


if __name__ == "__main__":
    main()
