# -*- coding: utf-8 -*-
"""
Czyta WSZYSTKIE *.tif z folderu Aral_Mask, koloruje maski (1=niebieski, 0=szary, NULL=czerwony),
nakłada tytuł rokiem i składa w MP4, gdzie każda klatka trwa 5 sekund.
"""

import os
import re
import glob
import numpy as np
import rasterio
import imageio.v2 as imageio
import matplotlib.pyplot as plt

# --- KONFIG ---
FOLDER = r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake\Aral_Mask_AOI"
OUT_MP4 = r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake\Aral_mask_change.mp4"

SECONDS_PER_FRAME = 1       # ile sekund ma wisieć jeden rok
FPS = 30                     # klatki/s w wideo
REPEAT_FRAMES = int(SECONDS_PER_FRAME * FPS)  # ile razy powtórzyć 1 kadr
FIGSIZE = (8, 8)
DPI = 150

def extract_year(path):
    """Wyciąga pierwszy 4-cyfrowy rok z nazwy pliku; jeśli brak – zwraca None."""
    m = re.search(r"(19|20)\d{2}", os.path.basename(path))
    return int(m.group(0)) if m else None

def list_tifs_sorted(folder):
    """Zwraca listę ścieżek *.tif posortowanych po roku, potem po nazwie."""
    paths = glob.glob(os.path.join(folder, "*.tif"))
    items = []
    for p in paths:
        y = extract_year(p)
        items.append((y if y is not None else 0, os.path.basename(p).lower(), p))
    items.sort(key=lambda t: (t[0], t[1]))
    return [p for _,__,p in items]

def colorize_mask(mask, nodata):
    """
    Zwraca RGB (uint8) dla maski [0,1,NULL].
    1 -> niebieski, 0 -> szary, NULL -> czerwony.
    """
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    # NULL: jeśli nodata jest ustawione → mask == nodata;
    # jeśli brak → wszystko inne niż {0,1} to NULL (włącznie z NaN).
    if nodata is not None and not np.isnan(nodata):
        is_null = (mask == nodata)
    else:
        is_null = ~np.isin(mask, [0, 1]) | np.isnan(mask)

    is_one = (mask == 1) & (~is_null)
    is_zero = (mask == 0) & (~is_null)

    rgb[is_one]  = [0, 0, 255]         # niebieski
    rgb[is_zero] = [128, 128, 128]     # szary
    rgb[is_null] = [255, 0, 0]         # czerwony
    return rgb

def raster_to_rgb(path):
    """Wczytuje raster (pierwszy band) i zamienia na RGB."""
    with rasterio.open(path) as ds:
        arr = ds.read(1)
        nodata = ds.nodata
    # float/NaN obsługa
    if arr.dtype.kind == "f" and np.isnan(arr).any():
        nodata = np.nan
    return colorize_mask(arr.astype(float), nodata)

def fig_to_numpy(fig):
    """Zamienia figurę matplotlib na RGB (bez kanału alfa)."""
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    return buf[..., :3].copy()

def render_frame(rgb, title_text):
    """Renderuje pojedynczą ramkę z tytułem (rok) i legendą; zwraca tablicę RGB."""
    plt.close("all")
    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    ax.imshow(rgb)
    ax.set_axis_off()
    ax.set_title(title_text, fontsize=24, weight="bold", pad=12)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=(0/255,0/255,255/255), edgecolor="black", label="1 (woda)"),
        Patch(facecolor=(128/255,128/255,128/255), edgecolor="black", label="0 (ląd)"),
        Patch(facecolor=(255/255,0/255,0/255), edgecolor="black", label="NULL (nodata)"),
    ]
    ax.legend(handles=legend_elements, loc="lower left", framealpha=0.7)
    frame = fig_to_numpy(fig)
    plt.close(fig)
    return frame

def main():
    paths = list_tifs_sorted(FOLDER)
    if not paths:
        raise SystemExit(f"Brak plików .tif w: {FOLDER}")

    # Spróbuj H.264; jeśli brak kodeka, przełącz na mpeg4
    writer = None
    try:
        writer = imageio.get_writer(OUT_MP4, fps=FPS, codec="libx264", quality=8)
    except Exception:
        writer = imageio.get_writer(OUT_MP4, fps=FPS, codec="mpeg4", quality=8)

    with writer as w:
        for path in paths:
            year = extract_year(path)
            title = str(year) if year is not None else os.path.basename(path)
            rgb = raster_to_rgb(path)
            frame = render_frame(rgb, title)

            # aby uzyskać 5 s na obraz → powtórz klatkę REPEAT_FRAMES razy
            for _ in range(REPEAT_FRAMES):
                w.append_data(frame)

    print(f"[OK] Zapisano wideo: {OUT_MP4}")
    print(f"[OK] Liczba obrazów źródłowych: {len(paths)}  |  FPS: {FPS}  |  {SECONDS_PER_FRAME}s/obraz")

if __name__ == "__main__":
    main()
