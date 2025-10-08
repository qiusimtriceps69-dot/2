import os
import re
import glob
import numpy as np
import imageio.v2 as imageio
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import cm

# --- ŚCIEŻKI ---
SAL_DIR = r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake\Aral_Salinity"
OUT_GIF = os.path.join(SAL_DIR, "Aral_salinity_evolution.gif")

# --- PARAMETRY ---
DURATION = 5  # sekundy na klatkę
CMAP = cm.get_cmap("turbo")  # albo "viridis", "plasma", "inferno", "jet"

def extract_year(fname):
    m = re.search(r"(19|20)\d{2}", os.path.basename(fname))
    return int(m.group(0)) if m else None

def create_frame(data, year, cmap=CMAP):
    """Tworzy pojedynczą klatkę z legendą i tytułem."""
    fig, ax = plt.subplots(figsize=(7, 7), dpi=150)
    im = ax.imshow(data, cmap=cmap, vmin=0, vmax=1)
    ax.set_title(f"Aral Sea – Relative Salinity {year}", fontsize=12)
    ax.axis("off")
    # legenda kolorów
    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Relative salinity (0–1)", fontsize=9)
    # zrzut do numpy
    fig.canvas.draw()
    img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    return img

def main():
    tifs = sorted(glob.glob(os.path.join(SAL_DIR, "*_salinity_score.tif")))
    if not tifs:
        print("[BŁĄD] Brak plików *_salinity_score.tif w", SAL_DIR)
        return

    import rasterio
    frames = []
    for tif in tifs:
        year = extract_year(tif)
        with rasterio.open(tif) as src:
            arr = src.read(1).astype(np.float32)
            arr[arr == src.nodata] = np.nan
            # znormalizuj do 0–1
            arr = (arr - np.nanmin(arr)) / (np.nanmax(arr) - np.nanmin(arr) + 1e-6)
        frame = create_frame(arr, year)
        frames.append(frame)
        print(f"[OK] Dodano {os.path.basename(tif)} ({year})")

    # zapis GIF
    imageio.mimsave(OUT_GIF, frames, duration=DURATION)
    print(f"\n[ZAKOŃCZONO] GIF zapisany jako:\n{OUT_GIF}")

if __name__ == "__main__":
    main()
