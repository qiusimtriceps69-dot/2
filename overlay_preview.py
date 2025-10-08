import os
import rasterio
import geopandas as gpd
import matplotlib.pyplot as plt
from rasterio.plot import show

# --- ŚCIEŻKI (zmień tylko jeśli potrzebujesz) ---
tif_path = r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake\Aral_Mask\Landsat_SR_September_1987_MASK.tif"
shp_path = r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake\AOI\AOI.shp"
out_png  = r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake\overlay_check.png"

# --- Wczytaj raster i AOI ---
with rasterio.open(tif_path) as src:
    a = src.read(1)
    crs_raster = src.crs
    transform = src.transform
    fig, ax = plt.subplots(figsize=(8, 8), dpi=140)

    # pokaż raster (0=ląd, 1=woda, 255=NoData)
    # zrób delikatną paletę: 0 jasny, 1 niebieski, 255 biały
    import numpy as np
    from matplotlib.colors import ListedColormap

    vis = np.full(a.shape, 2, dtype=np.uint8)  # 2 -> NoData
    vis[a == 0] = 0
    vis[a == 1] = 1
    cmap = ListedColormap(["#f5f3ef", "#1f77b4", "#ffffff"])
    show(vis, transform=transform, ax=ax, cmap=cmap, vmin=0, vmax=2)

    # wczytaj AOI i dopasuj CRS
    gdf = gpd.read_file(shp_path)
    if gdf.crs is None:
        raise ValueError("Shapefile nie ma zdefiniowanego CRS.")
    if gdf.crs != crs_raster:
        gdf = gdf.to_crs(crs_raster)

    # narysuj obrys AOI
    gdf.boundary.plot(ax=ax, edgecolor="red", linewidth=2, alpha=0.9)

    ax.set_title("Overlay check: AOI (czerwony obrys) na masce")
    ax.set_xlabel(f"CRS: {crs_raster.to_string() if crs_raster else 'unknown'}")
    ax.set_xticks([]); ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.show()

print(f"[OK] Zapisano podgląd: {out_png}")
