import os
import glob
import numpy as np
import rasterio
from rasterio.features import geometry_mask
import geopandas as gpd

try:
    # shapely >= 2
    from shapely import make_valid
except Exception:
    make_valid = None

from shapely.geometry import Polygon, MultiPolygon, GeometryCollection
from shapely.ops import transform as shp_transform

def _fix_geom(g):
    """Napraw pojedynczą geometrię i zwróć listę POLYGON/MULTIPOLYGON (spłaszczone)."""
    if g is None:
        return []
    # naprawa geometrii
    gg = make_valid(g) if make_valid is not None else g.buffer(0)
    if gg.is_empty:
        return []
    # Jeśli 3D, zrzuć Z (funkcja pomocnicza; nie szkodzi 2D)
    try:
        import pyproj  # nie wymagane, ale shp_transform nie potrzebuje tego do prostej funkcji
        drop_z = lambda x, y, z=None: (x, y)
        gg2d = shp_transform(drop_z, gg)
    except Exception:
        gg2d = gg

    out = []
    # Rozpakuj do samych poligonów
    def _collect_polygons(geom):
        if isinstance(geom, (Polygon, MultiPolygon)):
            if isinstance(geom, Polygon):
                out.append(geom)
            else:
                out.extend([p for p in geom.geoms if not p.is_empty])
        elif isinstance(geom, GeometryCollection):
            for sub in geom.geoms:
                _collect_polygons(sub)
        else:
            # Linie/punkty ignorujemy
            pass

    _collect_polygons(gg2d)
    # Usuń puste lub nieważne poligony
    out = [p for p in out if (p is not None and not p.is_empty)]
    return out

def _prepare_polygons_from_shp(shp_path: str, target_crs):
    """Wczytaj AOI, zrzuć złe geometrie, napraw i wyciągnij tylko polygon/multipolygon. Zwróć listę geometrii."""
    aoi = gpd.read_file(shp_path)
    if aoi.empty:
        raise ValueError("Shapefile nie zawiera geometrii.")
    if aoi.crs is None:
        raise ValueError("Shapefile nie ma zdefiniowanego CRS.")

    if aoi.crs != target_crs:
        aoi = aoi.to_crs(target_crs)

    # Usuń puste/None i napraw pojedynczo
    aoi = aoi[~aoi.geometry.is_empty & aoi.geometry.notna()].copy()
    if aoi.empty:
        raise ValueError("AOI nie ma ważnych geometrii po wstępnym czyszczeniu.")

    polys = []
    for g in aoi.geometry:
        polys.extend(_fix_geom(g))

    if not polys:
        raise ValueError("Po naprawie AOI nie zawiera żadnych poligonów.")
    return polys

def clip_mask_with_aoi(mask_path: str, shp_path: str, out_dir: str):
    """
    Poza AOI ustaw 0 (nadpisz także NoData), wewnątrz AOI pozostaw wartości bez zmian.
    Bez dissolve/union: geometry_mask dostaje listę poligonów (sama je „zsumuje”).
    """
    fname = os.path.basename(mask_path)
    print(f"[INFO] Przetwarzanie: {fname}")

    with rasterio.open(mask_path) as src:
        arr = src.read(1)
        profile = src.profile.copy()

        # przygotuj listę poprawionych poligonów w CRS rastra
        polys = _prepare_polygons_from_shp(shp_path, src.crs)

        # maska wnętrza AOI (True = inside)
        inside = geometry_mask(
            geometries=polys,
            out_shape=arr.shape,
            transform=src.transform,
            invert=True,       # wnętrze AOI == True
            all_touched=False  # ostra krawędź
        )
        outside = ~inside

        out = arr.copy()
        out[outside] = 0  # WSZYSTKO poza AOI = 0 (także to, co było 255)

        # zapis: bez nodata, by 0 nie było maskowane
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, os.path.splitext(fname)[0] + "_AOI.tif")
        profile.update(count=1, nodata=None)
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(out, 1)

        print(f"  [OK] Zapisano: {out_path}")

def main():
    in_mask_dir = r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake\Aral_Mask"
    shp_path    = r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake\AOI\AOI.shp"
    out_dir     = r"C:\Users\Szymon\Documents\II sem\Python\Aral_lake\Aral_Mask_AOI"

    masks = sorted(glob.glob(os.path.join(in_mask_dir, "*_MASK.tif")))
    if not masks:
        print("[BŁĄD] Brak plików *_MASK.tif w:", in_mask_dir)
        return

    print(f"[INFO] Znaleziono {len(masks)} masek.")
    for p in masks:
        clip_mask_with_aoi(p, shp_path, out_dir)

    print("\n[ZAKOŃCZONO] Wszystkie maski zapisane z 0 poza AOI (wewnątrz bez zmian).")

if __name__ == "__main__":
    main()
