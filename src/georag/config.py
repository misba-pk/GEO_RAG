"""Shared settings for GeoRAG. Every script imports from here."""
from pyproj import Transformer

HAZARD = "flood"
STUDY_AREA_NAME = "Ahr valley, Germany (July 2021 flood)"

# Study area box, in WGS84 degrees. Always labelled, never four bare numbers!
WEST, SOUTH, EAST, NORTH = 6.56, 50.33, 7.30, 50.66

# Metric CRS for distances: ETRS89 / UTM zone 32N
METRIC_CRS = "EPSG:25832"


if __name__ == "__main__":
    # Quick sanity check: how big is our box in kilometres?
    t = Transformer.from_crs("EPSG:4326", METRIC_CRS, always_xy=True)
    x_sw, y_sw = t.transform(WEST, SOUTH)
    x_se, _ = t.transform(EAST, SOUTH)
    _, y_nw = t.transform(WEST, NORTH)
    width_km = (x_se - x_sw) / 1000
    height_km = (y_nw - y_sw) / 1000
    print(f"{STUDY_AREA_NAME}")
    print(f"Box: {width_km:.1f} km wide x {height_km:.1f} km tall "
          f"= about {width_km * height_km:.0f} km²")