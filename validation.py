import os
import glob
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import matplotlib.pyplot as plt

from rasterio.warp import transform_bounds
from shapely.ops import unary_union
from shapely.geometry import GeometryCollection
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 10,
    "axes.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
})
colors = {"TP": "#009E73", "FN": "#E69F00", "FP": "#D55E00"}

# 1. File paths and settings
manual_folder = r"C:\Users\johan\OneDrive\Skrivebord\Mapping\Project\lakes"
automatic_folder = r"C:\Users\johan\OneDrive\Skrivebord\Mapping\Project\lake_locations\lake_locations"
reference_image = r"C:\Users\johan\OneDrive\Skrivebord\Mapping\Project\Greenland_Sentinel2_withSWIR\Sentinel2_2025_08_30km.tif"

method_paths = {
    "K-means": os.path.join(automatic_folder, "lakes_all_dates_wgs84.geojson"),
    "QDA": os.path.join(automatic_folder, "lakes_qda.geojson"),
    "Threshold": os.path.join(automatic_folder, "lakes_threshold.geojson"),
}
output_folder = os.path.join(manual_folder, "Validation_all_methods_2025")
os.makedirs(output_folder, exist_ok=True)
target_crs = "EPSG:32622"
months = {6: "June", 7: "July", 8: "August", 9: "September"}
show_figures = True

# 2. Geometry and validation functions
def polygon_only(geometry):
    if geometry is None or geometry.is_empty:
        return GeometryCollection()
    if geometry.geom_type in ("Polygon", "MultiPolygon"):
        return geometry
    if geometry.geom_type == "GeometryCollection":
        return unary_union([polygon_only(g) for g in geometry.geoms])
    return GeometryCollection()


def prepare_gdf(gdf):
    if gdf.crs is None:
        raise ValueError("Dataset has no CRS.")
    gdf = gdf.to_crs(target_crs)
    gdf["geometry"] = gdf.geometry.make_valid().apply(polygon_only)
    return gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].copy()


def merge_polygons(gdf):
    return unary_union(gdf.geometry.tolist()) if not gdf.empty else GeometryCollection()


def area_km2(geometry):
    return geometry.area / 1e6


def divide(a, b):
    return a / b if b > 0 else np.nan


def metrics(tp, fp, fn, manual_area, automatic_area):
    return {
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "f1_score": divide(2 * tp, 2 * tp + fp + fn),
        "iou": divide(tp, tp + fp + fn),
        "relative_area_error_pct": 100 * divide(automatic_area - manual_area, manual_area),
    }

# 3. Load manual reference polygons
manual_parts = {month: [] for month in months}
for path in sorted(glob.glob(os.path.join(manual_folder, "manual_lakes_2025_*_wgs84.geojson"))):
    month = int(os.path.basename(path).split("_")[3])
    if month in months:
        manual_parts[month].append(prepare_gdf(gpd.read_file(path)))

manual = {}
for month, parts in manual_parts.items():
    if not parts:
        raise FileNotFoundError(f"Missing manual reference for {months[month]} 2025.")
    gdf = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=target_crs)
    manual[month] = merge_polygons(gdf)

# 4. Load automatic polygons and filter to 2025
methods = {}
for method, path in method_paths.items():
    gdf = gpd.read_file(path)
    if "year" in gdf.columns and "month" in gdf.columns:
        gdf["year"] = pd.to_numeric(gdf["year"])
        gdf["month"] = pd.to_numeric(gdf["month"])
    elif "date" in gdf.columns:
        dates = pd.to_datetime(gdf["date"])
        gdf["year"] = dates.dt.year
        gdf["month"] = dates.dt.month
    else:
        raise ValueError(f"Missing date information for {method}.")
    gdf = prepare_gdf(gdf[(gdf["year"] == 2025) & gdf["month"].isin(months)].copy())
    methods[method] = {
        month: merge_polygons(gdf[gdf["month"] == month]) for month in months
    }

# 5. Monthly spatial comparison
rows = []
spatial = {}
for method, automatic in methods.items():
    for month, name in months.items():
        ref = manual[month]
        pred = automatic[month]  # Empty geometry means zero detected lakes.
        tp_geom = ref.intersection(pred)
        fp_geom = pred.difference(ref)
        fn_geom = ref.difference(pred)
        tp, fp, fn = map(area_km2, (tp_geom, fp_geom, fn_geom))
        manual_area = area_km2(ref)
        automatic_area = area_km2(pred)
        scores = metrics(tp, fp, fn, manual_area, automatic_area)
        rows.append({
            "method": method, "month": month, "month_name": name,
            "manual_area_km2": manual_area,
            "automatic_area_km2": automatic_area,
            "true_positive_km2": tp, "false_positive_km2": fp,
            "false_negative_km2": fn, **scores,
        })
        spatial[method, month] = {
            "TP": tp_geom, "FP": fp_geom, "FN": fn_geom,
            "empty": pred.is_empty, **scores,
        }

monthly = pd.DataFrame(rows)
monthly.to_csv(os.path.join(output_folder, "validation_all_methods_2025.csv"), index=False)
print("\nMONTHLY VALIDATION RESULTS")
print(monthly.round(3).to_string(index=False))

# 6. Season-wide metrics for the report table (pooled areas)
summary_rows = []
for method in methods:
    data = monthly[monthly["method"] == method]
    tp = data["true_positive_km2"].sum()
    fp = data["false_positive_km2"].sum()
    fn = data["false_negative_km2"].sum()
    manual_area = data["manual_area_km2"].sum()
    automatic_area = data["automatic_area_km2"].sum()
    summary_rows.append({"method": method, **metrics(tp, fp, fn, manual_area, automatic_area)})

summary = pd.DataFrame(summary_rows)
summary.to_csv(os.path.join(output_folder, "season_summary_all_methods.csv"), index=False)
print("\nSEASON-WIDE VALIDATION — JUNE TO SEPTEMBER 2025")
print(summary.round(4).to_string(index=False))

# 7. Study area and 0–30 km map coordinates
with rasterio.open(reference_image) as src:
    if src.crs is None:
        raise ValueError("Reference TIFF has no CRS.")
    xmin, ymin, original_xmax, original_ymax = transform_bounds(src.crs, target_crs, *src.bounds)

xmax, ymax = xmin + 30000, ymin + 30000
if abs(original_xmax - xmax) > 100 or abs(original_ymax - ymax) > 100:
    print("Warning: reference image differs from the 30 x 30 km map extent.")

# 8. Compact spatial validation figure (17 x 22 cm)
fig, axes = plt.subplots(4, 3, figsize=(17 / 2.54, 22 / 2.54), sharex=True, sharey=True)
for row, (month, name) in enumerate(months.items()):
    for col, method in enumerate(methods):
        ax = axes[row, col]
        data = spatial[method, month]
        for category in ("TP", "FN", "FP"):
            geometry = polygon_only(data[category])
            if not geometry.is_empty:
                gpd.GeoSeries([geometry], crs=target_crs).plot(ax=ax, color=colors[category], edgecolor="none")

        # Format after plotting to remove GeoPandas' automatic metre labels.
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")
        ax.set_xticks(xmin + np.arange(0, 30001, 5000))
        ax.set_yticks(ymin + np.arange(0, 30001, 5000))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{(x - xmin)/1000:.0f}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, pos: f"{(y - ymin)/1000:.0f}"))
        ax.tick_params(labelsize=7, length=2.5, width=0.6, pad=2,
                       labelbottom=(row == 3), labelleft=(col == 0))
        ax.set_xlabel("")
        ax.set_ylabel(name if col == 0 else "", fontsize=10, fontweight="bold")
        if row == 0:
            ax.set_title(method, fontsize=11, fontweight="bold", pad=5)

        ax.text(0.03, 0.97, f"IoU = {data['iou']:.2f}\nF1 = {data['f1_score']:.2f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
        if data["empty"]:
            ax.text(0.5, 0.04, "No lakes detected", transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=7,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))

legend_elements = [
    Patch(facecolor=colors["TP"], label="True positive"),
    Patch(facecolor=colors["FN"], label="False negative"),
    Patch(facecolor=colors["FP"], label="False positive"),
]
fig.legend(handles=legend_elements, loc="lower center", bbox_to_anchor=(0.5, 0.008),
           ncol=3, fontsize=8, frameon=False, handlelength=1.2,
           handletextpad=0.5, columnspacing=1.3)
fig.supxlabel("Easting (km)", fontsize=10, y=0.055)
fig.supylabel("Northing (km)", fontsize=10, x=0.015)
fig.suptitle("Spatial validation of lake detection methods, 2025", fontsize=12, y=0.985)
fig.subplots_adjust(left=0.16, right=0.98, top=0.925, bottom=0.14, wspace=0.10, hspace=0.12)

for extension in ("png", "pdf"):
    fig.savefig(os.path.join(output_folder, f"spatial_comparison_all_methods.{extension}"),
                dpi=300, facecolor="white")
if show_figures:
    plt.show()
plt.close(fig)
print(f"\nResults saved in: {output_folder}")
