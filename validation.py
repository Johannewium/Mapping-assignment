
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
project = r"C:\Users\johan\OneDrive\Skrivebord\Mapping\Project"
manual_folder = os.path.join(project, "lakes")
automatic_folder = os.path.join(project, "lake_locations", "lake_locations")
reference_image = os.path.join(project, "Greenland_Sentinel2_withSWIR", "Sentinel2_2025_08_30km.tif")

method_paths = {
    "K-means": "lakes_all_dates_wgs84.geojson",
    "QDA": "lakes_qda.geojson",
    "Threshold": "lakes_threshold.geojson",
}

output_folder = os.path.join(manual_folder, "Validation_all_methods_2025")
os.makedirs(output_folder, exist_ok=True)

target_crs = "EPSG:32622"
months = {6: "June", 7: "July", 8: "August", 9: "September"}

# 2. Validation functions
def area(geometry):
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


def polygon_only(geometry):
    if geometry.geom_type in ("Polygon", "MultiPolygon"):
        return geometry
    if geometry.geom_type == "GeometryCollection":
        return unary_union([polygon_only(g) for g in geometry.geoms])
    return GeometryCollection()


# 3. Load manual reference polygons
manual_parts = {month: [] for month in months}

for path in sorted(glob.glob(os.path.join(manual_folder, "manual_lakes_2025_*_wgs84.geojson"))):
    month = int(os.path.basename(path).split("_")[3])
    manual_parts[month].extend(gpd.read_file(path).to_crs(target_crs).geometry)

manual = {month: unary_union(parts) for month, parts in manual_parts.items()}

# 4. Load automatic polygons
methods = {}

for method, filename in method_paths.items():
    gdf = gpd.read_file(os.path.join(automatic_folder, filename))

    if "year" in gdf.columns and "month" in gdf.columns:
        gdf[["year", "month"]] = gdf[["year", "month"]].apply(pd.to_numeric)
    else:
        dates = pd.to_datetime(gdf["date"])
        gdf["year"], gdf["month"] = dates.dt.year, dates.dt.month

    gdf = gdf[(gdf["year"] == 2025) & gdf["month"].isin(months)].to_crs(target_crs)

    methods[method] = {
        month: unary_union(gdf.loc[gdf["month"] == month, "geometry"])
        for month in months
    }

# 5. Monthly spatial comparison
rows, spatial = [], {}

for method, automatic in methods.items():
    for month, name in months.items():
        ref, pred = manual[month], automatic[month]

        tp_geom = ref.intersection(pred)
        fp_geom = pred.difference(ref)
        fn_geom = ref.difference(pred)

        tp, fp, fn = map(area, (tp_geom, fp_geom, fn_geom))
        manual_area, automatic_area = area(ref), area(pred)
        scores = metrics(tp, fp, fn, manual_area, automatic_area)

        rows.append({
            "method": method,
            "month": month,
            "month_name": name,
            "manual_area_km2": manual_area,
            "automatic_area_km2": automatic_area,
            "true_positive_km2": tp,
            "false_positive_km2": fp,
            "false_negative_km2": fn,
            **scores,
        })

        spatial[method, month] = {
            "TP": tp_geom, "FP": fp_geom, "FN": fn_geom,
            "empty": pred.is_empty, **scores,
        }

monthly = pd.DataFrame(rows)
monthly.to_csv(os.path.join(output_folder, "validation_all_methods_2025.csv"), index=False)

print("\nMONTHLY VALIDATION RESULTS")
print(monthly.round(3).to_string(index=False))

# 6. Season-wide validation
area_columns = [
    "true_positive_km2",
    "false_positive_km2",
    "false_negative_km2",
    "manual_area_km2",
    "automatic_area_km2",
]

summary = pd.DataFrame([
    {
        "method": method,
        **metrics(*monthly.loc[monthly["method"] == method, area_columns].sum())
    }
    for method in methods
])

summary.to_csv(os.path.join(output_folder, "season_summary_all_methods.csv"), index=False)

print("\nSEASON-WIDE VALIDATION — JUNE TO SEPTEMBER 2025")
print(summary.round(4).to_string(index=False))

# 7. Study area
with rasterio.open(reference_image) as src:
    xmin, ymin, _, _ = transform_bounds(src.crs, target_crs, *src.bounds)

xmax, ymax = xmin + 30000, ymin + 30000

# 8. Spatial validation figure
fig, axes = plt.subplots(4, 3, figsize=(17 / 2.54, 22 / 2.54), sharex=True, sharey=True)

for row, (month, name) in enumerate(months.items()):
    for col, method in enumerate(methods):
        ax = axes[row, col]
        data = spatial[method, month]

        for category in colors:
            geometry = polygon_only(data[category])
            if not geometry.is_empty:
                gpd.GeoSeries([geometry], crs=target_crs).plot(
                    ax=ax, color=colors[category], edgecolor="none"
                )

        ax.set(
            xlim=(xmin, xmax),
            ylim=(ymin, ymax),
            aspect="equal",
            xticks=xmin + np.arange(0, 30001, 5000),
            yticks=ymin + np.arange(0, 30001, 5000),
            xlabel="",
        )

        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{(x - xmin)/1000:.0f}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, pos: f"{(y - ymin)/1000:.0f}"))

        ax.tick_params(labelsize=7, length=2.5, width=0.6, pad=2,
                       labelbottom=(row == 3), labelleft=(col == 0))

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

fig.legend(
    handles=[
        Patch(facecolor=color, label=label)
        for color, label in zip(colors.values(), ["True positive", "False negative", "False positive"])
    ],
    loc="lower center", bbox_to_anchor=(0.5, 0.008),
    ncol=3, fontsize=8, frameon=False, handlelength=1.2,
    handletextpad=0.5, columnspacing=1.3,
)

fig.supxlabel("Easting (km)", fontsize=10, y=0.055)
fig.supylabel("Northing (km)", fontsize=10, x=0.015)
fig.suptitle("Spatial validation of lake detection methods, 2025", fontsize=12, y=0.985)
fig.subplots_adjust(left=0.16, right=0.98, top=0.925, bottom=0.14, wspace=0.10, hspace=0.12)

for extension in ("png", "pdf"):
    fig.savefig(os.path.join(output_folder, f"spatial_comparison_all_methods.{extension}"),
                dpi=300, facecolor="white")

plt.show()
plt.close(fig)

print(f"\nResults saved in: {output_folder}")
