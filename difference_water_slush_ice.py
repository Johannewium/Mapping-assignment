import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 14,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
})


# 1. FILE PATHS

csv_path = r"C:\Users\johan\OneDrive\Skrivebord\Mapping\Project\markedarea.csv"

image_path = r"C:\Users\johan\OneDrive\Skrivebord\Mapping\Project\Greenland_Sentinel2_withSWIR\Sentinel2_2020_08_30km.tif"

vertices_path = r"C:\Users\johan\OneDrive\Skrivebord\Mapping\Project\vertices"

# Class names and colours

class_names = [
    "Water",
    "Ice type 1",
    "Ice type 2",
    "Snow"
]

colors = {
    "Water": "orange",
    "Ice type 1": "red",
    "Ice type 2": "green",
    "Snow": "blue"
}


# 2. READ SENTINEL-2 IMAGE

with rasterio.open(image_path) as src:
    img = src.read().astype(float)

nb, nrow, ncol = img.shape


rgb = np.dstack([
    img[2],
    img[1],
    img[0]
])

# Contrast stretch

lo, hi = np.nanpercentile(rgb, (2, 98))

rgb = np.clip(
    (rgb - lo) / (hi - lo),
    0, 1
)


# 3. LOAD TRAINING POLYGONS

polygons = {
    name: np.load(fr"{vertices_path}\{name}.npy")
    for name in class_names
}


# 4. PLOT LOCATIONS OF MARKED AREAS

fig, ax = plt.subplots(figsize=(12, 9))

ax.imshow(
    rgb,
    extent=[0, 30, 30, 0]
)

for name in class_names:

    polygon = polygons[name]

    # Convert pixel coordinates to kilometres
    x_km = polygon[:, 0] / ncol * 30
    y_km = polygon[:, 1] / nrow * 30

    # Plot closed polygon boundaries
    ax.plot(
        np.append(x_km, x_km[0]),
        np.append(y_km, y_km[0]),
        color=colors[name],
        linewidth=2.5,
        label=name
    )

ax.set_title("RGB Image of August 2020 with Marked Areas")

ax.set_xlabel("Distance (km)")
ax.set_ylabel("Distance (km)")

ax.set_xlim(0, 30)
ax.set_ylim(30, 0)

ax.set_xticks(np.arange(0, 31, 5))
ax.set_yticks(np.arange(0, 31, 5))

ax.legend(loc="upper right", framealpha=0.9)

plt.tight_layout()
plt.show()

# --------------------------------------------------
# 5. READ TRAINING DATA
# --------------------------------------------------

train = pd.read_csv(csv_path)

band_cols = [
    col for col in train.columns
    if col not in ["class", "cell"]
]

# Calculate mean reflectance for each class and band

spectral_means = (
    train.groupby("class")[band_cols].mean() / 10000
)

# --------------------------------------------------
# 6. PLOT SPECTRAL SIGNATURES
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

for name in class_names:

    ax.plot(
        band_cols,
        spectral_means.loc[name],
        color=colors[name],
        marker="o",
        markersize=6,
        linewidth=2,
        label=name
    )

ax.set_title("Spectral Signatures of Water, Ice and Snow")

ax.set_xlabel("Sentinel-2 Band")
ax.set_ylabel("Mean Reflectance")

ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()