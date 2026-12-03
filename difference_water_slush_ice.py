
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

# 1. File paths and colours
project = r"C:\Users\johan\OneDrive\Skrivebord\Mapping\Project"
csv_path = fr"{project}\markedarea.csv"
image_path = fr"{project}\Greenland_Sentinel2_withSWIR\Sentinel2_2020_08_30km.tif"
vertices_path = fr"{project}\vertices"

colors = {
    "Water": "orange",
    "Ice type 1": "red",
    "Ice type 2": "green",
    "Snow": "blue",
}

# 2. Read Sentinel-2 image and stretch contrast
with rasterio.open(image_path) as src:
    img = src.read().astype(float)

_, nrow, ncol = img.shape
rgb = img[[2, 1, 0]].transpose(1, 2, 0)

lo, hi = np.nanpercentile(rgb, (2, 98))
rgb = np.clip((rgb - lo) / (hi - lo), 0, 1)

# 3. Plot locations of marked areas
fig, ax = plt.subplots(figsize=(12, 9))
ax.imshow(rgb, extent=[0, 30, 30, 0])

for name, color in colors.items():
    polygon = np.load(fr"{vertices_path}\{name}.npy")
    polygon = np.vstack([polygon, polygon[0]])
    x, y = (polygon / [ncol, nrow] * 30).T

    ax.plot(x, y, color=color, linewidth=2.5, label=name)

ax.set(
    title="RGB Image of August 2020 with Marked Areas",
    xlabel="Distance (km)",
    ylabel="Distance (km)",
    xlim=(0, 30),
    ylim=(30, 0),
    xticks=np.arange(0, 31, 5),
    yticks=np.arange(0, 31, 5),
)

ax.legend(loc="upper right", framealpha=0.9)
plt.tight_layout()
plt.show()

# 4. Calculate mean spectral reflectance
train = pd.read_csv(csv_path)
spectral_means = train.drop(columns="cell").groupby("class").mean() / 10000

# 5. Plot spectral signatures
fig, ax = plt.subplots(figsize=(10, 6))

for name, color in colors.items():
    ax.plot(
        spectral_means.columns,
        spectral_means.loc[name],
        color=color,
        marker="o",
        markersize=6,
        linewidth=2,
        label=name,
    )

ax.set(
    title="Spectral Signatures of Water, Ice and Snow",
    xlabel="Sentinel-2 Band",
    ylabel="Mean Reflectance",
)

ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
