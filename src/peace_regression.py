from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import ExifTags, Image

# ================== PATHS ==================
# notebook is inside MLDL, so base is "."
base = Path(".")

folders = {
    "high f landscape": base / "high f landscape",
    "low f potrait": base / "low f potrait",  # spelling matches your folder
}

# quick check
for name, folder in folders.items():
    print(name, "→", folder, "exists?", folder.exists())

# ================== EXIF HELPERS ==================
tag_map = {v: k for k, v in ExifTags.TAGS.items()}


def get_exif_value(img, tag_name):
    """Return EXIF tag as float, or None if missing."""
    exif = img._getexif()
    if not exif:
        return None
    tag_id = tag_map.get(tag_name)
    if tag_id not in exif:
        return None
    value = exif[tag_id]
    if isinstance(value, tuple) and len(value) == 2:  # e.g. (1, 125)
        return value[0] / value[1]
    if isinstance(value, Fraction):
        return float(value)
    try:
        return float(value)
    except Exception:
        return None


# ================== READ DATA ==================
data = []

for label, folder in folders.items():
    if not folder.exists():
        continue

    for file in folder.iterdir():
        if not file.is_file():
            continue
        if file.suffix.lower() not in [".JPG", ".JPEG", ".jpg", ".jpeg"]:
            continue  # adjust if you have other formats

        try:
            with Image.open(file) as img:
                fnumber = get_exif_value(img, "FNumber")  # f-stop
                exptime = get_exif_value(img, "ExposureTime")  # seconds

            if fnumber is None or exptime is None:
                print(f"Missing EXIF for {file.name} ({label})")
                continue

            data.append(
                {
                    "label": label,
                    "file": file.name,
                    "f": fnumber,
                    "t": exptime,
                }
            )
        except Exception as e:
            print(f"Error reading {file}: {e}")

print(f"\nTotal images with EXIF: {len(data)}")

# ================== SPLIT BY GROUP ==================
high_f_f = [d["f"] for d in data if d["label"] == "high f landscape"]
high_f_t = [d["t"] for d in data if d["label"] == "high f landscape"]

low_f_f = [d["f"] for d in data if d["label"] == "low f potrait"]
low_f_t = [d["t"] for d in data if d["label"] == "low f potrait"]

# ================== PLOT ==================
if not data:
    print("No EXIF data found – check file types / EXIF presence.")
else:
    plt.figure(figsize=(8, 6))

    if high_f_f:
        plt.scatter(high_f_f, high_f_t, label="high f landscape")
    if low_f_f:
        plt.scatter(low_f_f, low_f_t, label="low f portrait")

    plt.xlabel("F-number (f-stop)")
    plt.ylabel("Shutter speed (seconds)")
    plt.yscale("log")  # shutter speeds are usually fractions of a second
    plt.ylabel("Shutter speed (seconds, log scale)")

    plt.title("F-stop vs Shutter Speed for Each Photo")
    plt.grid(True, which="both", ls="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()
