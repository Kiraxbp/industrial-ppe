from pathlib import Path
from collections import Counter, defaultdict
import xml.etree.ElementTree as ET

ROOT = Path("dataset")
IMG = ROOT / "images"
YOLO = ROOT / "labels"
VOC = ROOT / "voc_labels"

image_exts = {".jpg", ".jpeg", ".png", ".webp"}
images = {p.stem: p for p in IMG.iterdir()
          if p.suffix.lower() in image_exts}

class_counts = Counter()
class_mapping = defaultdict(Counter)
missing_labels = []
invalid_labels = []
missing_images = []

# Read YOLO labels
for stem, image_path in images.items():
    label = YOLO / f"{stem}.txt"
    if not label.exists():
        missing_labels.append(stem)
        continue

    for line in label.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            invalid_labels.append((stem, line))
            continue

        try:
            cid = int(parts[0])
            coords = list(map(float, parts[1:]))
            if cid < 0 or not all(0 <= x <= 1 for x in coords):
                invalid_labels.append((stem, line))
                continue
            class_counts[cid] += 1
        except ValueError:
            invalid_labels.append((stem, line))

# Match VOC class names to YOLO class IDs by image
for xml in VOC.glob("*.xml"):
    stem = xml.stem
    txt = YOLO / f"{stem}.txt"

    if not txt.exists():
        continue

    root = ET.parse(xml).getroot()
    names = [obj.findtext("name") for obj in root.findall("object")]

    ids = []
    for line in txt.read_text().splitlines():
        parts = line.split()
        if len(parts) == 5:
            try:
                ids.append(int(parts[0]))
            except ValueError:
                pass

    if len(names) == len(ids):
        for name, cid in zip(names, ids):
            class_mapping[cid][name] += 1

train = (ROOT / "train_files.txt").read_text().splitlines()
val = (ROOT / "val_files.txt").read_text().splitlines()

print("\n========== DATASET REPORT ==========")
print("Images:", len(images))
print("Train entries:", len(train))
print("Validation entries:", len(val))
print("Missing image labels:", len(missing_labels))
print("Invalid YOLO annotations:", len(invalid_labels))

print("\n========== CLASS DISTRIBUTION ==========")
for cid, count in sorted(class_counts.items()):
    print(f"Class {cid}: {count} objects")

print("\n========== CLASS NAME MAPPING ==========")
for cid, names in sorted(class_mapping.items()):
    print(f"Class {cid}: {names.most_common()}")

print("\n========== SPLIT VALIDATION ==========")
for name, entries in [("Train", train), ("Val", val)]:
    missing = [x for x in entries if Path(x).stem not in images]
    print(f"{name} missing images: {len(missing)}")

print("\n========== OVERLAP ==========")
print("Train/Val duplicates:", len(set(train) & set(val)))

print("\nReport complete.")
