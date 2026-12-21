import csv
import random
import shutil
from pathlib import Path

base = Path.home() / "fiftyone/open-images-v7/validation"

images = base/ "data"
labels = base/ "labels/detections.csv"
classes = base/ "metadata/classes.csv"

output = Path(__file__).parent/ "yolo_dataset"

class_names = {}

with open(classes, encoding="utf-8") as file:
    for row in csv.reader(file):
        class_names[row[0]] = row[1]


class_ids = {
    "Human face": 0,
    "Human hand": 1
}

photos = sorted(images.glob("*.jpg"))
annot = {photo.stem: [] for photo in photos}

with open(labels, encoding="utf-8") as file:
    for row in csv.DictReader(file):

        imageid = row["ImageID"]
        name = class_names.get(row["LabelName"])

        if imageid not in annot:
            continue

        if name not in class_ids:
            continue

        x1 = float(row["XMin"])
        y1 = float(row["YMin"])
        x2 = float(row["XMax"])
        y2 = float(row["YMax"])

        x = (x1 + x2) / 2
        y = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1

        if w <= 0 or h <= 0:
            continue

        line = f"{class_ids[name]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"

        annot[imageid].append(line)

photos = [p for p in photos if annot[p.stem]]

if len(photos) < 2:
    raise RuntimeError("Not images has found")

random.Random(42).shuffle(photos)

limit = int(len(photos) * 0.8)

for i, photo in enumerate(photos):
    split = "train" if i < limit else "val"

    imagedir = output / "images" / split
    labeldir = output / "labels" / split

    imagedir.mkdir(parents= True, exist_ok= True)
    labeldir.mkdir(parents= True, exist_ok= True)

    shutil.copy2(photo, imagedir / photo.name)

    labelfile = labeldir / (photo.stem + ".txt")

    labelfile.write_text(
        "\n".join(annot[photo.stem]),
        encoding="utf-8"
    )

print("Ready")
print("Tr imag", limit)
print("Valid image", len(photos) - limit)