import csv
import shutil
from pathlib import Path

base = Path.home() / "fiftyone/open-images-v7/train"
csvfile = base / "labels/detections.csv"

images = Path("yolo_dataset_v2/images/train")
labels = Path("yolo_dataset_v2/labels/train")

classids = {
    "/m/0dzct": 0,
    "/m/0k65p": 1
}


annot = {}

for photo in images.glob("*.jpg"):
    annot[photo.stem] = []

print("...")

with open(csvfile, encoding="utf-8") as file:
    for row in csv.DictReader(file):

        imgid = row["ImageID"]
        label = row["LabelName"]

        if imgid not in annot:
            continue

        if label not in classids:
            continue

        if row.get("IsGroupOf") == "1":
            continue

        if row.get("IsDepiction") == "1":
            continue

        x1 = float(row["XMin"])
        x2 = float(row["XMax"])
        y1 = float(row["YMin"])
        y2 = float(row["YMax"])

        x = (x1 + x2) / 2
        y = (y1 + y2) / 2

        w = x2 - x1
        h = y2 - y1

        if w <= 0 or h <= 0:
            continue
        classid = classids[label]

        line = f"{classid} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"

        annot[imgid].append(line)

miss = [i for i in annot if not annot[i]]

if not annot or miss:
    raise RuntimeError(f"{len(miss)}")

backup = Path("labels_backup_original")
shutil.copytree(labels, backup, dirs_exist_ok= True)

for imgid,lines in annot.items():
    path = labels / f"{imgid}.txt"
    path.write_text("\n".join(lines), encoding="utf-8")

print(len(annot))