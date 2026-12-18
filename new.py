import csv
import random
import shutil
from pathlib import Path
from urllib.request import urlopen

pr = Path(__file__).parent
base = Path.home()/ "fiftyone/open-images-v7/train"

label = base / "labels/detections.csv"
classes = base / "metadata/classes.csv"

out = pr / "yolo_dataset_v2"

imgdir = out / "images/train"
lbldir = out / "labels/train"

imgdir.mkdir(parents= True, exist_ok= True)
lbldir.mkdir(parents= True, exist_ok= True)

def download(url, path):
    if path.exists():
        return

    path.parent.mkdir(parents= True, exist_ok= True)
    temp = path.with_suffix(path.suffix + ".part")

    with urlopen(url, timeout=60) as res:
        with open(temp, "wb") as file:
            shutil.copyfileobj(res,file)

    temp.replace(path)

download(
    "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
    label
)

download(
    "https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv",
    classes
)

classids = {
    "/m/0dzct":0,
    "/m/0k65p":1
}

handids = set()
faceids = set()

with open(label, encoding="utf-8") as file:
    for row in csv.DictReader(file):
        label2 = row["LabelName"]
        imageid = row["ImageID"] 

        if row.get("IsGroupOf") == "1":
            continue

        if row.get("IsDepiction") == "1":
            continue

        if classids.get(label2) == 1:
            handids.add(imageid)

        elif classids.get(label2) == 0:
            faceids.add(imageid)

faceonly = faceids - handids
random.seed(42)

hands = random.sample (
    sorted(handids),
    min(3000, len(handids))
)

faces = random.sample(
    sorted(faceonly),
    min(1000, len(faceonly))
)

select = set(hands + faces)

annot = {}

for imageid in select:
    annot[imageid] = []

print("preparing")

with open(label, encoding="utf-8") as file:
    for row in csv.DictReader(file):

        imageid = row["ImageID"]
        label2 = row["LabelName"]

        if imageid not in select:
            continue

        if label2 not in classids:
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

        if w <= 0 or h <=0:
            continue

        classid = classids[label2]

        line = f"{classid} {x:.6f} {w:.6f}, {h:.6f}"
        annot[imageid].append(line)

count = 0

for imageid in sorted(select):

    if not annot[imageid]:
        continue

    url = (
        "https://open-images-dataset.s3.amazonaws.com/"
        f"train/{imageid}.jpg"
    )

    try: 
        download(url, imgdir/ f"{imageid}.jpg")

    except OSError as error:
        print("Fail")
        continue

    labelfile = lbldir / f"{imageid}.txt"

    labelfile.write_text(
        "\n".join(annot[imageid]),
        encoding="utf-8"
    )

    count += 1

    if count % 50 == 0:
        print(f"Download")

print("ready")
