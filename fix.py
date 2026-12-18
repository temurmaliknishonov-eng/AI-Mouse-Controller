from pathlib import Path
import shutil

foldr = Path("yolo_dataset_v2/labels/train")
backup = Path("labels_backup")

backup.mkdir(exist_ok= True)

c = 0

for file in foldr.glob("*.text"):
    txt = file.read_text(encoding="utf-8")
    fixed = txt.replace(","," ")

    if txt != fixed:
        shutil.copy2(file, backup / file.name)
        file.write_text(fixed, encoding= "utf-8")
        c += 1

print(c)