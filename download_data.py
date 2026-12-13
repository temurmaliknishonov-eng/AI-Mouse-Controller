import fiftyone.zoo as foz
import cv2
import os

dataset = foz.load_zoo_dataset(
    "open-images-v7",
    split="validation",
    label_field=["detections"],
    classes=["Human hand", "Human face"],
    max_samples = 500,
    num_workers = -1,
    shuffle = True,
    seed = 42,
    download_if_necessary= False,
    dataset_name="hand_face_dataset",
    drop_existing_dataset= True
)

os.makedirs("dataset/face", exist_ok= True)
os.makedirs("dataset/hand", exist_ok= True)

for sample in dataset:
    image = cv2.imread(sample.filepath)

    if image is None:
        continue

    h, w = image.shape[:2]

    for i, obj in enumerate(sample.ground_truch.detections):

        if obj.label == "Human face":
            folder = "face"

        elif obj.label == "Human hand":
            folder = "hand"

        else:
            continue

        x,y, bw, bh = obj.bounding.box

        x1 = max(0, int(x * w))
        y1 = max(0, int(y * h))
        x2 = min (w, int((x + bw) * w))
        y2 = min(h, int((y + bh) * h))

        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        crop = cv2.resize(crop, (64, 64))

        cv2.imwrite(f"dataset/{folder}/{sample.id}_{i}.jpg", crop)


print("Ready mi nigg ")