import os
import random
import shutil
from pathlib import Path
from tqdm import tqdm

# === CONFIGURATION ===
SRC_DIR = Path("data/MRL_raw")
DST_DIR = Path("data/MRL")
VAL_SPLIT = 0.2  # 20% validation
SEED = 42

def collect_images(src_root):
    image_paths = []
    for subdir, _, files in os.walk(src_root):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                image_paths.append(Path(subdir) / f)
    return image_paths

def main():
    random.seed(SEED)
    imgs = collect_images(SRC_DIR)
    print(f"Found {len(imgs)} images.")

    open_imgs = [p for p in imgs if "open" in p.name.lower()]
    closed_imgs = [p for p in imgs if "closed" in p.name.lower()]

    print(f"Open images: {len(open_imgs)}, Closed images: {len(closed_imgs)}")

    # shuffle and split
    random.shuffle(open_imgs)
    random.shuffle(closed_imgs)

    n_open_val = int(len(open_imgs) * VAL_SPLIT)
    n_closed_val = int(len(closed_imgs) * VAL_SPLIT)

    splits = {
        "train": {
            "open": open_imgs[n_open_val:],
            "closed": closed_imgs[n_closed_val:]
        },
        "val": {
            "open": open_imgs[:n_open_val],
            "closed": closed_imgs[:n_closed_val]
        }
    }

    # Create dirs
    for split in ["train", "val"]:
        for label in ["open", "closed"]:
            (DST_DIR / split / label).mkdir(parents=True, exist_ok=True)

    # Copy files
    for split in ["train", "val"]:
        for label in ["open", "closed"]:
            print(f"Copying {split}/{label} ...")
            for p in tqdm(splits[split][label]):
                shutil.copy(p, DST_DIR / split / label / p.name)

    print("✅ Done! Dataset is ready at:", DST_DIR)

if __name__ == "__main__":
    main()
