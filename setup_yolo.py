from pathlib import Path
import shutil

root = Path("dataset")
output = root / "yolo"

images = {
    p.name: p for p in (root / "images").iterdir()
    if p.is_file()
}

for split in ["train", "val"]:
    image_dir = output / "images" / split
    label_dir = output / "labels" / split

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    filenames = (root / f"{split}_files.txt").read_text().splitlines()

    for filename in filenames:
        filename = filename.strip()
        if not filename:
            continue

        if filename not in images:
            raise FileNotFoundError(f"Image missing: {filename}")

        source_image = images[filename]
        source_label = root / "labels" / (source_image.stem + ".txt")

        if not source_label.exists():
            raise FileNotFoundError(f"Label missing: {source_label}")

        for source, destination in [
            (source_image, image_dir / filename),
            (source_label, label_dir / source_label.name)
        ]:
            if destination.is_symlink():
                destination.unlink()
            elif destination.exists():
                raise FileExistsError(destination)

            destination.symlink_to(source.resolve())

    print(f"{split}: {len(filenames)} images prepared")

print("YOLO directory preparation complete.")
