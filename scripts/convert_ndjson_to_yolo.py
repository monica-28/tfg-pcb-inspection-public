"""Convert NDJSON annotations into a YOLO dataset structure."""

import argparse
import json
import shutil
from pathlib import Path

import yaml

YOLO_SPLITS = ["train", "val", "test"]


def create_yolo_folders(output_dir):
    """Create the `images` and `labels` folders expected by YOLO."""
    for split in YOLO_SPLITS:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)


def write_yolo_label(label_path, boxes):
    """Write image boxes in YOLO format."""
    with open(label_path, "w", encoding="utf-8") as label_file:
        for box in boxes:
            cls, x_center, y_center, width, height = box
            label_file.write(f"{int(cls)} {x_center} {y_center} {width} {height}\n")


def write_data_yaml(output_dir, class_names):
    """Generate the `data.yaml` file used by YOLO for training."""
    data_yaml = {
        "path": str(output_dir),
        "task": "detect",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": class_names,
    }

    yaml_path = output_dir / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as yaml_file:
        yaml.dump(data_yaml, yaml_file, sort_keys=False, allow_unicode=True)

    return yaml_path


def convert_ndjson_to_yolo(ndjson_path, images_source_dir, output_dir):
    """
    Convert an NDJSON annotation file into a YOLO-compatible structure.

    Args:
        ndjson_path (str | Path): Path to the NDJSON file.
        images_source_dir (str | Path): Folder containing the source images.
        output_dir (str | Path): Folder where the YOLO dataset will be saved.

    Returns:
        dict: Summary with image counts, missing images, and YAML path.
    """
    ndjson_path = Path(ndjson_path)
    images_source_dir = Path(images_source_dir)
    output_dir = Path(output_dir)

    create_yolo_folders(output_dir)

    class_names = None
    image_count = {"train": 0, "val": 0, "test": 0}
    missing_images = []

    with open(ndjson_path, "r", encoding="utf-8") as ndjson_file:
        for line in ndjson_file:
            data = json.loads(line)

            if data.get("type") == "dataset":
                class_names = data.get("class_names", None)
                continue

            if data.get("type") != "image":
                continue

            filename = data["file"]
            split = data["split"]

            if split not in YOLO_SPLITS:
                print(f"Unrecognized split in {filename}: {split}")
                continue

            source_image = images_source_dir / filename
            target_image = output_dir / "images" / split / filename

            if source_image.exists():
                shutil.copy2(source_image, target_image)
            else:
                missing_images.append(filename)
                continue

            label_filename = Path(filename).with_suffix(".txt")
            label_path = output_dir / "labels" / split / label_filename
            boxes = data.get("annotations", {}).get("boxes", [])

            write_yolo_label(label_path, boxes)
            image_count[split] += 1

    if class_names is None:
        raise ValueError("Class names were not found in the NDJSON file.")

    yaml_path = write_data_yaml(output_dir, class_names)

    return {
        "output_dir": output_dir,
        "yaml_path": yaml_path,
        "image_count": image_count,
        "missing_images": missing_images,
    }


def print_conversion_summary(summary):
    """Print the conversion summary to the console."""
    print("Conversion completed.")
    print(f"YOLO dataset saved in: {summary['output_dir']}")
    print(f"YAML file created in: {summary['yaml_path']}")
    print()
    print("Copied images:")
    print(summary["image_count"])

    if summary["missing_images"]:
        print()
        print("Missing images:")
        for image_name in summary["missing_images"]:
            print(image_name)


def build_parser():
    parser = argparse.ArgumentParser(description="Convert an NDJSON dataset to YOLO format.")
    parser.add_argument("--ndjson-path", required=True, help="Path to the exported NDJSON file.")
    parser.add_argument("--images-source-dir", required=True, help="Folder containing the source images.")
    parser.add_argument("--output-dir", required=True, help="Destination folder for the YOLO dataset.")
    return parser


def main():
    args = build_parser().parse_args()
    summary = convert_ndjson_to_yolo(
        ndjson_path=args.ndjson_path,
        images_source_dir=args.images_source_dir,
        output_dir=args.output_dir,
    )
    print_conversion_summary(summary)


if __name__ == "__main__":
    main()
