"""Create expected component positions from a YOLO-labeled Gerber dataset."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml


def load_yolo_names_from_yaml(data_yaml_path):
    """Load YOLO class names from data.yaml as a class_id -> class_name mapping."""
    with open(data_yaml_path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    names = data["names"]

    if isinstance(names, dict):
        names = {int(key): value for key, value in names.items()}
    elif isinstance(names, list):
        names = {index: name for index, name in enumerate(names)}
    else:
        raise ValueError("Unrecognized names format in data.yaml")

    return names


def find_single_file(folder, extensions):
    """Find the first file in a folder that matches one of the given extensions."""
    files = []
    for extension in extensions:
        files.extend(list(folder.glob(f"*{extension}")))

    if len(files) == 0:
        raise FileNotFoundError(f"No file was found in {folder}")

    if len(files) > 1:
        print(f"[WARN] Multiple files were found in {folder}. Using: {files[0].name}")

    return files[0]


def read_yolo_template_labels(label_path, image_shape, class_names):
    """Read normalized YOLO labels from the Gerber template and return pixel centers."""
    img_h, img_w = image_shape[:2]

    rows = []

    with open(label_path, "r", encoding="utf-8") as file:
        lines = file.readlines()

    for line in lines:
        parts = line.strip().split()

        if len(parts) != 5:
            continue

        class_id = int(parts[0])
        x_c, y_c, _width, _height = map(float, parts[1:])

        x_px = x_c * img_w
        y_px = y_c * img_h

        rows.append(
            {
                "class_id": class_id,
                "class": class_names[class_id],
                "x": x_px,
                "y": y_px,
            }
        )

    return pd.DataFrame(rows)


def assign_position_ids_by_grid(df, n_cols=3):
    """
    Assign row, column, and position_id by ordering labels within each class.

    For each class:
        1. Sort labels by y coordinate.
        2. Split them into rows with n_cols elements.
        3. Sort each row by x coordinate.
        4. Assign:
            row = row index
            col = column index
            position_id = row * n_cols + col
    """
    final_rows = []

    for _class_id, df_cls in df.groupby("class_id"):
        df_cls = df_cls.copy()

        # Approximate top-to-bottom order.
        df_cls = df_cls.sort_values("y").reset_index(drop=True)

        ordered_rows = []

        # Split detections into rows of n_cols items.
        for row_id in range(int(np.ceil(len(df_cls) / n_cols))):
            start = row_id * n_cols
            end = start + n_cols

            df_row = df_cls.iloc[start:end].copy()

            # Sort each row from left to right.
            df_row = df_row.sort_values("x").reset_index(drop=True)

            for col_id, (_, item) in enumerate(df_row.iterrows()):
                position_id = row_id * n_cols + col_id

                ordered_rows.append(
                    {
                        "class_id": int(item["class_id"]),
                        "class": item["class"],
                        "position_id": int(position_id),
                        "row": int(row_id),
                        "col": int(col_id),
                        "x": float(item["x"]),
                        "y": float(item["y"]),
                    }
                )

        final_rows.extend(ordered_rows)

    expected_df = pd.DataFrame(final_rows)

    expected_df = expected_df.sort_values(by=["class_id", "position_id"]).reset_index(drop=True)

    return expected_df


def build_expected_positions_from_gerber_dataset(plantilla_dir, output_csv, n_cols=3):
    """Generate the expected positions CSV from the YOLO Gerber template."""
    plantilla_dir = Path(plantilla_dir)

    data_yaml_path = plantilla_dir / "data.yaml"
    images_dir = plantilla_dir / "images"
    labels_dir = plantilla_dir / "labels"

    class_names = load_yolo_names_from_yaml(data_yaml_path)

    image_path = find_single_file(images_dir, [".png", ".jpg", ".jpeg"])
    label_path = find_single_file(labels_dir, [".txt"])

    img = cv2.imread(str(image_path))

    if img is None:
        raise ValueError(f"Could not read template image: {image_path}")

    raw_df = read_yolo_template_labels(
        label_path=label_path,
        image_shape=img.shape,
        class_names=class_names,
    )

    expected_df = assign_position_ids_by_grid(raw_df, n_cols=n_cols)

    expected_df.to_csv(output_csv, index=False)

    print(f"Expected positions CSV saved to: {output_csv}")
    print(f"Number of expected positions: {len(expected_df)}")
    print(expected_df["class"].value_counts())

    return expected_df


def build_parser():
    """Build the command line interface for expected position generation."""
    parser = argparse.ArgumentParser(
        description="Create expected component positions from a YOLO-labeled Gerber dataset."
    )
    parser.add_argument("--plantilla-dir", required=True, help="Folder with data.yaml, images, and labels.")
    parser.add_argument("--output-csv", required=True, help="Path where the expected positions CSV will be saved.")
    parser.add_argument("--n-cols", type=int, default=3, help="Number of components per panel row.")
    return parser


def main():
    args = build_parser().parse_args()
    expected_df = build_expected_positions_from_gerber_dataset(
        plantilla_dir=args.plantilla_dir,
        output_csv=args.output_csv,
        n_cols=args.n_cols,
    )
    print(expected_df.head())


if __name__ == "__main__":
    main()
