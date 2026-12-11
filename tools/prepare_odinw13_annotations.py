"""Prepare the per-task and merged ODinW-13 COCO annotations for TADA."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


# Keep the merge order used to assign global image, category, and annotation IDs.
TEST_ANNOTATIONS = (
    "AerialMaritimeDrone/tiled/test/annotations_without_background.json",
    "Aquarium/Aquarium Combined.v2-raw-1024.coco/test/annotations_without_background.json",
    "CottontailRabbits/test/annotations_without_background.json",
    "EgoHands/generic/test/annotations_without_background.json",
    "Packages/augmented-v1/test/annotations_without_background.json",
    "PascalVOC/valid/annotations_without_background.json",
    "pistols/export/test_annotations_without_background.json",
    "pothole/test/annotations_without_background.json",
    "Raccoon/Raccoon.v38-416x416-resize.coco/test/annotations_without_background.json",
    "ShellfishOpenImages/416x416/test/annotations_without_background.json",
    "thermalDogsAndPeople/test/annotations_without_background.json",
    "VehiclesOpenImages/416x416/test/annotations_without_background.json",
    "NorthAmericaMushrooms/North American Mushrooms.v2-416x416augmented.coco/"
    "train/annotations_without_background.json",
)

TRAIN_ANNOTATIONS = (
    "VehiclesOpenImages/416x416/train/annotations_without_background.json",
    "NorthAmericaMushrooms/North American Mushrooms.v1-416x416.coco/"
    "train/annotations_without_background.json",
)

NORMALIZED_SUFFIXES = {
    "VehiclesOpenImages": "_motorbike",
    "NorthAmericaMushrooms": "_laetiporus",
}


def normalize_category_names(categories, dataset):
    for category in categories:
        name = category["name"]
        if name.casefold() in {"motorcycle", "motorbike"}:
            category["name"] = "motorbike"
        elif dataset == "NorthAmericaMushrooms" and name == "CoW":
            category["name"] = "Laetiporus sulphureus"


def fix_zero_annotation_ids(annotations):
    next_id = max((annotation["id"] for annotation in annotations), default=0) + 1
    fixed = []
    for annotation in annotations:
        if annotation["id"] == 0:
            annotation = dict(annotation, id=next_id)
            next_id += 1
        fixed.append(annotation)
    return fixed


def merge_annotations(datasets):
    merged = {
        "info": {"description": "Merged ODINW13 Dataset (Virtual Path)"},
        "licenses": [],
        "categories": [],
        "images": [],
        "annotations": [],
    }
    category_ids_by_name = {}

    for relative_path, data in datasets:
        category_ids = {}
        for category in data["categories"]:
            name = category["name"].lower()
            if name not in category_ids_by_name:
                category_ids_by_name[name] = len(merged["categories"]) + 1
                merged["categories"].append({
                    "id": category_ids_by_name[name],
                    "name": name,
                    "supercategory": category.get("supercategory", "none"),
                })
            category_ids[category["id"]] = category_ids_by_name[name]

        image_ids = {}
        for image in data["images"]:
            image_id = len(merged["images"]) + 1
            image_ids[image["id"]] = image_id
            file_name = (relative_path.parent / image["file_name"]).as_posix()
            merged["images"].append(dict(image, id=image_id, file_name=file_name))

        for annotation in data["annotations"]:
            image_id = annotation["image_id"]
            if image_id not in image_ids:
                continue
            merged["annotations"].append(dict(
                annotation,
                id=len(merged["annotations"]) + 1,
                image_id=image_ids[image_id],
                category_id=category_ids[annotation["category_id"]],
            ))

    return merged


def write_json(path, data, indent=None):
    # Replace the destination only after the complete JSON has been written.
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary_path = Path(directory) / path.name
        with temporary_path.open("w", encoding="utf-8") as output:
            json.dump(data, output, indent=indent)
        temporary_path.replace(path)


def with_annotation_suffix(path, suffix):
    return path.with_name(f"{path.stem}{suffix}{path.suffix}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Normalizes ODinW-13 category names and writes the 13 *_1.json test files "
        "and merged_annotations.json. For VehiclesOpenImages and NorthAmericaMushrooms, "
        "also writes category-normalized annotation copies for the available splits. "
        "The *_1.json files replace zero IDs with unused positive IDs. "
        "The merged file assigns global annotation IDs starting from 1.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("datasets/odinw13"),
        help="ODinW-13 dataset directory (default: %(default)s).",
    )
    args = parser.parse_args()

    test_datasets = []
    outputs = {}
    for name in (*TEST_ANNOTATIONS, *TRAIN_ANNOTATIONS):
        relative_path = Path(name)
        dataset = relative_path.parts[0]
        is_test = name in TEST_ANNOTATIONS
        original_path = args.dataset_root / relative_path
        normalized_suffix = NORMALIZED_SUFFIXES.get(dataset, "")
        normalized_path = with_annotation_suffix(original_path, normalized_suffix)
        source_path = original_path if original_path.is_file() else normalized_path
        if not is_test and not source_path.is_file():
            continue
        with source_path.open(encoding="utf-8") as source:
            data = json.load(source)
        normalize_category_names(data["categories"], dataset)
        if normalized_suffix:
            outputs[normalized_path] = data
        if is_test:
            fixed = dict(data, annotations=fix_zero_annotation_ids(data["annotations"]))
            outputs[with_annotation_suffix(normalized_path, "_1")] = fixed
            test_datasets.append((relative_path, fixed))

    merged = merge_annotations(test_datasets)
    for destination, data in outputs.items():
        write_json(destination, data)
        print(f"Wrote {destination}")

    destination = args.dataset_root / "merged_annotations.json"
    write_json(destination, merged, indent=4)
    print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
