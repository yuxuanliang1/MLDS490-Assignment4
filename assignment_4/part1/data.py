"""Development split and final-only access to the held-out arrays."""

from collections import Counter
import numpy as np

from .io import read_json, sha256, write_json


def load_arrays(data_dir, partition):
    sources = source_files(data_dir, partition)
    if len(sources) == 2:
        x = np.load(sources[0], allow_pickle=False)
        y = np.load(sources[1], allow_pickle=False)
    else:
        # The user designated the instructor's federated object arrays as the official source.
        raw = np.load(sources[0], allow_pickle=True)
        groups = raw if partition == "train" else raw[:1]
        selected_images, selected_labels = [], []
        for group in groups:
            images = np.asarray(group["images"])
            labels = np.asarray(group["labels"]).reshape(-1)
            if len(images) != len(labels):
                raise ValueError(f"Image and label counts differ in {sources[0]}")
            digits = np.isin(labels, np.arange(10))
            selected_images.append(images[digits])
            selected_labels.append(labels[digits])
        x = np.concatenate(selected_images)
        y = np.concatenate(selected_labels)
    if x.ndim < 2 or x.shape[0] == 0 or np.prod(x.shape[1:]) != 784:
        raise ValueError(f"Expected nonempty 28x28 images or flattened equivalent, got {x.shape}")
    if y.shape not in ((len(x),), (len(x), 1)):
        raise ValueError(f"Expected one label per image, got {y.shape}")
    if x.dtype.kind not in "fiu" or not np.all(np.isfinite(x)):
        raise ValueError("Pixels must be finite real numbers")
    if y.dtype.kind not in "fiu" or not np.all(np.isin(y, np.arange(10))):
        raise ValueError("Labels must be integer-valued digit IDs in [0, 9]")
    if float(x.min()) < 0 or float(x.max()) > 255:
        raise ValueError("Expected pixel values in [0, 255]")
    return x, y


def source_files(data_dir, partition):
    federated = data_dir / f"{partition}_data.npy"
    flat = (data_dir / f"{partition}_X.npy", data_dir / f"{partition}_y.npy")
    if flat[0].is_file() and flat[1].is_file():
        return flat
    if federated.is_file():
        return (federated,)
    raise FileNotFoundError(f"Missing {partition} digit arrays or trusted federated source in {data_dir}")


def class_counts(y):
    return np.bincount(y.reshape(-1).astype(np.int64), minlength=10).tolist()


def describe(x, y):
    return {
        "images": {"shape": list(x.shape), "dtype": str(x.dtype), "min": float(x.min()), "max": float(x.max())},
        "labels": {"shape": list(y.shape), "dtype": str(y.dtype), "min": int(y.min()), "max": int(y.max())},
        "class_counts": class_counts(y),
    }


def stratified_split(y, seed):
    """Largest-remainder allocation, with a split total rounded to 20%."""
    y = y.reshape(-1)
    counts = np.array(class_counts(y))
    if np.any(counts < 5):
        raise ValueError("Stratification requires at least five examples of every digit")
    validation_counts = counts // 5
    remainder = round(len(y) / 5) - validation_counts.sum()
    order = sorted(range(10), key=lambda digit: (-(counts[digit] % 5), digit))
    validation_counts[order[:remainder]] += 1
    rng = np.random.default_rng(seed)
    fitting, validation = [], []
    for digit, n_validation in enumerate(validation_counts):
        shuffled = rng.permutation(np.flatnonzero(y == digit))
        validation.extend(shuffled[:n_validation])
        fitting.extend(shuffled[n_validation:])
    return rng.permutation(fitting), rng.permutation(validation)


def load_development(data_dir, output_dir, seed, *, initialize=False):
    x, y_raw = load_arrays(data_dir, "train")
    y = y_raw.reshape(-1).astype(np.int64)
    sources = {path.name: sha256(path) for path in source_files(data_dir, "train")}
    manifest_path = output_dir / "split.json"
    if initialize and not manifest_path.exists():
        fitting, validation = stratified_split(y, seed)
        maximum = float(x[fitting].max())
        manifest = {
            "seed": seed, "source_sha256": sources, "raw": describe(x, y_raw),
            "fitting_indices": fitting.tolist(), "validation_indices": validation.tolist(),
            "fitting_counts": class_counts(y[fitting]), "validation_counts": class_counts(y[validation]),
            "fitting_pixel_range": [float(x[fitting].min()), maximum],
            "pixel_divisor": 1.0 if maximum <= 1 else 255.0,
        }
        write_json(manifest_path, manifest)
    manifest = read_json(manifest_path)
    if manifest["seed"] != seed or manifest["source_sha256"] != sources:
        raise ValueError("Saved split belongs to different data or seed")
    fitting = np.array(manifest["fitting_indices"])
    validation = np.array(manifest["validation_indices"])
    if Counter(np.concatenate((fitting, validation)).tolist()) != Counter(range(len(x))):
        raise ValueError("Saved split must partition all development examples exactly once")
    if len(validation) != round(len(x) / 5) or (
        manifest["fitting_counts"] != class_counts(y[fitting])
        or manifest["validation_counts"] != class_counts(y[validation])
    ):
        raise ValueError("Saved split sizes or class counts are inconsistent")
    if initialize and "invert_pixels" not in manifest:
        fitting_images = x[fitting].reshape(-1, 28, 28)
        border = np.concatenate((fitting_images[:, 0, :], fitting_images[:, -1, :],
                                 fitting_images[:, 1:-1, 0], fitting_images[:, 1:-1, -1]), axis=1)
        edge_brightness = float(border.mean(dtype=np.float64) / manifest["pixel_divisor"])
        manifest["fitting_border_mean_scaled"] = edge_brightness
        manifest["invert_pixels"] = edge_brightness > 0.5
        write_json(manifest_path, manifest)
    return x, y, fitting, validation, manifest


def flatten(x, divisor, invert):
    scaled = np.ascontiguousarray(x.reshape(-1, 784), dtype=np.float32) / divisor
    return 1.0 - scaled if invert else scaled
