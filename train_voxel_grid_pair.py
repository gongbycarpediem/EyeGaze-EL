from pathlib import Path
import argparse
from bisect import bisect_right
from collections import OrderedDict
from contextlib import nullcontext
import csv
from dataclasses import dataclass
import random
import sys

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import DilatedNet_voxel_grid


EYE_NAME = {
    "R": "right_eye",
    "L": "left_eye",
}

IMAGE_SHAPE = (1, 64, 96)
VOXEL_SHAPE = (5, 64, 96)


@dataclass(frozen=True)
class ChunkMeta:
    user: int
    exp: int
    image_path: str
    voxel_path: str
    label_path: str
    headpose_path: str
    start: int
    stop: int

    @property
    def rows(self):
        return self.stop - self.start


def pitchyaw_to_vector(pitchyaws):
    n = pitchyaws.shape[0]
    sin = np.sin(pitchyaws)
    cos = np.cos(pitchyaws)

    vectors = np.empty((n, 3), dtype=np.float32)
    vectors[:, 0] = cos[:, 0] * sin[:, 1]
    vectors[:, 1] = sin[:, 0]
    vectors[:, 2] = cos[:, 0] * cos[:, 1]
    return vectors


def angular_error(a, b):
    a = pitchyaw_to_vector(a) if a.shape[1] == 2 else a
    b = pitchyaw_to_vector(b) if b.shape[1] == 2 else b

    ab = np.sum(a * b, axis=1)
    a_norm = np.linalg.norm(a, axis=1)
    b_norm = np.linalg.norm(b, axis=1)
    a_norm = np.clip(a_norm, a_min=1e-7, a_max=None)
    b_norm = np.clip(b_norm, a_min=1e-7, a_max=None)
    similarity = ab / (a_norm * b_norm)
    similarity = np.clip(similarity, -1.0, 1.0)
    return np.arccos(similarity) * 180.0 / np.pi


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_device(cuda_id):
    if str(cuda_id).lower() == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(f"cuda:{cuda_id}")


def infer_rows_from_label(label_path):
    with h5py.File(label_path, "r") as h5_file:
        shape = h5_file["data"].shape

    if len(shape) == 2 and shape[0] == 2:
        return shape[1]
    if len(shape) == 2 and shape[1] == 2:
        return shape[0]
    raise ValueError(f"Cannot infer row count from label shape {shape}: {label_path}")


def ensure_exists(paths):
    missing = [str(path) for path in paths if not Path(path).exists()]
    if missing:
        raise FileNotFoundError("Missing dataset files:\n" + "\n".join(missing[:20]))


def build_chunks(data_dir, users, exps, eye):
    # Build a light-weight index: each chunk is one user/experiment H5 group.
    # We store only paths and row ranges here, not the large voxel arrays.
    eye_name = EYE_NAME[eye]
    chunks = []
    start = 0

    for user in users:
        for exp in exps:
            image_path = data_dir / f"64_96_{eye_name}_normalized_user_{user}_exp{exp}.h5"
            voxel_path = data_dir / f"64_96_voxel_grid_{eye_name}_normalized_user_{user}_exp{exp}.h5"
            label_path = data_dir / f"{eye}_pitch_yaw_user_{user}_exp{exp}.h5"
            headpose_path = data_dir / f"headpose_{eye}_pitch_yaw_user_{user}_exp{exp}.h5"
            ensure_exists([image_path, voxel_path, label_path, headpose_path])

            rows = infer_rows_from_label(label_path)
            chunks.append(
                ChunkMeta(
                    user=user,
                    exp=exp,
                    image_path=str(image_path),
                    voxel_path=str(voxel_path),
                    label_path=str(label_path),
                    headpose_path=str(headpose_path),
                    start=start,
                    stop=start + rows,
                )
            )
            start += rows

    return chunks


def read_sample_array(dataset, local_index, rows, flat_size, name):
    shape = dataset.shape
    if len(shape) >= 1 and shape[0] == rows:
        array = dataset[local_index]
    elif len(shape) >= 1 and shape[-1] == rows:
        key = (slice(None),) * (len(shape) - 1) + (local_index,)
        array = dataset[key]
    elif len(shape) == 1 and shape[0] == rows * flat_size:
        start = local_index * flat_size
        array = dataset[start:start + flat_size]
    else:
        raise ValueError(f"Unexpected {name} shape {shape}; rows={rows}")

    array = np.asarray(array)
    if array.size != flat_size:
        raise ValueError(f"Unexpected {name} sample size {array.size}; expected {flat_size}")
    return array


def read_full_array(path, rows, target_shape, name):
    with h5py.File(path, "r") as h5_file:
        data = np.asarray(h5_file["data"][()])

    flat_size = int(np.prod(target_shape))
    expected_size = rows * flat_size
    if data.size != expected_size:
        raise ValueError(f"Unexpected {name} size {data.size}; expected {expected_size}: {path}")

    if len(data.shape) >= 1 and data.shape[0] == rows:
        return data.reshape((rows, *target_shape))
    if len(data.shape) >= 1 and data.shape[-1] == rows:
        return np.moveaxis(data, -1, 0).reshape((rows, *target_shape))
    if len(data.shape) == 1:
        return data.reshape((rows, *target_shape))
    raise ValueError(f"Unexpected {name} shape {data.shape}; rows={rows}: {path}")


def normalize_chunk_arrays(image, voxel, label, headpose):
    return {
        "image": image.astype(np.float32, copy=False) / np.float32(255.0),
        "voxel": voxel.astype(np.float32, copy=False),
        "label": label.astype(np.float32, copy=False),
        "headpose": headpose.astype(np.float32, copy=False),
    }


class EyeGazeH5Dataset(Dataset):
    # Memory-friendly H5 dataset. It opens files lazily and reads one sample
    # at a time, so RAM usage depends mainly on the current batch.
    def __init__(self, data_dir, users, exps, eye, h5_cache_size=8, ram_cache_gb=0.0):
        self.chunks = build_chunks(Path(data_dir), users, exps, eye)
        if not self.chunks:
            raise ValueError("No dataset chunks were found.")

        self.ends = [chunk.stop for chunk in self.chunks]
        self.h5_cache_size = h5_cache_size
        self.ram_cache_bytes = max(0, int(float(ram_cache_gb) * (1024 ** 3)))
        self._ram_cache_bytes = 0
        self._cache = OrderedDict()
        self._ram_cache = OrderedDict()

    def __len__(self):
        return self.chunks[-1].stop

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_cache"] = OrderedDict()
        state["_ram_cache"] = OrderedDict()
        state["_ram_cache_bytes"] = 0
        return state

    def close(self):
        for handles in self._cache.values():
            for h5_file in handles["files"]:
                h5_file.close()
        self._cache.clear()
        self._ram_cache.clear()
        self._ram_cache_bytes = 0

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def disk_size_gb(self):
        paths = set()
        for chunk in self.chunks:
            paths.update([chunk.image_path, chunk.voxel_path, chunk.label_path, chunk.headpose_path])
        total = sum(Path(path).stat().st_size for path in paths)
        return total / (1024 ** 3)

    def ram_cache_limit_gb(self):
        return self.ram_cache_bytes / (1024 ** 3)

    def ram_cache_used_gb(self):
        return self._ram_cache_bytes / (1024 ** 3)

    def _open_chunk(self, chunk_index):
        # Keep a small LRU cache of open H5 handles. This avoids repeatedly
        # opening the same file while still keeping file handle count bounded.
        if chunk_index in self._cache:
            self._cache.move_to_end(chunk_index)
            return self._cache[chunk_index]

        chunk = self.chunks[chunk_index]
        image_file = h5py.File(chunk.image_path, "r")
        voxel_file = h5py.File(chunk.voxel_path, "r")
        label_file = h5py.File(chunk.label_path, "r")
        headpose_file = h5py.File(chunk.headpose_path, "r")
        handles = {
            "files": [image_file, voxel_file, label_file, headpose_file],
            "image": image_file["data"],
            "voxel": voxel_file["data"],
            "label": label_file["data"],
            "headpose": headpose_file["data"],
        }
        self._cache[chunk_index] = handles

        while len(self._cache) > self.h5_cache_size:
            _, old_handles = self._cache.popitem(last=False)
            for h5_file in old_handles["files"]:
                h5_file.close()

        return handles

    def _load_chunk_to_ram(self, chunk_index):
        chunk = self.chunks[chunk_index]
        image = read_full_array(chunk.image_path, chunk.rows, IMAGE_SHAPE, "image")
        voxel = read_full_array(chunk.voxel_path, chunk.rows, VOXEL_SHAPE, "voxel")
        label = read_full_array(chunk.label_path, chunk.rows, (2,), "label")
        headpose = read_full_array(chunk.headpose_path, chunk.rows, (2,), "headpose")
        arrays = normalize_chunk_arrays(image, voxel, label, headpose)
        chunk_bytes = sum(array.nbytes for array in arrays.values())
        return arrays, chunk_bytes

    def _get_ram_chunk(self, chunk_index):
        if self.ram_cache_bytes <= 0:
            return None
        if chunk_index in self._ram_cache:
            self._ram_cache.move_to_end(chunk_index)
            return self._ram_cache[chunk_index]["arrays"]

        arrays, chunk_bytes = self._load_chunk_to_ram(chunk_index)
        if chunk_bytes > self.ram_cache_bytes:
            return arrays

        self._ram_cache[chunk_index] = {"arrays": arrays, "bytes": chunk_bytes}
        self._ram_cache_bytes += chunk_bytes
        while self._ram_cache_bytes > self.ram_cache_bytes and self._ram_cache:
            _, old_item = self._ram_cache.popitem(last=False)
            self._ram_cache_bytes -= old_item["bytes"]
        return arrays

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)

        chunk_index = bisect_right(self.ends, index)
        chunk = self.chunks[chunk_index]
        local_index = index - chunk.start

        ram_chunk = self._get_ram_chunk(chunk_index)
        if ram_chunk is not None:
            return (
                ram_chunk["image"][local_index],
                ram_chunk["voxel"][local_index],
                ram_chunk["label"][local_index],
                ram_chunk["headpose"][local_index],
            )

        handles = self._open_chunk(chunk_index)

        image = read_sample_array(
            handles["image"],
            local_index,
            chunk.rows,
            int(np.prod(IMAGE_SHAPE)),
            "image",
        ).reshape(IMAGE_SHAPE)
        voxel = read_sample_array(
            handles["voxel"],
            local_index,
            chunk.rows,
            int(np.prod(VOXEL_SHAPE)),
            "voxel",
        ).reshape(VOXEL_SHAPE)
        label = read_sample_array(handles["label"], local_index, chunk.rows, 2, "label").reshape(2)
        headpose = read_sample_array(handles["headpose"], local_index, chunk.rows, 2, "headpose").reshape(2)

        image = image.astype(np.float32, copy=False) / np.float32(255.0)
        voxel = voxel.astype(np.float32, copy=False)
        label = label.astype(np.float32, copy=False)
        headpose = headpose.astype(np.float32, copy=False)
        return image, voxel, label, headpose


class ChunkBatchSampler(Sampler):
    # Yield batches inside the same H5 chunk where possible. Sequential reads
    # are much cheaper than fully random reads for these large voxel files.
    def __init__(
        self,
        dataset,
        batch_size,
        drop_last=False,
        shuffle_chunks=False,
        shuffle_within_chunk=False,
        seed=1337,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle_chunks = shuffle_chunks
        self.shuffle_within_chunk = shuffle_within_chunk
        self.seed = seed
        self.iteration = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.iteration)
        self.iteration += 1

        chunk_indices = list(range(len(self.dataset.chunks)))
        if self.shuffle_chunks:
            rng.shuffle(chunk_indices)

        for chunk_index in chunk_indices:
            chunk = self.dataset.chunks[chunk_index]
            indices = list(range(chunk.start, chunk.stop))
            if self.shuffle_within_chunk:
                rng.shuffle(indices)

            for start in range(0, len(indices), self.batch_size):
                batch = indices[start:start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                yield batch

    def __len__(self):
        total = 0
        for chunk in self.dataset.chunks:
            if self.drop_last:
                total += chunk.rows // self.batch_size
            else:
                total += (chunk.rows + self.batch_size - 1) // self.batch_size
        return total


def make_loader(
    dataset,
    batch_size,
    num_workers,
    device,
    drop_last=False,
    shuffle_chunks=False,
    shuffle_within_chunk=False,
    seed=1337,
    prefetch_factor=2,
):
    batch_sampler = ChunkBatchSampler(
        dataset,
        batch_size=batch_size,
        drop_last=drop_last,
        shuffle_chunks=shuffle_chunks,
        shuffle_within_chunk=shuffle_within_chunk,
        seed=seed,
    )
    kwargs = {
        "batch_sampler": batch_sampler,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(dataset, **kwargs)


def move_batch_to_device(batch, device):
    images, voxels, labels, headposes = batch
    non_blocking = device.type == "cuda"
    return (
        images.to(device, non_blocking=non_blocking),
        voxels.to(device, non_blocking=non_blocking),
        labels.to(device, non_blocking=non_blocking),
        headposes.to(device, non_blocking=non_blocking),
    )


def evaluate(model, loader, device, desc):
    criterion = torch.nn.MSELoss(reduction="mean")
    model.eval()

    loss_sum = 0.0
    angle_sum = 0.0
    sample_count = 0

    with torch.no_grad():
        for batch in tqdm(loader, total=len(loader), desc=desc, leave=False):
            images, voxels, labels, headposes = move_batch_to_device(batch, device)
            preds = model(images, voxels, headposes)
            batch_size = labels.shape[0]

            loss_sum += criterion(preds, labels).item() * batch_size
            angles = angular_error(preds.detach().cpu().numpy(), labels.cpu().numpy())
            angle_sum += float(np.sum(angles))
            sample_count += batch_size

    return loss_sum / sample_count, angle_sum / sample_count


def format_svg_value(value):
    if value is None or np.isnan(value):
        return "nan"
    return f"{value:.6f}"


def save_training_curves_svg(history, plot_path):
    if not history:
        return

    epochs = [row["epoch"] for row in history]
    train_losses = [float(row["train_loss"]) for row in history]
    val_losses = [float(row["val_loss"]) for row in history]
    distances = [float(row["distance"]) for row in history]

    width = 1000
    height = 720
    margin_left = 88
    margin_right = 32
    margin_top = 72
    plot_gap = 64
    plot_height = 250
    top_plot_y = margin_top
    bottom_plot_y = margin_top + plot_height + plot_gap
    plot_width = width - margin_left - margin_right

    def clean_values(values):
        return [value for value in values if not np.isnan(value)]

    def x_pos(epoch):
        if len(epochs) == 1:
            return margin_left + plot_width / 2
        return margin_left + (epoch - min(epochs)) * plot_width / (max(epochs) - min(epochs))

    def y_scale(values, y_top):
        valid = clean_values(values)
        if not valid:
            return lambda _value: y_top + plot_height / 2
        v_min = min(valid)
        v_max = max(valid)
        if abs(v_max - v_min) < 1e-12:
            v_min -= 1.0
            v_max += 1.0
        pad = (v_max - v_min) * 0.08
        v_min -= pad
        v_max += pad

        def scale(value):
            return y_top + plot_height - (float(value) - v_min) * plot_height / (v_max - v_min)

        return scale

    def polyline(values, y_top, color):
        scale_y = y_scale(values, y_top)
        points = []
        dots = []
        for epoch, value in zip(epochs, values):
            if np.isnan(value):
                continue
            x = x_pos(epoch)
            y = scale_y(value)
            points.append(f"{x:.2f},{y:.2f}")
            dots.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.5" fill="{color}" />')
        if not points:
            return ""
        return (
            f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.2" />\n'
            + "\n".join(dots)
        )

    def add_axes(parts, y_top, title, y_label, values):
        valid = clean_values(values)
        v_min = min(valid) if valid else 0.0
        v_max = max(valid) if valid else 1.0
        parts.extend(
            [
                f'<text x="{margin_left}" y="{y_top - 16}" font-family="Arial" font-size="16" font-weight="700">{title}</text>',
                f'<line x1="{margin_left}" y1="{y_top}" x2="{margin_left}" y2="{y_top + plot_height}" stroke="#111827" stroke-width="1.2" />',
                f'<line x1="{margin_left}" y1="{y_top + plot_height}" x2="{margin_left + plot_width}" y2="{y_top + plot_height}" stroke="#111827" stroke-width="1.2" />',
                f'<text x="22" y="{y_top + plot_height / 2}" transform="rotate(-90 22 {y_top + plot_height / 2})" text-anchor="middle" font-family="Arial" font-size="13">{y_label}</text>',
                f'<text x="{margin_left - 10}" y="{y_top + 5}" text-anchor="end" font-family="Arial" font-size="11" fill="#4b5563">{format_svg_value(v_max)}</text>',
                f'<text x="{margin_left - 10}" y="{y_top + plot_height}" text-anchor="end" font-family="Arial" font-size="11" fill="#4b5563">{format_svg_value(v_min)}</text>',
            ]
        )
        for i in range(1, 5):
            y = y_top + plot_height * i / 5
            parts.append(
                f'<line x1="{margin_left}" y1="{y:.2f}" x2="{margin_left + plot_width}" y2="{y:.2f}" stroke="#e5e7eb" stroke-width="1" />'
            )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff" />',
        '<text x="500" y="34" text-anchor="middle" font-family="Arial" font-size="22" font-weight="700">Voxel Grid Gaze Training</text>',
    ]
    add_axes(parts, top_plot_y, "Loss", "MSE loss", train_losses + val_losses)
    add_axes(parts, bottom_plot_y, "Angular Error", "Degrees", distances)
    parts.append(polyline(train_losses, top_plot_y, "#2563eb"))
    parts.append(polyline(val_losses, top_plot_y, "#16a34a"))
    parts.append(polyline(distances, bottom_plot_y, "#dc2626"))

    legend_y = height - 38
    legend_items = [("train loss", "#2563eb"), ("val loss", "#16a34a"), ("angular error", "#dc2626")]
    legend_x = margin_left
    for name, color in legend_items:
        parts.append(f'<rect x="{legend_x}" y="{legend_y - 12}" width="16" height="4" fill="{color}" />')
        parts.append(f'<text x="{legend_x + 24}" y="{legend_y - 6}" font-family="Arial" font-size="13">{name}</text>')
        legend_x += 150

    parts.append(
        f'<text x="{width / 2}" y="{height - 12}" text-anchor="middle" font-family="Arial" font-size="12" fill="#4b5563">epoch {epochs[0]} to {epochs[-1]}</text>'
    )
    parts.append("</svg>")
    plot_path.write_text("\n".join(parts), encoding="utf-8")


def make_grad_scaler(use_amp):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=use_amp)
        except TypeError:
            return torch.amp.GradScaler(enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def make_autocast(device, use_amp):
    if not use_amp or device.type != "cuda":
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", default="0", help="GPU id, or cpu")
    parser.add_argument("--epoch", default=80, type=int)
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--eval_batch_size", default=128, type=int)
    parser.add_argument("--num_workers", default=2, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--seed", default=1337, type=int)
    parser.add_argument("--save_every", default=10, type=int)
    parser.add_argument("--eval_every", default=1, type=int)
    parser.add_argument("--h5_cache_size", default=8, type=int)
    parser.add_argument("--ram_cache_gb", default=28.0, type=float)
    parser.add_argument("--val_ram_cache_gb", default=4.0, type=float)
    parser.add_argument("--prefetch_factor", default=2, type=int)
    parser.add_argument("--eye", default="R", choices=["R", "L"])
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--shuffle_within_chunk", action="store_true", default=True)
    parser.add_argument("--no_shuffle_within_chunk", dest="shuffle_within_chunk", action="store_false")

    parser.add_argument("--train_start", default=1, type=int)
    parser.add_argument("--train_end", default=34, type=int)
    parser.add_argument("--test_start", default=34, type=int)
    parser.add_argument("--test_end", default=67, type=int)

    parser.add_argument(
        "--data_path",
        default=str(PROJECT_ROOT / "dataset" / "processed_data" / "data_network_training_for_event_method_eva"),
    )
    parser.add_argument(
        "--result_save_path",
        default=str(PROJECT_ROOT / "models"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_path)
    result_dir = Path(args.result_save_path)
    result_dir.mkdir(parents=True, exist_ok=True)

    device = make_device(args.cuda)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    print(f"device: {device}")
    print(f"data path: {data_dir}")
    print(f"save path: {result_dir}")
    print(f"batch_size: {args.batch_size}, eval_batch_size: {args.eval_batch_size}")
    print(f"num_workers: {args.num_workers}, amp: {args.amp}")

    exps = [1, 2, 3, 4, 5, 6]
    train_users = range(args.train_start, args.train_end)
    test_users = range(args.test_start, args.test_end)

    worker_count = max(args.num_workers, 1)
    train_ram_cache_gb = max(args.ram_cache_gb, 0.0) / worker_count
    val_ram_cache_gb = max(args.val_ram_cache_gb, 0.0) / worker_count

    # Only indexes are created here. The heavy H5 arrays are not loaded into RAM.
    train_dataset = EyeGazeH5Dataset(
        data_dir,
        train_users,
        exps,
        args.eye,
        args.h5_cache_size,
        ram_cache_gb=train_ram_cache_gb,
    )
    test_dataset = EyeGazeH5Dataset(
        data_dir,
        test_users,
        exps,
        args.eye,
        args.h5_cache_size,
        ram_cache_gb=val_ram_cache_gb,
    )

    sample_mb = (np.prod(IMAGE_SHAPE) + np.prod(VOXEL_SHAPE) + 4) * 4 / (1024 ** 2)
    print(
        f"train samples: {len(train_dataset):,}, chunks: {len(train_dataset.chunks)}, "
        f"disk: {train_dataset.disk_size_gb():.2f} GB"
    )
    print(
        f"validation samples: {len(test_dataset):,}, chunks: {len(test_dataset.chunks)}, "
        f"disk: {test_dataset.disk_size_gb():.2f} GB"
    )
    print(f"estimated batch tensor memory: {sample_mb * args.batch_size:.1f} MB before model activations")
    print(
        f"RAM chunk cache target: train={args.ram_cache_gb:.1f} GB total "
        f"({train_dataset.ram_cache_limit_gb():.1f} GB per worker), "
        f"validation={args.val_ram_cache_gb:.1f} GB total "
        f"({test_dataset.ram_cache_limit_gb():.1f} GB per worker)"
    )

    train_loader = make_loader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
        drop_last=True,
        shuffle_chunks=True,
        shuffle_within_chunk=args.shuffle_within_chunk,
        seed=args.seed,
        prefetch_factor=args.prefetch_factor,
    )
    test_loader = make_loader(
        test_dataset,
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        device=device,
        drop_last=False,
        shuffle_chunks=False,
        seed=args.seed,
        prefetch_factor=args.prefetch_factor,
    )

    model = DilatedNet_voxel_grid.DilatedNet().to(device)
    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.MSELoss(reduction="mean")
    use_amp = args.amp and device.type == "cuda"
    # AMP reduces GPU memory pressure and is usually faster on recent RTX GPUs.
    scaler = make_grad_scaler(use_amp)

    log_path = result_dir / f"voxel_grid_{args.eye}_eye.log"
    metrics_path = result_dir / f"voxel_grid_{args.eye}_eye_metrics.csv"
    plot_path = result_dir / f"voxel_grid_{args.eye}_eye_training_curves.svg"
    config_path = result_dir / f"voxel_grid_{args.eye}_eye_config.txt"
    config_path.write_text(
        "\n".join(
            [
                f"device={device}",
                f"data_path={data_dir}",
                f"save_path={result_dir}",
                f"eye={args.eye}",
                f"epoch={args.epoch}",
                f"batch_size={args.batch_size}",
                f"eval_batch_size={args.eval_batch_size}",
                f"num_workers={args.num_workers}",
                f"ram_cache_gb={args.ram_cache_gb}",
                f"val_ram_cache_gb={args.val_ram_cache_gb}",
                f"train_users={args.train_start}-{args.train_end - 1}",
                f"validation_users={args.test_start}-{args.test_end - 1}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    history = []
    metric_fields = ["epoch", "train_loss", "val_loss", "distance", "lr"]
    with log_path.open("w", encoding="utf-8") as log_file, metrics_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as metrics_file:
        metrics_writer = csv.DictWriter(metrics_file, fieldnames=metric_fields)
        metrics_writer.writeheader()

        for epoch in range(1, args.epoch + 1):
            model.train()
            train_loss_sum = 0.0
            train_count = 0

            train_bar = tqdm(train_loader, total=len(train_loader), desc=f"train {epoch}/{args.epoch}")
            for batch in train_bar:
                images, voxels, labels, headposes = move_batch_to_device(batch, device)

                optimizer.zero_grad(set_to_none=True)
                with make_autocast(device, use_amp):
                    preds = model(images, voxels, headposes)
                    loss = criterion(preds, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                batch_size = labels.shape[0]
                train_loss_sum += loss.item() * batch_size
                train_count += batch_size
                train_bar.set_postfix(loss=f"{loss.item():.5f}")

            train_loss = train_loss_sum / train_count
            test_loss = float("nan")
            test_angle = float("nan")

            if args.eval_every > 0 and epoch % args.eval_every == 0:
                test_loss, test_angle = evaluate(model, test_loader, device, desc=f"val {epoch}/{args.epoch}")

            log = (
                f"[{epoch}/{args.epoch}] "
                f"train_loss:{train_loss:.6f} "
                f"val_loss:{test_loss:.6f} "
                f"distance:{test_angle:.4f}"
            )
            print(log)
            log_file.write(log + "\n")
            log_file.flush()

            metric_row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": test_loss,
                "distance": test_angle,
                "lr": optimizer.param_groups[0]["lr"],
            }
            history.append(metric_row)
            metrics_writer.writerow(metric_row)
            metrics_file.flush()

            if epoch % args.save_every == 0 or epoch == args.epoch:
                checkpoint_path = result_dir / f"voxel_grid_{args.eye}_eye_Iter_{epoch:03d}.pt"
                torch.save(model.state_dict(), checkpoint_path)
                print(f"saved: {checkpoint_path}")

            save_training_curves_svg(history, plot_path)

    train_dataset.close()
    test_dataset.close()


if __name__ == "__main__":
    main()
