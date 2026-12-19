from pathlib import Path
import argparse
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
import re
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
    # Build a path/index table for the requested users. No large H5 array is
    # loaded during this step.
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


class EyeGazeH5Dataset(Dataset):
    # Same lazy-loading idea as the training script, but evaluation creates a
    # fresh dataset per user so full user 34-66 evaluation stays memory-light.
    def __init__(self, data_dir, users, exps, eye, h5_cache_size=8):
        self.chunks = build_chunks(Path(data_dir), users, exps, eye)
        if not self.chunks:
            raise ValueError("No dataset chunks were found.")

        self.ends = [chunk.stop for chunk in self.chunks]
        self.h5_cache_size = h5_cache_size
        self._cache = OrderedDict()

    def __len__(self):
        return self.chunks[-1].stop

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_cache"] = OrderedDict()
        return state

    def close(self):
        for handles in self._cache.values():
            for h5_file in handles["files"]:
                h5_file.close()
        self._cache.clear()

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

    def _open_chunk(self, chunk_index):
        # LRU cache for open H5 files. It improves repeated sequential reads
        # without letting the number of open files grow without limit.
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

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)

        chunk_index = bisect_right(self.ends, index)
        chunk = self.chunks[chunk_index]
        local_index = index - chunk.start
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
    # Evaluation does not need random order. Reading each chunk sequentially is
    # friendlier to the disk and keeps GPU input steady.
    def __init__(self, dataset, batch_size):
        self.dataset = dataset
        self.batch_size = batch_size

    def __iter__(self):
        for chunk in self.dataset.chunks:
            for start in range(chunk.start, chunk.stop, self.batch_size):
                yield list(range(start, min(start + self.batch_size, chunk.stop)))

    def __len__(self):
        total = 0
        for chunk in self.dataset.chunks:
            total += (chunk.rows + self.batch_size - 1) // self.batch_size
        return total


def make_loader(dataset, batch_size, num_workers, device, prefetch_factor=2):
    kwargs = {
        "batch_sampler": ChunkBatchSampler(dataset, batch_size),
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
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


def evaluate_user(model, loader, device, desc):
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

    return loss_sum / sample_count, angle_sum / sample_count, sample_count


def load_state_dict(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def find_latest_checkpoint(checkpoint_dir, eye):
    # Prefer an explicitly named final checkpoint if it exists; otherwise use
    # the largest Iter number produced by the training script.
    direct = checkpoint_dir / f"voxel_grid_{eye}_eye.pt"
    if direct.exists():
        return direct

    pattern = re.compile(rf"voxel_grid_{eye}_eye_Iter_(\d+)\.pt$")
    candidates = []
    for path in checkpoint_dir.glob(f"voxel_grid_{eye}_eye_Iter_*.pt"):
        match = pattern.match(path.name)
        if match:
            candidates.append((int(match.group(1)), path))

    if not candidates:
        raise FileNotFoundError(
            f"No checkpoint found in {checkpoint_dir}. Use --checkpoint to specify one."
        )
    return max(candidates, key=lambda item: item[0])[1]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", default="0", help="GPU id, or cpu")
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--num_workers", default=2, type=int)
    parser.add_argument("--h5_cache_size", default=8, type=int)
    parser.add_argument("--prefetch_factor", default=2, type=int)
    parser.add_argument("--eye", default="R", choices=["R", "L"])

    parser.add_argument("--users_start", default=34, type=int)
    parser.add_argument("--users_end", default=67, type=int)

    parser.add_argument(
        "--data_path",
        default=str(PROJECT_ROOT / "dataset" / "processed_data" / "data_network_training_for_event_method_eva"),
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="If empty, use the latest checkpoint in the default checkpoint directory.",
    )
    parser.add_argument(
        "--checkpoint_dir",
        default=str(PROJECT_ROOT / "models"),
    )
    parser.add_argument(
        "--output_path",
        default=None,
        help="Optional path to save per-user evaluation results.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = make_device(args.cuda)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    data_dir = Path(args.data_path)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else find_latest_checkpoint(Path(args.checkpoint_dir), args.eye)

    print(f"device: {device}")
    print(f"data path: {data_dir}")
    print(f"checkpoint: {checkpoint_path}")
    print(f"batch_size: {args.batch_size}, num_workers: {args.num_workers}")

    model = DilatedNet_voxel_grid.DilatedNet().to(device)
    model.load_state_dict(load_state_dict(checkpoint_path, device))

    exps = [1, 2, 3, 4, 5, 6]
    output_lines = []
    total_loss = 0.0
    total_angle = 0.0
    total_samples = 0

    for user in range(args.users_start, args.users_end):
        dataset = EyeGazeH5Dataset(data_dir, range(user, user + 1), exps, args.eye, args.h5_cache_size)
        loader = make_loader(
            dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            prefetch_factor=args.prefetch_factor,
        )
        print(
            f"user {user}: samples={len(dataset):,}, chunks={len(dataset.chunks)}, "
            f"disk={dataset.disk_size_gb():.2f} GB"
        )

        loss, angle, samples = evaluate_user(model, loader, device, desc=f"user {user}")
        log = f"user:{user} samples:{samples} loss:{loss:.6f} distance:{angle:.4f}"
        print(log)
        output_lines.append(log)

        total_loss += loss * samples
        total_angle += angle * samples
        total_samples += samples
        dataset.close()

    summary = (
        f"all_users:{args.users_start}-{args.users_end - 1} "
        f"samples:{total_samples} "
        f"loss:{total_loss / total_samples:.6f} "
        f"distance:{total_angle / total_samples:.4f}"
    )
    print(summary)
    output_lines.append(summary)

    if args.output_path:
        output_path = Path(args.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(output_lines) + "\n", encoding="utf-8")
        print(f"saved: {output_path}")


if __name__ == "__main__":
    main()
