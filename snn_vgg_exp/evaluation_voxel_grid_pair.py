from pathlib import Path
import argparse
import re
import sys

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_PROJECT_ROOT = Path(r"E:\work\Programming\Eye_gaze")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import SNNVGG_voxel_grid


EYE_NAME = {
    "R": "right_eye",
    "L": "left_eye",
}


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


def read_h5_data(path):
    with h5py.File(path, "r") as h5_file:
        return h5_file["data"][()]


def count_rows(data_dir, user, exps, eye):
    total_rows = 0
    for exp in exps:
        label_path = data_dir / f"{eye}_pitch_yaw_user_{user}_exp{exp}.h5"
        label_data = read_h5_data(label_path)
        total_rows += label_data.shape[1]
    return total_rows


def load_user(data_dir, user, exps, eye):
    eye_name = EYE_NAME[eye]
    total_rows = count_rows(data_dir, user, exps, eye)

    images = np.empty((total_rows, 1, 64, 96), dtype=np.float32)
    voxels = np.empty((total_rows, 5, 64, 96), dtype=np.float32)
    labels = np.empty((total_rows, 2), dtype=np.float32)
    headposes = np.empty((total_rows, 2), dtype=np.float32)

    index = 0
    for exp in exps:
        image_path = data_dir / f"64_96_{eye_name}_normalized_user_{user}_exp{exp}.h5"
        voxel_path = data_dir / f"64_96_voxel_grid_{eye_name}_normalized_user_{user}_exp{exp}.h5"
        label_path = data_dir / f"{eye}_pitch_yaw_user_{user}_exp{exp}.h5"
        headpose_path = data_dir / f"headpose_{eye}_pitch_yaw_user_{user}_exp{exp}.h5"

        image_temp = read_h5_data(image_path).T.reshape(-1, 1, 64, 96).astype(np.float32)
        voxel_temp = read_h5_data(voxel_path).reshape(-1, 5, 64, 96).astype(np.float32)
        label_temp = read_h5_data(label_path).T.astype(np.float32)
        headpose_temp = read_h5_data(headpose_path).T.astype(np.float32)

        rows = image_temp.shape[0]
        images[index:index + rows] = image_temp
        voxels[index:index + rows] = voxel_temp
        labels[index:index + rows] = label_temp
        headposes[index:index + rows] = headpose_temp
        index += rows

    return images, voxels, labels, headposes


def make_loader(images, voxels, labels, headposes, batch_size, num_workers, device):
    dataset = TensorDataset(
        torch.from_numpy(images) / 255.0,
        torch.from_numpy(voxels),
        torch.from_numpy(labels),
        torch.from_numpy(headposes),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )


def evaluate_user(model, loader, device, desc="eval"):
    criterion = torch.nn.MSELoss(reduction="mean")
    model.eval()

    loss_sum = 0.0
    angle_sum = 0.0
    sample_count = 0

    with torch.no_grad():
        eval_bar = tqdm(loader, total=len(loader), desc=desc, leave=False, dynamic_ncols=True)
        for images, voxels, labels, headposes in eval_bar:
            images = images.to(device)
            voxels = voxels.to(device)
            labels = labels.to(device)
            headposes = headposes.to(device)

            preds = model(images, voxels, headposes)
            batch_size = labels.shape[0]

            loss_sum += criterion(preds, labels).item() * batch_size
            angles = angular_error(preds.detach().cpu().numpy(), labels.cpu().numpy())
            angle_sum += float(np.sum(angles))
            sample_count += batch_size
            eval_bar.set_postfix(
                loss=f"{loss_sum / sample_count:.5f}",
                distance=f"{angle_sum / sample_count:.3f}",
            )

    return loss_sum / sample_count, angle_sum / sample_count, sample_count


def load_state_dict(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def find_latest_checkpoint(checkpoint_dir, eye):
    pattern = re.compile(rf"snn_vgg_{eye}_eye_Iter_(\d+)\.pt$")
    candidates = []
    for path in checkpoint_dir.glob(f"snn_vgg_{eye}_eye_Iter_*.pt"):
        match = pattern.match(path.name)
        if match:
            candidates.append((int(match.group(1)), path))

    if not candidates:
        raise FileNotFoundError(f"No SNN-VGG checkpoint found in {checkpoint_dir}. Use --checkpoint to specify one.")
    return max(candidates, key=lambda item: item[0])[1]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", default="0", help="GPU id, or cpu")
    parser.add_argument("--batch_size", default=256, type=int)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--eye", default="R", choices=["R", "L"])
    parser.add_argument("--snn_beta", default=0.5, type=float)
    parser.add_argument("--vgg_pretrained", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--users_start", default=34, type=int)
    parser.add_argument("--users_end", default=67, type=int)

    parser.add_argument(
        "--data_path",
        default=str(SOURCE_PROJECT_ROOT / "dataset" / "processed_data" / "data_network_training_for_event_method_eva"),
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--checkpoint_dir", default=str(PROJECT_ROOT / "models"))
    parser.add_argument("--output_path", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    device = make_device(args.cuda)

    data_dir = Path(args.data_path)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else find_latest_checkpoint(Path(args.checkpoint_dir), args.eye)

    print(f"device: {device}")
    print(f"data path: {data_dir}")
    print(f"checkpoint: {checkpoint_path}")
    print(f"snn_beta: {args.snn_beta}, vgg_pretrained: {args.vgg_pretrained}")

    model = SNNVGG_voxel_grid.SNNVGGNet(
        beta=args.snn_beta,
        vgg_pretrained=args.vgg_pretrained,
    ).to(device)
    model.load_state_dict(load_state_dict(checkpoint_path, device))

    exps = [1, 2, 3, 4, 5, 6]
    output_lines = []
    total_loss = 0.0
    total_angle = 0.0
    total_samples = 0

    for user in range(args.users_start, args.users_end):
        print(f"evaluating user {user}")
        images, voxels, labels, headposes = load_user(data_dir, user, exps, args.eye)
        loader = make_loader(
            images,
            voxels,
            labels,
            headposes,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
        )

        print(f"user {user} batches: {len(loader)}")
        loss, angle, samples = evaluate_user(model, loader, device, desc=f"user {user}")
        log = f"user:{user} samples:{samples} loss:{loss:.6f} distance:{angle:.4f}"
        print(log)
        output_lines.append(log)
        total_loss += loss * samples
        total_angle += angle * samples
        total_samples += samples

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
