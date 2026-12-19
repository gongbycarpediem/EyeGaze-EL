from pathlib import Path
import argparse
import random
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


def resolve_path(path_text, base_dir):
    path = Path(path_text)
    if path.is_absolute():
        return path

    project_path = base_dir / path
    if project_path.exists():
        return project_path
    return Path.cwd() / path


def infer_epoch_from_checkpoint_name(path):
    match = re.search(r"Iter_(\d+)", path.stem)
    if match:
        return int(match.group(1))
    return 0


def make_lr_token(lr):
    return f"{lr:g}".replace(".", "p").replace("-", "m")


def make_safe_tag(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip()).strip("_")


def load_model_weights(path, device):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    return checkpoint


def read_h5_data(path):
    with h5py.File(path, "r") as h5_file:
        return h5_file["data"][()]


def count_rows(data_dir, users, exps, eye):
    total_rows = 0
    for user in users:
        for exp in exps:
            label_path = data_dir / f"{eye}_pitch_yaw_user_{user}_exp{exp}.h5"
            label_data = read_h5_data(label_path)
            total_rows += label_data.shape[1]
    return total_rows


def load_split(data_dir, users, exps, eye):
    eye_name = EYE_NAME[eye]
    total_rows = count_rows(data_dir, users, exps, eye)

    images = np.empty((total_rows, 1, 64, 96), dtype=np.float32)
    voxels = np.empty((total_rows, 5, 64, 96), dtype=np.float32)
    labels = np.empty((total_rows, 2), dtype=np.float32)
    headposes = np.empty((total_rows, 2), dtype=np.float32)

    index = 0
    for user in users:
        print(f"loading user {user}")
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


def make_loader(images, voxels, labels, headposes, batch_size, shuffle, num_workers, device, drop_last=False):
    dataset = TensorDataset(
        torch.from_numpy(images) / 255.0,
        torch.from_numpy(voxels),
        torch.from_numpy(labels),
        torch.from_numpy(headposes),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=drop_last,
    )


def evaluate(model, loader, device, desc="eval"):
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

    return loss_sum / sample_count, angle_sum / sample_count


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", default="0", help="GPU id, or cpu")
    parser.add_argument("--epoch", default=80, type=int)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument(
        "--lr",
        default=5e-4,
        type=float,
        help="Learning rate. SNN-VGG is sensitive, so the default is lower than 1e-3.",
    )
    parser.add_argument("--seed", default=1337, type=int)
    parser.add_argument(
        "--save_every",
        default=1,
        type=int,
        help="Save one checkpoint every N epochs. The default 1 keeps every epoch.",
    )
    parser.add_argument("--eye", default="R", choices=["R", "L"])
    parser.add_argument("--snn_beta", default=0.5, type=float)
    parser.add_argument("--vgg_pretrained", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to a checkpoint .pt file. Loads model weights before training.",
    )
    parser.add_argument(
        "--start_epoch",
        default=None,
        type=int,
        help="Epoch number of the resumed checkpoint. Defaults to the Iter_XXX number in the file name.",
    )
    parser.add_argument(
        "--run_tag",
        default="",
        help="Optional suffix for log/checkpoint names. Useful for comparing resumed runs.",
    )

    parser.add_argument("--train_start", default=1, type=int)
    parser.add_argument("--train_end", default=34, type=int)
    parser.add_argument("--test_start", default=34, type=int)
    parser.add_argument("--test_end", default=67, type=int)

    parser.add_argument(
        "--data_path",
        default=str(SOURCE_PROJECT_ROOT / "dataset" / "processed_data" / "data_network_training_for_event_method_eva"),
    )
    parser.add_argument("--result_save_path", default=str(PROJECT_ROOT / "models"))
    return parser.parse_args()


def main():
    args = parse_args()
    if args.save_every < 1:
        raise ValueError("--save_every must be greater than or equal to 1.")
    if args.lr <= 0:
        raise ValueError("--lr must be greater than 0.")
    if args.epoch < 1:
        raise ValueError("--epoch must be greater than or equal to 1.")
    if args.start_epoch is not None and args.start_epoch < 0:
        raise ValueError("--start_epoch must be greater than or equal to 0.")

    set_seed(args.seed)

    data_dir = Path(args.data_path)
    result_dir = Path(args.result_save_path)
    result_dir.mkdir(parents=True, exist_ok=True)

    device = make_device(args.cuda)
    print(f"device: {device}")
    print(f"data path: {data_dir}")
    print(f"save path: {result_dir}")
    print(f"model: SNN event branch + VGG image branch")
    print(f"learning rate: {args.lr}")
    print(f"snn_beta: {args.snn_beta}, vgg_pretrained: {args.vgg_pretrained}")
    print(f"checkpoint save_every: {args.save_every}")

    exps = [1, 2, 3, 4, 5, 6]
    train_users = range(args.train_start, args.train_end)
    test_users = range(args.test_start, args.test_end)

    train_images, train_voxels, train_labels, train_headposes = load_split(data_dir, train_users, exps, args.eye)
    test_images, test_voxels, test_labels, test_headposes = load_split(data_dir, test_users, exps, args.eye)

    print(train_images.shape, train_voxels.shape, train_labels.shape, train_headposes.shape)
    print(test_images.shape, test_voxels.shape, test_labels.shape, test_headposes.shape)

    train_loader = make_loader(
        train_images,
        train_voxels,
        train_labels,
        train_headposes,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        device=device,
        drop_last=True,
    )
    test_loader = make_loader(
        test_images,
        test_voxels,
        test_labels,
        test_headposes,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        device=device,
    )

    model = SNNVGG_voxel_grid.SNNVGGNet(
        beta=args.snn_beta,
        vgg_pretrained=args.vgg_pretrained,
    ).to(device)
    resume_path = None
    resume_epoch = 0
    if args.resume:
        resume_path = resolve_path(args.resume, PROJECT_ROOT)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        resume_epoch = args.start_epoch
        if resume_epoch is None:
            resume_epoch = infer_epoch_from_checkpoint_name(resume_path)
        model.load_state_dict(load_model_weights(resume_path, device))
        print(f"resume checkpoint: {resume_path}")
        print(f"resume checkpoint epoch: {resume_epoch}")
        print("resume mode: model weights only; optimizer state starts fresh.")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.MSELoss(reduction="mean")

    print(f"train batches per epoch: {len(train_loader)}")
    print(f"validation batches per epoch: {len(test_loader)}")

    prefix = f"snn_vgg_{args.eye}_eye"
    run_tag = make_safe_tag(args.run_tag)
    if args.resume and not run_tag:
        run_tag = f"resume_from_{resume_epoch:03d}_lr_{make_lr_token(args.lr)}"
    if run_tag:
        prefix = f"{prefix}_{run_tag}"

    first_epoch = resume_epoch + 1
    last_epoch = resume_epoch + args.epoch
    print(f"run epochs this time: {args.epoch}")
    print(f"checkpoint epoch range: {first_epoch}-{last_epoch}")

    log_path = result_dir / f"{prefix}.log"
    config_path = result_dir / f"{prefix}_config.txt"
    config_path.write_text(
        "\n".join(
            [
                f"data_path={data_dir}",
                f"eye={args.eye}",
                f"epoch={args.epoch}",
                f"batch_size={args.batch_size}",
                f"lr={args.lr}",
                f"save_every={args.save_every}",
                f"resume={resume_path if resume_path else ''}",
                f"resume_epoch={resume_epoch}",
                f"run_epochs_this_time={args.epoch}",
                f"checkpoint_epoch_range={first_epoch}-{last_epoch}",
                f"run_tag={run_tag}",
                f"snn_beta={args.snn_beta}",
                f"vgg_pretrained={args.vgg_pretrained}",
                f"train_users={args.train_start}-{args.train_end - 1}",
                f"test_users={args.test_start}-{args.test_end - 1}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with log_path.open("w", encoding="utf-8") as log_file:
        for epoch in range(first_epoch, last_epoch + 1):
            model.train()
            train_loss_sum = 0.0
            train_count = 0

            train_bar = tqdm(
                train_loader,
                total=len(train_loader),
                desc=f"train {epoch}/{last_epoch}",
                leave=False,
                dynamic_ncols=True,
            )
            for images, voxels, labels, headposes in train_bar:
                images = images.to(device)
                voxels = voxels.to(device)
                labels = labels.to(device)
                headposes = headposes.to(device)

                preds = model(images, voxels, headposes)
                loss = criterion(preds, labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                batch_size = labels.shape[0]
                train_loss_sum += loss.item() * batch_size
                train_count += batch_size
                train_bar.set_postfix(
                    loss=f"{loss.item():.5f}",
                    avg=f"{train_loss_sum / train_count:.5f}",
                )

            train_loss = train_loss_sum / train_count
            test_loss, test_angle = evaluate(model, test_loader, device, desc=f"eval {epoch}/{last_epoch}")

            log = (
                f"[{epoch}/{last_epoch}] "
                f"train_loss:{train_loss:.6f} "
                f"test_loss:{test_loss:.6f} "
                f"distance:{test_angle:.4f}"
            )
            print(log)
            log_file.write(log + "\n")
            log_file.flush()

            if epoch % args.save_every == 0 or epoch == args.epoch:
                checkpoint_path = result_dir / f"{prefix}_Iter_{epoch:03d}.pt"
                torch.save(model.state_dict(), checkpoint_path)
                print(f"saved: {checkpoint_path}")


if __name__ == "__main__":
    main()
