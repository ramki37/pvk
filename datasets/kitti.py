import os
import numpy as np
import torch
from torch.utils.data import Dataset
from utils.augmentations import apply_weather_augmentations


class KITTIDataset:
    def __init__(self, root, cfg):
        self.root = root
        self.cfg = cfg

        self.train_list = self._read_split("training")
        self.val_list = self._read_split("validation")  # optional split
        self.train_set = KITTIDatasetInternal(self.train_list, root, cfg, augment=True)
        self.val_set = KITTIDatasetInternal(self.val_list, root, cfg, augment=False)

    def _read_split(self, split):
        if split == "training":
            velodyne_dir = os.path.join(self.root, "training", "velodyne")
        else:
            velodyne_dir = os.path.join(self.root, "testing", "velodyne")

        if not os.path.exists(velodyne_dir):
            print(f"[WARN] {velodyne_dir} not found, using synthetic fallback.")
            N = 16 if split == "training" else 4
            return list(range(N))

        ids = sorted([f.replace(".bin", "") for f in os.listdir(velodyne_dir) if f.endswith(".bin")])
        return ids

    @staticmethod
    def collate_fn(batch):
        return batch


class KITTIDatasetInternal(Dataset):
    def __init__(self, sample_list, root, cfg, augment=False):
        super().__init__()
        self.samples = sample_list
        self.root = root
        self.cfg = cfg
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_id = self.samples[idx]

        velo_path = os.path.join(self.root, "training", "velodyne", f"{sample_id}.bin")
        label_path = os.path.join(self.root, "training", "label_2", f"{sample_id}.txt")

        if os.path.exists(velo_path):
            pts = np.fromfile(velo_path, dtype=np.float32).reshape(-1, 4)
        else:
            pts = np.random.rand(12000, 4).astype(np.float32)

        # Load labels (optional)
        bboxes = []
        if os.path.exists(label_path):
            with open(label_path, "r") as f:
                for line in f.readlines():
                    parts = line.strip().split(" ")
                    if len(parts) >= 15:
                        # KITTI labels: type, truncated, occluded, alpha, bbox(4), dimensions(3), location(3), rotation_y
                        h, w, l = map(float, parts[8:11])
                        x, y, z = map(float, parts[11:14])
                        yaw = float(parts[14])
                        bboxes.append([x, y, z, l, w, h, yaw])
        if not bboxes:
            bboxes = np.array([[0, 0, 0, 1, 1, 1, 0]], dtype=np.float32)
        else:
            bboxes = np.array(bboxes, dtype=np.float32)

        if self.augment and self.cfg.get("augmentation", {}).get("enable_weather_sim", False):
            pts = apply_weather_augmentations(pts, self.cfg["augmentation"])

        # Create voxel + region features (placeholder)
        voxel_tensor = np.zeros((4, 8, 8, 8), dtype=np.float32)
        point_features = np.random.rand(8, 4).astype(np.float32)

        sample = {
            "points": pts,
            "voxels": voxel_tensor,
            "point_feats": point_features,
            "bboxes": bboxes,
            "id": sample_id,
        }
        return sample
