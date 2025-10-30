# main.py
import argparse, yaml, os
from torch.utils.data import DataLoader
import torch

from utils.trainer import Trainer
from utils.evaluator import Evaluator
from models.nhpva import R_NHPVA, NHPVA
from datasets.kitti import KITTIDataset
# Stubs exist for other datasets; focus is KITTI per request.
# from datasets.nuscenes import NuScenesDataset
# from datasets.waymo import WaymoDataset

def parse_args():
    p = argparse.ArgumentParser(description="Train or evaluate the NHPVA model")
    p.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    p.add_argument("--mode", type=str, choices=["train","eval"], default="train", help="Mode: train or eval")
    return p.parse_args()

def build_dataset(cfg):
    ds = cfg['dataset'].lower()
    root = cfg['data_root']
    if ds == "kitti":
        return KITTIDataset(root, cfg)
    # elif ds == "nuscenes":
    #     return NuScenesDataset(root, cfg)
    # elif ds == "waymo":
    #     return WaymoDataset(root, cfg)
    else:
        raise ValueError(f"Unknown dataset: {ds}")

def main():
    args = parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    for k in ["lr", "weight_decay"]:
        v = cfg["train"][k]
        if isinstance(v, str):
            try:
                cfg["train"][k] = float(v)
            except ValueError:
                raise ValueError(f"Invalid numeric value for {k}: {v}")

    device = torch.device(cfg['train']['device'] if torch.cuda.is_available() else "cpu")

    # dataset & loaders
    dataset = build_dataset(cfg)
    train_loader = DataLoader(dataset.train_set,
                              batch_size=cfg['train']['batch_size'],
                              shuffle=True,
                              num_workers=cfg['train']['num_workers'],
                              collate_fn=dataset.collate_fn)
    val_loader = DataLoader(dataset.val_set,
                            batch_size=cfg['train']['batch_size'],
                            shuffle=False,
                            num_workers=cfg['train']['num_workers'],
                            collate_fn=dataset.collate_fn)

    # model
    if cfg['model']['name'].lower().startswith("r"):
        model = R_NHPVA(cfg['model'])
    else:
        model = NHPVA(cfg['model'])
    model = model.to(device)

    # run
    if args.mode == "train":
        trainer = Trainer(model, device, cfg)
        trainer.train(train_loader, val_loader)
    else:
        evaluator = Evaluator(model, device, cfg)
        evaluator.evaluate(val_loader)

if __name__ == "__main__":
    main()
