# utils/trainer.py
import os
from tqdm import tqdm
import torch
from torch.utils.tensorboard import SummaryWriter
from utils.metrics import Evaluator3D

class Trainer:
    def __init__(self, model, device, cfg):
        self.model = model
        self.device = device
        self.cfg = cfg
        self.optimizer = torch.optim.Adam(model.parameters(),
                                          lr=cfg['train']['lr'],
                                          weight_decay=cfg['train']['weight_decay'])
        self.writer = SummaryWriter(cfg['logging']['tb_logdir'])
        self.evaluator = Evaluator3D(cfg)

    def train(self, train_loader, val_loader):
        epochs = self.cfg['train']['epochs']
        best_map = 0.0
        for epoch in range(epochs):
            self.model.train()
            pbar = tqdm(train_loader, desc=f"Train E{epoch}")
            for batch in pbar:
                # unpack minimal placeholders
                # Expect batch is a list of dicts; pick first for toy forward
                sample = batch[0]
                vox = torch.tensor(sample['voxels']).unsqueeze(0).to(self.device)  # [1,C,D,H,W]
                pfeats = torch.tensor(sample['point_feats']).unsqueeze(0).to(self.device)  # [1,R,4]

                # Toy targets
                target_cls = torch.zeros((pfeats.shape[1],), dtype=torch.long, device=self.device)
                target_reg = torch.zeros((pfeats.shape[1], 7), dtype=torch.float32, device=self.device)

                cls_logits, reg_out = self.model(vox, pfeats)
                # Simple toy losses
                cls_loss = torch.nn.functional.cross_entropy(cls_logits, target_cls)
                reg_loss = torch.nn.functional.smooth_l1_loss(reg_out, target_reg)
                loss = cls_loss + reg_loss

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                pbar.set_postfix(loss=float(loss.item()))

            # validate (toy mAP)
            mAP = self.validate(val_loader)
            self.writer.add_scalar("val/mAP", mAP, epoch)
            if mAP > best_map:
                best_map = mAP
                self.save_ckpt(epoch)
        self.writer.close()

    def validate(self, val_loader):
        self.model.eval()
        detections, gts = [], []
        with torch.no_grad():
            for batch in val_loader:
                detections.append({})  # placeholders
                gts.append({})
        avg_map, _ = self.evaluator.compute_map(detections, gts)
        return avg_map

    def save_ckpt(self, epoch):
        os.makedirs(self.cfg['save_dir'], exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(self.cfg['save_dir'], f"model_epoch_{epoch}.pth"))
