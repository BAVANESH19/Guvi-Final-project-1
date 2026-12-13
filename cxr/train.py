"""Train one model.

    python -m cxr.train --model resnet18
    python -m cxr.train --model vgg19
    python -m cxr.train --model custom_cnn
    python -m cxr.train --model resnet18 --set train.epochs=2 data.train_fraction=0.1   # quick test
    python -m cxr.train --model resnet18 --resume                                         # continue after a Kaggle timeout

Outputs (outputs/<model>/):  best.pt  last.pt  history.json  train_config.yaml
"""
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .data import get_splits, make_loader
from .losses import build_loss
from .metrics import mean_auroc
from .models import build_model, count_params
from .utils import base_parser, ensure_dir, get_device, load_config, save_json, seed_everything


class Tracker:
    """Thin wrapper so MLflow is optional (falls back to history.json only)."""

    def __init__(self, cfg, run_name):
        self.on = cfg["train"].get("tracker") == "mlflow"
        if self.on:
            try:
                import mlflow
                self.mlflow = mlflow
                # SQLite backend (newer MLflow refuses the old ./mlruns file store)
                db = Path(cfg["output_dir"]).resolve() / "mlflow.db"
                mlflow.set_tracking_uri(f"sqlite:///{db}")
                mlflow.set_experiment("nih-cxr14")
                mlflow.start_run(run_name=run_name)
                flat = {"model": run_name, **{f"train.{k}": v for k, v in cfg["train"].items()},
                        **{f"model.{k}": v for k, v in cfg["models"][run_name].items()},
                        "seed": cfg["seed"], "image_size": cfg["data"]["image_size"],
                        "train_fraction": cfg["data"]["train_fraction"]}
                mlflow.log_params(flat)
            except ImportError:
                print("[track] mlflow not installed; logging to history.json only")
                self.on = False

    def log(self, metrics, step):
        if self.on:
            self.mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)

    def artifact(self, path):
        if self.on:
            self.mlflow.log_artifact(str(path))

    def end(self):
        if self.on:
            self.mlflow.end_run()


@torch.no_grad()
def predict(model, loader, device, amp=True):
    """Return (targets, probabilities, loss-ready logits) for a whole loader."""
    model.eval()
    ys, ps = [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = model(x)
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def build_scheduler(opt, cfg, steps_per_epoch):
    t = cfg["train"]
    if t["scheduler"] == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.3, patience=1), "epoch"
    total = t["epochs"] * steps_per_epoch
    warm = t["warmup_epochs"] * steps_per_epoch

    def f(step):
        if step < warm:
            return (step + 1) / max(1, warm)
        prog = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    return torch.optim.lr_scheduler.LambdaLR(opt, f), "step"


def train(cfg, model_name, resume=False):
    seed_everything(cfg["seed"])
    device = get_device()
    out = ensure_dir(Path(cfg["output_dir"], model_name))
    with open(out / "train_config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)

    split = get_splits(cfg)
    mc, t = cfg["models"][model_name], cfg["train"]
    train_loader = make_loader(cfg, split["train"], train=True, batch_size=mc["batch_size"])
    val_loader = make_loader(cfg, split["val"], train=False, batch_size=mc["batch_size"] * 2)
    print(f"[train] {model_name} on {device} | train {len(split['train'])} | val {len(split['val'])} images")

    model = build_model(model_name, cfg).to(device)
    print(f"[train] parameters: {count_params(model) / 1e6:.2f} M")
    criterion = build_loss(cfg, split["train"][cfg["labels"]].values).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=mc["lr"], weight_decay=t["weight_decay"])
    sched, sched_mode = build_scheduler(opt, cfg, len(train_loader))
    use_amp = t["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best, start_epoch, bad_epochs = [], -1.0, 0, 0
    if resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        history, best, start_epoch = ck["history"], ck["best"], ck["epoch"] + 1
        bad_epochs = ck.get("bad_epochs", 0)
        print(f"[train] resumed from epoch {start_epoch}")

    tracker = Tracker(cfg, model_name)
    global_step = start_epoch * len(train_loader)
    for epoch in range(start_epoch, t["epochs"]):
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for b, (x, y, _) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
            loss = criterion(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            scaler.step(opt)
            scaler.update()
            if sched_mode == "step":
                sched.step()
            run_loss += loss.item() * len(x)
            n += len(x)
            global_step += 1
            if b % t["log_every"] == 0:
                print(f"  epoch {epoch} batch {b}/{len(train_loader)} loss {loss.item():.4f}", flush=True)
                tracker.log({"train_batch_loss": loss.item(), "lr": opt.param_groups[0]["lr"]}, global_step)

        # ---- validation
        yv, pv = predict(model, val_loader, device, use_amp)
        with torch.no_grad():
            pt = torch.from_numpy(np.clip(pv, 1e-6, 1 - 1e-6))
            vloss = criterion(torch.log(pt / (1 - pt)).to(device), torch.from_numpy(yv).to(device)).item()
        vauc = mean_auroc(yv, pv)
        if sched_mode == "epoch":
            sched.step(vauc)
        rec = {"epoch": epoch, "train_loss": run_loss / max(n, 1), "val_loss": vloss,
               "val_mean_auroc": vauc, "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0}
        history.append(rec)
        tracker.log({k: v for k, v in rec.items() if k != "epoch"}, epoch)
        print(f"[epoch {epoch}] train_loss {rec['train_loss']:.4f} | val_loss {vloss:.4f} | "
              f"val mean AUROC {vauc:.4f} | {rec['seconds'] / 60:.1f} min")

        state = {"model_name": model_name, "state_dict": model.state_dict(), "labels": cfg["labels"],
                 "epoch": epoch, "val_mean_auroc": vauc}
        if vauc > best:
            best, bad_epochs = vauc, 0
            torch.save(state, out / "best.pt")
            print(f"  -> new best ({best:.4f}) saved")
        else:
            bad_epochs += 1
        torch.save({**state, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "history": history, "best": best, "bad_epochs": bad_epochs}, out / "last.pt")
        save_json(history, out / "history.json")
        if bad_epochs >= t["early_stop_patience"]:
            print(f"[train] early stopping: no improvement for {bad_epochs} epochs")
            break

    tracker.log({"best_val_mean_auroc": best}, len(history))
    tracker.artifact(out / "history.json")
    tracker.end()
    print(f"[train] done. best val mean AUROC = {best:.4f}  ({out / 'best.pt'})")
    return best


if __name__ == "__main__":
    p = base_parser("Train a chest X-ray classifier")
    p.add_argument("--model", required=True, choices=["resnet18", "vgg19", "custom_cnn"])
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    train(load_config(a.config, a.set), a.model, a.resume)
