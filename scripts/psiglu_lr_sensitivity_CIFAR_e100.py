"""
pSigLU learning-rate sensitivity -- CIFAR-10 / CIFAR-100 compact CNN (100 epochs)

============================================================================
  pSigLU Learning-Rate Sensitivity (revision experiment, Symmetry R1 / Reviewer 2, major comment 5)
============================================================================
  Trains the compact CNN of the main protocol with each activation at several
  peak learning rates, so that every activation is compared at its own best
  learning rate instead of at a single shared value. Everything else (model,
  Adam + cosine schedule, data pipeline, batch size, epochs, seeds) is identical
  to psiglu_main_MNIST_CIFAR10_CIFAR100_e100.py.

  Default grid:
      datasets    : cifar100, cifar10
      activations : psiglu (p = 2), laplu (b = 1), gelu, elu, relu
      lr          : 5e-4, 1e-3, 2e-3            (0.5x, 1x, 2x the shared value)
      seeds       : 5 (seeds 0-4), 100 epochs
  = 2 * 5 * 3 * 5 = 150 runs.

  Optional wider grid (adds 2.5e-4 and 4e-3):   --lrs 2.5e-4 5e-4 1e-3 2e-3 4e-3
  Optional no-BatchNorm variant of the same CNN: --no-bn   (writes to a separate outdir)

  Results are written to ./results_lr_sensitivity/ (or ./results_lr_sensitivity_nobn/):
      checkpoint.jsonl   one line per finished run (resume support)
      raw_results.csv    dataset, activation, lr, batchnorm, seed, final_acc, best_acc, seconds
      summary_<dataset>.csv   mean/std per activation x lr
      best_lr_<dataset>.csv   per activation: best lr, accuracy at best lr, accuracy at the
                              shared lr 1e-3, and the spread (max - min) across the lr grid
      history_long.csv   per-epoch train loss / test accuracy for every run

  USAGE:
      pip install torch torchvision scipy numpy pandas
      python psiglu_lr_sensitivity_CIFAR_e100.py
      python psiglu_lr_sensitivity_CIFAR_e100.py --no-bn        (optional second job)
  Re-running the same command resumes from the checkpoint.
============================================================================
"""

import argparse, os, time, json, csv, functools
from datetime import datetime, timedelta
import numpy as np
import pandas as pd   # imported up front so a missing package fails before training, not after

print = functools.partial(print, flush=True)   # progress lines appear immediately, also when logged to a file

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T

# ---------------------------------------------------------------------------
# 1.  ACTIVATIONS (identical to the main script)
# ---------------------------------------------------------------------------
class LapLU(nn.Module):
    """LapLU(x) = relu(x) - 0.5 * |x| * exp(-|x| / b)."""
    def __init__(self, b: float = 1.0):
        super().__init__()
        self.register_buffer("b", torch.tensor(float(b)))

    def forward(self, x):
        ax = x.abs()
        return torch.relu(x) - 0.5 * ax * torch.exp(-ax / self.b)


class pSigLU(nn.Module):
    """pSigLU(x) = relu(x) - 0.5 * |x| * (1 + |x|) ** (-p),  p > 1."""
    def __init__(self, p: float = 2.0):
        super().__init__()
        if p <= 1.0:
            raise ValueError("pSigLU requires p > 1 (got %r)" % p)
        self.p = float(p)

    def forward(self, x):
        ax = x.abs()
        return torch.relu(x) - 0.5 * ax * (1.0 + ax).pow(-self.p)


def make_activation(name: str):
    name = name.lower()
    if name in ("laplu", "laplub1"):
        return LapLU(b=1.0)
    if name == "laplub05":
        return LapLU(b=0.5)
    if name in ("psiglu", "psiglup2"):
        return pSigLU(p=2.0)
    if name == "psiglup15":
        return pSigLU(p=1.5)
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name in ("swish", "silu"):
        return nn.SiLU()
    if name == "elu":
        return nn.ELU()
    raise ValueError("unknown activation: %s" % name)


ACTIVATIONS = ["psiglu", "laplu", "gelu", "elu", "relu"]
LRS = [5e-4, 1e-3, 2e-3]
SHARED_LR = 1e-3


# ---------------------------------------------------------------------------
# 2.  MODEL (compact CNN of the main protocol; --no-bn removes BatchNorm2d)
# ---------------------------------------------------------------------------
class SmallCNN(nn.Module):
    def __init__(self, act_name, n_classes=10, batchnorm=True):
        super().__init__()
        def act():
            return make_activation(act_name)
        def bn(c):
            return nn.BatchNorm2d(c) if batchnorm else nn.Identity()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),   bn(32),  act(),
            nn.Conv2d(32, 32, 3, padding=1),  bn(32),  act(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),  bn(64),  act(),
            nn.Conv2d(64, 64, 3, padding=1),  bn(64),  act(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), bn(128), act(),
            nn.Conv2d(128, 128, 3, padding=1), bn(128), act(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), act(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# 3.  DATA (identical to the main script)
# ---------------------------------------------------------------------------
def get_loaders(dataset, batch_size=128, data_root="./data"):
    if dataset == "cifar10":
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        cls, n_classes = torchvision.datasets.CIFAR10, 10
    elif dataset == "cifar100":
        mean, std = (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)
        cls, n_classes = torchvision.datasets.CIFAR100, 100
    else:
        raise ValueError(dataset)
    tf_train = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                          T.ToTensor(), T.Normalize(mean, std)])
    tf_test = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    train = cls(data_root, train=True, download=True, transform=tf_train)
    test = cls(data_root, train=False, download=True, transform=tf_test)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False)
    test_loader = DataLoader(test, batch_size=128, shuffle=False, num_workers=0, pin_memory=False)
    return train_loader, test_loader, n_classes


# ---------------------------------------------------------------------------
# 4.  TRAIN / EVAL
# ---------------------------------------------------------------------------
def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item(); total += y.numel()
    return correct / total


def train_one(dataset, act_name, lr, seed, epochs, device, batchnorm, epoch_ckpt_dir=None, data_root="./data"):
    set_seed(seed)
    train_loader, test_loader, n_classes = get_loaders(dataset, data_root=data_root)
    model = SmallCNN(act_name, n_classes=n_classes, batchnorm=batchnorm).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    start_ep, best_acc, ep_ckpt, history = 0, 0.0, None, []
    if epoch_ckpt_dir is not None:
        os.makedirs(epoch_ckpt_dir, exist_ok=True)
        ep_ckpt = os.path.join(epoch_ckpt_dir, "epoch_%s_%s_lr%g_seed%d.pt" % (dataset, act_name, lr, seed))
        if os.path.exists(ep_ckpt):
            try:
                state = torch.load(ep_ckpt, map_location=device, weights_only=True)
                model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"])
                sched.load_state_dict(state["sched"])
                start_ep, best_acc, history = state["epoch"] + 1, state["best_acc"], state.get("history", [])
                print("      (resumed %s/lr%g/seed%d from epoch %d/%d)" % (act_name, lr, seed, start_ep, epochs))
            except Exception as e:
                print("      (could not load epoch checkpoint, starting run over: %s)" % e)
                start_ep, best_acc, history = 0, 0.0, []

    for ep in range(start_ep, epochs):
        model.train()
        loss_sum, n_batches = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            loss_sum += loss.item(); n_batches += 1
        sched.step()
        acc = evaluate(model, test_loader, device)
        best_acc = max(best_acc, acc)
        history.append({"epoch": ep, "train_loss": round(loss_sum / max(n_batches, 1), 5), "test_acc": round(acc, 5)})
        if ep_ckpt is not None:
            tmp = ep_ckpt + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": ep, "best_acc": best_acc, "history": history}, tmp)
            os.replace(tmp, ep_ckpt)
    final_acc = evaluate(model, test_loader, device)
    if ep_ckpt is not None and os.path.exists(ep_ckpt):
        os.remove(ep_ckpt)
    return {"final_acc": final_acc, "best_acc": best_acc, "history": history}


# ---------------------------------------------------------------------------
# 5.  CHECKPOINTING
# ---------------------------------------------------------------------------
def _job_key(dataset, act, lr, seed):
    return "%s|%s|%g|%d" % (dataset, act, lr, seed)


def load_checkpoint(path):
    done, rows = {}, []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                done[_job_key(rec["dataset"], rec["activation"], rec["lr"], rec["seed"])] = rec
                rows.append(rec)
    return done, rows


def append_checkpoint(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())


def _fmt_hms(seconds):
    seconds = int(round(seconds)); h = seconds // 3600; m = (seconds % 3600) // 60; s = seconds % 60
    return ("%dh %dm %ds" % (h, m, s)) if h else (("%dm %ds" % (m, s)) if m else ("%ds" % s))


# ---------------------------------------------------------------------------
# 6.  MAIN
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cifar100", "cifar10"])
    ap.add_argument("--activations", nargs="+", default=ACTIVATIONS)
    ap.add_argument("--lrs", nargs="+", type=float, default=LRS)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--no-bn", action="store_true", help="remove BatchNorm2d from the compact CNN")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    batchnorm = not args.no_bn
    outdir = args.outdir or ("./results_lr_sensitivity" if batchnorm else "./results_lr_sensitivity_nobn")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(outdir, exist_ok=True)
    ckpt_path = os.path.join(outdir, "checkpoint.jsonl")
    if args.fresh and os.path.exists(ckpt_path):
        os.remove(ckpt_path); print("(--fresh) removed existing checkpoint")
    print("device = %s | batchnorm = %s | outdir = %s" % (device, batchnorm, outdir))
    if device == "cpu":
        print("WARNING: no CUDA GPU found; the full grid on CPU would take days. Check the PyTorch install.")

    # job order: dataset -> seed -> lr -> activation, so that every (dataset, seed) block
    # finishes with all activations at all learning rates before the next seed starts;
    # partial results are therefore always balanced across activations.
    jobs = []
    for dataset in args.datasets:
        for seed in range(args.seed_start, args.seed_start + args.seeds):
            for lr in args.lrs:
                for act in args.activations:
                    jobs.append((dataset, act, lr, seed))
    total_jobs = len(jobs)

    done, all_rows = load_checkpoint(ckpt_path)
    n_already = sum(1 for (d, a, l, s) in jobs if _job_key(d, a, l, s) in done)
    print(("Resuming: %d/%d runs already completed." % (n_already, total_jobs)) if n_already
          else ("Starting fresh: %d runs to perform." % total_jobs))

    durations = [rec["seconds"] for rec in all_rows if "seconds" in rec]
    completed = n_already
    for (dataset, act, lr, seed) in jobs:
        key = _job_key(dataset, act, lr, seed)
        if key in done:
            continue
        t0 = time.time()
        r = train_one(dataset, act, lr, seed, args.epochs, device, batchnorm,
                      epoch_ckpt_dir=os.path.join(outdir, "epoch_ckpt"), data_root=args.data_root)
        dt = time.time() - t0
        durations.append(dt)
        rec = {"dataset": dataset, "activation": act, "lr": lr, "batchnorm": int(batchnorm), "seed": seed,
               "final_acc": r["final_acc"], "best_acc": r["best_acc"], "seconds": round(dt, 1),
               "history": r["history"]}
        append_checkpoint(ckpt_path, rec); all_rows.append(rec); done[key] = rec; completed += 1

        now = datetime.now(); avg = sum(durations) / len(durations)
        eta = (total_jobs - completed) * avg
        print("[%s] DONE %s/%s/lr%g/seed%d: final=%.4f best=%.4f (took %s)"
              % (now.strftime("%Y-%m-%d %H:%M:%S"), dataset, act, lr, seed, r["final_acc"], r["best_acc"], _fmt_hms(dt)))
        print("    progress : %d/%d runs (%.1f%%)   time left: ~%s (est. finish %s)"
              % (completed, total_jobs, 100.0 * completed / total_jobs, _fmt_hms(eta),
                 (now + timedelta(seconds=eta)).strftime("%Y-%m-%d %H:%M:%S")))

    # ---- outputs ----
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "history"} for r in all_rows])
    df.to_csv(os.path.join(outdir, "raw_results.csv"), index=False)

    for dataset in args.datasets:
        sub = df[df.dataset == dataset]
        if len(sub) == 0:
            continue
        summ = (sub.groupby(["activation", "lr"])["final_acc"].agg(["mean", "std", "count"]).reset_index())
        summ["mean"] = 100 * summ["mean"]; summ["std"] = 100 * summ["std"]
        summ.to_csv(os.path.join(outdir, "summary_%s.csv" % dataset), index=False)
        print("\n=== %s: mean test accuracy (%%) by activation x lr ===" % dataset)
        print(summ.pivot(index="activation", columns="lr", values="mean").round(2).to_string())

        rows = []
        for act, g in summ.groupby("activation"):
            g = g.sort_values("mean", ascending=False)
            best = g.iloc[0]
            at_shared = g[np.isclose(g["lr"], SHARED_LR)]
            rows.append({"activation": act, "best_lr": best["lr"], "acc_at_best_lr": round(best["mean"], 2),
                         "std_at_best_lr": round(best["std"], 2),
                         "acc_at_shared_lr": round(float(at_shared["mean"].iloc[0]), 2) if len(at_shared) else "",
                         "spread_across_lrs_pp": round(float(g["mean"].max() - g["mean"].min()), 2),
                         "n_seeds": int(best["count"])})
        bl = pd.DataFrame(rows).sort_values("acc_at_best_lr", ascending=False)
        bl.to_csv(os.path.join(outdir, "best_lr_%s.csv" % dataset), index=False)
        print("\n=== %s: best learning rate per activation ===" % dataset)
        print(bl.to_string(index=False))

    with open(os.path.join(outdir, "history_long.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "activation", "lr", "batchnorm", "seed", "epoch", "train_loss", "test_acc"])
        for r in all_rows:
            for h in r.get("history", []):
                w.writerow([r["dataset"], r["activation"], r["lr"], r["batchnorm"], r["seed"],
                            h["epoch"], h["train_loss"], h["test_acc"]])

    print("\nAll done at %s. Results in: %s/" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), outdir))
    print("Files: checkpoint.jsonl, raw_results.csv, summary_<dataset>.csv, best_lr_<dataset>.csv, history_long.csv")


if __name__ == "__main__":
    main()
