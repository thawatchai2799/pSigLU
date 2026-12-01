"""
pSigLU revision experiment 3: Eikonal learning-rate sensitivity + pre-activation analysis

============================================================================
  Part A  Learning-rate sensitivity on the Eikonal PINN (unit circle)
          activations : psiglu (p = 2), laplu (b = 1), laplub0p5 (b = 1/2, the "mirror"), gelu
          learning rate: 5e-4, 1e-3 (the value used in the paper), 2e-3
          seeds       : 10, 5000 steps, everything else exactly as in pSigLU_Eikonal_PINN.py
          = 4 x 3 x 10 = 120 runs  (about 50 s each on the RTX 4050 Laptop GPU -> ~1 h 40 min)
  Part B  Pre-activation distributions of the four activations of the two-by-two design
          (psiglu, psiglus2, laplu, laplub0p5), one seed each at the paper's learning rate:
          after training, the inputs of every activation layer are recorded on the evaluation
          grid and on 65,536 random domain points, and summarised as histograms and quantiles.
          Also computed: the mean absolute difference of f' and f'' between the members of each
          matched pair, weighted by the observed pre-activation distribution.
          = 4 runs (about 4 min). Part B runs first.

  This script IMPORTS the model, the shapes and the training loop of pSigLU_Eikonal_PINN.py,
  so it must sit in the same folder as that file (scripts/).

  USAGE (one command, resumable):
      python psiglu_eikonal_lr_and_preact.py
  Results: ./results_eikonal_lr_preact/
      checkpoint.jsonl            one line per finished Part A run
      raw_results.csv             shape, activation, lr, seed, sdf_mae, eikonal_res, surface_err, seconds
      summary_lr.csv              mean/std per activation x lr, best lr per activation
      pairs_lr.csv                pSigLU vs LapLU / LapLU_1/2 / GELU at each lr: ratio of means and Wilcoxon p
      preact_summary.csv          per activation and layer: mean, std, quantiles, share of |x| < 0.5, 1, 2
      preact_hist.csv             histogram counts per activation and layer (bins of 0.1 on [-6, 6])
      preact_pair_differences.csv distribution-weighted mean |f'_a - f'_b| and |f''_a - f''_b| for the four pairs
============================================================================
"""
import argparse, os, sys, time, json, csv, functools
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn as nn

print = functools.partial(print, flush=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import pSigLU_Eikonal_PINN as E
except ImportError:
    raise SystemExit("pSigLU_Eikonal_PINN.py must be in the same folder as this script (the scripts/ folder of the repository)")

PART_A_ACTS = ["psiglu", "laplu", "laplub0p5", "gelu"]
PART_A_LRS = [5e-4, 1e-3, 2e-3]
PART_B_ACTS = ["psiglu", "psiglus2", "laplu", "laplub0p5"]
LAB = {"psiglu": "pSigLU_2", "psiglus2": "pSigLU_2,2", "laplu": "LapLU_1", "laplub0p5": "LapLU_1/2", "gelu": "GELU"}


# ---------------------------------------------------------------------------
# closed forms for Part B (numpy): f, f', f'' of the four activations
# ---------------------------------------------------------------------------
def deriv_fns(name):
    if name == "psiglu":
        p, s = 2.0, 1.0
    elif name == "psiglus2":
        p, s = 2.0, 2.0
    elif name == "laplu":
        b = 1.0
    elif name == "laplub0p5":
        b = 0.5
    else:
        raise ValueError(name)
    if name.startswith("psiglu"):
        # f = relu(x) - 0.5 |x| (1 + |x|/s)^-p ; derivatives from the manuscript, dilated by s
        def f1(x):
            t = np.abs(x) / s; u = (1.0 + t) ** (-p - 1)
            right = 1.0 - 0.5 * u * (1.0 + t - p * t)            # f'(x) for x > 0, unscaled variable t
            # f'(x) = F'(x/s) where F is the unscaled activation (dilation keeps slopes)
            return np.where(x >= 0, right, 1.0 - right)          # odd part: f'(-x) = 1 - f'(x)
        def f2(x):
            t = np.abs(x) / s
            return (p / 2.0) * (1.0 + t) ** (-p - 2) * (2.0 - (p - 1.0) * t) / s   # even; divided by s
    else:
        def f1(x):
            t = np.abs(x) / b
            right = 1.0 - 0.5 * np.exp(-t) * (1.0 - t)
            return np.where(x >= 0, right, 1.0 - right)
        def f2(x):
            t = np.abs(x) / b
            return (1.0 / (2.0 * b)) * np.exp(-t) * (2.0 - t)
    return f1, f2


def _selfcheck_derivs():
    """numerical check of the closed forms above against the torch activations (run once at start)."""
    xs = np.linspace(-5, 5, 2000)   # even count: avoids x = 0 exactly, where autograd of relu and |x| returns subgradient 0
    for name in PART_B_ACTS:
        act = E.make_activation(name)
        x = torch.tensor(xs, dtype=torch.float64, requires_grad=True)
        y = act(x)
        g1 = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
        g2 = torch.autograd.grad(g1.sum(), x)[0]
        f1, f2 = deriv_fns(name)
        e1 = np.abs(g1.detach().numpy() - f1(xs)).max(); e2 = np.abs(g2.detach().numpy() - f2(xs)).max()
        assert e1 < 1e-9 and e2 < 1e-8, (name, e1, e2)


# ---------------------------------------------------------------------------
# Part B: train one model, record pre-activations
# ---------------------------------------------------------------------------
def train_model(shape, act_name, seed, steps, lr, device, n_dom=2048, n_surf=512, lam_eik=1.0, lam_nrm=1.0):
    """Same loop as pSigLU_Eikonal_PINN.run_one, but returns the trained model."""
    torch.manual_seed(seed)
    gen = torch.Generator(device=device); gen.manual_seed(seed)
    model = E.MLP(act_name).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    surf_pool = E.sample_surface(shape, max(8192, n_surf), device, gen).detach()
    norm_pool = E.surface_normal(shape, surf_pool)
    for _ in range(steps):
        x_dom = (torch.rand(n_dom, 2, device=device, generator=gen) * 4.0) - 2.0
        idx = torch.randint(0, surf_pool.shape[0], (n_surf,), device=device, generator=gen)
        x_srf = surf_pool[idx]; n_srf = norm_pool[idx]
        _, g = E.grad_u(model, x_dom)
        eik = ((g.norm(dim=-1) - 1.0) ** 2).mean()
        u_srf, g_srf = E.grad_u(model, x_srf)
        surf = (u_srf ** 2).mean()
        nrm = ((g_srf - n_srf) ** 2).sum(dim=-1).mean()
        loss = surf + lam_eik * eik + lam_nrm * nrm
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    return model


@torch.no_grad()
def collect_preacts(model, x):
    """Inputs of every activation layer (= outputs of every hidden Linear) for a batch x. Returns list of 1-D arrays."""
    outs = []
    hooks = []
    linears = [m for m in model.net if isinstance(m, nn.Linear)][:-1]   # hidden layers only
    for lin in linears:
        hooks.append(lin.register_forward_hook(lambda m, i, o: outs.append(o.detach().reshape(-1).cpu().numpy())))
    model.eval(); model(x)
    for h in hooks: h.remove()
    return outs


def part_b(outdir, device, steps, lr):
    print("=" * 78); print("PART B  pre-activation distributions (4 runs, one seed each)")
    _selfcheck_derivs()
    lin = torch.linspace(-2.0, 2.0, 200, device=device)
    gx, gy = torch.meshgrid(lin, lin, indexing="ij")
    grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    gen = torch.Generator(device=device); gen.manual_seed(777)
    x_rand = (torch.rand(65536, 2, device=device, generator=gen) * 4.0) - 2.0
    bins = np.arange(-6.0, 6.0 + 1e-9, 0.1)
    summ, hist, samples = [], [], {}
    t0 = time.time()
    for k, act in enumerate(PART_B_ACTS):
        t1 = time.time()
        model = train_model("circle", act, 0, steps, lr, device)
        for src, x in [("grid", grid), ("random", x_rand)]:
            layers = collect_preacts(model, x)
            for li, v in enumerate(layers):
                q = np.quantile(v, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
                summ.append(dict(activation=act, source=src, layer=li + 1, n=len(v), mean=v.mean(), std=v.std(),
                                 q01=q[0], q05=q[1], q25=q[2], q50=q[3], q75=q[4], q95=q[5], q99=q[6],
                                 share_abs_lt_0p5=(np.abs(v) < 0.5).mean(), share_abs_lt_1=(np.abs(v) < 1.0).mean(),
                                 share_abs_lt_2=(np.abs(v) < 2.0).mean(), share_negative=(v < 0).mean()))
                c, _ = np.histogram(np.clip(v, -6.0, 6.0 - 1e-9), bins=bins)
                for b0, cc in zip(bins[:-1], c):
                    hist.append(dict(activation=act, source=src, layer=li + 1, bin_left=round(float(b0), 2), count=int(cc)))
                if src == "random":
                    samples.setdefault(act, []).append(v)
        print("  %-10s trained and recorded (%.0f s)" % (LAB[act], time.time() - t1))
    # distribution-weighted derivative differences between the members of each pair
    pairs = [("psiglu", "laplub0p5", "matched curvature f''(0) = 2 (tail differs)"),
             ("psiglus2", "laplu", "matched curvature f''(0) = 1 (tail differs)"),
             ("psiglu", "psiglus2", "same power-law tail (curvature differs)"),
             ("laplub0p5", "laplu", "same exponential tail (curvature differs)")]
    rows = []
    for a, b, lab in pairs:
        fa1, fa2 = deriv_fns(a); fb1, fb2 = deriv_fns(b)
        for who in (a, b):                      # weight by the pre-activations of each member in turn
            v = np.concatenate(samples[who])
            rows.append(dict(pair="%s vs %s" % (LAB[a], LAB[b]), kind=lab, weighted_by=LAB[who],
                             mean_abs_diff_f1=np.abs(fa1(v) - fb1(v)).mean(), mean_abs_diff_f2=np.abs(fa2(v) - fb2(v)).mean(),
                             mean_abs_f2_a=np.abs(fa2(v)).mean(), mean_abs_f2_b=np.abs(fb2(v)).mean()))
    _write_csv(os.path.join(outdir, "preact_summary.csv"), summ)
    _write_csv(os.path.join(outdir, "preact_hist.csv"), hist)
    _write_csv(os.path.join(outdir, "preact_pair_differences.csv"), rows)
    print("  share of pre-activations with |x| < 1 (random domain points), by layer:")
    for act in PART_B_ACTS:
        sh = [r["share_abs_lt_1"] for r in summ if r["activation"] == act and r["source"] == "random"]
        print("    %-10s " % LAB[act] + "  ".join("layer %d: %.0f%%" % (i + 1, 100 * s) for i, s in enumerate(sh)))
    print("  distribution-weighted mean |f''_a - f''_b| (weighted by the first member's pre-activations):")
    for r in rows[::2]:
        print("    %-24s %-44s |df'| %.4f  |df''| %.4f  (|f''| of members: %.3f, %.3f)"
              % (r["pair"], r["kind"], r["mean_abs_diff_f1"], r["mean_abs_diff_f2"], r["mean_abs_f2_a"], r["mean_abs_f2_b"]))
    print("PART B done in %s" % _hms(time.time() - t0))


# ---------------------------------------------------------------------------
# Part A: learning-rate sweep with checkpoint/resume and ETA
# ---------------------------------------------------------------------------
FIELDS = ["shape", "activation", "lr", "seed", "sdf_mae", "sdf_mae_signfree", "flipped", "eikonal_res", "surface_err", "seconds"]


def _key(r): return "%s|%s|%g|%d" % (r["shape"], r["activation"], r["lr"], r["seed"])


def _hms(s):
    s = int(round(s)); h, m, sec = s // 3600, (s % 3600) // 60, s % 60
    return ("%dh %dm %ds" % (h, m, sec)) if h else (("%dm %ds" % (m, sec)) if m else ("%ds" % sec))


def _write_csv(path, rows):
    if not rows: return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def part_a(outdir, device, shapes, acts, lrs, seeds, steps):
    print("=" * 78)
    jobs = [(sh, a, lr, s) for sh in shapes for s in range(seeds) for lr in lrs for a in acts]
    ckpt = os.path.join(outdir, "checkpoint.jsonl"); done = {}; rows = []
    if os.path.exists(ckpt):
        for line in open(ckpt):
            line = line.strip()
            if not line: continue
            try: r = json.loads(line)
            except json.JSONDecodeError: continue
            if set(r.keys()) != set(FIELDS): continue
            done[_key(r)] = r; rows.append(r)
    n_done = sum(1 for sh, a, lr, s in jobs if _key(dict(shape=sh, activation=a, lr=lr, seed=s)) in done)
    print("PART A  learning-rate sweep: %d runs (%d already done, resuming)" % (len(jobs), n_done) if n_done else
          "PART A  learning-rate sweep: %d runs" % len(jobs))
    durations = [r["seconds"] for r in rows]; completed = n_done
    with open(ckpt, "a") as ck:
        for sh, a, lr, s in jobs:
            k = _key(dict(shape=sh, activation=a, lr=lr, seed=s))
            if k in done: continue
            r = E.run_one(sh, a, s, steps, 1.0, 1.0, 2048, 512, lr, device)
            r = dict(shape=r["shape"], activation=r["activation"], lr=lr, seed=r["seed"], sdf_mae=r["sdf_mae"],
                     sdf_mae_signfree=r["sdf_mae_signfree"], flipped=r["flipped"], eikonal_res=r["eikonal_res"],
                     surface_err=r["surface_err"], seconds=r["seconds"])
            ck.write(json.dumps(r) + "\n"); ck.flush(); os.fsync(ck.fileno())
            rows.append(r); done[k] = r; completed += 1; durations.append(r["seconds"])
            now = datetime.now(); avg = sum(durations) / len(durations); left = (len(jobs) - completed) * avg
            print("[%s] DONE %s/%s/lr%g/seed%d: sdf_mae %.5f eik %.5f (%.0f s)" % (now.strftime("%Y-%m-%d %H:%M:%S"), sh, a, lr, s, r["sdf_mae"], r["eikonal_res"], r["seconds"]))
            print("    progress : %d/%d runs (%.1f%%)   time left: ~%s   est. finish %s"
                  % (completed, len(jobs), 100.0 * completed / len(jobs), _hms(left), (now + timedelta(seconds=left)).strftime("%a %Y-%m-%d %H:%M")))
    # ---- outputs ----
    df = pd.DataFrame(rows); df.to_csv(os.path.join(outdir, "raw_results.csv"), index=False)
    summ = []; pairs = []
    for sh in shapes:
        d = df[df["shape"] == sh]
        for a in acts:
            for lr in lrs:
                v = d[(d.activation == a) & (np.isclose(d.lr, lr))]
                if len(v) == 0: continue
                summ.append(dict(shape=sh, activation=a, lr=lr, n=len(v), sdf_mae_mean=v.sdf_mae.mean() * 1e3, sdf_mae_std=v.sdf_mae.std(ddof=1) * 1e3,
                                 eik_mean=v.eikonal_res.mean() * 1e4, eik_std=v.eikonal_res.std(ddof=1) * 1e4,
                                 surf_mean=v.surface_err.mean() * 1e4, flipped=int(v.flipped.sum())))
        for lr in lrs:
            dl = d[np.isclose(d.lr, lr)]
            P = dl.pivot(index="seed", columns="activation", values="sdf_mae"); Q = dl.pivot(index="seed", columns="activation", values="eikonal_res")
            for b in acts:
                if b == "psiglu" or b not in P: continue
                pairs.append(dict(shape=sh, lr=lr, comparison="pSigLU vs %s" % LAB[b],
                                  sdf_ratio=P[b].mean() / P["psiglu"].mean(), sdf_wilcoxon_p=stats.wilcoxon(P["psiglu"], P[b]).pvalue if len(P) > 1 else float("nan"),
                                  eik_ratio=Q[b].mean() / Q["psiglu"].mean(), eik_wilcoxon_p=stats.wilcoxon(Q["psiglu"], Q[b]).pvalue if len(Q) > 1 else float("nan")))
    _write_csv(os.path.join(outdir, "summary_lr.csv"), summ); _write_csv(os.path.join(outdir, "pairs_lr.csv"), pairs)
    print("\n=== Part A summary: SDF error x1e-3 (mean +/- std), Eikonal residual x1e-4 ===")
    for r in summ:
        print("  %-10s %-10s lr %-6g  sdf %.2f +/- %.2f   eik %.2f +/- %.2f   flipped %d" % (r["shape"], LAB[r["activation"]], r["lr"], r["sdf_mae_mean"], r["sdf_mae_std"], r["eik_mean"], r["eik_std"], r["flipped"]))
    sm = pd.DataFrame(summ)
    for sh in shapes:
        for a in acts:
            s = sm[(sm["shape"] == sh) & (sm.activation == a)]
            if len(s): print("  best lr for %-10s on %s: by SDF error %g, by residual %g" % (LAB[a], sh, s.loc[s.sdf_mae_mean.idxmin(), "lr"], s.loc[s.eik_mean.idxmin(), "lr"]))
    print("=== pSigLU against each baseline at each learning rate (ratio baseline/pSigLU; Wilcoxon p, 10 seeds) ===")
    for r in pairs:
        print("  %-10s lr %-6g %-22s SDF x%.2f (p=%.3f)   residual x%.2f (p=%.3f)" % (r["shape"], r["lr"], r["comparison"], r["sdf_ratio"], r["sdf_wilcoxon_p"], r["eik_ratio"], r["eik_wilcoxon_p"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="./results_eikonal_lr_preact")
    ap.add_argument("--shapes", nargs="+", default=["circle"])
    ap.add_argument("--activations", nargs="+", default=PART_A_ACTS)
    ap.add_argument("--lrs", nargs="+", type=float, default=PART_A_LRS)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--skip-preact", action="store_true", help="skip Part B")
    ap.add_argument("--skip-lr", action="store_true", help="skip Part A")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.outdir, exist_ok=True)
    print("device = %s | outdir = %s | started %s" % (device, args.outdir, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    if device == "cpu": print("WARNING: no CUDA GPU found; this will be very slow.")
    n_a = len(args.shapes) * len(args.activations) * len(args.lrs) * args.seeds
    print("planned: Part B %d runs (~1 min each), Part A %d runs (~50 s each on the RTX 4050) -> roughly %s in total"
          % (0 if args.skip_preact else len(PART_B_ACTS), 0 if args.skip_lr else n_a, _hms((0 if args.skip_preact else 4 * 60) + (0 if args.skip_lr else n_a * 50))))
    if not args.skip_preact:
        part_b(args.outdir, device, args.steps, 1e-3)
    if not args.skip_lr:
        part_a(args.outdir, device, args.shapes, args.activations, args.lrs, args.seeds, args.steps)
    print("\nAll done at %s. Results in: %s/" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), args.outdir))


if __name__ == "__main__":
    main()
