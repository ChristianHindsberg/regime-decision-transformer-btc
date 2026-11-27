"""Training, validation-only selection, the single test evaluation, and the
parallel runner. Each run's result JSON records its config and git state."""

import copy
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
import torch.nn.functional as F

import config as C
from backtest import daily_returns, metrics, rollout
from data import load_bars, make_trajectories, prepare
from model import DecisionTransformer


def sample_batch(trajs, rng, batch_size, context, device):
    """Random windows of `context` steps from random trajectories, as tensors."""
    keys = ("x", "action", "rtg", "regime")
    picks = {k: [] for k in keys}
    for i in rng.integers(len(trajs), size=batch_size):
        j = rng.integers(len(trajs[i]["action"]) - context + 1)
        for k in keys:
            picks[k].append(trajs[i][k][j : j + context])
    b = {k: torch.as_tensor(np.stack(v), device=device) for k, v in picks.items()}
    return b["rtg"], b["x"], b["action"].long(), b["regime"].long()


def uses_regime(arm):
    return C.ARMS[arm]["regime"] is not None


# Settings that do not change results; left out of the config hash.
NOT_HASHED = {"RAW_DIR", "RUNS_DIR", "RESULTS_DIR", "ARMS", "SEEDS"}


def config_snapshot():
    return {k: getattr(C, k) for k in sorted(dir(C)) if k.isupper() and k not in NOT_HASHED}


def config_hash():
    blob = json.dumps(config_snapshot(), sort_keys=True, default=list)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def git_state():
    """Current commit and whether any .py file has uncommitted changes, or None outside git."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--", "*.py"], capture_output=True, text=True
            ).stdout.strip()
        )
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return None


def train(arm, seed, data, steps=None, eval_every=None, log=print):
    """Train one model and select checkpoint + target RTG on validation Sharpe.
    The test split is not touched here."""
    steps = steps or C.TRAIN_STEPS
    eval_every = eval_every or C.EVAL_EVERY
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_regime = uses_regime(arm)
    trajs = make_trajectories(data["train"], seed)
    all_rtg = np.concatenate([t["rtg"] for t in trajs])
    targets = [float(np.quantile(all_rtg, q)) for q in C.TARGET_QUANTILES]
    model = DecisionTransformer(
        trajs[0]["x"].shape[1],
        n_regimes=C.N_REGIMES if use_regime else 0,
        context=C.CONTEXT,
        d_model=C.D_MODEL,
        n_layers=C.N_LAYERS,
        n_heads=C.N_HEADS,
        dropout=C.DROPOUT,
        see_actions=C.ARMS[arm]["see_actions"],
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    best, history = None, []
    for step in range(1, steps + 1):
        model.train()
        rtg, x, a, r = sample_batch(trajs, rng, C.BATCH_SIZE, C.CONTEXT, device)
        logits = model(rtg, x, a, r if use_regime else None)
        loss = F.cross_entropy(logits.reshape(-1, 3), a.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % eval_every == 0 or step == steps:
            pos = rollout(model, data["val"], targets, [0] * len(targets), use_regime)
            for target, p in zip(targets, pos):
                m = metrics(p, data["val"])
                # A near-flat policy with one lucky trade can post a high Sharpe,
                # so policies that are degenerate on validation rank last. If all
                # are degenerate the run is kept but marked, see make_table.
                key = (not m["degenerate_reasons"], m["sharpe"] if m["sharpe"] is not None else float("-inf"))
                history.append({"step": step, "target": target, "loss": loss.item(), **m})
                if best is None or key > best["key"]:
                    best = {
                        "step": step,
                        "target": target,
                        "key": key,
                        "val": m,
                        "state": copy.deepcopy(model.state_dict()),
                    }
            log(
                f"{arm} seed={seed} step={step} loss={loss.item():.4f} "
                f"best val sharpe={best['key'][1]:.2f} (step {best['step']}, "
                f"degenerate={not best['key'][0]})"
            )
    model.load_state_dict(best.pop("state"))
    best["val_degenerate"] = not best.pop("key")[0]
    return model, best, history


def evaluate_test(model, target, data, use_regime):
    """The only place the test split is used: one call per final model.
    The headline result starts flat; the long and short starts only check
    whether the result depends on the starting position."""
    starts = [0, 1, -1]
    pos = rollout(model, data["test"], [target] * 3, starts, use_regime)
    runs = [metrics(p, data["test"], s) for p, s in zip(pos, starts)]
    out = runs[0]
    sharpes = [m["sharpe"] if m["sharpe"] is not None else 0.0 for m in runs]
    out["sharpe_by_start"] = dict(zip(["flat", "long", "short"], sharpes))
    if max(sharpes) - min(sharpes) > C.DEGENERATE_START_SHARPE_GAP:
        out["degenerate_reasons"].append("result depends on the starting position")
    out["daily_returns"] = daily_returns(pos[0], data["test"]).tolist()
    change = np.flatnonzero(np.diff(np.concatenate([[0], pos[0]])))
    out["position_changes"] = [[int(i), int(pos[0][i])] for i in change]  # [bar, new position]
    return out


def run_path(arm, seed):
    return f"{C.RESULTS_DIR}/runs/{arm}_seed{seed}.json"


def run_one(arm, seed, steps=None, threads=0):
    """Train, select and test one (arm, seed); write results/runs/<arm>_seed<seed>.json."""
    if threads:
        torch.set_num_threads(threads)
    steps = steps or C.TRAIN_STEPS
    t0 = time.time()
    data = prepare(load_bars(), arm, seed)
    model, best, history = train(arm, seed, data, steps=steps)
    test = evaluate_test(model, best["target"], data, uses_regime(arm))
    os.makedirs(f"{C.RESULTS_DIR}/runs", exist_ok=True)
    os.makedirs(C.RUNS_DIR, exist_ok=True)
    torch.save(model.state_dict(), f"{C.RUNS_DIR}/{arm}_seed{seed}.pt")
    result = {
        "arm": arm,
        "seed": seed,
        "arm_spec": C.ARMS[arm],
        "train_steps": steps,
        "config_hash": config_hash(),
        "config": config_snapshot(),
        "git": git_state(),
        "selected": best,
        "test": test,
        "val_history": history,
        "minutes": (time.time() - t0) / 60,
    }
    path = run_path(arm, seed)
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, default=list)
    os.replace(path + ".tmp", path)  # no half-written result if the run is killed
    print(
        json.dumps(
            {"arm": arm, "seed": seed, "test_sharpe": test["sharpe"], "minutes": round(result["minutes"], 1)}
        ),
        flush=True,
    )


def is_done(arm, seed, steps=None):
    """A finished run with the current config and step count. Legacy runs
    without a hash count as done, since they predate provenance tracking."""
    try:
        with open(run_path(arm, seed), encoding="utf-8") as f:
            r = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    h = r.get("config_hash")
    return h is None or (h == config_hash() and r.get("train_steps") == (steps or C.TRAIN_STEPS))


def run_all(arms, seeds, jobs, steps=None, force=False):
    """Every (arm, seed) not yet done, `jobs` at a time, one CPU thread each."""
    todo = [(a, s) for s in seeds for a in arms if force or not is_done(a, s, steps)]
    print(f"{len(todo)} runs to do, {jobs} at a time", flush=True)
    failed = []
    with ProcessPoolExecutor(jobs) as pool:
        futures = {pool.submit(run_one, a, s, steps, 1): (a, s) for a, s in todo}
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as e:  # keep the other runs going
                failed.append(futures[fut])
                print(f"FAILED {futures[fut]}: {e!r}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} runs failed: {failed}")
