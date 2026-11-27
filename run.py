"""Entry point.

python run.py --arm rcdt --seed 0    train, select on validation, test once
python run.py --all --jobs 4         every arm x seed not yet run with this config
python run.py --table                baselines + all finished runs -> results/
"""

import argparse

import config as C


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=C.ARMS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=C.TRAIN_STEPS)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    p.add_argument("--table", action="store_true")
    p.add_argument("--all", action="store_true", help="run every arm x seed not yet done")
    p.add_argument("--arms", nargs="+", choices=C.ARMS, default=list(C.ARMS), help="with --all")
    p.add_argument("--seeds", nargs="+", type=int, default=list(C.SEEDS), help="with --all")
    p.add_argument("--jobs", type=int, default=4, help="parallel runs with --all")
    p.add_argument("--force", action="store_true", help="with --all, redo finished runs")
    a = p.parse_args()
    # Imported here so --help does not load torch.
    from report import make_table
    from train import run_all, run_one

    if a.table:
        make_table()
    elif a.all:
        run_all(a.arms, a.seeds, a.jobs, a.steps, a.force)
    elif a.arm:
        run_one(a.arm, a.seed, a.steps, a.threads)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
