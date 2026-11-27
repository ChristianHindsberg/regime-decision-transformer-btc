"""All settings in one place. Dates are UTC and inclusive."""

RAW_DIR = "data/raw"
RUNS_DIR = "runs"
RESULTS_DIR = "results"

# Longest run of missing hours that load_bars will forward-fill. A longer gap
# (e.g. a month that failed to download) raises instead of silently becoming
# a flat price.
MAX_GAP_HOURS = 12

# Hourly bars aggregated from Binance 5-minute klines.
BAR = "1h"
BARS_PER_DAY = 24

# Splits. Data before TRAIN_START is only used to warm up trailing features.
# The 7-day gaps between train/val and val/test are embargoes. Features look
# back at most 30 days and labels forward 24h, so 7 days is generous.
TRAIN_START, TRAIN_END = "2020-02-01", "2022-12-31"
VAL_START, VAL_END = "2023-01-08", "2024-06-30"
TEST_START, TEST_END = "2024-07-08", "2026-04-30"
EMBARGO_DAYS = 7

COST = 5 / 10_000  # per side, charged on |change in position|

# State features: trailing log returns and volatilities, all causal.
RETURN_WINDOWS = (1, 4, 24, 168)
VOL_WINDOWS = (24, 168)

# Regime label: 2 volatility buckets x 2 trend buckets, from 30-day trailing
# windows. Thresholds are fitted on the training split only.
REGIME_WINDOW = 720
N_REGIMES = 4

# Offline data. The oracle sees the next ORACLE_HORIZON bars; it is only used
# to generate training trajectories.
ORACLE_HORIZON = 24
ORACLE_THRESHOLD = 0.005
ORACLE_NOISE = (0.0, 0.1, 0.25, 0.5)  # prob. of a uniformly random action
RANDOM_SWITCH_PROB = 0.05  # random behaviour policy: switch rate per bar
RTG_HORIZON = 24  # return-to-go = sum of the next 24 hourly rewards
REWARD_SCALE = 100.0  # rewards in percent

# Model and training.
CONTEXT = 24
D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
DROPOUT = 0.1
BATCH_SIZE = 128
LR = 3e-4
WEIGHT_DECAY = 1e-4
TRAIN_STEPS = 4000
EVAL_EVERY = 500
TARGET_QUANTILES = (0.5, 0.75, 0.9, 0.975)  # of training RTG, tried on validation

# Each arm: which regime label the model gets (None, the real label, or the
# shifted control) and whether it sees its own past actions. The no-past-actions
# arms are the ones that actually trade (the others mostly copy their previous
# position), so the regime comparison is repeated there.
ARMS = {
    "dt": {"regime": None, "see_actions": True},
    "dt_random": {"regime": "shifted", "see_actions": True},
    "rcdt": {"regime": "real", "see_actions": True},
    "dt_no_actions": {"regime": None, "see_actions": False},
    "dt_random_no_actions": {"regime": "shifted", "see_actions": False},
    "rcdt_no_actions": {"regime": "real", "see_actions": False},
}
SEEDS = (0, 1, 2, 3, 4)

# Rule-based baselines: sign of the trailing 24h and 168h return.
MOMENTUM_WINDOWS = (24, 168)

# Fitted baselines (see backtest.fitted_baselines): ridge regression of the
# forward 24h return on the state features, flat below a threshold picked on
# validation from these quantiles of |prediction| on train.
RIDGE_PENALTY = 1.0
RIDGE_THRESHOLD_QUANTILES = (0.0, 0.5, 0.75, 0.9)

# Bootstrap for confidence intervals on test Sharpe.
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_BLOCK_DAYS = 20

# A policy is flagged degenerate if any of these hold on the test split.
DEGENERATE_MAX_SHARE = 0.95
DEGENERATE_MIN_CHANGES_PER_YEAR = 12
DEGENERATE_MAX_CORR_BH = 0.95
DEGENERATE_START_SHARPE_GAP = 0.25  # Sharpe range across start positions
