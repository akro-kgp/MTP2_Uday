from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
UNIVERSE_CSV = DATA_DIR / "universe" / "sp500_constituents.csv"
RESULTS_DIR = ROOT / "results"
PRICES_PARQUET = PROCESSED_DIR / "close_adj.parquet"


@dataclass
class Config:
    # data
    data_start: str = "2014-07-01"
    data_end: str = "2025-12-31"
    # walk-forward
    test_years: list[int] = field(default_factory=lambda: list(range(2018, 2026)))
    formation_years: int = 3
    val_days: int = 126
    min_coverage: float = 0.98
    # selection
    pca_variance: float = 0.80
    optics_min_samples: int = 3
    coint_alpha: float = 0.05
    hurst_max: float = 0.5
    half_life_min: float = 1.0
    half_life_max: float = 252.0
    min_crosses_per_year: float = 12.0
    n_pairs: int = 20
    max_pairs_per_stock: int = 3
    # costs / execution
    cost_bps: float = 7.0  # 5 bp commission per leg + 2 bp slippage, per unit traded notional
    delay: int = 0  # 0: trade at close t; 1: trade at close t+1
    # strategies
    boll_window: int = 20
    boll_entry: float = 2.0
    boll_exit: float = 0.5
    zrule_entry: float = 1.5
    coint_window: int = 60
    coint_entry: float = 2.0
    coint_exit: float = 0.5
    kpss_alpha: float = 0.05
    ou_entry: float = 2.0
    ou_exit: float = 0.5
    copula_lo: float = 0.05
    copula_hi: float = 0.95
    mpi_entry: float = 0.6
    # forecasting
    lookback: int = 40
    horizon: int = 1
    quantiles: list[float] = field(default_factory=lambda: [0.1, 0.5, 0.9])
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    epochs: int = 60
    patience: int = 8
    batch_size: int = 256
    lr: float = 1e-3
    hidden: int = 32
    r1_q: float = 0.90
    features: str = "formation"  # 'formation' (z vs formation mean) or 'local' (z minus its causal rolling mean)
    local_window: int = 60

    def to_dict(self) -> dict:
        return asdict(self)


def new_run_dir(label: str, cfg: Config, description: str) -> Path:
    """Create results/<YYYYMMDD-HHMM>_<label>/ and register it in results/INDEX.md."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    run = RESULTS_DIR / f"{stamp}_{label}"
    (run / "tables").mkdir(parents=True, exist_ok=True)
    (run / "figures").mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    (run / "README.md").write_text(f"# {run.name}\n\n{description}\n\nCreated {datetime.now():%Y-%m-%d %H:%M}.\n")
    index = RESULTS_DIR / "INDEX.md"
    if not index.exists():
        index.write_text("# Results index\n\n| Run folder | Label | Description |\n|---|---|---|\n")
    with index.open("a", encoding="utf-8") as f:
        f.write(f"| `{run.name}` | {label} | {description} |\n")
    return run
