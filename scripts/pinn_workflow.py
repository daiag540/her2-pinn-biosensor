#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Physics-informed neural network (PINN) workflow for AuNP electrodeposition
on the dual-aptamer Y-shaped DNA molecular-pendulum HER2 biosensor.

The network maps the cumulative active deposition time t to the normalised
real impedance Z_real and open-circuit potential (OCP) of the electrode.
Three physics terms constrain the fit:

    L_total = L_data + lambda_phys * L_Cottrell + L_phase + lambda_z * L_deriv

* L_Cottrell  analytical integral of the Cottrell current, compared with the
              cumulative charge Q(t) integrated from the chronoamperograms
* L_phase     sigmoid percolation model of the impedance collapse at the
              learned cumulative charge threshold Qc
* L_deriv     smoothness penalty on dR/dt

Pipeline
    1. Data extraction    raw CHI604E exports (it/ocp/eis) -> processed CSV
    2. Training           5001 epochs, seed 42, full loss-component record
    3. Transition point   t_crit, Qc, Rc, D_eff from the trained model
    4. Sensitivity        sweeps of lambda_phys, lambda_z, width and lr
    5. Figure S1          four-panel training / sensitivity figure (PNG + PDF)
    6. Audit              gradient coupling, lambda_phys ablation, charge fit

Usage
    python scripts/pinn_workflow.py                  # full run
    python scripts/pinn_workflow.py --quick          # 300-epoch smoke test
    PINN_DATA_DIR=/path/to/data python scripts/pinn_workflow.py

All paths resolve relative to the repository root; no absolute path is used.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from matplotlib.ticker import ScalarFormatter
from scipy import integrate

# ===========================================================================
# Paths and fixed constants
# ===========================================================================
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("PINN_DATA_DIR") or ROOT / "data").resolve()
RESULTS_DIR = Path(os.environ.get("PINN_RESULTS_DIR") or ROOT / "results").resolve()
RAW_DIR = DATA_DIR / "raw"
PROCESSED_CSV = DATA_DIR / "processed" / "pinn_final_training_set.csv"

# Electrode and electrolyte constants of the deposition bath.
STATIC_PARAMS: Dict[str, float] = {
    "sigma": 1.6688,      # dimensionless transport/geometry factor
    "E_onset": 0.5983,    # onset potential (V)
    "A_base": 0.1963,     # 5 mm diameter working disk (cm^2)
}
PULSE_PERIOD_S = 3.0      # 0.15 s pulse + 2.85 s relaxation
N_ELECTRONS = 3           # Au(III) -> Au(0)
FARADAY = 96485.0         # C/mol
BULK_CONC = 1e-6          # 1.0 mM HAuCl4 in mol/cm^3
SEED = 42

# Figure S1 styling
C_BLUE = "#2C3E6B"
C_RED = "#E05638"
C_TEAL = "#009A88"
C_AMBER = "#E69F00"
C_GREY = "#64748B"
C_EDGE = "#CBD5E1"
TCRIT_YLIM = (15.5, 18.5)  # fixed to match the archived Figure S1

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "axes.unicode_minus": False,
    "axes.linewidth": 1.0,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "figure.dpi": 300,
})


# ===========================================================================
# Shared helpers
# ===========================================================================
def set_seed(seed: int = SEED) -> None:
    """Fix NumPy and Torch seeds so repeated runs give identical results."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logging(log_path: Path) -> logging.Logger:
    """Attach a single UTF-8 file handler to the package logger."""
    logger = logging.getLogger("pinn")
    logger.setLevel(logging.INFO)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s")
    )
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def cottrell_charge_mC(t, D, delta_t, A_eff):
    """Cumulative Cottrell charge (mC) at time t.

        Q_theory(t) = 2 n F A_eff sqrt(D) C / sqrt(pi)
                      * [sqrt(t + |delta_t|) - sqrt(|delta_t|)] * 1e3

    Accepts floats, NumPy arrays and Torch tensors, so the training loss, the
    audit printout and the diagnostic plot share one implementation.
    """
    prefactor = 2.0 * N_ELECTRONS * FARADAY * A_eff * D ** 0.5 * BULK_CONC / np.pi ** 0.5
    dt = abs(delta_t)
    return prefactor * ((t + dt) ** 0.5 - dt ** 0.5) * 1e3


def phase_impedance(Q, Qc, R_initial: float, R_plateau: float, width: float = 0.05):
    """Monotonic sigmoid decay of Z_real across the percolation threshold."""
    return R_plateau + (R_initial - R_plateau) / (1.0 + torch.exp((Q - Qc) / width))


def normalisation_stats(df: pd.DataFrame) -> Dict[str, float]:
    """Z-score statistics of the impedance and OCP channels."""
    return {
        "R_mean": float(df["Z_real"].mean()),
        "R_std": float(df["Z_real"].std()),
        "OCP_mean": float(df["OCP"].mean()),
        "OCP_std": float(df["OCP"].std()),
    }


def data_tensors(df: pd.DataFrame, stats: Dict[str, float]):
    """Column tensors of the training table (normalised where supervised)."""
    t = torch.tensor(df["Time"].values, dtype=torch.float32).view(-1, 1)
    R_norm = torch.tensor(
        (df["Z_real"].values - stats["R_mean"]) / stats["R_std"], dtype=torch.float32
    ).view(-1, 1)
    OCP_norm = torch.tensor(
        (df["OCP"].values - stats["OCP_mean"]) / stats["OCP_std"], dtype=torch.float32
    ).view(-1, 1)
    Q = torch.tensor(df["Q_mC"].values, dtype=torch.float32).view(-1, 1)
    return t, R_norm, OCP_norm, Q


def load_pinn_checkpoint(model_path: Path) -> Tuple["BioSensorPINN", Dict]:
    """Rebuild a model in eval mode from a training checkpoint."""
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model = BioSensorPINN(hidden_width=checkpoint.get("hidden_width", 64))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint["stats"]


# ===========================================================================
# 1. Data extraction
# ===========================================================================
class DataExtractor:
    """Build the PINN training table from the raw CHI604E exports."""

    def __init__(self, raw_dir: Path = RAW_DIR, static_params: Optional[Dict] = None):
        self.raw_dir = Path(raw_dir)
        self.static_params = static_params or STATIC_PARAMS

    def read_chi_file(self, prefix: str, seg_idx: int) -> pd.DataFrame:
        """Read one export, skipping the instrument header block."""
        path = None
        for name in (f"{prefix}_{seg_idx}.txt", f"{prefix}_%n{seg_idx}.txt"):
            candidate = self.raw_dir / name
            if candidate.exists():
                path = candidate
                break
        if path is None:
            raise FileNotFoundError(f"{prefix}_{seg_idx}.txt not found in {self.raw_dir}")

        with open(path, "r", encoding="gbk", errors="ignore") as handle:
            lines = handle.readlines()

        data_start = 0
        for idx, line in enumerate(lines):
            clean = line.strip()
            if clean and (clean[0].isdigit() or clean[0] in "-+."):
                data_start = idx
                break

        df = pd.read_csv(
            io.StringIO("".join(lines[data_start:])),
            sep=None,
            engine="python",
            header=None,
        )
        return df.apply(pd.to_numeric, errors="coerce").dropna()

    def extract_segment_data(self, num_segments: int = 10,
                             out_path: Path = PROCESSED_CSV) -> pd.DataFrame:
        """Integrate each pulse and write the processed training table."""
        print(f"Extracting {num_segments} deposition segments from {self.raw_dir}")
        records: List[Dict] = []
        total_q = 0.0

        for i in range(1, num_segments + 1):
            try:
                df_it = self.read_chi_file("it", i)
                t = df_it.iloc[:, 0].values
                current = df_it.iloc[:, 1].values
                q_segment = float(integrate.trapezoid(np.abs(current), x=t) * 1000.0)
                total_q += q_segment

                ocp_val = float(self.read_chi_file("ocp", i).iloc[:, 1].mean())
                z_real = float(self.read_chi_file("eis", i).iloc[:, 1].mean())

                records.append({
                    "segment": i,
                    "Time": i * PULSE_PERIOD_S,
                    "Q_seg_mC": q_segment,
                    "Q_mC": total_q,
                    "OCP": ocp_val,
                    "Z_real": z_real,
                    "sigma": self.static_params["sigma"],
                    "E_onset": self.static_params["E_onset"],
                    "A_base": self.static_params["A_base"],
                })
            except Exception as exc:  # keep the remaining segments usable
                print(f"  [warn] segment {i} skipped: {exc}")

        if not records:
            raise ValueError("no segment could be processed")

        df = pd.DataFrame(records)
        diff_Z = np.abs(np.diff(df["Z_real"].values, prepend=df["Z_real"].iloc[0]))
        diff_Q = np.diff(df["Q_mC"].values, prepend=0)
        df["dR_dQ"] = np.where(diff_Q != 0, diff_Z / diff_Q, 0.0)
        df = df.round(4)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

        print(f"[ok] {len(df)} segments | total charge {total_q:.2f} mC")
        print(f"     table written to {out_path}")
        return df


# ===========================================================================
# 2. Model and physics loss
# ===========================================================================
class BioSensorPINN(nn.Module):
    """Two-output PINN: inputs t, outputs [R_norm, OCP_norm].

    Learnable physical parameters:
        log_D     log10 of the apparent diffusion coefficient D_eff
        Qc        cumulative percolation charge threshold (mC)
        delta_t   regulariser of the t -> 0 singularity (s)
    """

    def __init__(self, hidden_width: int = 64):
        super().__init__()
        self.hidden_width = hidden_width
        self.net = nn.Sequential(
            nn.Linear(1, hidden_width),
            nn.Tanh(),
            nn.Linear(hidden_width, hidden_width),
            nn.Tanh(),
            nn.Linear(hidden_width, 2),
        )
        self.log_D = nn.Parameter(torch.tensor([-6.0]))
        self.Qc = nn.Parameter(torch.tensor([0.30]))
        self.delta_t = nn.Parameter(torch.tensor([0.005]))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.net(t)

    def get_physical_params(self) -> Dict[str, float]:
        return {
            "D": torch.pow(10, self.log_D).item(),
            "Qc": torch.abs(self.Qc).item(),
            "delta_t": torch.abs(self.delta_t).item(),
        }


def compute_loss_terms(model: BioSensorPINN, t_in: torch.Tensor,
                       R_obs_norm: torch.Tensor, OCP_obs_norm: torch.Tensor,
                       Q_obs: torch.Tensor, stats: Dict, params: Dict) -> Dict:
    """Evaluate every loss component; `t_in` must require grad."""
    preds = model(t_in)
    R_pred_norm = preds[:, 0]
    OCP_pred_norm = preds[:, 1]
    R_pred_real = R_pred_norm * stats["R_std"] + stats["R_mean"]

    # A. data fidelity
    loss_data_R = torch.mean((R_pred_norm - R_obs_norm.squeeze()) ** 2)
    loss_data_OCP = torch.mean((OCP_pred_norm - OCP_obs_norm.squeeze()) ** 2)

    # B. Cottrell transport: theoretical cumulative charge vs measured Q(t)
    A_eff = params["A_base"] * params["sigma"]
    D_real = torch.pow(10, model.log_D)
    delta_t_abs = torch.abs(model.delta_t)
    Q_theory_mC = cottrell_charge_mC(t_in.squeeze(), D_real, delta_t_abs, A_eff)
    Q_scale = torch.clamp(torch.max(Q_obs.squeeze()), min=1e-3)
    loss_cottrell = torch.mean(((Q_theory_mC - Q_obs.squeeze()) / Q_scale) ** 2)

    # C. percolation phase transition of the impedance
    Q_c_param = torch.abs(model.Qc)
    R_initial = stats["R_mean"] + stats["R_std"]
    R_plateau = stats["R_mean"] - stats["R_std"]
    R_phase_theory = phase_impedance(Q_obs.squeeze(), Q_c_param, R_initial, R_plateau)
    loss_phase = torch.mean((R_pred_real - R_phase_theory) ** 2) / (stats["R_std"] ** 2)

    # D. smoothness of the impedance trajectory
    try:
        dR_dt = torch.autograd.grad(
            R_pred_real.sum(), t_in, create_graph=True, retain_graph=True
        )[0]
        loss_deriv = torch.mean(torch.abs(dR_dt)) * 1e-4
    except RuntimeError:
        loss_deriv = torch.tensor(0.0, device=t_in.device)

    return {
        "data": loss_data_R + loss_data_OCP,
        "data_R": loss_data_R,
        "data_OCP": loss_data_OCP,
        "cottrell": loss_cottrell,
        "phase": loss_phase,
        "deriv": loss_deriv,
        "D": D_real,
        "Qc": Q_c_param,
        "delta_t": delta_t_abs,
        "R_pred_real": R_pred_real,
        "Q_theory": Q_theory_mC,
    }


def compute_pinn_loss(model: BioSensorPINN, t_obs: torch.Tensor,
                      R_obs_norm: torch.Tensor, OCP_obs_norm: torch.Tensor,
                      Q_obs: torch.Tensor, stats: Dict, params: Dict
                      ) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Weighted total loss and its per-component metrics."""
    t_in = t_obs.clone().detach().requires_grad_(True)
    terms = compute_loss_terms(model, t_in, R_obs_norm, OCP_obs_norm, Q_obs, stats, params)

    total_loss = (
        terms["data"]
        + params["lambda_phys"] * terms["cottrell"]
        + terms["phase"]
        + params.get("lambda_z", 1e-3) * terms["deriv"]
    )
    metrics = {
        "total_loss": float(total_loss.item()),
        "data_loss": float(terms["data"].item()),
        "R_loss": float(terms["data_R"].item()),
        "OCP_loss": float(terms["data_OCP"].item()),
        "cottrell_loss": float(terms["cottrell"].item()),
        "phase_loss": float(terms["phase"].item()),
        "deriv_loss": float(terms["deriv"].item()),
        "D": float(terms["D"].item()),
        "Qc": float(terms["Qc"].item()),
        "delta_t": float(terms["delta_t"].item()),
    }
    return total_loss, metrics


# ===========================================================================
# 3. Trainer
# ===========================================================================
class PINNTrainer:
    """Train BioSensorPINN and persist the checkpoints and loss history."""

    def __init__(self, data_path: Path = PROCESSED_CSV,
                 save_dir: Optional[Path] = None,
                 logger: Optional[logging.Logger] = None):
        self.data_path = Path(data_path)
        self.save_dir = Path(save_dir) if save_dir else self.data_path.parent
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger or logging.getLogger("pinn")

    def prepare_data(self):
        df = pd.read_csv(self.data_path)
        stats = normalisation_stats(df)
        static = {
            "A_base": float(df["A_base"].iloc[0]) if "A_base" in df.columns
            else STATIC_PARAMS["A_base"],
            "sigma": float(df["sigma"].iloc[0]) if "sigma" in df.columns
            else STATIC_PARAMS["sigma"],
        }
        t, R_norm, OCP_norm, Q = data_tensors(df, stats)
        return t, R_norm, OCP_norm, Q, stats, static

    def train(self, epochs: int = 5001, lr: float = 1e-3,
              lambda_phys: float = 10.0, lambda_z: float = 1e-3,
              hidden_width: int = 64, seed: int = SEED,
              record_interval: int = 10, save_artifacts: bool = True
              ) -> Tuple[BioSensorPINN, pd.DataFrame, Dict]:
        set_seed(seed)
        t_train, R_train, OCP_train, Q_train, stats, static = self.prepare_data()

        model = BioSensorPINN(hidden_width=hidden_width)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        params = {**static, "lambda_phys": lambda_phys, "lambda_z": lambda_z}

        best_loss = float("inf")
        best_model_path = self.save_dir / "biosensor_pinn_model_best.pth"
        final_model_path = self.save_dir / "biosensor_pinn_model.pth"
        history: List[Dict] = []

        if save_artifacts:
            print(f"\nTraining PINN (seed={seed}, epochs={epochs}, "
                  f"width={hidden_width}, lr={lr:g}, lambda_phys={lambda_phys:g})")

        metrics: Dict[str, float] = {}
        for epoch in range(epochs):
            loss, metrics = compute_pinn_loss(
                model, t_train, R_train, OCP_train, Q_train, stats, params
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if save_artifacts and loss.item() < best_loss:
                best_loss = loss.item()
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": best_loss,
                    "stats": stats,
                    "hidden_width": hidden_width,
                    "learned_D": metrics["D"],
                    "learned_Qc": metrics["Qc"],
                    "learned_delta_t": metrics["delta_t"],
                }, best_model_path)

            if record_interval and epoch % record_interval == 0:
                history.append({"epoch": epoch, **metrics})

            if save_artifacts and epoch % 500 == 0:
                message = (
                    f"Epoch {epoch:4d} | Total: {metrics['total_loss']:.4f} | "
                    f"Data: {metrics['data_loss']:.5f} | Cottrell: {metrics['cottrell_loss']:.5f} | "
                    f"Phase: {metrics['phase_loss']:.5f} | Deriv: {metrics['deriv_loss']:.5f} | "
                    f"D: {metrics['D']:.2e} cm2/s | Qc: {metrics['Qc']:.4f} mC"
                )
                print(message)
                self.logger.info(message)

        history_df = pd.DataFrame(history)

        if save_artifacts:
            history_df.to_csv(self.save_dir / "pinn_loss_history.csv", index=False)
            with open(self.save_dir / "training_history.json", "w", encoding="utf-8") as handle:
                json.dump(history_df.to_dict(orient="list"), handle, indent=4)
            torch.save({
                "epoch": epochs - 1,
                "model_state_dict": model.state_dict(),
                "final_loss": metrics["total_loss"],
                "stats": stats,
                "hidden_width": hidden_width,
                "learned_D": metrics["D"],
                "learned_Qc": metrics["Qc"],
                "learned_delta_t": metrics["delta_t"],
            }, final_model_path)
            print(f"[ok] best loss {best_loss:.4f} | checkpoints and loss history "
                  f"in {self.save_dir}")

        return model, history_df, stats


# ===========================================================================
# 4. Transition-point analysis
# ===========================================================================
class PiercePointAnalyzer:
    """Locate the percolation transition from a trained model."""

    def __init__(self, model_path: Optional[Path] = None,
                 data_path: Path = PROCESSED_CSV,
                 model: Optional[BioSensorPINN] = None,
                 stats: Optional[Dict] = None):
        self.model_path = Path(model_path) if model_path else None
        self.data_path = Path(data_path)
        self.model = model
        self.stats = stats

    def find_pierce_point(self, t_range: Optional[Tuple[float, float]] = None,
                          num_points: int = 2000) -> Dict[str, float]:
        if self.model is None:
            self.model, self.stats = load_pinn_checkpoint(self.model_path)

        data = pd.read_csv(self.data_path)
        if t_range is None:
            t_min, t_max = float(data["Time"].min()), float(data["Time"].max())
        else:
            t_min, t_max = t_range

        t_fine = torch.linspace(t_min, t_max, num_points).view(-1, 1)
        with torch.no_grad():
            preds = self.model(t_fine)
            R_real = preds[:, 0].numpy() * self.stats["R_std"] + self.stats["R_mean"]

        t_np = t_fine.squeeze().numpy()
        dR_dt = np.gradient(R_real, t_np)
        max_idx = int(np.argmin(dR_dt))  # steepest impedance decay
        phys = self.model.get_physical_params()

        return {
            "t_crit": float(t_np[max_idx]),
            "Q_c_learned": phys["Qc"],
            "Q_interp_at_tcrit": float(
                np.interp(t_np[max_idx], data["Time"].values, data["Q_mC"].values)
            ),
            "R_c": float(R_real[max_idx]),
            "D_eff": phys["D"],
            "delta_t": phys["delta_t"],
            "dR_dt_max": float(-dR_dt[max_idx]),
        }

    @staticmethod
    def print_results(results: Dict[str, float]) -> None:
        print("\n" + "=" * 66)
        print("     Percolation transition node of the AuNP/rGO interface")
        print("=" * 66)
        print(f"  transition time        t_crit = {results['t_crit']:.2f} s")
        print(f"  learned threshold      Q_c    = {results['Q_c_learned']:.3f} mC "
              f"(interpolated Q = {results['Q_interp_at_tcrit']:.3f} mC)")
        print(f"  transition impedance   R_c    = {results['R_c']:.2f} Ohm")
        print(f"  apparent diffusivity   D_eff  = {results['D_eff']:.2e} cm2/s")
        print(f"  singularity regulator  |dt|   = {results['delta_t']:.4f} s")
        print(f"  max decay rate         |dZ/dt|= {results['dR_dt_max']:.4f} Ohm/s")
        print("=" * 66)


# ===========================================================================
# 5. Hyper-parameter and loss-weight sensitivity
# ===========================================================================
BASE_CONFIG = {"lambda_phys": 10.0, "lambda_z": 1e-3, "hidden_width": 64, "lr": 1e-3}
# (sweep label, training keyword, values to scan)
SWEEP_GRID = [
    ("lambda_phys", "lambda_phys", [1.0, 5.0, 10.0, 25.0, 50.0]),
    ("lambda_z", "lambda_z", [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]),
    ("hidden_width", "hidden_width", [32, 64, 128]),
    ("learning_rate", "lr", [1e-4, 1e-3, 1e-2]),
]


class SensitivityAnalyzer:
    """Sweep the physics weights, network width and learning rate."""

    def __init__(self, data_path: Path = PROCESSED_CSV,
                 save_dir: Optional[Path] = None,
                 trainer: Optional[PINNTrainer] = None):
        self.data_path = Path(data_path)
        self.save_dir = Path(save_dir) if save_dir else RESULTS_DIR
        self.trainer = trainer or PINNTrainer(self.data_path, self.save_dir)

    def run_sensitivity_study(self, epochs: int = 5001, seed: int = SEED) -> pd.DataFrame:
        print("\nSensitivity study over lambda_phys, lambda_z, width and learning rate")
        records: List[Dict] = []

        for sweep_type, keyword, values in SWEEP_GRID:
            for value in values:
                config = {**BASE_CONFIG, keyword: value}
                model, _, stats = self.trainer.train(
                    epochs=epochs, seed=seed, record_interval=0,
                    save_artifacts=False, **config
                )
                result = PiercePointAnalyzer(
                    data_path=self.data_path, model=model, stats=stats
                ).find_pierce_point()
                records.append({
                    "sweep_type": sweep_type,
                    "param_value": value,
                    **config,
                    "t_crit": result["t_crit"],
                    "D_eff": result["D_eff"],
                    "Q_c": result["Q_c_learned"],
                })
                print(f"  {sweep_type:<13s} = {value:<8g} -> t_crit = {result['t_crit']:.4f} s")

        sens_df = pd.DataFrame(records)
        out_csv = self.save_dir / "pinn_sensitivity_results.csv"
        sens_df.to_csv(out_csv, index=False)
        print(f"[ok] sensitivity table written to {out_csv}")
        return sens_df


# ===========================================================================
# 6. Publication figures
# ===========================================================================
def _panel_label(ax, label: str, x: float = -0.17, y: float = 1.08) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=13.5,
            fontweight="bold", va="top", ha="left")


class PINNVisualizer:
    """Export Supporting Information Figure S1."""

    def __init__(self, model_path: Path = RESULTS_DIR / "biosensor_pinn_model_best.pth",
                 data_path: Path = PROCESSED_CSV):
        self.model_path = Path(model_path)
        self.data_path = Path(data_path)
        self.model: Optional[BioSensorPINN] = None
        self.stats: Optional[Dict] = None

    def plot_figure_s1_four_panel(self, history_df: pd.DataFrame,
                                  sens_df: Optional[pd.DataFrame],
                                  save_prefix: Path) -> None:
        """Four panels matching the Figure S1 caption:

        (a) total training loss vs epoch
        (b) individual data, Cottrell, phase-transition and derivative losses
        (c) sensitivity of t_crit to lambda_phys and lambda_Z
        (d) measured Z_real / OCP vs PINN predictions
        """
        if self.model is None:
            self.model, self.stats = load_pinn_checkpoint(self.model_path)

        df = pd.read_csv(self.data_path)
        t_fine = torch.linspace(
            float(df["Time"].min()), float(df["Time"].max()), 2000
        ).view(-1, 1)
        with torch.no_grad():
            preds_norm = self.model(t_fine)
            R_pred_real = preds_norm[:, 0].numpy() * self.stats["R_std"] + self.stats["R_mean"]
            OCP_pred_real = preds_norm[:, 1].numpy() * self.stats["OCP_std"] + self.stats["OCP_mean"]

        t_np = t_fine.squeeze().numpy()
        t_crit = float(t_np[np.argmin(np.gradient(R_pred_real, t_np))])

        fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.8), dpi=300)
        plt.subplots_adjust(hspace=0.38, wspace=0.32, left=0.085, right=0.915,
                            top=0.92, bottom=0.09)
        epochs = history_df["epoch"].values

        # ---------------- (a) total loss ----------------
        ax_a = axes[0, 0]
        ax_a.semilogy(epochs, np.maximum(history_df["total_loss"].values, 1e-12),
                      color=C_BLUE, linewidth=1.8,
                      label=r"Total objective ($\mathcal{L}_{\mathrm{total}}$)")
        ax_a.set_yticks([0.25, 0.5, 1.0, 2.0, 5.0, 10.0])
        ax_a.get_yaxis().set_major_formatter(ScalarFormatter())
        ax_a.set_xlabel("Training Epoch", fontsize=11.0, fontweight="bold")
        ax_a.set_ylabel("Total Loss (log scale)", fontsize=11.0, fontweight="bold")
        ax_a.tick_params(labelsize=9.8)
        ax_a.legend(fontsize=9.2, loc="upper right", frameon=True,
                    facecolor="white", edgecolor=C_EDGE)
        _panel_label(ax_a, "(a)")

        # ---------------- (b) loss components ----------------
        ax_b = axes[0, 1]
        components = [
            ("data_loss", C_BLUE, "-", r"Data fidelity ($\mathcal{L}_{\mathrm{data}}$)"),
            ("cottrell_loss", C_RED, "-", r"Cottrell transport ($\mathcal{L}_{\mathrm{Cottrell}}$)"),
            ("phase_loss", C_TEAL, "-", r"Phase transition ($\mathcal{L}_{\mathrm{phase}}$)"),
            ("deriv_loss", C_AMBER, "--", r"Smoothness ($\mathcal{L}_{\mathrm{deriv}}$)"),
        ]
        for column, colour, style, label in components:
            ax_b.semilogy(epochs, np.maximum(history_df[column].values, 1e-12),
                          color=colour, linestyle=style,
                          linewidth=1.5 if style == "--" else 1.6, label=label)
        ax_b.set_xlabel("Training Epoch", fontsize=11.0, fontweight="bold")
        ax_b.set_ylabel("Component Loss (log scale)", fontsize=11.0, fontweight="bold")
        ax_b.tick_params(labelsize=9.8)
        ax_b.legend(fontsize=8.5, loc="upper right", frameon=True,
                    facecolor="white", edgecolor=C_EDGE)
        _panel_label(ax_b, "(b)")

        # ---------------- (c) sensitivity of t_crit ----------------
        ax_c = axes[1, 0]
        if sens_df is None or len(sens_df) == 0:
            ax_c.text(0.5, 0.5, "sensitivity study not run", ha="center",
                      va="center", transform=ax_c.transAxes, fontsize=10.5)
            ax_c.set_xticks([])
            ax_c.set_yticks([])
        else:
            sub_phys = sens_df[sens_df["sweep_type"] == "lambda_phys"]
            sub_z = sens_df[sens_df["sweep_type"] == "lambda_z"]
            line_phys = ax_c.semilogx(
                sub_phys["param_value"], sub_phys["t_crit"], "-o", color=C_BLUE,
                linewidth=1.7, markersize=6.0,
                label=r"Sweep $\lambda_{\mathrm{phys}} \in [1, 50]$ ($\lambda_Z = 10^{-3}$)")
            ax_c.set_xlabel(r"Physics Weight $\lambda_{\mathrm{phys}}$", fontsize=11.0,
                            fontweight="bold", color=C_BLUE)
            ax_c.set_ylabel(r"Predicted Transition Time $t_{\mathrm{crit}}$ (s)",
                            fontsize=11.0, fontweight="bold")
            ax_c.set_ylim(*TCRIT_YLIM)
            ax_c.tick_params(axis="x", colors=C_BLUE, labelsize=9.8)
            ax_c.tick_params(axis="y", labelsize=9.8)

            ax_c_top = ax_c.twiny()
            line_z = ax_c_top.semilogx(
                sub_z["param_value"], sub_z["t_crit"], "--s", color=C_RED,
                linewidth=1.6, markersize=5.5,
                label=(r"Sweep $\lambda_Z \in [10^{-4}, 10^{-2}]$ "
                       r"($\lambda_{\mathrm{phys}} = 10$)"))
            ax_c_top.set_xlabel(r"Derivative Weight $\lambda_Z$", fontsize=10.5,
                                fontweight="bold", color=C_RED, labelpad=5)
            ax_c_top.tick_params(axis="x", colors=C_RED, labelsize=9.5)
            ax_c.legend([line_phys[0], line_z[0]],
                        [line_phys[0].get_label(), line_z[0].get_label()],
                        fontsize=8.0, loc="lower left", frameon=True,
                        facecolor="white", edgecolor=C_EDGE)
        _panel_label(ax_c, "(c)", x=-0.20, y=1.15)

        # ---------------- (d) measurement vs prediction ----------------
        ax_d = axes[1, 1]
        p1 = ax_d.scatter(df["Time"], df["Z_real"], color=C_BLUE, s=38, zorder=4,
                          label=r"Exp. $Z_{\mathrm{real}}$")
        p2, = ax_d.plot(t_np, R_pred_real, color=C_BLUE, linewidth=1.8, zorder=3,
                        label=r"PINN $Z_{\mathrm{real}}$")
        ax_d.axvline(t_crit, color=C_GREY, linestyle="--", linewidth=1.1, zorder=2)
        ax_d.set_xlabel(r"Deposition Time $t$ (s)", fontsize=11.0, fontweight="bold")
        ax_d.set_ylabel(r"Real Impedance $Z_{\mathrm{real}}$ ($\Omega$)", fontsize=11.0,
                        fontweight="bold", color=C_BLUE)
        ax_d.tick_params(axis="y", colors=C_BLUE, labelsize=9.8)
        ax_d.tick_params(axis="x", labelsize=9.8)

        ax_d_r = ax_d.twinx()
        p3 = ax_d_r.scatter(df["Time"], df["OCP"], marker="s", facecolors="white",
                            edgecolors=C_RED, linewidths=1.3, s=34, zorder=4,
                            label="Exp. OCP")
        p4, = ax_d_r.plot(t_np, OCP_pred_real, color=C_RED, linestyle="--",
                          linewidth=1.7, zorder=3, label="PINN OCP")
        ax_d_r.set_ylabel("Open-Circuit Potential OCP (V)", fontsize=11.0,
                          fontweight="bold", color=C_RED)
        ax_d_r.tick_params(axis="y", colors=C_RED, labelsize=9.8)

        handles = [p1, p2, p3, p4]
        ax_d.legend(handles, [handle.get_label() for handle in handles], fontsize=8.2,
                    loc="center right", frameon=True, facecolor="white", edgecolor=C_EDGE)
        _panel_label(ax_d, "(d)")

        save_prefix = Path(save_prefix)
        save_prefix.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(f"{save_prefix}.png", dpi=600, bbox_inches="tight", facecolor="white")
        plt.savefig(f"{save_prefix}.pdf", bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"[ok] Figure S1 written to {save_prefix.name}.png / .pdf")


# ===========================================================================
# 7. Training audit: gradient coupling, ablation, charge fit
# ===========================================================================
def audit_gradient_coupling_and_ablation(data_file: Path = PROCESSED_CSV,
                                         save_dir: Path = RESULTS_DIR,
                                         static_params: Optional[Dict] = None,
                                         trainer: Optional[PINNTrainer] = None) -> None:
    """Gradient coupling per loss term, lambda_phys ablation, Q(t) fit check."""
    static_params = static_params or STATIC_PARAMS
    print("\n" + "=" * 66)
    print("  Gradient coupling, Cottrell ablation and cumulative-charge fit")
    print("=" * 66)

    df = pd.read_csv(data_file)
    stats = normalisation_stats(df)
    t_obs, R_norm, OCP_norm, Q_obs = data_tensors(df, stats)
    params = {**static_params, "lambda_phys": 10.0, "lambda_z": 1e-3}

    # 1. gradient magnitude reaching the trunk and the physical parameters
    set_seed(SEED)
    probe = BioSensorPINN(64)
    for term in ("data", "cottrell", "phase", "deriv"):
        probe.zero_grad()
        t_in = t_obs.clone().detach().requires_grad_(True)
        terms = compute_loss_terms(probe, t_in, R_norm, OCP_norm, Q_obs, stats, params)
        terms[term].backward()
        trunk = sum(p.grad.abs().sum().item() for p in probe.net.parameters()
                    if p.grad is not None)
        log_d = probe.log_D.grad.abs().item() if probe.log_D.grad is not None else 0.0
        qc = probe.Qc.grad.abs().item() if probe.Qc.grad is not None else 0.0
        dt = probe.delta_t.grad.abs().item() if probe.delta_t.grad is not None else 0.0
        print(f"  Loss[{term:<8s}] grad -> MLP={trunk:.3e}, Qc={qc:.3e}, "
              f"log_D={log_d:.3e}, delta_t={dt:.3e}")

    # 2. ablating the Cottrell weight under otherwise identical conditions
    trainer = trainer or PINNTrainer(data_file, save_dir)
    fitted = None
    for lam in (0.0, 10.0, 50.0):
        model, _, stats_ab = trainer.train(
            epochs=5001, lr=1e-3, lambda_phys=lam, lambda_z=1e-3,
            hidden_width=64, seed=SEED, record_interval=0, save_artifacts=False
        )
        result = PiercePointAnalyzer(data_path=data_file, model=model,
                                     stats=stats_ab).find_pierce_point()
        print(f"  ablation lambda_phys={lam:4.1f} -> t_crit={result['t_crit']:.4f} s, "
              f"Qc={result['Q_c_learned']:.4f} mC, R_c={result['R_c']:.2f} Ohm, "
              f"D_eff={result['D_eff']:.3e} cm2/s, |dt|={result['delta_t']:.4f} s")
        if lam == 10.0:
            fitted = result

    if fitted is None:
        return

    # 3. measured cumulative charge vs the Cottrell integral, with residuals
    A_eff = static_params["A_base"] * static_params["sigma"]
    t_exp = df["Time"].values
    q_exp = df["Q_mC"].values
    q_pred = cottrell_charge_mC(t_exp, fitted["D_eff"], fitted["delta_t"], A_eff)
    residual = q_exp - q_pred
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    q_theory_at_tc = float(cottrell_charge_mC(fitted["t_crit"], fitted["D_eff"],
                                              fitted["delta_t"], A_eff))
    q_exp_at_tc = float(np.interp(fitted["t_crit"], t_exp, q_exp))
    print(f"\n  charge fit: RMSE = {rmse:.4f} mC | at t_crit = {fitted['t_crit']:.2f} s "
          f"Q_theory = {q_theory_at_tc:.3f} mC vs Q_interp = {q_exp_at_tc:.3f} mC "
          f"({abs(q_theory_at_tc - q_exp_at_tc) / q_exp_at_tc * 100:.2f} %)")

    t_dense = np.linspace(float(t_exp.min()), float(t_exp.max()), 300)
    q_dense = cottrell_charge_mC(t_dense, fitted["D_eff"], fitted["delta_t"], A_eff)

    fig_q, (ax_1, ax_2) = plt.subplots(1, 2, figsize=(7.4, 3.1), dpi=300,
                                       constrained_layout=True)
    ax_1.plot(t_exp, q_exp, "o", color=C_BLUE, markersize=5.5,
              label=r"Exp. $Q_{\mathrm{obs}}(t)$")
    ax_1.plot(t_dense, q_dense, "-", color="#CC0000", lw=1.8,
              label=r"Cottrell $Q_{\mathrm{theory}}(t)$")
    ax_1.axvline(fitted["t_crit"], color=C_GREY, ls="--", lw=1.1,
                 label=rf"$t_{{\mathrm{{crit}}}} = {fitted['t_crit']:.2f}\ \mathrm{{s}}$")
    ax_1.set_title("(e) Cumulative Charge Fit", fontsize=10, fontweight="bold", loc="left")
    ax_1.set_xlabel("Cumulative Active Time $t$ (s)", fontsize=9.5)
    ax_1.set_ylabel("Cumulative Charge $Q$ (mC)", fontsize=9.5)
    ax_1.legend(frameon=True, fontsize=7.8, loc="upper left")

    ax_2.axhline(0, color="black", ls="--", lw=1.0)
    ax_2.axhspan(-rmse, rmse, color="#E2E8F0", alpha=0.8,
                 label=f"+/-1 RMSE (+/-{rmse:.4f} mC)")
    ax_2.plot(t_exp, residual, "s-", color="#CC0000", lw=1.1, markersize=4.5,
              label=r"Residual ($Q_{\mathrm{obs}} - Q_{\mathrm{theory}}$)")
    ax_2.set_title("(f) Charge Fit Residuals", fontsize=10, fontweight="bold", loc="left")
    ax_2.set_xlabel("Cumulative Active Time $t$ (s)", fontsize=9.5)
    ax_2.set_ylabel("Residual (mC)", fontsize=9.5)
    ax_2.legend(frameon=True, fontsize=7.8, loc="best")

    png_path = Path(save_dir) / "Figure_S1_Charge_Fit_Diagnostics.png"
    pdf_path = Path(save_dir) / "Figure_S1_Charge_Fit_Diagnostics.pdf"
    fig_q.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.08)
    fig_q.savefig(pdf_path, dpi=600, bbox_inches="tight", pad_inches=0.08,
                  metadata={"CreationDate": None})
    plt.close(fig_q)
    print(f"[ok] charge-fit diagnostics written to {png_path.name} / {pdf_path.name}")


# ===========================================================================
# 8. Entry point
# ===========================================================================
def run(epochs: int = 5001, data_dir: Path = DATA_DIR, results_dir: Path = RESULTS_DIR,
        force_extract: bool = False, skip_sensitivity: bool = False,
        skip_audit: bool = False) -> Dict:
    """Run the full workflow and return the main artefacts."""
    data_file = Path(data_dir) / "processed" / PROCESSED_CSV.name
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(results_dir / "pinn_training.log")

    print("=" * 66)
    print("  PINN workflow - AuNP electrodeposition on the HER2 aptasensor")
    print("=" * 66)

    # 1. processed training table
    if force_extract or not data_file.exists():
        print("\n[1/6] extracting the training table")
        data = DataExtractor(Path(data_dir) / "raw").extract_segment_data(
            num_segments=10, out_path=data_file
        )
    else:
        print(f"\n[1/6] using existing table {data_file}")
        data = pd.read_csv(data_file)

    # 2. main training run
    print(f"\n[2/6] training the main model ({epochs} epochs)")
    trainer = PINNTrainer(data_file, save_dir=results_dir, logger=logger)
    model, history_df, _ = trainer.train(
        epochs=epochs, lr=1e-3, lambda_phys=10.0, lambda_z=1e-3,
        hidden_width=64, seed=SEED, record_interval=max(1, epochs // 500),
        save_artifacts=True
    )

    # 3. transition point of the trained model
    print("\n[3/6] locating the percolation transition")
    best_model = results_dir / "biosensor_pinn_model_best.pth"
    pierce = PiercePointAnalyzer(model_path=best_model, data_path=data_file)
    pierce_results = pierce.find_pierce_point()
    pierce.print_results(pierce_results)

    # 4. sensitivity study
    sens_df: Optional[pd.DataFrame] = None
    if skip_sensitivity:
        print("\n[4/6] sensitivity study skipped")
    else:
        print(f"\n[4/6] sensitivity study ({epochs} epochs per sweep)")
        sens_df = SensitivityAnalyzer(data_file, results_dir, trainer).run_sensitivity_study(
            epochs=epochs, seed=SEED
        )

    # 5. Figure S1
    print("\n[5/6] rendering Figure S1")
    PINNVisualizer(best_model, data_file).plot_figure_s1_four_panel(
        history_df, sens_df, results_dir / "Figure_S1_PINN_Training_and_Sensitivity"
    )

    # 6. audit
    if skip_audit:
        print("\n[6/6] audit skipped")
    else:
        print("\n[6/6] audit")
        audit_gradient_coupling_and_ablation(data_file, results_dir, STATIC_PARAMS, trainer)

    print("\n" + "=" * 66)
    print(f"  done - artefacts in {results_dir}")
    print("=" * 66)
    return {"model": model, "pierce_point": pierce_results,
            "history": history_df, "sensitivity": sens_df, "data": data}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=5001,
                        help="training epochs for every run (default: 5001)")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR,
                        help="folder holding raw/ and processed/ (default: ./data)")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                        help="output folder (default: ./results)")
    parser.add_argument("--force-extract", action="store_true",
                        help="rebuild the training table from data/raw even if it exists")
    parser.add_argument("--skip-sensitivity", action="store_true",
                        help="skip the four hyper-parameter sweeps")
    parser.add_argument("--skip-audit", action="store_true",
                        help="skip the gradient/ablation audit")
    parser.add_argument("--quick", action="store_true",
                        help="smoke test: 300 epochs, no audit")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> Dict:
    args = parse_args(argv)
    if args.quick:
        args.epochs = 300
        args.skip_audit = True
    return run(epochs=args.epochs, data_dir=args.data_dir, results_dir=args.results_dir,
               force_extract=args.force_extract, skip_sensitivity=args.skip_sensitivity,
               skip_audit=args.skip_audit)


if __name__ == "__main__":
    main()
