#!/usr/bin/env python3
"""Agent-based simulation for the tri-token imaginary case study."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCENARIOS = ("single_token", "tri_no_feedback", "tri_feedback")
SCENARIO_LABELS = {
    "single_token": "Single-token",
    "tri_no_feedback": "Tri-token (No feedback)",
    "tri_feedback": "Tri-token (Feedback)",
}
METRIC_LABELS = {
    "active_mass": "Active governance mass",
    "hhi": "Delegate concentration H",
    "gas_uni": "Gas cost (UNI units)",
    "gas_uni_vol": "Gas-cost volatility (UNI units)",
    "uni_price": "UNI price level",
    "unc_price": "UNC price level",
    "premium_uc": "UNI-UNC price premium",
    "uni_ret_vol": "UNI return volatility",
    "unc_ret_vol": "UNC return volatility",
    "rho_rev": "Revenue-backing ratio",
    "abs_delta11": "Abs. 1:1 passthrough error",
    "abs_delta_burn": "Abs. burn-split error",
}


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable logistic link."""
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def weighted_hhi(delegate_ids: np.ndarray, weights: np.ndarray, n_delegates: int) -> float:
    """Herfindahl concentration on delegate-weighted governance mass."""
    total = float(weights.sum())
    if total <= 0.0:
        return float("nan")
    shares = np.bincount(delegate_ids, weights=weights, minlength=n_delegates) / total
    return float(np.square(shares).sum())


def simulate_scenario(
    scenario: str,
    seed: int,
    n_holders: int,
    n_delegates: int,
    t_steps: int,
) -> dict[str, np.ndarray]:
    """Run one simulation path for a scenario.

    The tri-token branch uses bounded-rational utility choices:
    agents choose between feasible states via soft comparisons of
    state utilities instead of fixed hazard rates.
    """
    rng = np.random.default_rng(seed)

    holdings = rng.lognormal(mean=0.0, sigma=1.0, size=n_holders)
    holdings = holdings / holdings.sum()
    delegates = rng.integers(0, n_delegates, size=n_holders)
    delegate_quality = rng.uniform(0.2, 1.0, size=n_delegates)
    liquidity_pref = rng.beta(2.0, 2.0, size=n_holders)
    governance_pref = rng.beta(2.1, 1.9, size=n_holders)
    utility_pref = rng.beta(1.9, 2.1, size=n_holders)
    risk_aversion = rng.beta(2.2, 2.0, size=n_holders)
    decision_temp = 0.35 + 0.45 * liquidity_pref
    learning_rate = rng.uniform(0.05, 0.20, size=n_holders)
    social_weight = rng.uniform(0.25, 0.75, size=n_holders)
    behavioral_bias = rng.normal(0.0, 0.04, size=n_holders)
    state = np.zeros(n_holders, dtype=np.int8)  # 0=UNI, 1=UNG, 2=UNC dominant
    value_u = rng.normal(0.0, 0.03, size=n_holders)
    value_g = rng.normal(0.0, 0.03, size=n_holders)
    value_c = rng.normal(0.0, 0.03, size=n_holders)
    exp_ret_u_i = np.zeros(n_holders)
    exp_ret_c_i = np.zeros(n_holders)

    p_u = 1.0
    p_c = 0.82
    i_g = 0.021 if scenario == "single_token" else 0.020
    o_c = 0.0
    h_prev = 0.30
    vol_u = 0.020
    vol_c = 0.024
    exp_ret_u = 0.0
    exp_ret_c = 0.0
    gas_expect = 1.0
    delegate_signal = np.full(n_delegates, 0.35)

    metrics = {
        "active_mass": np.full(t_steps, np.nan),
        "hhi": np.full(t_steps, np.nan),
        "gas_uni": np.full(t_steps, np.nan),
        "rho_rev": np.full(t_steps, np.nan),
        "delta_11": np.full(t_steps, np.nan),
        "delta_burn": np.full(t_steps, np.nan),
        "premium_uc": np.full(t_steps, np.nan),
        "p_u": np.full(t_steps, np.nan),
        "p_c": np.full(t_steps, np.nan),
        "ret_u": np.full(t_steps, np.nan),
        "ret_c": np.full(t_steps, np.nan),
        "vol_u": np.full(t_steps, np.nan),
        "vol_c": np.full(t_steps, np.nan),
    }

    for t in range(t_steps):
        vote_window = 1.0 if 40 <= t <= 45 else 0.0
        gas_spike = 1.0 if 70 <= t <= 74 else 0.0
        liquidity_shock = -0.07 if 90 <= t <= 95 else 0.0

        if scenario == "single_token":
            q_i = delegate_quality[delegates]
            u_active = (
                1.1 * (18.0 * i_g)
                + 0.8 * q_i
                + 0.7 * vote_window
                - 0.7 * liquidity_pref
                - 0.4 * risk_aversion
                - 0.4 * h_prev
                + 0.3 * exp_ret_u
            )
            u_passive = 0.8 * liquidity_pref + 0.5 * risk_aversion + 0.3 * vol_u - 0.2 * exp_ret_u
            p_active = sigmoid((u_active - u_passive) / (0.55 + 0.45 * decision_temp))
            active = rng.random(n_holders) < p_active
            active_weights = holdings * active

            if vote_window > 0.0:
                top_delegate = int(
                    np.argmax(np.bincount(delegates, weights=active_weights, minlength=n_delegates))
                )
                movers = active & (rng.random(n_holders) < 0.30)
                delegates[movers] = top_delegate
                active_weights = holdings * active

            hhi = weighted_hhi(delegates, active_weights, n_delegates)
            active_mass = float(active_weights.sum())
            base_gas = max(
                0.05,
                1.1 + 0.22 * math.sin(2.0 * math.pi * t / 24.0) + 0.9 * gas_spike + rng.normal(0.0, 0.08),
            )
            gas_uni = base_gas * (1.18 + 0.70 * (0.0 if np.isnan(hhi) else hhi))
            payout = 18.0 * i_g * active_mass
            revenue = 0.15 + 0.22 * base_gas
            rho_rev = revenue / max(payout, 1e-6)
            delta11 = float("nan")
            delta_burn = float("nan")
            premium = float("nan")

            flow_u = active_mass - 0.35
            r_u = 0.001 + 0.05 * flow_u + vol_u * rng.normal(0.0, 1.0) + 0.008 * vote_window * rng.normal(0.0, 1.0)
            p_u = max(0.05, p_u * math.exp(r_u))
            vol_u = float(np.clip(0.010 + 0.55 * abs(r_u) + 0.004 * vote_window + 0.003 * gas_spike, 0.008, 0.12))
            exp_ret_u = 0.80 * exp_ret_u + 0.20 * r_u
            r_u_obs = r_u
            r_c_obs = float("nan")
            p_c_obs = float("nan")
        else:
            q_i = delegate_quality[delegates]
            peer_signal = delegate_signal[delegates]
            premium_norm = (p_u - p_c) / max(p_u, 1e-6)

            # Learned value estimates are blended with current fundamentals.
            score_u = (
                0.90 * liquidity_pref
                + 0.65 * exp_ret_u_i
                + 0.90 * value_u
                - 0.45 * vol_u
                - 0.15 * premium_norm
                + 0.20 * (state == 0)
                + behavioral_bias
            )
            score_g = (
                0.65 * governance_pref
                + 0.55 * (18.0 * i_g)
                + 0.55 * q_i
                + 0.38 * peer_signal
                + 1.00 * value_g
                - 0.60 * liquidity_pref
                - 0.35 * h_prev
                + 0.25 * vote_window
                + 0.20 * (state == 1)
            )
            score_c = (
                0.70 * utility_pref
                + 0.45 * gas_expect
                + 0.60 * exp_ret_c_i
                + 0.90 * value_c
                - 0.45 * vol_c
                - 0.35 * p_c
                - 0.15 * i_g
                + 0.20 * (state == 2)
            )

            to_g = np.zeros(n_holders, dtype=bool)
            to_c = np.zeros(n_holders, dtype=bool)
            to_u = np.zeros(n_holders, dtype=bool)

            u_idx = state == 0
            if np.any(u_idx):
                temp_u = 0.45 + 0.40 * decision_temp[u_idx]
                social_push = 0.65 * social_weight[u_idx] * (peer_signal[u_idx] - 0.35)
                prob_g = sigmoid((score_g[u_idx] - score_u[u_idx] + social_push) / temp_u)
                move = rng.random(np.sum(u_idx)) < prob_g
                idx = np.where(u_idx)[0]
                to_g[idx[move]] = True
                state[idx[move]] = 1

            g_idx = state == 1
            if np.any(g_idx):
                temp_g = 0.45 + 0.40 * decision_temp[g_idx]
                prob_c = sigmoid((score_c[g_idx] - score_g[g_idx] + 0.20 * gas_spike) / temp_g)
                move = rng.random(np.sum(g_idx)) < prob_c
                idx = np.where(g_idx)[0]
                to_c[idx[move]] = True
                state[idx[move]] = 2

            # Re-entry from UNC to UNI has additional friction.
            c_idx = state == 2
            if np.any(c_idx):
                temp_c = 0.45 + 0.40 * decision_temp[c_idx]
                friction = 0.35 + 0.25 * social_weight[c_idx]
                prob_u = sigmoid((score_u[c_idx] - score_c[c_idx] - friction) / temp_c)
                move = rng.random(np.sum(c_idx)) < prob_u
                idx = np.where(c_idx)[0]
                to_u[idx[move]] = True
                state[idx[move]] = 0

            u_to_g_mass = float(holdings[to_g].sum())
            g_to_c_mass = float(holdings[to_c].sum())
            c_to_u_mass = float(holdings[to_u].sum())

            g_idx = state == 1
            delegate_active_prob = np.clip(
                0.24 + 0.35 * peer_signal + 0.20 * q_i - 0.25 * np.maximum(peer_signal - 0.55, 0.0),
                0.0,
                1.0,
            )
            delegate_active = rng.random(n_holders) < delegate_active_prob
            gov_signal = (
                0.90 * value_g
                + 0.55 * (18.0 * i_g)
                + 0.40 * q_i
                + 0.20 * vote_window
                - 0.45 * liquidity_pref
                - 0.30 * h_prev
                - 0.20 * risk_aversion
            )
            passive_signal = 0.50 * value_u + 0.30 * liquidity_pref + 0.25 * risk_aversion + 0.20 * vol_u
            holder_active = rng.random(n_holders) < sigmoid(
                (gov_signal - passive_signal) / (0.55 + 0.45 * decision_temp)
            )
            active = g_idx & delegate_active & holder_active
            active_weights = holdings * active

            if vote_window > 0.0:
                top_delegate = int(
                    np.argmax(np.bincount(delegates, weights=active_weights, minlength=n_delegates))
                )
                # Keep coalition-shock intensity constant across tri-token variants,
                # so the only design difference is policy feedback activation.
                shock_share = 0.16
                movers = active & (rng.random(n_holders) < shock_share)
                delegates[movers] = top_delegate
                if scenario == "tri_feedback":
                    # Feedback regime includes delegate-diversification pressure.
                    diversify_share = float(np.clip(0.06 + 0.35 * max(h_prev - 0.08, 0.0), 0.0, 0.20))
                    diversify = active & (rng.random(n_holders) < diversify_share)
                    n_div = int(np.sum(diversify))
                    if n_div > 0:
                        delegates[diversify] = rng.integers(0, n_delegates, size=n_div)
                active_weights = holdings * active

            if scenario == "tri_feedback":
                # Additional anti-concentration routing toward underrepresented delegates.
                rebalance_share = float(np.clip(0.10 + 0.55 * max(h_prev - 0.08, 0.0), 0.0, 0.35))
                rebalancers = active & (rng.random(n_holders) < rebalance_share)
                n_reb = int(np.sum(rebalancers))
                if n_reb > 0:
                    delegate_mass = np.bincount(delegates, weights=active_weights, minlength=n_delegates)
                    target_prob = delegate_mass.max() - delegate_mass + 1e-8
                    target_prob = target_prob / target_prob.sum()
                    delegates[rebalancers] = rng.choice(n_delegates, size=n_reb, p=target_prob)
                    active_weights = holdings * active

            hhi = weighted_hhi(delegates, active_weights, n_delegates)
            active_mass = float(active_weights.sum())
            if np.isfinite(hhi):
                h_prev = hhi

            delegate_total = np.bincount(delegates, weights=holdings, minlength=n_delegates)
            delegate_active_mass = np.bincount(delegates, weights=active_weights, minlength=n_delegates)
            delegate_share = delegate_active_mass / np.maximum(delegate_total, 1e-8)
            delegate_signal = 0.75 * delegate_signal + 0.25 * delegate_share

            utility_mass = float(np.sum(holdings * (0.4 + 1.1 * utility_pref) * (state != 1)))
            activity = (
                0.85
                + 0.55 * utility_mass
                + 0.20 * math.sin(2.0 * math.pi * t / 24.0)
                + 1.0 * gas_spike
                + rng.normal(0.0, 0.08)
            )
            subsidy = max(0.0, 0.20 * o_c)
            g_t = max(0.05, 0.95 + 0.82 * activity - 0.42 * p_c + 0.58 * subsidy + rng.normal(0.0, 0.07))
            n_c = max(0.0, 0.72 * g_t + rng.normal(0.0, 0.03))

            theta_b, theta_x = 0.25, 0.45
            # Execution-layer noise is held constant across tri-token variants.
            seq_sd = 0.018
            burn_sd = 0.014

            r_u = theta_x * n_c * (1.0 + rng.normal(0.0, seq_sd))
            b_c = theta_b * n_c * (1.0 + rng.normal(0.0, burn_sd))
            delta11 = 0.0 if n_c <= 1e-8 else (r_u / (theta_x * n_c) - 1.0)
            delta_burn = 0.0 if n_c <= 1e-8 else (b_c / n_c - theta_b)

            payout = 18.0 * i_g * active_mass
            revenue = 0.55 * r_u + 0.08 * g_t
            rho_rev = revenue / max(payout, 1e-6)
            gas_uni = g_t * (p_c / max(p_u, 1e-6))

            net_u_flow = c_to_u_mass - u_to_g_mass + 0.05 * theta_x * n_c - 0.03 * max(0.0, p_u - 1.0)
            net_c_flow = g_to_c_mass - c_to_u_mass + 0.25 * g_t - 0.15 * theta_x * n_c + 0.04 * max(0.0, 0.9 - p_c)
            r_u_ret = (
                0.0008
                + 0.10 * net_u_flow
                - 0.03 * (p_u - 1.0)
                + vol_u * rng.normal(0.0, 1.0)
                + 0.006 * vote_window * rng.normal(0.0, 1.0)
            )
            r_c_ret = (
                0.0005
                + 0.12 * net_c_flow
                - 0.05 * (p_c - 0.8)
                + 0.03 * o_c
                + vol_c * rng.normal(0.0, 1.0)
                + liquidity_shock
            )

            p_u = max(0.10, p_u * math.exp(r_u_ret))
            p_c = max(0.15, p_c * math.exp(r_c_ret))
            p_c = min(p_c, p_u * 0.92)
            premium = p_u - p_c

            vol_u = float(np.clip(0.010 + 0.55 * abs(r_u_ret) + 0.004 * vote_window + 0.003 * gas_spike, 0.008, 0.12))
            vol_c = float(np.clip(0.012 + 0.60 * abs(r_c_ret) + 0.004 * gas_spike + 0.003 * abs(o_c), 0.010, 0.14))
            exp_ret_u = 0.80 * exp_ret_u + 0.20 * r_u_ret
            exp_ret_c = 0.80 * exp_ret_c + 0.20 * r_c_ret
            exp_ret_u_i = np.clip(
                0.88 * exp_ret_u_i + 0.12 * (r_u_ret + rng.normal(0.0, 0.010, size=n_holders)),
                -0.35,
                0.35,
            )
            exp_ret_c_i = np.clip(
                0.88 * exp_ret_c_i + 0.12 * (r_c_ret + rng.normal(0.0, 0.012, size=n_holders)),
                -0.40,
                0.40,
            )
            gas_expect = 0.80 * gas_expect + 0.20 * g_t

            realized_u = 0.70 * r_u_ret + 0.25 * liquidity_pref - 0.22 * vol_u + 0.10 * (state == 0)
            realized_g = (
                0.85 * (18.0 * i_g) * active.astype(float)
                + 0.30 * q_i
                + 0.10 * vote_window
                - 0.35 * liquidity_pref
                - 0.22 * h_prev
            )
            realized_c = 0.70 * r_c_ret + 0.25 * utility_pref + 0.20 * subsidy - 0.20 * (gas_uni / (1.0 + gas_expect))

            value_u *= 0.995
            value_g *= 0.995
            value_c *= 0.995
            u_idx = state == 0
            g_idx = state == 1
            c_idx = state == 2
            value_u[u_idx] = (1.0 - learning_rate[u_idx]) * value_u[u_idx] + learning_rate[u_idx] * realized_u[u_idx]
            value_g[g_idx] = (1.0 - learning_rate[g_idx]) * value_g[g_idx] + learning_rate[g_idx] * realized_g[g_idx]
            value_c[c_idx] = (1.0 - learning_rate[c_idx]) * value_c[c_idx] + learning_rate[c_idx] * realized_c[c_idx]

            if scenario == "tri_feedback":
                i_g = float(np.clip(i_g + 0.13 * (0.15 - active_mass), 0.010, 0.080))
                o_c = float(np.clip(o_c + 0.25 * (0.12 - premium), -0.60, 0.60))
            else:
                i_g = 0.022
                o_c = 0.0

            r_u_obs = r_u_ret
            r_c_obs = r_c_ret
            p_c_obs = p_c

        metrics["active_mass"][t] = active_mass
        metrics["hhi"][t] = hhi
        metrics["gas_uni"][t] = gas_uni
        metrics["rho_rev"][t] = rho_rev
        metrics["delta_11"][t] = delta11
        metrics["delta_burn"][t] = delta_burn
        metrics["premium_uc"][t] = premium
        metrics["p_u"][t] = p_u
        metrics["p_c"][t] = p_c_obs
        metrics["ret_u"][t] = r_u_obs
        metrics["ret_c"][t] = r_c_obs
        metrics["vol_u"][t] = vol_u
        metrics["vol_c"][t] = vol_c if np.isfinite(p_c_obs) else float("nan")

    metrics["abs_delta11"] = np.abs(metrics["delta_11"])
    metrics["abs_delta_burn"] = np.abs(metrics["delta_burn"])
    metrics["uni_price"] = metrics["p_u"]
    metrics["unc_price"] = metrics["p_c"]
    metrics["uni_ret_vol"] = metrics["ret_u"]
    metrics["unc_ret_vol"] = metrics["ret_c"]
    return metrics


def summarize_results(run_records: pd.DataFrame) -> pd.DataFrame:
    """Summarize runs with median and inter-decile ranges."""
    grouped = run_records.groupby(["scenario", "metric"])["value"]
    summary = grouped.agg(
        median="median",
        p10=lambda x: x.quantile(0.10),
        p90=lambda x: x.quantile(0.90),
    )
    return summary.reset_index()


def format_stat(med: float, p10: float, p90: float) -> str:
    """Format summary cell as median [p10, p90]."""
    if np.isnan(med):
        return "--"
    return f"{med:.3f} [{p10:.3f}, {p90:.3f}]"


def write_tables(summary: pd.DataFrame, output_dir: Path) -> None:
    """Write CSV/Markdown/LaTeX summary tables."""
    summary.to_csv(output_dir / "abm_summary.csv", index=False)

    rows = []
    metric_order = [
        "active_mass",
        "hhi",
        "gas_uni",
        "gas_uni_vol",
        "uni_price",
        "unc_price",
        "premium_uc",
        "uni_ret_vol",
        "unc_ret_vol",
        "rho_rev",
        "abs_delta11",
        "abs_delta_burn",
    ]
    for metric in metric_order:
        row = {"Metric": METRIC_LABELS[metric]}
        for scenario in SCENARIOS:
            subset = summary[(summary["scenario"] == scenario) & (summary["metric"] == metric)]
            if subset.empty:
                row[SCENARIO_LABELS[scenario]] = "--"
            else:
                r = subset.iloc[0]
                row[SCENARIO_LABELS[scenario]] = format_stat(r["median"], r["p10"], r["p90"])
        rows.append(row)
    table_df = pd.DataFrame(rows)
    table_df.to_csv(output_dir / "abm_table.csv", index=False)
    md_lines = [
        "| Metric | Single-token | Tri-token (No feedback) | Tri-token (Feedback) |",
        "|---|---:|---:|---:|",
    ]
    for _, row in table_df.iterrows():
        md_lines.append(
            f"| {row['Metric']} | {row['Single-token']} | {row['Tri-token (No feedback)']} | {row['Tri-token (Feedback)']} |"
        )
    (output_dir / "abm_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    latex_lines = [
        "\\begin{table}[t]",
        "    \\centering",
        "    \\small",
        "    \\begin{tabular}{p{3.2cm}p{2.8cm}p{2.8cm}p{2.8cm}}",
        "    \\hline",
        "    Metric & Single-token & Tri-token (No feedback) & Tri-token (Feedback) \\\\",
        "    \\hline",
    ]
    for _, row in table_df.iterrows():
        latex_lines.append(
            f"    {row['Metric']} & {row['Single-token']} & {row['Tri-token (No feedback)']} & {row['Tri-token (Feedback)']} \\\\"
        )
    latex_lines.extend(
        [
            "    \\hline",
            "    \\end{tabular}",
            "    \\caption{Agent-based simulation summary. Entries are median [10th, 90th percentile] over repeated seeds.}",
            "    \\label{tab:abm_summary}",
            "\\end{table}",
        ]
    )
    (output_dir / "abm_table.tex").write_text("\n".join(latex_lines) + "\n", encoding="utf-8")


def plot_core_paths(time_series: dict[str, dict[str, np.ndarray]], output_dir: Path) -> None:
    """Plot median and inter-decile time paths for key outcomes."""
    metrics = [
        ("active_mass", "Active governance mass"),
        ("hhi", "Delegate concentration H"),
        ("gas_uni", "Gas cost (UNI units)"),
        ("rho_rev", "Revenue-backing ratio"),
    ]
    colors = {
        "single_token": "#1f77b4",
        "tri_no_feedback": "#ff7f0e",
        "tri_feedback": "#2ca02c",
    }
    t_steps = next(iter(next(iter(time_series.values())).values())).shape[1]
    x = np.arange(t_steps)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    axes = axes.flatten()
    for ax, (metric, title) in zip(axes, metrics):
        for scenario in SCENARIOS:
            mat = time_series[scenario][metric]
            p10 = np.nanquantile(mat, 0.10, axis=0)
            med = np.nanquantile(mat, 0.50, axis=0)
            p90 = np.nanquantile(mat, 0.90, axis=0)
            ax.plot(x, med, lw=1.6, color=colors[scenario], label=SCENARIO_LABELS[scenario])
            ax.fill_between(x, p10, p90, color=colors[scenario], alpha=0.15)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=8)
    for ax in axes[2:]:
        ax.set_xlabel("Simulation period")
    fig.tight_layout()
    fig.savefig(output_dir / "abm_core_paths.png", dpi=180)
    plt.close(fig)


def plot_compliance_paths(time_series: dict[str, dict[str, np.ndarray]], output_dir: Path) -> None:
    """Plot UNC settlement compliance diagnostics for tri-token scenarios."""
    metrics = [
        ("abs_delta11", "|1:1 passthrough error|"),
        ("abs_delta_burn", "|Burn-split error|"),
    ]
    tri_scenarios = ("tri_no_feedback", "tri_feedback")
    colors = {"tri_no_feedback": "#ff7f0e", "tri_feedback": "#2ca02c"}
    t_steps = next(iter(next(iter(time_series.values())).values())).shape[1]
    x = np.arange(t_steps)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharex=True)
    for ax, (metric, title) in zip(axes, metrics):
        for scenario in tri_scenarios:
            mat = time_series[scenario][metric]
            p10 = np.nanquantile(mat, 0.10, axis=0)
            med = np.nanquantile(mat, 0.50, axis=0)
            p90 = np.nanquantile(mat, 0.90, axis=0)
            ax.plot(x, med, lw=1.6, color=colors[scenario], label=SCENARIO_LABELS[scenario])
            ax.fill_between(x, p10, p90, color=colors[scenario], alpha=0.15)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Simulation period")
        ax.grid(alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "abm_compliance_paths.png", dpi=180)
    plt.close(fig)


def plot_price_paths(time_series: dict[str, dict[str, np.ndarray]], output_dir: Path) -> None:
    """Plot UNI/UNC price levels and conditional volatility paths."""
    colors = {
        "single_token": "#1f77b4",
        "tri_no_feedback": "#ff7f0e",
        "tri_feedback": "#2ca02c",
    }
    t_steps = next(iter(next(iter(time_series.values())).values())).shape[1]
    x = np.arange(t_steps)

    panels = [
        ("p_u", "UNI price", SCENARIOS),
        ("p_c", "UNC price", ("tri_no_feedback", "tri_feedback")),
        ("vol_u", "UNI volatility state", SCENARIOS),
        ("vol_c", "UNC volatility state", ("tri_no_feedback", "tri_feedback")),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    axes = axes.flatten()
    for ax, (metric, title, scenarios) in zip(axes, panels):
        plotted = False
        for scenario in scenarios:
            mat = time_series[scenario][metric]
            if np.isnan(mat).all():
                continue
            p10 = np.nanquantile(mat, 0.10, axis=0)
            med = np.nanquantile(mat, 0.50, axis=0)
            p90 = np.nanquantile(mat, 0.90, axis=0)
            ax.plot(x, med, lw=1.6, color=colors[scenario], label=SCENARIO_LABELS[scenario])
            ax.fill_between(x, p10, p90, color=colors[scenario], alpha=0.15)
            plotted = True
        if plotted:
            ax.legend(loc="upper right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
    for ax in axes[2:]:
        ax.set_xlabel("Simulation period")
    fig.tight_layout()
    fig.savefig(output_dir / "abm_price_paths.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tri-token ABM simulation.")
    parser.add_argument("--runs", type=int, default=120, help="Number of seeds per scenario.")
    parser.add_argument("--steps", type=int, default=120, help="Time steps per run.")
    parser.add_argument("--holders", type=int, default=5000, help="Number of holder agents.")
    parser.add_argument("--delegates", type=int, default=30, help="Number of delegate nodes.")
    parser.add_argument("--burn-in", type=int, default=40, help="Burn-in periods dropped for summary means.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("simulation/results"),
        help="Directory for generated outputs.",
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    run_rows: list[dict[str, object]] = []
    time_series: dict[str, dict[str, list[np.ndarray]]] = {
        scenario: {
            "active_mass": [],
            "hhi": [],
            "gas_uni": [],
            "rho_rev": [],
            "abs_delta11": [],
            "abs_delta_burn": [],
            "p_u": [],
            "p_c": [],
            "vol_u": [],
            "vol_c": [],
            "premium_uc": [],
        }
        for scenario in SCENARIOS
    }

    for scenario in SCENARIOS:
        for run_idx in range(args.runs):
            sim = simulate_scenario(
                scenario=scenario,
                seed=10_000 + run_idx,
                n_holders=args.holders,
                n_delegates=args.delegates,
                t_steps=args.steps,
            )
            for metric in time_series[scenario]:
                time_series[scenario][metric].append(sim[metric])

            for metric in METRIC_LABELS:
                if metric in {"gas_uni_vol", "uni_ret_vol", "unc_ret_vol"}:
                    source_metric = {
                        "gas_uni_vol": "gas_uni",
                        "uni_ret_vol": "ret_u",
                        "unc_ret_vol": "ret_c",
                    }[metric]
                    series = sim[source_metric][args.burn_in :]
                    value = float("nan") if np.isnan(series).all() else float(np.nanstd(series))
                else:
                    series = sim[metric][args.burn_in :]
                    value = float("nan") if np.isnan(series).all() else float(np.nanmean(series))
                run_rows.append(
                    {
                        "scenario": scenario,
                        "run": run_idx,
                        "metric": metric,
                        "value": value,
                    }
                )

    run_df = pd.DataFrame(run_rows)
    run_df.to_csv(output_dir / "abm_run_metrics.csv", index=False)

    for scenario in SCENARIOS:
        for metric in time_series[scenario]:
            time_series[scenario][metric] = np.vstack(time_series[scenario][metric])

    summary = summarize_results(run_df)
    write_tables(summary, output_dir)
    plot_core_paths(time_series, output_dir)
    plot_compliance_paths(time_series, output_dir)
    plot_price_paths(time_series, output_dir)

    print(f"Saved outputs to: {output_dir}")
    print(f"Summary table: {output_dir / 'abm_table.md'}")
    print(f"Core plot: {output_dir / 'abm_core_paths.png'}")
    print(f"Price plot: {output_dir / 'abm_price_paths.png'}")


if __name__ == "__main__":
    main()
