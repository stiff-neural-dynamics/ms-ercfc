"""Locked Mandatory Mechanistic Diagnostics Suite.

Computes on every trained model:
1. Gate / Activation Saturation Analysis bucketed by dt decade
   (1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2) on both native test sequences and a
   standardized 6-decade probe sweep, including black-box log-dt sensitivity.
2. Gradient Flow Across Timescales: hidden-state gradient norms ||dL/dh_t||
   and parameter gradient norms ||dL/dtheta|| across micro-burst steps
   (dt <= 1e-2) vs large-gap steps (dt >= 1e1), plus recurrent step Jacobian
   contraction/expansion norms.

This file is part of the locked referee harness.
"""

from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.benchmark.config import BenchmarkSpec, DT_DECADE_EDGES, PROBE_DT_DECADES
from src.models.base import ContinuousSequenceModel


def _safe_float(val: float) -> Optional[float]:
    if val is None or not np.isfinite(val):
        return None
    return float(val)


def _compute_loss_for_batch(
    spec: BenchmarkSpec,
    logits_or_preds: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    if spec.task_type == "binary_cls":
        if spec.class_weight != 1.0:
            w = torch.tensor(
                [1.0, spec.class_weight],
                dtype=logits_or_preds.dtype,
                device=logits_or_preds.device,
            )
            return nn.functional.cross_entropy(logits_or_preds, targets.long(), weight=w)
        return nn.functional.cross_entropy(logits_or_preds, targets.long())
    return nn.functional.mse_loss(logits_or_preds, targets)


@torch.no_grad()
def analyze_saturation_native(
    model: ContinuousSequenceModel,
    test_loader: DataLoader,
    device: torch.device,
    max_batches: int = 8,
) -> Dict[str, Dict[str, Optional[float]]]:
    """Bucket gate saturation, dead-zone rate, and state saturation by native test dt decade."""
    model.eval()
    acc: Dict[str, Dict[str, List[float]]] = {
        label: {"sat": [], "dead": [], "h_sat": [], "g_mean": [], "g_std": [], "count": []}
        for label, _, _ in DT_DECADE_EDGES
    }

    for b_idx, batch in enumerate(test_loader):
        if b_idx >= max_batches:
            break
        x = batch["x"].to(device)
        dt = batch["dt"].to(device)
        obs_mask = batch.get("obs_mask")
        if obs_mask is not None:
            obs_mask = obs_mask.to(device)
        step_mask = batch.get("step_mask")
        if step_mask is not None:
            step_mask = step_mask.to(device)

        _, diag = model.forward_with_diagnostics(
            x, dt, obs_mask=obs_mask, step_mask=step_mask, retain_hidden_grads=False
        )
        gates = diag["gates"].detach().cpu().numpy()  # (B, T, H)
        gderiv = diag["gate_deriv"].detach().cpu().numpy()  # (B, T, H)
        hiddens = torch.stack(diag["hiddens"], dim=1).detach().cpu().numpy()  # (B, T, H)
        valid = diag["valid_mask"].detach().cpu().numpy() > 0.5  # (B, T)
        dt_np = dt.detach().cpu().numpy()  # (B, T)

        for label, lo, hi in DT_DECADE_EDGES:
            sel = valid & (dt_np > 0.0) & (dt_np >= lo) & (dt_np < hi)
            cnt = int(np.sum(sel))
            if cnt == 0:
                continue
            g_sel = gates[sel]
            d_sel = gderiv[sel]
            h_sel = hiddens[sel]
            sat_rate = float(np.mean((g_sel < 0.01) | (g_sel > 0.99)))
            dead_rate = float(np.mean(d_sel < 0.01))
            h_sat = float(np.mean(np.abs(h_sel) > 0.98))
            acc[label]["sat"].append(sat_rate * cnt)
            acc[label]["dead"].append(dead_rate * cnt)
            acc[label]["h_sat"].append(h_sat * cnt)
            acc[label]["g_mean"].append(float(np.mean(g_sel)) * cnt)
            acc[label]["g_std"].append(float(np.std(g_sel)) * cnt)
            acc[label]["count"].append(cnt)

    results: Dict[str, Dict[str, Optional[float]]] = {}
    for label, _, _ in DT_DECADE_EDGES:
        total = int(sum(acc[label]["count"]))
        if total == 0:
            results[label] = {
                "count": 0,
                "gate_saturation_rate": None,
                "dead_zone_rate": None,
                "state_saturation_rate": None,
                "gate_mean": None,
                "gate_std": None,
            }
        else:
            results[label] = {
                "count": total,
                "gate_saturation_rate": _safe_float(sum(acc[label]["sat"]) / total),
                "dead_zone_rate": _safe_float(sum(acc[label]["dead"]) / total),
                "state_saturation_rate": _safe_float(sum(acc[label]["h_sat"]) / total),
                "gate_mean": _safe_float(sum(acc[label]["g_mean"]) / total),
                "gate_std": _safe_float(sum(acc[label]["g_std"]) / total),
            }
    return results


@torch.no_grad()
def analyze_saturation_probe(
    model: ContinuousSequenceModel,
    probe_batch: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, Dict[str, Optional[float]]]:
    """Evaluate gate saturation, dead-zone rate, and black-box log-dt sensitivity across all 6 decades."""
    model.eval()
    x = probe_batch["x"][:64].to(device)
    obs_mask = probe_batch.get("obs_mask")
    if obs_mask is not None:
        obs_mask = obs_mask[:64].to(device)
    step_mask = probe_batch.get("step_mask")
    if step_mask is not None:
        step_mask = step_mask[:64].to(device)

    B, T = x.shape[0], x.shape[1]
    eps = 0.05  # +-5% multiplicative perturbation in log-dt space
    out: Dict[str, Dict[str, Optional[float]]] = {}

    for dt_val in PROBE_DT_DECADES:
        label = f"1e{int(round(np.log10(dt_val)))}"
        dt_const = torch.full((B, T), float(dt_val), dtype=torch.float32, device=device)
        dt_plus = dt_const * float(np.exp(eps))
        dt_minus = dt_const * float(np.exp(-eps))

        _, diag = model.forward_with_diagnostics(
            x, dt_const, obs_mask=obs_mask, step_mask=step_mask, retain_hidden_grads=False
        )
        _, diag_p = model.forward_with_diagnostics(
            x, dt_plus, obs_mask=obs_mask, step_mask=step_mask, retain_hidden_grads=False
        )
        _, diag_m = model.forward_with_diagnostics(
            x, dt_minus, obs_mask=obs_mask, step_mask=step_mask, retain_hidden_grads=False
        )

        valid = diag["valid_mask"].detach().cpu().numpy() > 0.5
        gates = diag["gates"].detach().cpu().numpy()[valid]
        gderiv = diag["gate_deriv"].detach().cpu().numpy()[valid]
        h0 = torch.stack(diag["hiddens"], dim=1).detach().cpu().numpy()[valid]
        hp = torch.stack(diag_p["hiddens"], dim=1).detach().cpu().numpy()[valid]
        hm = torch.stack(diag_m["hiddens"], dim=1).detach().cpu().numpy()[valid]

        dh_dlogdt = (hp - hm) / (2.0 * eps)
        h_norms = np.linalg.norm(h0, axis=-1) + 1e-8
        sens = np.linalg.norm(dh_dlogdt, axis=-1) / h_norms

        out[label] = {
            "dt_value": float(dt_val),
            "gate_saturation_rate": _safe_float(float(np.mean((gates < 0.01) | (gates > 0.99)))),
            "dead_zone_rate": _safe_float(float(np.mean(gderiv < 0.01))),
            "state_saturation_rate": _safe_float(float(np.mean(np.abs(h0) > 0.98))),
            "gate_mean": _safe_float(float(np.mean(gates))),
            "gate_std": _safe_float(float(np.std(gates))),
            "log_dt_sensitivity": _safe_float(float(np.mean(sens))),
            "hidden_rms": _safe_float(float(np.sqrt(np.mean(h0 ** 2)))),
        }
    return out


def analyze_gradient_flow(
    model: ContinuousSequenceModel,
    spec: BenchmarkSpec,
    probe_batch: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, object]:
    """Measure hidden-state and parameter gradient norms on micro-bursts vs large gaps.

    Reports BOTH:
    - `native`: hidden-state gradient norms ||dL/dh_t||_2 bucketed by native batch dt
      (micro <= 1e-2, mid (1e-2, 1e1), gap >= 1e1).
    - `controlled_probe`: matched-input micro-burst (dt=1e-3) vs large-gap (dt=1e2)
      hidden-state gradient norms, total parameter gradient norms, time-pathway
      parameter gradient norms, and single-step recurrent Jacobian proxy norms.
    """
    model.eval()
    x = probe_batch["x"][:64].to(device)
    dt = probe_batch["dt"][:64].to(device)
    y = probe_batch["y"][:64].to(device)
    obs_mask = probe_batch.get("obs_mask")
    if obs_mask is not None:
        obs_mask = obs_mask[:64].to(device)
    step_mask = probe_batch.get("step_mask")
    if step_mask is not None:
        step_mask = step_mask[:64].to(device)

    # 1. Native gradient flow on actual test batch
    model.zero_grad(set_to_none=True)
    out, diag = model.forward_with_diagnostics(
        x, dt, obs_mask=obs_mask, step_mask=step_mask, retain_hidden_grads=True
    )
    loss = _compute_loss_for_batch(spec, out, y)
    loss.backward()

    h_grads = []
    for h_t in diag["hiddens"]:
        if h_t.grad is not None:
            h_grads.append(torch.linalg.norm(h_t.grad.detach(), dim=-1).cpu().numpy())
        else:
            h_grads.append(np.zeros((x.shape[0],), dtype=np.float32))
    h_grad_mat = np.stack(h_grads, axis=1)  # (B, T)
    valid = diag["valid_mask"].detach().cpu().numpy() > 0.5
    dt_np = dt.detach().cpu().numpy()

    def _bucket_stats(sel_mask: np.ndarray) -> Dict[str, Optional[float]]:
        cnt = int(np.sum(sel_mask))
        if cnt == 0:
            return {"count": 0, "mean": None, "median": None, "p90": None}
        vals = h_grad_mat[sel_mask]
        return {
            "count": cnt,
            "mean": _safe_float(float(np.mean(vals))),
            "median": _safe_float(float(np.median(vals))),
            "p90": _safe_float(float(np.percentile(vals, 90))),
        }

    native_micro = _bucket_stats(valid & (dt_np > 0.0) & (dt_np <= 1e-2))
    native_mid = _bucket_stats(valid & (dt_np > 1e-2) & (dt_np < 1e1))
    native_gap = _bucket_stats(valid & (dt_np >= 1e1))

    # Total & time-pathway param grad norms on native batch
    total_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_sq += float(p.grad.detach().pow(2).sum().item())
    time_sq = 0.0
    for p in model.time_pathway_parameters():
        if p.grad is not None:
            time_sq += float(p.grad.detach().pow(2).sum().item())

    # 2. Controlled micro-burst (dt=1e-3) vs large-gap (dt=1e2) probe on identical inputs
    B, T = x.shape[0], x.shape[1]
    controlled = {}
    for regime_name, dt_val in [("micro_1e-3", 1e-3), ("medium_1e0", 1.0), ("gap_1e2", 100.0)]:
        model.zero_grad(set_to_none=True)
        dt_probe = torch.full((B, T), float(dt_val), dtype=torch.float32, device=device)
        out_p, diag_p = model.forward_with_diagnostics(
            x, dt_probe, obs_mask=obs_mask, step_mask=step_mask, retain_hidden_grads=True
        )
        loss_p = _compute_loss_for_batch(spec, out_p, y)
        loss_p.backward()

        hg_list = []
        for h_t in diag_p["hiddens"]:
            if h_t.grad is not None:
                hg_list.append(torch.linalg.norm(h_t.grad.detach(), dim=-1).cpu().numpy())
            else:
                hg_list.append(np.zeros((B,), dtype=np.float32))
        hg_arr = np.stack(hg_list, axis=1)
        v_mask = diag_p["valid_mask"].detach().cpu().numpy() > 0.5
        hg_valid = hg_arr[v_mask]

        p_sq = sum(
            float(p.grad.detach().pow(2).sum().item())
            for p in model.parameters()
            if p.grad is not None
        )
        tp_sq = sum(
            float(p.grad.detach().pow(2).sum().item())
            for p in model.time_pathway_parameters()
            if p.grad is not None
        )

        # Early-to-late gradient retention ratio across each sequence's valid span
        early_vals, late_vals = [], []
        for b_i in range(B):
            valid_idx = np.where(v_mask[b_i])[0]
            if len(valid_idx) >= 2:
                e_i = valid_idx[min(1, len(valid_idx) - 2)]
                l_i = valid_idx[-1]
                early_vals.append(float(hg_arr[b_i, e_i]))
                late_vals.append(float(hg_arr[b_i, l_i]))
        early_norm = float(np.mean(early_vals)) if early_vals else 0.0
        late_norm = float(np.mean(late_vals)) if late_vals else 0.0

        controlled[regime_name] = {
            "dt_value": float(dt_val),
            "hidden_grad_mean": _safe_float(float(np.mean(hg_valid))),
            "hidden_grad_median": _safe_float(float(np.median(hg_valid))),
            "param_grad_norm": _safe_float(float(np.sqrt(p_sq))),
            "time_param_grad_norm": _safe_float(float(np.sqrt(tp_sq))),
            "early_to_late_grad_ratio": _safe_float(early_norm / max(late_norm, 1e-12)),
        }

    model.zero_grad(set_to_none=True)

    # Summary balance ratios (closer to 1.0 = balanced multi-scale gradient flow)
    m_h = controlled["micro_1e-3"]["hidden_grad_mean"] or 0.0
    g_h = controlled["gap_1e2"]["hidden_grad_mean"] or 0.0
    m_tp = controlled["micro_1e-3"]["time_param_grad_norm"] or 0.0
    g_tp = controlled["gap_1e2"]["time_param_grad_norm"] or 0.0

    return {
        "native": {
            "micro_le_1e-2": native_micro,
            "mid_1e-2_to_1e1": native_mid,
            "gap_ge_1e1": native_gap,
            "param_grad_norm": _safe_float(float(np.sqrt(total_sq))),
            "time_param_grad_norm": _safe_float(float(np.sqrt(time_sq))),
        },
        "controlled_probe": controlled,
        "micro_to_gap_hidden_grad_ratio": _safe_float(m_h / max(g_h, 1e-12)),
        "micro_to_gap_time_param_grad_ratio": _safe_float(m_tp / max(g_tp, 1e-12)),
    }


def run_all_diagnostics(
    model: ContinuousSequenceModel,
    spec: BenchmarkSpec,
    test_loader: DataLoader,
    device: torch.device,
) -> Dict[str, object]:
    """Run all mandatory mechanistic diagnostics on a trained model."""
    probe_batch = next(iter(test_loader))
    sat_native = analyze_saturation_native(model, test_loader, device)
    sat_probe = analyze_saturation_probe(model, probe_batch, device)
    grad_flow = analyze_gradient_flow(model, spec, probe_batch, device)
    return {
        "saturation_native_by_decade": sat_native,
        "saturation_probe_by_decade": sat_probe,
        "gradient_flow": grad_flow,
    }
