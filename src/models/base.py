"""Common base interface for continuous-time sequence models and diagnostics."""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn


class ContinuousSequenceModel(nn.Module):
    """Abstract interface implemented by all baselines and proposed models."""

    def forward(
        self,
        x: torch.Tensor,
        timespans: torch.Tensor,
        obs_mask: Optional[torch.Tensor] = None,
        step_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward_with_diagnostics(
        self,
        x: torch.Tensor,
        timespans: torch.Tensor,
        obs_mask: Optional[torch.Tensor] = None,
        step_mask: Optional[torch.Tensor] = None,
        retain_hidden_grads: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        """Run forward pass and return standardized mechanistic diagnostic tensors.

        Returns:
            readout: (B, out_features) or (B, T, out_features)
            diag: dict containing:
                - "gates": Tensor (B, T, H) in [0, 1]
                - "gate_deriv": Tensor (B, T, H) >= 0 (local gate sensitivity)
                - "hiddens": list[Tensor] of length T, each (B, H)
                - "valid_mask": Tensor (B, T) in {0, 1}
        """
        raise NotImplementedError

    def time_pathway_parameters(self):
        """Yield parameters belonging to time-modulation / decay pathways."""
        for name, param in self.named_parameters():
            if any(
                key in name.lower()
                for key in ("time", "tau", "omega", "freq", "rate", "alpha", "scale", "log_dt")
            ):
                yield param
