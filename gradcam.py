"""
Grad-CAM implementation supporting ResNet-50, EfficientNet-B0, and VGG-16.
Hooks into the final convolutional layer of each architecture.
"""

import torch
import torch.nn.functional as F
import numpy as np


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.
    
    For each supported architecture, we register forward + backward hooks
    on the last convolutional feature map.  The CAM is computed as:
        cam = ReLU( Σ_k  α_k · A_k )
    where α_k = global-average-pool of ∂score_c / ∂A_k.
    """

    # ── Architecture → target layer path ─────────────────────────────────────
    _LAYER_MAP = {
        "ResNet-50":       "layer4",
        "EfficientNet-B0": "features",
        "VGG-16":          "features",
    }

    def __init__(self, model: torch.nn.Module, model_name: str):
        self.model      = model
        self.model_name = model_name

        self._activations: torch.Tensor | None = None
        self._gradients:   torch.Tensor | None = None
        self._hooks: list = []

        target_layer = self._resolve_layer(model, model_name)
        self._register_hooks(target_layer)

    # ── Layer resolution ──────────────────────────────────────────────────────
    def _resolve_layer(self, model, name):
        attr = self._LAYER_MAP.get(name)
        if attr is None:
            raise ValueError(f"GradCAM: unsupported model '{name}'")
        return getattr(model, attr)

    # ── Hook helpers ──────────────────────────────────────────────────────────
    def _register_hooks(self, layer):
        def fwd_hook(_, __, output):
            self._activations = output.detach()

        def bwd_hook(_, __, grad_output):
            self._gradients = grad_output[0].detach()

        self._hooks.append(layer.register_forward_hook(fwd_hook))
        self._hooks.append(layer.register_full_backward_hook(bwd_hook))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    # ── CAM generation ────────────────────────────────────────────────────────
    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """
        Returns a (H, W) numpy array (unnormalised, non-negative) representing
        the Grad-CAM heat map for `class_idx`.
        """
        self.model.zero_grad()

        # Forward pass (with grad enabled)
        input_tensor = input_tensor.requires_grad_(True)
        output = self.model(input_tensor)          # (1, 1000)

        # One-hot score for the target class
        score = output[0, class_idx]
        score.backward()

        # α_k  =  GAP( ∂score / ∂A_k )
        grads = self._gradients   # (1, C, H, W)
        acts  = self._activations # (1, C, H, W)

        if grads is None or acts is None:
            raise RuntimeError("GradCAM: hooks did not fire — check layer name.")

        weights = grads.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * acts).sum(dim=1).squeeze(0)    # (H, W)
        cam = F.relu(cam)

        return cam.cpu().numpy()
