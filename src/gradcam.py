"""Pure PyTorch Grad-CAM implementation for visual model interpretability."""

from typing import Optional

import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Compute Grad-CAM activation maps on a target convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inp, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_inp, grad_out) -> None:
        self.gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """Return normalized 2D heatmap [0, 1] for input_tensor of shape (1, C, H, W)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        # Ensure gradients can flow even if backbone was frozen during Feature Extraction
        input_req = input_tensor.clone().detach().requires_grad_(True)
        logits = self.model(input_req)

        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        score = logits[:, class_idx]
        score.backward()

        # Global average pooling over gradients: (1, C, H', W') -> (1, C, 1, 1)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np


def overlay_gradcam(
    orig_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> Image.Image:
    """Blend a [0, 1] heatmap onto a PIL RGB image."""
    orig_rgb = orig_image.convert("RGB")
    heatmap_resized = Image.fromarray(np.uint8(heatmap * 255)).resize(
        orig_rgb.size, resample=Image.BILINEAR
    )
    heat_norm = np.asarray(heatmap_resized, dtype=np.float32) / 255.0
    colored = cm.jet(heat_norm)[..., :3]  # RGB in [0, 1]
    colored_uint8 = np.uint8(colored * 255)

    orig_np = np.asarray(orig_rgb, dtype=np.float32)
    blended = np.uint8((1.0 - alpha) * orig_np + alpha * colored_uint8)
    return Image.fromarray(blended)
