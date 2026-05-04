"""Grad-CAM utilities for model interpretability on EfficientNet predictions."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
	"""Compute Grad-CAM maps for CNN-based classifiers."""

	def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None) -> None:
		self.model = model
		self.target_layer = target_layer if target_layer is not None else self._find_last_conv_layer(model)
		if self.target_layer is None:
			raise ValueError("Could not locate a Conv2d layer for Grad-CAM.")

		self.activations: Optional[torch.Tensor] = None
		self.gradients: Optional[torch.Tensor] = None
		self._hooks: list = []
		self._register_hooks()

	@staticmethod
	def _find_last_conv_layer(model: nn.Module) -> Optional[nn.Module]:
		# Target the deepest spatial layer for strongest localization signal.
		for module in reversed(list(model.modules())):
			if isinstance(module, nn.Conv2d):
				return module
		return None

	def _register_hooks(self) -> None:
		def forward_hook(_module, _inputs, output):
			self.activations = output
			if hasattr(output, "register_hook") and getattr(output, "requires_grad", False):
				output.register_hook(lambda grad: setattr(self, "gradients", grad.detach()))

		self._hooks.append(self.target_layer.register_forward_hook(forward_hook))

	def generate(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
		"""Generate a normalized Grad-CAM heatmap for one input image tensor."""
		if input_tensor.ndim == 3:
			input_tensor = input_tensor.unsqueeze(0)

		device = next(self.model.parameters()).device
		input_tensor = input_tensor.to(device, non_blocking=True)
		input_tensor = input_tensor.requires_grad_(True)

		self.model.eval()
		self.model.zero_grad(set_to_none=True)
		params = list(self.target_layer.parameters())
		original_flags = [param.requires_grad for param in params]
		for param in params:
			param.requires_grad_(True)

		logits = self.model(input_tensor)
		if logits.ndim == 2 and logits.shape[1] == 1:
			target = logits[:, 0]
		else:
			if class_idx is None:
				class_idx = int(torch.argmax(logits, dim=1).item())
			target = logits[:, class_idx]

		target.mean().backward()

		for param, flag in zip(params, original_flags):
			param.requires_grad_(flag)

		if self.activations is None or self.gradients is None:
			raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

		activations = self.activations.detach()
		gradients = self.gradients

		weights = gradients.mean(dim=(2, 3), keepdim=True)
		cam = (weights * activations).sum(dim=1, keepdim=True)
		cam = F.relu(cam)
		cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)

		cam_min = cam.amin(dim=(2, 3), keepdim=True)
		cam_max = cam.amax(dim=(2, 3), keepdim=True)
		cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
		return cam[0, 0].detach().cpu().numpy()

	def close(self) -> None:
		"""Remove all hooks attached by this Grad-CAM instance."""
		for hook in self._hooks:
			hook.remove()
		self._hooks.clear()

	def __del__(self) -> None:
		self.close()


def overlay_cam_on_image(image_rgb: np.ndarray, cam_map: np.ndarray, alpha: float = 0.45) -> np.ndarray:
	"""Blend a Grad-CAM heatmap over an RGB image."""
	if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
		raise ValueError("image_rgb must be an HxWx3 RGB image.")

	if image_rgb.dtype != np.uint8:
		image_rgb = np.clip(image_rgb * 255.0, 0, 255).astype(np.uint8)

	cam_uint8 = np.clip(cam_map * 255.0, 0, 255).astype(np.uint8)
	heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
	heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

	alpha = float(np.clip(alpha, 0.0, 1.0))
	overlay_rgb = cv2.addWeighted(image_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)
	return overlay_rgb
