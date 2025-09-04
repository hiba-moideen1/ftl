import os
from typing import Optional, Tuple

import torch
import torch.nn as nn


class FeatureEncoder(nn.Module):
	def __init__(self, input_dim: int, hidden_dims: Tuple[int, ...] = (128, 64)) -> None:
		super().__init__()
		layers = []
		prev = input_dim
		for hidden in hidden_dims:
			layers.append(nn.Linear(prev, hidden))
			layers.append(nn.ReLU())
			layers.append(nn.BatchNorm1d(hidden))
			prev = hidden
		self.net = nn.Sequential(*layers)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.net(x)


class IDSClassifier(nn.Module):
	def __init__(self, input_dim: int, num_classes: int, transfer_checkpoint: Optional[str] = None) -> None:
		super().__init__()
		self.encoder = FeatureEncoder(input_dim)
		self.head = nn.Sequential(
			nn.Dropout(0.2),
			nn.Linear(64, 32),
			nn.ReLU(),
			nn.Linear(32, num_classes),
		)
		if transfer_checkpoint and os.path.isfile(transfer_checkpoint):
			self._load_transfer_weights(transfer_checkpoint)

	def _load_transfer_weights(self, ckpt_path: str) -> None:
		try:
			state = torch.load(ckpt_path, map_location="cpu")
			self.encoder.load_state_dict(state, strict=False)
		except Exception:
			pass

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		features = self.encoder(x)
		return self.head(features)


def create_model(input_dim: int, num_classes: int, transfer_checkpoint: Optional[str] = None) -> IDSClassifier:
	return IDSClassifier(input_dim=input_dim, num_classes=num_classes, transfer_checkpoint=transfer_checkpoint)
