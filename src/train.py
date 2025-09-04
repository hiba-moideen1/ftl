from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device) -> Tuple[float, float]:
	model.train()
	criterion = nn.CrossEntropyLoss()
	running_loss = 0.0
	correct = 0
	total = 0
	for inputs, targets in loader:
		inputs = inputs.to(device)
		targets = targets.to(device)
		optimizer.zero_grad()
		outputs = model(inputs)
		loss = criterion(outputs, targets)
		loss.backward()
		optimizer.step()
		running_loss += loss.item() * inputs.size(0)
		_, preds = outputs.max(1)
		correct += preds.eq(targets).sum().item()
		total += targets.size(0)
	return running_loss / max(total, 1), correct / max(total, 1)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
	model.eval()
	criterion = nn.CrossEntropyLoss()
	running_loss = 0.0
	correct = 0
	total = 0
	with torch.no_grad():
		for inputs, targets in loader:
			inputs = inputs.to(device)
			targets = targets.to(device)
			outputs = model(inputs)
			loss = criterion(outputs, targets)
			running_loss += loss.item() * inputs.size(0)
			_, preds = outputs.max(1)
			correct += preds.eq(targets).sum().item()
			total += targets.size(0)
	return running_loss / max(total, 1), correct / max(total, 1)


def get_parameters(model: nn.Module) -> Dict[str, torch.Tensor]:
	return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def set_parameters(model: nn.Module, parameters: Dict[str, torch.Tensor]) -> None:
	state_dict = model.state_dict()
	for k in state_dict.keys():
		if k in parameters:
			state_dict[k] = parameters[k].to(state_dict[k].device)
	model.load_state_dict(state_dict)
