import argparse
from typing import Dict, Tuple

import flwr as fl
import torch
import torch.nn as nn
import torch.optim as optim

from src.data import load_tabular_csv
from src.model import create_model
from src.train import train_one_epoch, evaluate, get_parameters, set_parameters


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser()
	parser.add_argument("--server", type=str, default="0.0.0.0:8080")
	parser.add_argument("--data_path", type=str, required=True)
	parser.add_argument("--label_column", type=str, default="label")
	parser.add_argument("--epochs", type=int, default=1)
	parser.add_argument("--batch_size", type=int, default=64)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--transfer_checkpoint", type=str, default=None)
	parser.add_argument("--client_id", type=int, default=0)
	return parser.parse_args()


class IDSClient(fl.client.NumPyClient):
	def __init__(self, model: nn.Module, loaders: Tuple, device: torch.device) -> None:
		self.model = model
		self.train_loader, self.val_loader, self.test_loader = loaders
		self.device = device
		self.model.to(self.device)
		self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3)

	def get_parameters(self, config: Dict):
		params = get_parameters(self.model)
		return [v.numpy() for v in params.values()]

	def fit(self, parameters, config):
		state_dict_keys = list(self.model.state_dict().keys())
		incoming = {k: torch.tensor(v) for k, v in zip(state_dict_keys, parameters)}
		set_parameters(self.model, incoming)

		self.model.train()
		for _ in range(int(config.get("local_epochs", 1))):
			train_one_epoch(self.model, self.train_loader, self.optimizer, self.device)

		params = get_parameters(self.model)
		return [v.numpy() for v in params.values()], len(self.train_loader.dataset), {}

	def evaluate(self, parameters, config):
		state_dict_keys = list(self.model.state_dict().keys())
		incoming = {k: torch.tensor(v) for k, v in zip(state_dict_keys, parameters)}
		set_parameters(self.model, incoming)
		loss, acc = evaluate(self.model, self.test_loader, self.device)
		return float(loss), len(self.test_loader.dataset), {"accuracy": float(acc)}


def main() -> None:
	args = parse_args()
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	train_loader, val_loader, test_loader, input_dim, num_classes, _ = load_tabular_csv(
		args.data_path,
		label_column=args.label_column,
		batch_size=args.batch_size,
	)
	model = create_model(input_dim=input_dim, num_classes=num_classes, transfer_checkpoint=args.transfer_checkpoint)
	client = IDSClient(model, (train_loader, val_loader, test_loader), device)
	fl.client.start_numpy_client(server_address=args.server, client=client)


if __name__ == "__main__":
	main()
