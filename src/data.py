from typing import Tuple, List

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader


def _prepare_features(df: pd.DataFrame, label_column: str = "label") -> Tuple[np.ndarray, np.ndarray, List[str]]:
	labels = df[label_column]
	features_df = df.drop(columns=[label_column])

	# Numeric-only baseline. Extend to handle categoricals with one-hot if needed.
	numeric_df = features_df.select_dtypes(include=[np.number]).copy()
	feature_names = list(numeric_df.columns)
	X = numeric_df.values.astype(np.float32)

	# Binary/Multiclass labels handling
	if labels.dtype == object:
		unique = sorted(labels.unique())
		label_to_idx = {k: i for i, k in enumerate(unique)}
		y = labels.map(label_to_idx).astype(int).values
	else:
		y = labels.astype(int).values

	return X, y, feature_names


def load_tabular_csv(
	csv_path: str,
	label_column: str = "label",
	test_size: float = 0.2,
	val_size: float = 0.1,
	random_state: int = 42,
	batch_size: int = 64,
) -> Tuple[DataLoader, DataLoader, DataLoader, int, int, StandardScaler]:
	"""
	Load a CSV dataset and return train/val/test loaders, input_dim, num_classes, and the fitted scaler.
	"""
	df = pd.read_csv(csv_path)
	X, y, _ = _prepare_features(df, label_column=label_column)

	num_classes = int(np.unique(y).shape[0])

	X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=test_size + val_size, random_state=random_state, stratify=y)
	relative_val = val_size / (test_size + val_size) if (test_size + val_size) > 0 else 0.0
	X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=1 - relative_val, random_state=random_state, stratify=y_tmp)

	scaler = StandardScaler()
	X_train = scaler.fit_transform(X_train)
	X_val = scaler.transform(X_val)
	X_test = scaler.transform(X_test)

	train_ds = TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).long())
	val_ds = TensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(y_val).long())
	test_ds = TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(y_test).long())

	train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
	val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
	test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

	input_dim = X.shape[1]
	return train_loader, val_loader, test_loader, input_dim, num_classes, scaler
