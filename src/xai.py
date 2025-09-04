import argparse
import os
from typing import Optional

import numpy as np
import pandas as pd
import shap
import torch
from captum.attr import IntegratedGradients

from .data import _prepare_features
from .model import create_model


def explain_with_shap(model, X_sample: np.ndarray, out_dir: str, feature_names):
	os.makedirs(out_dir, exist_ok=True)
	explainer = shap.KernelExplainer(lambda data: model(torch.from_numpy(data).float()).softmax(dim=1).detach().numpy(), X_sample[:50])
	shap_values = explainer.shap_values(X_sample[:200], nsamples=100)
	for i, sv in enumerate(shap_values):
		shap.summary_plot(sv, X_sample[:200], feature_names=feature_names, show=False)
		shap.save_html(os.path.join(out_dir, f"shap_summary_class_{i}.html"), shap.plots._utils.getjs())


def explain_with_captum(model, X_sample: np.ndarray, out_dir: str):
	os.makedirs(out_dir, exist_ok=True)
	model.eval()
	ig = IntegratedGradients(model)
	inputs = torch.from_numpy(X_sample[:200]).float()
	inputs.requires_grad = True
	attr, _ = ig.attribute(inputs, target=None, return_convergence_delta=True)
	np.save(os.path.join(out_dir, "captum_ig.npy"), attr.detach().numpy())


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--data_path", required=True)
	parser.add_argument("--label_column", default="label")
	parser.add_argument("--checkpoint", required=True)
	parser.add_argument("--report_path", required=True)
	args = parser.parse_args()

	df = pd.read_csv(args.data_path)
	X, y, feature_names = _prepare_features(df, label_column=args.label_column)
	input_dim = X.shape[1]
	num_classes = int(np.unique(y).shape[0])
	model = create_model(input_dim, num_classes)
	state = torch.load(args.checkpoint, map_location="cpu")
	model.load_state_dict(state)
	model.eval()

	explain_with_captum(model, X, os.path.join(args.report_path, "captum"))
	try:
		explain_with_shap(model, X, os.path.join(args.report_path, "shap"), feature_names)
	except Exception:
		pass


if __name__ == "__main__":
	main()
