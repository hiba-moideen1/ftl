### Federated Transfer Learning IDS with Explainable AI

This project provides a minimal Flower-based federated learning setup for an intrusion detection system (IDS), leveraging transfer learning and explainability (SHAP and Captum).

#### Features
- Federated learning with FedAvg (Flower)
- Tabular IDS model in PyTorch with optional transfer-in checkpoint
- Data loaders for NSL-KDD / CIC-IDS2017 style CSVs
- Explainability via SHAP (Kernel) and Captum (Integrated Gradients)

#### Setup
```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

#### Configuration
Edit `config.yaml` to set data paths and hyperparameters.

#### Run
In separate terminals:
```bash
python run_server.py
```

For each client (update dataset paths in `config.yaml` or pass `--data_path`):
```bash
python run_client.py --client_id 1 --data_path data/client1.csv
python run_client.py --client_id 2 --data_path data/client2.csv
```

Generate explainability report after training:
```bash
python -m src.xai --data_path data/client1.csv --checkpoint runs/global_model.pth --report_path runs/xai_report_client1
```

#### Notes
- Provide CSVs with features and a `label` column. Unknown labels are treated as benign/0 unless specified.
- A transfer learning checkpoint can be provided via `--transfer_checkpoint` to initialize the encoder.
