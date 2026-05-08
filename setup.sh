#!/bin/bash
# setup_env.sh — Run once to initialize the project environment
# Usage: bash setup_env.sh
# Assumes a `venv/` directory already exists in the project root.

set -e  # Exit on any error

echo "==> Activating virtual environment..."
source venv/bin/activate

echo "==> Upgrading pip..."
pip install --upgrade pip

echo "==> Installing dependencies from requirements.txt..."
pip install -r requirements.txt

echo "==> Verifying PennyLane CPU backend..."
python -c "
import pennylane as qml
import torch

dev = qml.device('default.qubit', wires=4)

@qml.qnode(dev, diff_method='backprop', interface='torch')
def test_circuit(x):
    qml.RY(x[0], wires=0)
    qml.RY(x[1], wires=1)
    qml.CNOT(wires=[0, 1])
    return qml.expval(qml.PauliZ(0))

x = torch.tensor([0.5, 1.2], dtype=torch.float64, requires_grad=True)
result = test_circuit(x)
result.backward()
print('PennyLane OK | Output:', result.item(), '| Grad:', x.grad.tolist())
"

echo "==> Verifying PyTorch (CPU only)..."
python -c "
import torch
print('PyTorch version:', torch.__version__)
print('CUDA available (should be False):', torch.cuda.is_available())
"

echo "==> Creating directory structure..."
mkdir -p data/raw data/processed data/synthetic
mkdir -p src/preprocessing src/quantum src/federated src/baselines src/evaluation
mkdir -p scripts tests notebooks results/models results/logs
touch src/__init__.py
touch src/preprocessing/__init__.py
touch src/quantum/__init__.py
touch src/federated/__init__.py
touch src/baselines/__init__.py
touch src/evaluation/__init__.py

echo ""
echo "============================================"
echo "  Setup complete. To start working:"
echo "    source venv/bin/activate"
echo "    python scripts/generate_synthetic.py"
echo "    pytest tests/ -v"
echo "============================================"
