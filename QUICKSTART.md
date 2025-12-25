# Quick Start Guide

## 🚀 Get Started in 5 Minutes

### 1. Clone/Download the Project
Ensure you have the complete `CLGEN` directory with:
- `ConGenRec.ipynb`
- `datasets/` folder
- Virtual environment (`.venv/`) or create a new one

### 2. Set Up Environment

**Option A: Use Existing Virtual Environment**
```powershell
# Activate the virtual environment (Windows)
.\.venv\Scripts\activate

# Verify installation
python -c "import torch; print(f'PyTorch {torch.__version__} - CUDA: {torch.cuda.is_available()}')"
```

**Option B: Create New Virtual Environment**
```powershell
# Create new environment
python -m venv .venv

# Activate it
.\.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# For CUDA support (GPU acceleration):
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 torchaudio==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```

### 3. Set Your OpenAI API Key

```powershell
# Set environment variable (Required for LLM features)
$env:OPENAI_API_KEY = "sk-proj-YOUR-KEY-HERE"
```

Or edit Cell 1 in the notebook directly.

### 4. Launch Jupyter

```powershell
# Start Jupyter Lab
jupyter lab

# OR start Jupyter Notebook
jupyter notebook
```

### 5. Run the Notebook

1. Open `ConGenRec.ipynb`
2. Click **Run → Run All Cells**
3. Wait for training to complete (~10-30 minutes depending on dataset size and GPU)

## 📊 Expected Output

After running all cells, you should see:

```
[CL] Starting contrastive pretraining for TaFeng ...
[CL][TaFeng] Epoch 1/10 - loss: 11.3121
...
[CL][TaFeng] Epoch 10/10 - loss: 10.5694
[CL] Saved model to c:\...\results\cl_model_TaFeng.pt

[FT] Starting next-item finetuning for TaFeng ...
[FT][TaFeng] Epoch 1/10 - loss: 8.5032
...
[FT][TaFeng] Epoch 10/10 - loss: 8.1234
[FT] Saved model to c:\...\results\rec_model_TaFeng.pt

[EVAL] TaFeng Results:
  recall@5: 0.1234
  recall@10: 0.2345
  recall@20: 0.3456
  ndcg@5: 0.0987
  ndcg@10: 0.1234
  ndcg@20: 0.1567
```

## 🎯 Customization Quick Reference

### Change Dataset
Edit Cell 2:
```python
DATASETS = ["YourDataset"]  # Your CSV filename (without .csv)
```

### Adjust Training Speed
Edit Cell 2:
```python
# For faster training (lower quality)
CL_EPOCHS_DEMO = 3
FT_EPOCHS_DEMO = 3

# For better results (slower)
CL_EPOCHS_DEMO = 20
FT_EPOCHS_DEMO = 20
```

### Reduce Memory Usage
Edit Cell 2:
```python
CL_BATCH_SIZE = 64    # Reduce from 256
FT_BATCH_SIZE = 32    # Reduce from 128
```

### Disable LLM Features
Edit Cell 2:
```python
USE_OPENAI = False
USE_OLLAMA = False
LLM_LOSS_WEIGHT = 0.0  # Disable LLM loss
```

## 🔍 Verify Installation

Run this in Python/Jupyter to check your setup:

```python
import sys
import torch
import numpy as np
import pandas as pd
import sklearn
import annoy
import openai
import matplotlib
from tqdm.auto import tqdm

print("✅ All core packages installed!")
print(f"Python: {sys.version}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")
```

## 🐛 Common Issues

### Issue: "ModuleNotFoundError: No module named 'torch'"
**Solution**: 
```powershell
# Make sure virtual environment is activated
.\.venv\Scripts\activate

# Reinstall PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### Issue: "CUDA out of memory"
**Solution**: Reduce batch sizes in Cell 2:
```python
CL_BATCH_SIZE = 64
FT_BATCH_SIZE = 32
USE_AMP = False  # Disable mixed precision if needed
```

### Issue: "OpenAI API Error"
**Solution**: 
```python
# Option 1: Disable OpenAI
USE_OPENAI = False

# Option 2: Set API key
import os
os.environ["OPENAI_API_KEY"] = "sk-proj-..."
```

### Issue: "FileNotFoundError: Dataset not found"
**Solution**: Ensure CSV is in `datasets/` folder with correct name:
```
CLGEN/
  └── datasets/
      └── TaFeng.csv  ← File must exist here
```

## 📁 Output Files Location

After running, check these locations:

```
CLGEN/
├── results/
│   ├── cl_model_TaFeng.pt          ← Contrastive model
│   ├── rec_model_TaFeng.pt         ← Recommender model
│   ├── TaFeng_stats.csv            ← Dataset stats
│   └── TaFeng_metrics.csv          ← Evaluation results
└── llm_cache/
    ├── TaFeng_summaries.json       ← Cached LLM summaries
    └── TaFeng_hard_negatives.json  ← Cached hard negatives
```

## 🎓 Next Steps

1. **Experiment with hyperparameters** - Try different values in Cell 2
2. **Add your own datasets** - Place CSVs in `datasets/` folder
3. **Analyze results** - Check metrics in `results/` folder
4. **Modify architecture** - Edit model definitions in Cells 5-6

## 📚 Resources

- **Main README**: See `README.md` for detailed documentation
- **Dependencies**: See `requirements.txt` for all packages
- **Notebook**: `ConGenRec.ipynb` - Full implementation with comments

## ✨ Pro Tips

1. **Use GPU**: Training is 10-50x faster with CUDA GPU
2. **Cache LLM calls**: LLM responses are cached - you can re-run training without API costs
3. **Monitor progress**: Use `tqdm` progress bars to track training
4. **Save checkpoints**: Models are automatically saved to `results/`
5. **Batch experiments**: Modify `DATASETS` list to train on multiple datasets

---

**Need Help?** Check `README.md` for detailed troubleshooting and documentation.

**Date**: December 25, 2025  
**Version**: 1.0.0
