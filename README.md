# ConGenRec: Contrastive Learning + GenAI for Recommender Systems

## Overview

**ConGenRec** (Contrastive Generation Recommender) is a hybrid recommender system that combines contrastive learning with generative AI to improve recommendation quality. The system uses a SASRec-style transformer encoder enhanced with LLM-generated insights for hard negative mining and user behavior summarization.

## Project Structure

```
CLGEN/
├── ConGenRec.ipynb                    # Main notebook (featured implementation)
├── ConGenRec_Submission_Ready.ipynb   # Submission version
├── datasets/                          # Input CSV files
│   └── TaFeng.csv                    # Example dataset
├── results/                          # Model checkpoints & metrics
│   ├── cl_model_TaFeng.pt           # Contrastive learning model
│   ├── rec_model_TaFeng.pt          # Fine-tuned recommender model  
│   ├── TaFeng_stats.csv             # Dataset statistics
│   └── TaFeng_metrics.csv           # Evaluation metrics
├── llm_cache/                        # Cached LLM responses
│   ├── TaFeng_summaries.json        # User behavior summaries
│   └── TaFeng_hard_negatives.json   # Hard negative queries
└── .venv/                            # Virtual environment (if used)
```

## Key Features

### 1. **Contrastive Learning Pretraining**
- Self-supervised pretraining using InfoNCE loss
- Augmented views: time cropping + item dropout
- Hard negative mining via LLM-generated queries
- Mixed precision training (FP16) on CUDA

### 2. **GenAI Integration**
- **User Summary Alignment**: LLMs generate semantic summaries of user behavior, aligned with learned representations
- **Hard Negative Mining**: LLMs propose "near-miss" items (similar but different) for contrastive learning
- **Dual LLM Support**: OpenAI GPT-4o-mini (primary) and Ollama (local fallback)
- **Cached Inference**: All LLM calls are cached to disk for reproducibility

### 3. **Fine-tuning Pipeline**
- Next-item prediction task with cross-entropy loss
- Encoder weights initialized from contrastive pretraining
- Evaluation: Recall@K and NDCG@K metrics

### 4. **Efficient Retrieval**
- Annoy-based approximate nearest neighbor (ANN) search
- Fast top-K retrieval from item embeddings

## Technical Architecture

```
┌─────────────────────────────────────────────────────────┐
│  INPUT: User Sequence (Item IDs)                        │
└──────────────────┬──────────────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────────────┐
│  SASRecEncoder (Transformer)                            │
│  - Item Embeddings                                      │
│  - Positional Embeddings                                │
│  - Multi-head Self-Attention                            │
└──────────────────┬──────────────────────────────────────┘
                   │
      ┌────────────┴────────────┐
      │                         │
┌─────▼─────────┐      ┌────────▼──────────┐
│  Projector    │      │  LLM Integration  │
│  (for CL)     │      │  - User Summaries │
└─────┬─────────┘      │  - Hard Negatives │
      │                └────────┬──────────┘
      │                         │
┌─────▼─────────────────────────▼──────────┐
│  InfoNCE Loss (with LLM augmentation)    │
└──────────────────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────────────┐
│  Fine-tuning: Next-Item Prediction Head                 │
│  - Linear Softmax Layer                                 │
│  - Cross-Entropy Loss                                   │
└──────────────────────────────────────────────────────────┘
```

## Installation

### Prerequisites
- Python 3.8+
- CUDA-enabled GPU (recommended)
- 8GB+ RAM

### Setup Virtual Environment

```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment (Windows)
.\.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Core Dependencies

#### Deep Learning & ML
```
torch==2.6.0+cu124          # PyTorch with CUDA 12.4
torchvision==0.21.0+cu124   # Vision utilities
torchaudio==2.6.0+cu124     # Audio processing (optional)
numpy==2.3.1                # Numerical computing
pandas==2.3.3               # Data manipulation
scikit-learn==1.7.2         # ML utilities
scipy==1.16.3               # Scientific computing
```

#### Specialized Libraries
```
annoy==1.17.3               # Approximate Nearest Neighbors
openai==2.9.0               # OpenAI API client
matplotlib==3.10.0          # Plotting & visualization
tqdm==4.67.1                # Progress bars
```

#### Jupyter Environment
```
jupyter==1.1.1              # Jupyter metapackage
jupyterlab==4.5.0           # JupyterLab interface
notebook==7.5.0             # Classic Jupyter Notebook
ipykernel==6.30.1           # IPython kernel
ipywidgets==8.1.6           # Interactive widgets
```

#### Supporting Libraries
```
requests==2.32.5            # HTTP client
pydantic==2.12.5            # Data validation
python-dateutil==2.9.0      # Date utilities
colorama==0.4.6             # Terminal colors (Windows)
sympy==1.13.1               # Symbolic mathematics
networkx==3.5               # Graph algorithms
pillow==12.0.0              # Image processing
beautifulsoup4==4.14.2      # HTML/XML parsing
```

### Full Dependency List

See the complete package list with versions in [`requirements.txt`](requirements.txt) (generated from virtual environment).

<details>
<summary><b>Click to expand full package list</b></summary>

```
annotated-types==0.7.0
annoy==1.17.3
anyio==4.11.0
argon2-cffi==25.1.0
argon2-cffi-bindings==25.1.0
arrow==1.4.0
asttokens==3.0.1
async-lru==2.0.5
attrs==25.4.0
babel==2.17.0
beautifulsoup4==4.14.2
bleach==6.3.0
certifi==2025.11.12
cffi==2.0.0
charset-normalizer==3.4.4
colorama==0.4.6
comm==0.2.3
contourpy==1.3.3
cycler==0.12.1
debugpy==1.8.17
decorator==5.2.1
defusedxml==0.7.1
distro==1.9.0
executing==2.2.1
fastjsonschema==2.21.2
filelock==3.20.0
fonttools==4.58.3
fqdn==1.5.1
h11==0.14.0
httpcore==1.0.9
httpx==0.29.1
idna==3.12
ipykernel==6.30.1
ipython==8.33.1
ipywidgets==8.1.6
isoduration==23.17.0
jedi==0.20.1
jinja2==3.1.6
json5==2.0.0
jsonpointer==3.0.0
jsonschema==4.23.0
jsonschema-specifications==2025.1.14
jupyter==1.1.1
jupyter-console==6.7.1
jupyter-events==0.12.0
jupyter-lsp==3.0.1
jupyter_client==8.7.1
jupyter_core==5.10.1
jupyter_server==2.17.1
jupyter_server_terminals==0.5.3
jupyterlab==4.5.0
jupyterlab_pygments==0.3.0
jupyterlab_server==2.28.0
jupyterlab_widgets==3.0.16
kiwisolver==1.4.9
lark==1.3.1
markupsafe==3.0.2
matplotlib==3.10.0
matplotlib-inline==0.2.1
mistune==3.1.4
mpmath==1.3.0
nbclient==0.10.2
nbconvert==7.16.6
nbformat==5.10.4
nest-asyncio==1.6.0
networkx==3.5
notebook==7.5.0
notebook_shim==0.2.4
numpy==2.3.1
openai==2.9.0
overrides==7.8.0
packaging==25.0
pandas==2.3.3
pandocfilters==1.5.1
parso==0.8.5
pillow==12.0.0
platformdirs==4.5.0
prometheus_client==0.23.1
prompt_toolkit==3.0.52
psutil==7.1.3
pure_eval==0.2.3
pycparser==2.23
pydantic==2.12.5
pydantic_core==2.41.5
pygments==2.19.2
pyparsing==3.2.5
python-dateutil==2.9.0.post0
python-json-logger==4.0.0
pytz==2025.2
pywinpty==3.0.2
pyyaml==6.0.3
pyzmq==27.1.0
qtconsole==5.7.1
qtpy==2.4.2
referencing==0.37.0
requests==2.32.5
rfc3339-validator==0.1.4
rfc3986-validator==0.1.1
rfc3987-syntax==1.1.0
rpds-py==0.29.0
scikit-learn==1.7.2
scipy==1.16.3
send2trash==1.8.3
six==1.17.0
sniffio==1.3.1
soupsieve==2.8
stack-data==0.6.3
sympy==1.13.1
terminado==0.18.1
threadpoolctl==3.6.0
tinycss2==1.4.0
torch==2.6.0+cu124
torchaudio==2.6.0+cu124
torchvision==0.21.0+cu124
tornado==6.5.2
tqdm==4.67.1
traitlets==5.14.3
typing_extensions==4.15.0
typing-inspection==0.4.2
tzdata==2025.2
uri-template==1.3.0
urllib3==2.5.0
wcwidth==0.2.14
webcolors==25.10.0
webencodings==0.5.1
websocket-client==1.9.0
widgetsnbextension==4.0.15
```
</details>

## Usage

### 1. Prepare Your Dataset

Place CSV files in the `datasets/` folder. Expected columns (auto-detected):
- **User ID**: `CUSTOMER_ID`, `USER_ID`, or `USER`
- **Order/Time**: `ORDER_NUMBER`, `TIMESTAMP`, `DATE`, `TIME`, or `ORDER`
- **Item ID**: `MATERIAL_NUMBER`, `ITEM_ID`, `PRODUCT_ID`, or `SKU`

### 2. Configure Settings

Edit **Cell 2** in `ConGenRec.ipynb`:

```python
# LLM Configuration
USE_OLLAMA = False          # Use local Ollama model
USE_OPENAI = True           # Use OpenAI API

# Training Hyperparameters
MAX_SEQ_LEN = 32           # Maximum sequence length
CL_BATCH_SIZE = 256        # Contrastive learning batch size
FT_BATCH_SIZE = 128        # Fine-tuning batch size
CL_EPOCHS_DEMO = 10        # Pretraining epochs
FT_EPOCHS_DEMO = 10        # Fine-tuning epochs

# LLM Integration Weight
LLM_LOSS_WEIGHT = 0.1      # Weight for LLM alignment loss
```

### 3. Set API Keys

**Option 1: Environment Variable (Recommended)**
```powershell
# Windows
$env:OPENAI_API_KEY = "sk-proj-..."
```

**Option 2: Edit Cell 1 in Notebook**
```python
os.environ["OPENAI_API_KEY"] = "sk-proj-..."
```

### 4. Run the Notebook

```bash
# Start Jupyter Lab
jupyter lab

# Or Jupyter Notebook
jupyter notebook
```

Open `ConGenRec.ipynb` and run all cells sequentially.

### 5. Training Pipeline

The notebook automatically:
1. ✅ Loads and preprocesses dataset
2. ✅ Runs contrastive pretraining (with LLM augmentation)
3. ✅ Fine-tunes for next-item prediction
4. ✅ Evaluates on test set (Recall@K, NDCG@K)
5. ✅ Saves model checkpoints to `results/`

## Configuration

### Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MAX_SEQ_LEN` | 32 | Maximum user sequence length |
| `HIDDEN_DIM` | 128 | Transformer hidden dimension |
| `PROJ_DIM` | 64 | Contrastive projection dimension |
| `NUM_HEADS` | 2 | Number of attention heads |
| `NUM_LAYERS` | 2 | Number of transformer layers |
| `DROPOUT` | 0.2 | Dropout rate |
| `TEMPERATURE` | 0.2 | InfoNCE temperature |
| `CL_LR` | 1e-3 | Contrastive learning rate |
| `FT_LR` | 1e-3 | Fine-tuning learning rate |
| `LLM_LOSS_WEIGHT` | 0.1 | Weight for LLM alignment |

### LLM Settings

| Setting | Default | Description |
|---------|---------|-------------|
| `USE_OPENAI` | True | Use OpenAI GPT models |
| `USE_OLLAMA` | False | Use local Ollama model |
| `OLLAMA_MODEL` | "gpt-oss:2b" | Ollama model name |
| `OLLAMA_URL` | http://localhost:11434 | Ollama API endpoint |

## Evaluation Metrics

The system reports:
- **Recall@K**: Fraction of test items in top-K predictions
- **NDCG@K**: Normalized Discounted Cumulative Gain at K

Evaluated at K = {5, 10, 20} by default.

## Output Files

### Model Checkpoints
- `results/cl_model_{dataset}.pt` - Pretrained contrastive model
- `results/rec_model_{dataset}.pt` - Fine-tuned recommender

### Statistics & Metrics
- `results/{dataset}_stats.csv` - Dataset statistics
- `results/{dataset}_metrics.csv` - Evaluation results

### LLM Cache
- `llm_cache/{dataset}_summaries.json` - Cached user summaries
- `llm_cache/{dataset}_hard_negatives.json` - Cached hard negatives

## Requirements

### Hardware
- **GPU**: NVIDIA GPU with CUDA 12.4+ (8GB+ VRAM recommended)
- **CPU**: Multi-core processor (for data loading)
- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: 2GB+ free space

### Software
- Python 3.8 - 3.11
- CUDA 12.4 (for GPU acceleration)
- Windows 10/11 or Linux

## Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
```python
# Reduce batch sizes in Cell 2
CL_BATCH_SIZE = 128  # Instead of 256
FT_BATCH_SIZE = 64   # Instead of 128
```

**2. OpenAI API Error**
```python
# Check API key is set
print(os.environ.get("OPENAI_API_KEY"))

# Or use Ollama instead
USE_OPENAI = False
USE_OLLAMA = True
```

**3. Dataset Loading Error**
```
# Ensure CSV has correct columns
# Check column names in Cell 3 output:
[DATA] Detected columns -> user=..., order=..., item=...
```

**4. Mixed Precision Warnings**
```python
# Disable AMP if deprecated warnings appear
USE_AMP = False  # In Cell 2
```

## Citation

If you use this code in your research, please cite:

```bibtex
@software{congenrec2025,
  title={ConGenRec: Contrastive Learning with Generative AI for Recommender Systems},
  author={CLGEN Team},
  year={2025},
  url={https://github.com/yourusername/clgen}
}
```

## License

This project is provided as-is for educational and research purposes.

## Contact

For questions or issues, please open an issue on GitHub or contact the maintainers.

---

**Last Updated**: December 25, 2025  
**Version**: 1.0.0  
**Status**: Production Ready ✅
