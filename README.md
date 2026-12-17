# StraTyper: Automated Semantic Type Discovery and Multi-Type Annotation for Dataset Collections

> This repository contains the official codebase for the paper **"StraTyper: Automated Semantic Type Discovery and Multi-Type Annotation for Dataset Collections"**.

StraTyper is a cost-effective framework for *Column Type Discovery* and *Column Multi-Type Annotation* across a dataset collection. The framework operates in two phases:

- **Semantic Type Discovery**: First, StraTyper employs clustering and an optimized prompt synthesis to guide an LLM to discover semantic types across the collection.
- **Closed-Set Type Annotation**: After discovering the types, StraTyper propagates them and attempts to annotate remaining columns, by retrieving targeted type candidate sets to use an LLM for annotation.

## 📋 Contents

* [Installation](#installation)
* [Set up API Keys](#set-up-api-keys)
* [Configuration](#configuration)
* [Usage](#usage)
* [Python API](#python-api)
* [Code Structure](#code-structure)
* [Datasets](#datasets)
* [License](#license)

---

## Installation

StraTyper requires Python 3.11 or later.

```bash
pip install stratyper
```

### From source (for development)

```bash
git clone https://github.com/VIDA-NYU/stratyper.git
cd stratyper
conda create -n stratyper python=3.11 -y
conda activate stratyper
pip install -e .
```

### Set up API Keys

This project requires API keys to communicate with LLM providers (OpenAI, Portkey, OpenRouter). Ollama runs locally and needs no key.

#### Option 1 (`.env`)

Create a `.env` file in the directory you run StraTyper from, and add your keys:

```text
OPENROUTER_API_KEY=...
OPENAI_API_KEY=...

# Add others as needed
```

#### Option 2

You can also set the API key in your terminal

* For Windows:

```bash
set OPENAI_API_KEY=...
```
* For macOS/Linux:

```bash
export OPENAI_API_KEY=...
```

#### Environment variables

| Variable | Used for |
| --- | --- |
| `OPENAI_API_KEY` | Provider `openai` |
| `OPENROUTER_API_KEY` | Provider `openrouter` |
| `PORTKEY_API_KEY`, `PORTKEY_VIRTUAL_API_KEY` | Provider `portkey` |
| `PORTKEY_BASE_URL` | Optional: a Portkey gateway other than Portkey's public one (e.g. an institutional gateway) |
| `OLLAMA_BASE_URL` | Optional: the Ollama server for provider `ollama` (default `http://localhost:11434/v1`) |
| `STRATYPER_DEVICE` | Optional: the device for embeddings, e.g. `cpu`, `cuda` or `mps` (default: the GPU if there is one) |

---

## Configuration

We use a YAML configuration file to manage parameters and avoid long command-line arguments.

### Create your local configs

Start from the examples in the [`config`](https://github.com/VIDA-NYU/stratyper/tree/main/config) folder of the repository:

#### LLM Baseline

```bash
cp config/llm_baseline.example.yaml config/llm_baseline.yaml
```

#### StraTyper

```bash
cp config/stratyper.example.yaml config/stratyper.yaml
```

Edit `.yaml` to match your experiment needs. Example configuration files include explanations of all parameters.

## Usage

### Basic Run

Once your `.env` and `.yaml` configurations are set up, you can run either an LLM baseline or StraTyper.

#### LLM Baseline

```bash
stratyper-llm-baseline --config config/llm_baseline.yaml --store_path results/
```

#### StraTyper

```bash
stratyper --config config/stratyper.yaml [OPTIONAL --print --evaluate --restart-eval]
```

`python -m stratyper` works the same as `stratyper`.

#### Supported Arguments

| Flag | Description | Default |
| --- | --- | --- |
| `--store_path` | The path to store annotations from LLM Baseline (required) | `None`|
| `--print` | Print progress | `False` |
| `--evaluate` | Run LLM-judge evaluation | `False` |
| `--restart-eval` | Rerun evaluation | `False` |

#### Remarks

* LLM logs are stored automatically after every run in the specified results path.
* Re-running StraTyper with the same config will cause the method to read stored results. It is possible to run evaluation after running StraTyper without the `--evaluate` flag.

## Python API

StraTyper can also be used from Python. The configuration takes the same settings as [`config/stratyper.example.yaml`](https://github.com/VIDA-NYU/stratyper/blob/main/config/stratyper.example.yaml), as a dict or the path of a YAML file; settings left out take the example's defaults.

```python
from stratyper import Stratyper

stratyper = Stratyper.from_config({
    "dataset_path": "data/tables",        # a folder of CSV files
    "results_path": "results/run1",
    "name_clusters": [0.75],
    "value_clusters": [0.75],
    "providers": {"ctd": "ollama", "ccta": "ollama", "judge": "ollama"},
    "models": {"ctd": "qwen2.5:7b", "ccta": "qwen2.5:7b", "judge": "qwen2.5:7b",
               "embedding_model": "all-MiniLM-L6-v2"},
})
annotations = stratyper.run()
# {"table.csv": {"Borough": ["Borough"], "Latitude": ["Latitude"], ...}, ...}

stratyper.get_semantic_types()  # all the types discovered in the collection
```

## Code Structure

Here is an overview of the project's file organization:

```bash
|-- src/stratyper       # the stratyper package
	|-- core.py           # the Stratyper class (the `stratyper` command)
	|-- llm_inference.py  # LLM calls and the LLM baselines (the `stratyper-llm-baseline` command)
	|-- cli.py            # the commands
|-- config              # configuration files for StraTyper and LLM-Baselines
```

## Datasets

Datasets and corresponding metadata can be found in [Google Drive](https://drive.google.com/file/d/13h4nXcYq6o_eccmxBJryPvF0qqA3ECAH/view?usp=sharing). Simply download them and specify necessary paths in the `.yaml` configurations.

## License

StraTyper is released under the [MIT License](https://github.com/VIDA-NYU/stratyper/blob/main/LICENSE).
