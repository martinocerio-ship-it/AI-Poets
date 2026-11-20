# Poetry Stylometry: Can a Fine-Tuned LLM Mimic a Poet?

This project tests how well large language models can imitate the style of specific poets in **Arabic, Spanish and Italian**, and uses stylometric classifiers as the judge.

1. **Fine-tune** Llama-3.1-8B with QLoRA on poems by 9 poets (3 per language).
2. **Generate** new poems in each poet's style, and compare them with poems from Gemini, Llama 3.2 Instruct and the base Llama 3.1 8B.
3. **Evaluate** every set of poems with author-attribution classifiers (TF-IDF + SVM, sentence embeddings + SVM, per-author verifiers). Classifier predictions are treated as an **imperfect proxy** for stylometric similarity, not proof of faithful imitation.

## Poets

| Language | Target poets (fine-tuned on) | Distractor poets (added for the 6-class setting) |
|---|---|---|
| Arabic | Hafez Ibrahim, Nizar Qabbani, Mahmoud Darwish | Al-Mutanabbi, Al-Ma'arri, Abu Nuwas |
| Spanish | Antonio Machado, Federico García Lorca, Pedro Salinas | Luis de Góngora, Pablo Neruda, Lope de Vega |
| Italian | Boiardo, Ariosto, Dante | Francesco Petrarca, Torquato Tasso, Giovanni Pascoli |

## Repository layout

```
.
├── requirements-training.txt # additional GPU training dependencies
├── finetune-scripts/          # QLoRA fine-tuning + generation (run on a GPU: Kaggle / Colab)
│   ├── 01_dry_run.py          #   smoke test on a tiny subset
│   ├── 02_train_peft.py       #   full v1/v2 training (PEFT + bitsandbytes 4-bit)
│   └── 03_generate.py         #   generate poems from a trained adapter
├── stylometry-classifier/     # classifiers and evaluation (run on CPU)
│   ├── preprocessor.py        #   language-specific cleaning, chunking, author-name maps
│   ├── add_authors.py         #   adds distractor poets from external HF datasets
│   ├── train_classifier.py    #   TF-IDF + LinearSVC baseline, one model per language
│   ├── eval.py                #   3-class and 6-class evaluation on real + synthetic test sets
│   ├── embedding_classifier.py#   MiniLM embeddings + SVM (semantic vs. surface features)
│   ├── verifier_eval.py       #   per-author binary verifiers + similarity scores
│   └── compare_v1_v2.py       #   fine-tune v1 vs. regularised v2
├── synth_data/                # generated poems from each model (evaluation sets)
├── finetune_res_v1/           # v1 training logs, plots, generated poems
├── finetune_res_v2/           # v2 (regularised) training logs, plots, generated poems
├── outputs/                   # evaluation plots and metrics per language
├── tests/                     # fast, offline repository checks
└── notebooks/
    └── stylometry_classifier.ipynb   # self-contained Colab version of the evaluation
```

## Setup

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt           # evaluation only; no CUDA required
```

Fine-tuning and generation need access to the gated Meta Llama model. Set your Hugging Face token as `HF_TOKEN` (or authenticate with `huggingface-cli login`). Public evaluation datasets usually **do not require a token**. Never hardcode or commit one; training configuration snapshots exclude credentials.

```bash
export HF_TOKEN=hf_your_token_here
```

- **Colab:** add `HF_TOKEN` under *Secrets* (the key icon). The notebook reads it automatically.
- **Kaggle:** add it under *Add-ons → Secrets*, then run
  `os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")` before the script.
- Llama-3.1-8B is a gated model, so accept Meta's license on its Hugging Face page first.

## Reproducing the evaluation

Run everything **from the repository root**, because the scripts use relative paths such as `synth_data/...` and `outputs/...`.

```bash
python stylometry-classifier/train_classifier.py     # TF-IDF + SVM baseline
python stylometry-classifier/eval.py                 # 3-class / 6-class vs. all test sets
python stylometry-classifier/embedding_classifier.py # embeddings vs. TF-IDF
python stylometry-classifier/verifier_eval.py        # authentic-vs-impersonator verifiers
python stylometry-classifier/compare_v1_v2.py        # v1 vs. v2 fine-tune
```

The generated poems are already included, so classifier evaluation requires no GPU. Running evaluation requires downloading the source datasets from Hugging Face and may also download embedding model weights.

Newly computed classifier metrics and figures are written to `outputs/`, including `outputs/{arabic,spanish,italian}/` for the 3- and 6-class comparison plots. The source datasets and model weights are not vendored.

The notebook `notebooks/stylometry_classifier.ipynb` now reads the included `synth_data/` files. Launch it from the repository root (or set `STYLOMETRY_SYNTH_DIR`); in Colab, first clone/upload the project and change into its root directory. It no longer requires access to an external Google Drive folder.

## Reproducing the fine-tuning

Use a CUDA GPU (for example Kaggle T4). For QLoRA, install the extra requirements with `pip install -r requirements-training.txt` and accept Meta's gated-model terms first. You may need a CUDA-matched PyTorch installation on your runtime. Run from the repository root:

```bash
python finetune-scripts/01_dry_run.py                 # optional smoke test; separate adapter
python finetune-scripts/02_train_peft.py --variant v1
python finetune-scripts/03_generate.py --variant v1
```

For the regularised v2 configuration, use `--variant v2` on **both** training and generation. You may add `--output-dir /path/to/run` to both commands (or set `STYLOMETRY_OUTPUT_DIR`). Defaults are `/kaggle/working` for v1 and `/kaggle/working/v2` for v2 on Kaggle, or `training_runs/{v1,v2}` locally. The dry run writes into a separate `dry_run/` folder so it cannot overwrite the full adapter.

The full v2 settings were **reconstructed from the published hyperparameter summary**, not recovered from the original training script; exact reproduction of the historical v2 result is not guaranteed. Re-running GPU training and generation has not been verified in this repository review.

| | v1 | v2 (regularised) |
|---|---|---|
| Base model | Llama-3.1-8B | Llama-3.1-8B |
| Method | QLoRA (4-bit), ~42M trainable params (0.92%) | QLoRA (4-bit), lower rank (fewer trainable parameters) |
| LoRA rank / alpha | 16 / 32 | 8 / 32 |
| LoRA dropout | 0.05 | 0.1 |
| Learning rate / epochs | 2e-4 / 3 | 1e-4 / 2 |
| Train / val samples | 1,058 / 304 | 1,058 / 304 |
| Max sequence length | 512 | 512 |
| Training time | ~131 min | ~90 min |

Generation from each of the two fine-tuned checkpoints uses 20 poems per poet (180 per checkpoint), up to 400 new tokens, temperature 0.7 and top-p 0.92. The three other model CSVs in `synth_data/` contain 72 rows each, not 180. Three Llama 3.2 Instruct rows have empty text; evaluation scripts omit empty entries.

## Data

- **Poems:** Hugging Face datasets `zaghloul2012/poetry-stylometry-{ar,es,it}`.
- **Distractor poets:** `tahaio/arabicpoetry`, `andreamorgar/spanish_poetry` and `mattiaferrarini/wikisource-italian-poems` (see `add_authors.py`).
- **Synthetic poems** (`synth_data/`): `finetuned_llama_v1.csv` (ours), `gemini_merged.csv`, `Llama-3.2-Instructed_merged.csv` (**Instruct**, not base), `Llama-3.1-8B_merged.csv`. The v2 fine-tuned poems are in `finetune_res_v2/generated_poems.csv`.

## Results

Plots and metrics are in `outputs/` (per language: 3-class and 6-class confusion matrices, verifier similarity histograms) and in `finetune_res_v1/` and `finetune_res_v2/` (training curves).

![TF-IDF vs. embeddings](outputs/tfidf_vs_embeddings.png)

Surface features (TF-IDF) beat MiniLM sentence embeddings for author attribution in all three languages, on both the real test set and our generated poems.

![Verifier summary](outputs/summary_verifier.png)

## Fast offline checks

```bash
python -m unittest discover -s tests -v
```

These checks validate syntax, CSV structure, notebook parsing, non-secret training configuration, and helper logic. They are **not** a substitute for a CUDA training run or for downloading the upstream evaluation datasets.

## Notes

- Choose a code `LICENSE` before publication and check the licenses and attribution requirements of each source dataset and the Meta Llama model independently. No license was chosen automatically.
- The archived figures and results are historical artifacts; they have **not** been regenerated by these source-code fixes. Real end-to-end training/evaluation still needs compatible dependencies, model access, source datasets and (for training) a CUDA GPU.
