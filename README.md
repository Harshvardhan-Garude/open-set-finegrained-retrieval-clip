# Open-Set Image Retrieval with CLIP

A study of image retrieval when queries can belong to classes held out from task-specific training. The project compares supervised CNN embeddings with a frozen CLIP ViT-B/32 image encoder and explores image and text queries.

The [project report](report/final_report.pdf) is co-authored by Justin Wang, Sudip Aryal, and Harshvardhan Garude.

## Run image and text search

The scripts in [clip/](clip/) extract normalized OpenCLIP embeddings, save them locally, and rank images by cosine similarity using PyTorch dot products. The image encoder stays frozen. A text query uses CLIP's text encoder to search the same image embeddings.

Create a virtual environment with `python -m venv .venv`. Activate it with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. From the repository root, install dependencies and extract embeddings:

```bash
python -m pip install -r requirements.txt
python clip/clip_extract_embeddings.py --data_dir path/to/image_dataset
```

The input directory must contain one subfolder per class, each with its images. Embeddings, labels, and image paths are written to `outputs/clip/`. Keep the original images at those paths.

Search by text or by image:

```bash
python clip/clip_text_search.py --prompt "red pickup with roof rack"
python clip/clip_retrieval.py --query_image path/to/query.jpg
```

The first run downloads pretrained weights unless cached. Extraction and query scripts must use the same model and weights. These scripts perform exact similarity search. They operate directly on frozen CLIP embeddings.

## Reported experiment

The report describes vehicle datasets organized into coarse and fine classes, held-out fine classes, and CNN baselines using ArcFace and hierarchical triplet losses. It describes a learned projection head over frozen CLIP features and FAISS indexing. Those components are outside the quickstart above.

The report's retrieval tables contain these historical results:

| Model in the report | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| EfficientNet-B0 baseline | 0.196 | 0.586 | 0.768 |
| CLIP ViT-B/32 with frozen image encoder | 0.882 | 0.967 | 0.981 |

The report records 32 GPU-hours for the EfficientNet-B0 fine-tune and 3 GPU-hours for the CLIP head-training experiment with cached features. These are historical measurements of the stated experiments. Reproducing them requires the original data, splits, trained head, and hardware configuration.

## Evaluation

[clip/clip_retrieval_and_evaluation.py](clip/clip_retrieval_and_evaluation.py) computes class-based Recall@K on one supplied embedding set, excluding each query's own image. It infers labels from parent directory names and generates recall plots and a t-SNE visualization.

To reproduce the report's open-set experiment, use its original held-out-class split and query/gallery protocol. The supplied evaluation utility uses all supplied embeddings as both queries and gallery, so its scores depend on the input data. It allocates a pairwise distance matrix and is intended for manageable datasets. Its PCA and t-SNE defaults also require a sufficient number of samples.

## Repository layout

- [clip/](clip/) contains the frozen-encoder quickstart.
- [models/](models/) contains CNN baseline and metric-learning code.
- [data/](data/) contains dataset preparation utilities.
- [evaluation/](evaluation/) contains additional embedding and retrieval scripts.
- [report/final_report.pdf](report/final_report.pdf) contains the original study.
- [requirements.txt](requirements.txt) lists dependencies.

The original image datasets, trained checkpoints, and extracted embeddings must be supplied separately.
