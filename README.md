# Lawyer Engine • Indian legal research prototype

This repository adds 256 trainable feed-forward units to [Qwen3.5-9B-Base](https://huggingface.co/Qwen/Qwen3.5-9B-Base/tree/68c46c4b3498877f3ef123c856ecfde50c39f404). It contains the initialized adapter, a fixed reference to the upstream model, a supervised training script and a local draft generator. The adapter has not undergone legal training. It carries no measured improvement in reasoning, citation accuracy or language coverage.

## Five-role case review

Use the [case review guide](CASE_REVIEW.md) for local evidence intake, strategy and counterargument review, mentor feedback, supervised example preparation and blinded comparisons. Start with the [fictional delivery matter](examples/delivery.json). The workflow checks source IDs and filters supplied authorities by metadata. Source support and legal correctness require an advocate.

## What changed

| Language decoder blocks (zero-based) | Original width | Effective width |
| --- | ---: | ---: |
| 0–27 | 12,288 | 12,288 |
| 28–31 | 12,288 | 12,352 |

Each widened block adds a parallel SwiGLU path with 64 units. It computes `original(x) + down(silu(gate(x)) * up(x))`. Each new path has three trainable matrices. Across four blocks this makes 4 × 3 × 4,096 × 64 = **3,145,728 trainable parameters**. Original weights, attention, tokenizer and vision encoder stay frozen. The trainer accepts text only.

The final four blocks are an experimental choice to limit backpropagation cost. There is no evidence these units specifically encode legal reasoning. The gate and up rows are initialized from existing neurons selected by the largest L2 norms of the corresponding down-projection columns. The new down projection starts at zero. At the first update the output projection receives gradients. Subsequent steps can also change the gate and up projections. Omit the expansion to recover the original model.

## Files and provenance

- `base` is a Git submodule pinned to Qwen commit `68c46c4b3498877f3ef123c856ecfde50c39f404`. About 19.3 GB of upstream tensors remain hosted on Hugging Face. Use one of the download options below.
- `model/lock.json` pins sizes and SHA-256 values. The matching original configuration and weight index are included for inspection.
- `model/initial.safetensors` contains the four new blocks' gate, up and down tensors in BF16. SHA-256 is `081f66590333f2ed1e399f8fe92c43ec94f38eea8e44e16b248afb9129448fbc`. The adapter is promoted to FP32 during training.
- `model/expansion.json` records the selected rows and hashes of the 12 source tensors. `inspect_blocks.py` reproduces selection from verified local weights.
- The configuration, index and initialization derive from Qwen3.5-9B-Base under Apache 2.0. See [upstream license](model/LICENSE). The adapter copies selected gate and up weights and replaces the added output columns with zeros.

## Setup

Use Python 3.12 and an appropriate PyTorch 2.10 build for your machine. Full-model runs need BF16 support and enough memory for the base, activations, logits and runtime buffers. The download size is not a GPU memory estimate. These commands assume a fresh clone without recursive submodule fetching.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python checkpoint.py
python inspect_blocks.py --output runs/rebuilt.safetensors
```

Alternatively, with Git LFS installed, use `git submodule update --init base` and `python checkpoint.py --offline --folder base`. Add `--folder base` to the inspection and training commands instead of downloading a second copy. The scripts verify the local files before use. Initializing a fresh adapter from the pinned row indices is also available through `python lawyer.py init --output runs/fresh.safetensors`.

## Supervised training

Prepare authorized, de-identified, advocate-reviewed examples locally in `private/train.jsonl`. Each line contains one question, source text and a reference answer. This fictional format example is only for testing the data path.

```json
{"question":"Can we establish who signed this notice?","sources":"Exhibit A, page 1. The signature box is blank.","answer":"Exhibit A, page 1 does not identify a signer. Request the executed copy and proof of service before attributing the notice."}
```

```sh
python lawyer.py train --adapter model/initial.safetensors --input private/train.jsonl --output runs/pilot.safetensors
python lawyer.py draft --adapter runs/pilot.safetensors --input private/question.json
```

A draft input is one JSON object with question and sources. The training command takes one pass with batch size one, masks the prompt in the loss and rejects overlength examples. It saves only the adapter. A later run can use that adapter as a starting point with a fresh optimizer. The default 2,048-token budget and learning rate are trial settings. Do not publish client records, prompts or confidential checkpoints in this public repository.

## Validation boundary

- CPU tests used byte ranges of the pinned checkpoint covering the 12 actual MLP matrices, 1,207,959,552 bytes total. The four individual BF16 blocks matched the original outputs exactly at initialization on random inputs. Each new down projection received a finite nonzero gradient. Full-shard verification is available through the download script and was not performed in the partial test.
- An allocation-free model check tested the actual architecture and parameter count. A small randomly initialized Qwen model tested training, base freezing, reload and generation. The real tokenizer formatted English, Hindi and Punjabi examples.
- Full 9B training, generation and legal evaluation remain untested. The system prompt requests source support. This implementation does not retrieve legislation or independently validate citations.
- Before deployment, compare the original and trained variants on held-out matters separated by case family and date. Include state-specific provisions, changes in applicable law, missing facts, unsupported citations and multilingual drafting. Have advocates check authorities and score substantive errors separately from formatting. Treat generated text as an unverified draft.
