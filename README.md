# xLM — Job Descriptions Language Model

> The foundational model layer of the xHR ecosystem. Training a GPT-2 style transformer from scratch on real-world job description data, to understand how large language models work at the implementation level.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange?logo=pytorch)
![Part of](https://img.shields.io/badge/Part%20of-xHR%20Ecosystem-black)
![Based on](https://img.shields.io/badge/Based%20on-Karpathy%2FnanoGPT-black?logo=github)
![License](https://img.shields.io/badge/License-MIT-brightgreen)

---

## Why this project?

Most people use LLMs by calling an API. This project goes one level deeper — training a GPT-style transformer **from scratch**, character by character, to understand exactly what happens inside the model: attention, positional encoding, tokenization, and autoregressive generation.

The dataset is job descriptions from AI and software engineering roles, which ties directly to my [xHR — AI Job Application Agent](https://github.com/ajaykattevirupu/job-copilot) project. The model learns the structure and language patterns of real job postings, which is useful for understanding how AI can generate and evaluate career-related text.

---

## What it generates

After training, the model can generate realistic job description text from a prompt:

**Input prompt:**
```
Job Title: Senior AI Engineer
```

**Model output (sample):**
```
Job Title: Senior AI Engineer
Company: TechOps Inc
Location: Remote

We are looking for a Senior AI Engineer to build and deploy LLM-powered
applications using Python, LangChain, and OpenAI. You will design RAG
pipelines, fine-tune open-source models, and collaborate with product
teams to ship AI features end-to-end.

Requirements:
- 2+ years building AI/ML systems in production
- Strong Python and PyTorch skills
- Experience with vector databases and transformer models
```

---

## What I learned

- How **self-attention** works mathematically — queries, keys, values, and scaled dot-product attention
- How **character-level tokenization** differs from BPE tokenization used in GPT-2/GPT-4
- How **autoregressive generation** works — predicting one token at a time using the previous context
- How **training loss curves** reveal overfitting, underfitting, and good convergence
- How **model size vs dataset size** tradeoffs affect what the model can learn
- Why **temperature** and **top-k sampling** affect the creativity vs coherence of generated text

---

## Architecture

This uses Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) — a clean, minimal implementation of GPT-2 in ~300 lines of PyTorch.

| Parameter | Value |
|---|---|
| Model | GPT-2 style (character-level) |
| Layers | 4 transformer blocks |
| Attention heads | 4 |
| Embedding dim | 128 |
| Context length | 256 characters |
| Dataset | Job descriptions (AI & software roles) |
| Tokenization | Character-level (vocab ~80 chars) |
| Training steps | 3,000 iterations |
| Parameters | ~1.5M |

---

## Project Structure

```
nanogpt-jobs/
├── data/
│   └── job_descriptions/
│       ├── job_descriptions.txt   # Training dataset — AI/software job postings
│       ├── prepare.py             # Tokenize dataset → train.bin, val.bin, meta.pkl
│       ├── train.bin              # Tokenized training data (generated)
│       ├── val.bin                # Tokenized validation data (generated)
│       └── meta.pkl               # Vocabulary and tokenizer (generated)
├── config/
│   └── train_jobs.py              # Training hyperparameters for this dataset
├── out-jobs/
│   └── ckpt.pt                    # Trained model checkpoint (generated after training)
├── model.py                       # GPT model definition (from nanoGPT)
├── train.py                       # Training loop (from nanoGPT)
├── generate.py                    # Sample text from trained checkpoint
├── plot_loss.py                   # Plot training and validation loss curves
├── loss_curve.png                 # Training loss chart (generated after training)
└── README.md
```

---

## Setup & Usage

### 1. Install dependencies

```bash
pip install torch numpy matplotlib
```

### 2. Prepare the dataset

```bash
python data/job_descriptions/prepare.py
```

This tokenizes the text and saves `train.bin`, `val.bin`, and `meta.pkl`.

### 3. Train the model

```bash
# GPU (recommended, ~15 min on T4)
python train.py config/train_jobs.py | tee training.log

# CPU (works, takes longer ~1-2 hours)
python train.py config/train_jobs.py --device cpu | tee training.log
```

### 4. Generate job description text

```bash
# Default prompt
python generate.py

# Custom prompt
python generate.py --prompt "Job Title: Senior AI Engineer" --max_tokens 400

# More creative output
python generate.py --prompt "Requirements:" --temperature 1.0 --top_k 50
```

### 5. Plot the loss curve

```bash
python plot_loss.py --log training.log
```

---

## Loss Curve

Training and validation loss across 3,000 iterations on the job descriptions dataset.

![Loss Curve](loss_curve.png)

---

## xLM + xHR — Two sides of the same coin

| | xHR (job-copilot) | xLM |
|---|---|---|
| What | AI job application agent | Job description language model |
| How | GPT-4o-mini via API | GPT-2 style, trained from scratch |
| Layer | Product | Research / Foundational model |

xHR uses large frontier models to tailor resumes and score job fit. xLM goes one level deeper — training a GPT-style transformer from scratch on the same job description data, building intuition for why prompt engineering works, why temperature matters, and what the model is actually doing when it generates text.

---

## Credits

- [nanoGPT](https://github.com/karpathy/nanoGPT) by Andrej Karpathy — the cleanest GPT implementation out there
- Job descriptions dataset curated from public AI/software engineering job postings

---

## Author

**Ajay Kattevirupu** · [LinkedIn](https://linkedin.com/in/ajayk1999) · [GitHub](https://github.com/ajaykattevirupu)

---

## License

MIT
