# config/train_jobs.py
# Training configuration for nanoGPT on job descriptions dataset.
# Tuned for a single GPU (or CPU) — trains in ~15 min on a T4 GPU.
#
# Run with:
#   python train.py config/train_jobs.py

# — Dataset ————————————————————————————————————————————————————————————————————
dataset    = 'job_descriptions'
out_dir    = 'out-jobs'
init_from  = 'scratch'           # train from scratch (not a GPT-2 checkpoint)

# — Logging & checkpoints —————————————————————————————————————————————————————
eval_interval   = 100            # evaluate every N iterations
eval_iters      = 20             # how many batches to use for evaluation
log_interval    = 10             # print loss every N iterations

# — Model architecture ————————————————————————————————————————————————————————
# Small model — fast to train, still generates coherent job description text
n_layer    = 4                   # number of transformer layers
n_head     = 4                   # number of attention heads
n_embd     = 128                 # embedding dimension
block_size = 64                  # context length — short for fast CPU training
dropout    = 0.1

# vocab_size is read automatically from data/meta.pkl (set by prepare.py)

# — Training hyperparameters ——————————————————————————————————————————————————
batch_size     = 4               # small batch = fast iter on CPU
max_iters      = 200             # total training steps (~7 min on CPU)
learning_rate  = 1e-3            # higher LR is fine for small models
weight_decay   = 1e-1

# — Hardware ——————————————————————————————————————————————————————————————————
# compile = False               # set True for PyTorch 2.0 speedup (Linux/GPU)
