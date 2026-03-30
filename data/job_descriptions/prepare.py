"""
prepare.py — Tokenize the job descriptions dataset for nanoGPT training.
Uses character-level tokenization (same approach as nanoGPT's Shakespeare example).
"""

import os
import pickle
import numpy as np

# — Load dataset ——————————————————————————————————————————————————————————————
input_file = os.path.join(os.path.dirname(__file__), 'job_descriptions.txt')
with open(input_file, 'r', encoding='utf-8') as f:
    data = f.read()

print(f"Dataset loaded: {len(data):,} characters")

# — Build character-level vocabulary ——————————————————————————————————————————
chars = sorted(list(set(data)))
vocab_size = len(chars)
print(f"Vocabulary size: {vocab_size} unique characters")

# Mappings
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# — Train / validation split (90 / 10) ————————————————————————————————————————
n = len(data)
train_data = data[:int(n * 0.9)]
val_data   = data[int(n * 0.9):]

train_ids = encode(train_data)
val_ids   = encode(val_data)

print(f"Train tokens : {len(train_ids):,}")
print(f"Val tokens   : {len(val_ids):,}")

# — Save as binary arrays —————————————————————————————————————————————————————
train_ids = np.array(train_ids, dtype=np.uint16)
val_ids   = np.array(val_ids,   dtype=np.uint16)

train_ids.tofile(os.path.join(os.path.dirname(__file__), 'train.bin'))
val_ids.tofile(  os.path.join(os.path.dirname(__file__), 'val.bin'))

# — Save metadata —————————————————————————————————————————————————————————————
meta = {'vocab_size': vocab_size, 'itos': itos, 'stoi': stoi}
with open(os.path.join(os.path.dirname(__file__), 'meta.pkl'), 'wb') as f:
    pickle.dump(meta, f)

print(f"\nDone! Saved train.bin, val.bin, meta.pkl")
print(f"vocab_size = {vocab_size}  (update config/train_jobs.py accordingly)")
