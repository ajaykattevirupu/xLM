"""
generate.py — Sample job description text from a trained nanoGPT checkpoint.

Usage:
    # After training:
    python generate.py

    # With a custom prompt:
    python generate.py --prompt "Job Title: Senior AI Engineer" --max_tokens 300
"""

import os
import pickle
import argparse
import torch
from contextlib import nullcontext

# — Parse arguments ————————————————————————————————————————————————————————————
parser = argparse.ArgumentParser(description="Generate job description text from trained nanoGPT")
parser.add_argument('--prompt',      type=str,   default="Job Title:", help="Seed text to start generation")
parser.add_argument('--max_tokens',  type=int,   default=500,          help="Number of tokens to generate")
parser.add_argument('--temperature', type=float, default=0.8,          help="Sampling temperature (higher = more creative)")
parser.add_argument('--top_k',       type=int,   default=40,           help="Top-k sampling (0 = disabled)")
parser.add_argument('--checkpoint',  type=str,   default='out-jobs/ckpt.pt', help="Path to checkpoint")
parser.add_argument('--num_samples', type=int,   default=3,            help="Number of samples to generate")
args = parser.parse_args()

# — Device setup ———————————————————————————————————————————————————————————————
device  = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype   = 'float16' if torch.cuda.is_available() else 'float32'
ptdtype = {'float32': torch.float32, 'float16': torch.float16}[dtype]
ctx     = nullcontext() if device == 'cpu' else torch.amp.autocast(device_type='cuda', dtype=ptdtype)

print(f"Using device: {device}")

# — Load checkpoint ————————————————————————————————————————————————————————————
if not os.path.exists(args.checkpoint):
    print(f"Checkpoint not found at '{args.checkpoint}'")
    print("Train the model first:  python train.py config/train_jobs.py")
    exit(1)

checkpoint = torch.load(args.checkpoint, map_location=device)
gptconf    = checkpoint['model_args']

# Load model
from model import GPTConfig, GPT
model = GPT(GPTConfig(**gptconf))
state_dict = checkpoint['model']
# Strip any compile prefix
unwanted = '_orig_mod.'
state_dict = {(k[len(unwanted):] if k.startswith(unwanted) else k): v for k, v in state_dict.items()}
model.load_state_dict(state_dict)
model.eval()
model.to(device)

# — Load tokenizer ————————————————————————————————————————————————————————————
meta_path = os.path.join('data', 'job_descriptions', 'meta.pkl')
if not os.path.exists(meta_path):
    print(f"meta.pkl not found at '{meta_path}'. Run data/job_descriptions/prepare.py first.")
    exit(1)

with open(meta_path, 'rb') as f:
    meta = pickle.load(f)

stoi = meta['stoi']
itos = meta['itos']
encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: ''.join([itos[i] for i in l])

# — Generate ——————————————————————————————————————————————————————————————————
print(f"\nPrompt: \"{args.prompt}\"")
print(f"Generating {args.num_samples} sample(s) of {args.max_tokens} tokens...\n")
print("=" * 60)

x = torch.tensor(encode(args.prompt), dtype=torch.long, device=device)[None, ...]

with torch.no_grad():
    with ctx:
        for i in range(args.num_samples):
            y = model.generate(x, args.max_tokens, temperature=args.temperature, top_k=args.top_k)
            print(f"\n--- Sample {i+1} ---")
            print(decode(y[0].tolist()))
            print("=" * 60)
