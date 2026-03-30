"""
Train a nano-GPT from scratch (or fine-tune GPT-2) on character-level data.

Quick start (train on Shakespeare):
    python data/shakespeare/prepare.py   # download & tokenize
    python train.py                       # train a small GPT

For fine-tuning from GPT-2:
    python train.py --init_from gpt2 --dataset shakespeare

Source: adapted from https://github.com/karpathy/nanoGPT
"""

import os
import sys
import time
import math
import pickle
import argparse
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn import functional as F

from model import GPTConfig, GPT

# ─────────────────────────────────────────────
#  Defaults (override via CLI flags)
# ─────────────────────────────────────────────
def get_args():
    # Config-file support: python train.py config/train_jobs.py [extra flags]
    if len(sys.argv) > 1 and sys.argv[1].endswith('.py'):
        config_file = sys.argv.pop(1)
        cfg = {}
        exec(open(config_file).read(), cfg)
        # Store config vars so we can apply them as defaults after defining args
        _cfg_overrides = {k: v for k, v in cfg.items() if not k.startswith('_')}
    else:
        _cfg_overrides = {}

    p = argparse.ArgumentParser()
    # I/O
    p.add_argument("--out_dir",        default="out")
    p.add_argument("--dataset",        default="shakespeare",
                   help="subfolder under data/ containing train.bin and val.bin")
    p.add_argument("--init_from",      default="scratch",
                   choices=["scratch", "resume", "gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"])
    # training
    p.add_argument("--max_iters",      type=int,   default=5000)
    p.add_argument("--batch_size",     type=int,   default=12)
    p.add_argument("--block_size",     type=int,   default=256)
    p.add_argument("--learning_rate",  type=float, default=1e-3)
    p.add_argument("--weight_decay",   type=float, default=1e-1)
    p.add_argument("--grad_clip",      type=float, default=1.0)
    p.add_argument("--eval_interval",  type=int,   default=250)
    p.add_argument("--eval_iters",     type=int,   default=200)
    p.add_argument("--log_interval",   type=int,   default=10)
    # model (used only when init_from='scratch')
    p.add_argument("--n_layer",        type=int,   default=6)
    p.add_argument("--n_head",         type=int,   default=6)
    p.add_argument("--n_embd",         type=int,   default=384)
    p.add_argument("--dropout",        type=float, default=0.2)
    p.add_argument("--bias",           action="store_true", default=False)
    # system
    p.add_argument("--device",         default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--compile",        action="store_true", default=False)
    p.add_argument("--seed",           type=int,   default=1337)

    # Apply config-file overrides as defaults (CLI flags still win)
    if _cfg_overrides:
        known_dests = {a.dest for a in p._actions}
        p.set_defaults(**{k: v for k, v in _cfg_overrides.items() if k in known_dests})

    return p.parse_args()


def get_batch(split, data_dir, block_size, batch_size, device, device_type):
    fname = "train.bin" if split == "train" else "val.bin"
    data = np.memmap(os.path.join(data_dir, fname), dtype=np.uint16, mode="r")
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
    if device_type == "cuda":
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


@torch.no_grad()
def estimate_loss(model, data_dir, block_size, batch_size, eval_iters, device, device_type, ctx):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split, data_dir, block_size, batch_size, device, device_type)
            with ctx:
                _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


def get_lr(it, warmup_iters, lr_decay_iters, learning_rate, min_lr=1e-4):
    if it < warmup_iters:
        return learning_rate * it / warmup_iters
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def main():
    args = get_args()
    torch.manual_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    device_type = "cuda" if "cuda" in args.device else "cpu"

    dtype = (
        "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float16"
    )
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    ctx = (
        nullcontext()
        if device_type == "cpu"
        else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(dtype == "float16"))

    data_dir = os.path.join("data", args.dataset)

    # load vocab size from meta if available
    meta_path = os.path.join(data_dir, "meta.pkl")
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        vocab_size = meta["vocab_size"]
        print(f"vocab_size = {vocab_size} (from {meta_path})")
    else:
        vocab_size = 50304  # default GPT-2 rounded
        print(f"No meta.pkl found, using vocab_size = {vocab_size}")

    # ── Build model ──────────────────────────────────────
    if args.init_from == "scratch":
        print("Initialising model from scratch")
        model_args = dict(
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            block_size=args.block_size,
            bias=args.bias,
            vocab_size=vocab_size,
            dropout=args.dropout,
        )
        gptconf = GPTConfig(**model_args)
        model = GPT(gptconf)

    elif args.init_from == "resume":
        ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
        print(f"Resuming from {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location=args.device)
        model_args = checkpoint["model_args"]
        gptconf = GPTConfig(**model_args)
        model = GPT(gptconf)
        state_dict = checkpoint["model"]
        state_dict = {
            (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
            for k, v in state_dict.items()
        }
        model.load_state_dict(state_dict)

    else:  # gpt2 variants — fine-tune
        print(f"Fine-tuning from {args.init_from}")
        model = GPT.from_pretrained(args.init_from, dict(dropout=args.dropout))
        model.crop_block_size(args.block_size)
        model_args = dict(
            n_layer=model.config.n_layer,
            n_head=model.config.n_head,
            n_embd=model.config.n_embd,
            block_size=model.config.block_size,
            bias=model.config.bias,
            vocab_size=model.config.vocab_size,
            dropout=args.dropout,
        )

    model.to(args.device)

    if args.compile:
        print("Compiling model (requires PyTorch 2.0+)...")
        model = torch.compile(model)

    optimizer = model.configure_optimizers(
        args.weight_decay, args.learning_rate, (0.9, 0.95), device_type
    )

    # ── Training loop ─────────────────────────────────────
    warmup_iters = 100
    lr_decay_iters = args.max_iters
    best_val_loss = float("inf")

    X, Y = get_batch("train", data_dir, args.block_size, args.batch_size, args.device, device_type)
    t0 = time.time()

    for iter_num in range(args.max_iters + 1):

        # evaluate
        if iter_num % args.eval_interval == 0:
            losses = estimate_loss(
                model, data_dir, args.block_size, args.batch_size,
                args.eval_iters, args.device, device_type, ctx
            )
            print(f"step {iter_num:5d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                if iter_num > 0:
                    ckpt = {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "model_args": model_args,
                        "iter_num": iter_num,
                        "best_val_loss": best_val_loss,
                        "config": vars(args),
                    }
                    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
                    print(f"  -> saving checkpoint to {ckpt_path}")
                    torch.save(ckpt, ckpt_path)

        if iter_num == args.max_iters:
            break

        # update learning rate
        lr = get_lr(iter_num, warmup_iters, lr_decay_iters, args.learning_rate)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # forward / backward
        with ctx:
            logits, loss = model(X, Y)

        X, Y = get_batch("train", data_dir, args.block_size, args.batch_size, args.device, device_type)

        scaler.scale(loss).backward()
        if args.grad_clip != 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if iter_num % args.log_interval == 0:
            t1 = time.time()
            dt = t1 - t0
            t0 = t1
            lossf = loss.item()
            print(f"iter {iter_num:5d}: loss {lossf:.4f}, lr {lr:.2e}, time {dt*1000:.1f}ms")

    print("Training complete.")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Checkpoint saved to: {os.path.join(args.out_dir, 'ckpt.pt')}")


if __name__ == "__main__":
    main()
