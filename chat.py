"""
nano-chatgpt: Interactive chat using nanoGPT + pretrained GPT-2 weights.

Usage:
    python chat.py                          # uses gpt2 (124M) by default
    python chat.py --model gpt2-medium     # uses gpt2-medium (350M)
    python chat.py --checkpoint out/ckpt.pt  # load a custom trained checkpoint

Architecture: Andrej Karpathy's nanoGPT
Source: https://github.com/karpathy/nanoGPT
"""

import os
import sys
import argparse
import pickle
from contextlib import nullcontext

import torch
import tiktoken

from model import GPT, GPTConfig

# ─────────────────────────────────────────────
#  Prompt template (GPT-2 style "chat" format)
# ─────────────────────────────────────────────
SYSTEM_PROMPT = (
    "The following is a conversation between a human and a helpful, "
    "knowledgeable AI assistant.\n\n"
)

def build_prompt(history: list[dict]) -> str:
    """Turn the conversation history into a single string for the model."""
    text = SYSTEM_PROMPT
    for turn in history:
        role = turn["role"].capitalize()
        content = turn["content"]
        text += f"{role}: {content}\n"
    text += "Assistant:"
    return text


def extract_reply(generated: str, prompt: str) -> str:
    """Strip the prompt prefix and stop at the next 'Human:' turn."""
    reply = generated[len(prompt):]
    # Cut off at the next speaker token so we don't bleed into a hallucinated turn
    for stop in ["\nHuman:", "\nAssistant:", "<|endoftext|>"]:
        if stop in reply:
            reply = reply[:reply.index(stop)]
    return reply.strip()


# ─────────────────────────────────────────────
#  Model loading
# ─────────────────────────────────────────────
def load_model(args, device):
    if args.checkpoint:
        print(f"Loading checkpoint: {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location=device)
        gptconf = GPTConfig(**ckpt["model_args"])
        model = GPT(gptconf)
        state_dict = ckpt["model"]
        # strip _orig_mod. prefix added by torch.compile
        state_dict = {
            (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
            for k, v in state_dict.items()
        }
        model.load_state_dict(state_dict)

        # load custom tokenizer if available
        enc = None
        if "config" in ckpt and "dataset" in ckpt["config"]:
            meta_path = os.path.join("data", ckpt["config"]["dataset"], "meta.pkl")
            if os.path.exists(meta_path):
                with open(meta_path, "rb") as f:
                    meta = pickle.load(f)
                stoi, itos = meta["stoi"], meta["itos"]
                encode = lambda s: [stoi[c] for c in s]
                decode = lambda l: "".join([itos[i] for i in l])
                return model, encode, decode
        # fallback to gpt2 tiktoken
        enc = tiktoken.get_encoding("gpt2")
        encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
        decode = lambda l: enc.decode(l)
        return model, encode, decode

    else:
        model_type = args.model
        model = GPT.from_pretrained(model_type, dict(dropout=0.0))
        enc = tiktoken.get_encoding("gpt2")
        encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
        decode = lambda l: enc.decode(l)
        return model, encode, decode


# ─────────────────────────────────────────────
#  Chat loop
# ─────────────────────────────────────────────
def chat(model, encode, decode, args, device):
    model.eval()
    model.to(device)

    # autocast context
    device_type = "cuda" if "cuda" in device else "cpu"
    dtype = (
        "bfloat16"
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else "float16"
    )
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    ctx = (
        nullcontext()
        if device_type == "cpu"
        else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
    )

    history: list[dict] = []

    print("\n" + "="*60)
    print("  nano-chatgpt  |  powered by nanoGPT + GPT-2")
    print("="*60)
    print("Type your message and press Enter. Commands:")
    print("  /reset   - clear conversation history")
    print("  /quit    - exit")
    print("="*60 + "\n")

    while True:
        # get user input
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("/quit", "/exit", "/q"):
            print("Goodbye!")
            break

        if user_input.lower() == "/reset":
            history.clear()
            print("[Conversation reset]\n")
            continue

        # add user turn
        history.append({"role": "human", "content": user_input})

        # build prompt
        prompt = build_prompt(history)
        prompt_ids = encode(prompt)

        # make sure we don't exceed block size
        max_prompt = model.config.block_size - args.max_new_tokens
        if len(prompt_ids) > max_prompt:
            # trim oldest history turns to fit
            while len(prompt_ids) > max_prompt and len(history) > 1:
                history.pop(0)
                prompt = build_prompt(history)
                prompt_ids = encode(prompt)

        x = torch.tensor(prompt_ids, dtype=torch.long, device=device)[None, ...]

        # generate with streaming output
        print("Assistant: ", end="", flush=True)
        generated_ids = list(prompt_ids)

        with torch.no_grad():
            with ctx:
                for token_id in model.generate_streaming(
                    x,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                ):
                    generated_ids.append(token_id)
                    token_text = decode([token_id])
                    print(token_text, end="", flush=True)

                    # stop if we hit a human turn or end token
                    decoded_so_far = decode(generated_ids[len(prompt_ids):])
                    if any(stop in decoded_so_far for stop in ["\nHuman:", "\nAssistant:", "<|endoftext|>"]):
                        break

        full_reply = decode(generated_ids[len(prompt_ids):])
        reply = extract_reply(full_reply, "")
        print()  # newline after streamed output

        # add assistant turn to history
        history.append({"role": "assistant", "content": reply})
        print()


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="nano-chatgpt: chat with nanoGPT")
    parser.add_argument(
        "--model",
        type=str,
        default="gpt2",
        choices=["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"],
        help="Pretrained GPT-2 variant to use (default: gpt2)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to a custom nanoGPT checkpoint (.pt file)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run on: cpu, cuda, mps (default: auto-detect)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=200,
        help="Max tokens to generate per reply (default: 200)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature. Lower = more focused. (default: 0.8)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top-k sampling. Set to 0 to disable. (default: 50)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    args = parser.parse_args()

    if args.top_k == 0:
        args.top_k = None

    torch.manual_seed(args.seed)
    if "cuda" in args.device:
        torch.cuda.manual_seed(args.seed)

    print(f"Using device: {args.device}")
    model, encode, decode = load_model(args, args.device)
    chat(model, encode, decode, args, args.device)


if __name__ == "__main__":
    main()
