"""
plot_loss.py — Plot training and validation loss curves from nanoGPT log output.

Usage:
    # Pipe training output to a log file, then plot:
    python train.py config/train_jobs.py | tee training.log
    python plot_loss.py

    # Or point directly at your log file:
    python plot_loss.py --log training.log
"""

import re
import argparse
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

parser = argparse.ArgumentParser()
parser.add_argument('--log', type=str, default='training.log', help='Path to training log file')
args = parser.parse_args()

# — Parse log —————————————————————————————————————————————————————————————————
train_steps, train_losses = [], []
val_steps,   val_losses   = [], []

try:
    with open(args.log, 'r') as f:
        for line in f:
            # Match: "iter 100: loss 2.3456, time ..."
            m_train = re.search(r'iter\s+(\d+):.*?loss\s+([\d.]+)', line)
            if m_train:
                train_steps.append(int(m_train.group(1)))
                train_losses.append(float(m_train.group(2)))

            # Match: "step  100: train loss 1.23, val loss 1.45"
            m_val = re.search(r'step\s+\d+:.*?val loss\s+([\d.]+)', line)
            if m_val and train_steps:
                val_steps.append(train_steps[-1])
                val_losses.append(float(m_val.group(1)))
except FileNotFoundError:
    print(f"Log file '{args.log}' not found.")
    print("Run training first:  python train.py config/train_jobs.py | tee training.log")
    exit(1)

if not train_losses:
    print("No loss values found in log file. Make sure training has started.")
    exit(1)

# — Plot ———————————————————————————————————————————————————————————————————————
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(train_steps, train_losses, label='Train Loss', color='#2563EB', linewidth=1.5, alpha=0.8)
if val_losses:
    ax.plot(val_steps, val_losses, label='Val Loss', color='#DC2626', linewidth=2, marker='o', markersize=4)

ax.set_title('nanoGPT Training on Job Descriptions Dataset', fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Iteration', fontsize=12)
ax.set_ylabel('Cross-Entropy Loss', fontsize=12)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
ax.set_facecolor('#F9FAFB')
fig.patch.set_facecolor('white')

plt.tight_layout()
out_path = 'loss_curve.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"Loss curve saved to '{out_path}'")
plt.show()
