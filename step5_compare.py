
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Read latest result for each mode and batch size
rows = {}

with open("results.csv", "r") as f:
    for r in csv.DictReader(f):
        rows[(r["mode"], int(r["batch_size"]))] = r

batch_sizes = sorted({bs for mode, bs in rows})

def get(mode, bs, key):
    r = rows.get((mode, bs))
    if not r:
        return 0
    try:
        return float(r[key])
    except (ValueError, TypeError):
        return 0

# Print comparison table
print("Batch | Mode | Epoch time | Peak memory | Accuracy")
print("-" * 60)

for bs in batch_sizes:
    for mode in ("FP32", "AMP"):
        r = rows.get((mode, bs))
        if r:
            print(
                f"{bs:5} | {mode:4} | "
                f"{r['avg_epoch_s']:10} | "
                f"{r['peak_mem_mb']:11} | "
                f"{r['final_acc']}"
            )

# AMP comparison
print("\nAMP compared with FP32:")

for bs in batch_sizes:
    t32 = get("FP32", bs, "avg_epoch_s")
    t16 = get("AMP", bs, "avg_epoch_s")
    m32 = get("FP32", bs, "peak_mem_mb")
    m16 = get("AMP", bs, "peak_mem_mb")
    a32 = get("FP32", bs, "final_acc")
    a16 = get("AMP", bs, "final_acc")

    if t32 and t16 and m32 and m16:
        print(
            f"Batch {bs}: Speed-up {t32/t16:.2f}x, "
            f"Memory saved {100*(1-m16/m32):.1f}%, "
            f"Accuracy difference {a16-a32:+.2f} points"
        )

# Create manual-required comparison chart
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
w = 0.38

for ax, key, title in [
    (axes[0], "avg_epoch_s", "Time per epoch (s)"),
    (axes[1], "peak_mem_mb", "Peak GPU memory (MB)")
]:
    for k, mode in enumerate(("FP32", "AMP")):
        vals = [get(mode, bs, key) for bs in batch_sizes]
        ax.bar(
            [i + k*w for i in range(len(batch_sizes))],
            vals, w, label=mode
        )

    ax.set_xticks([i + w/2 for i in range(len(batch_sizes))])
    ax.set_xticklabels(batch_sizes)
    ax.set_xlabel("Batch size")
    ax.set_title(title)
    ax.legend()

plt.tight_layout()
plt.savefig("comparison.png", dpi=150)
print("\nSaved chart: comparison.png")
