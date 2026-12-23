Experiment 7: Mixed Precision Model Training
1. Introduction
Mixed Precision Training is a deep learning technique that combines different numerical precisions to improve training performance and reduce GPU memory usage.

Traditional deep learning training commonly uses 32-bit floating-point precision (FP32). Automatic Mixed Precision (AMP) uses lower precision, such as FP16, for selected operations while keeping other operations in FP32 when needed.

In this experiment, a Convolutional Neural Network (CNN) is trained on the CIFAR-10 dataset using both FP32 and AMP. Their execution time, test accuracy, and GPU memory consumption are compared.
2. Objectives
1. Implement a CNN model using PyTorch.
2. Train the model using standard FP32 precision.
3. Use Automatic Mixed Precision with autocast.
4. Understand the purpose of GradScaler.
5. Compare FP32 and AMP training performance.
6. Evaluate batch sizes 32, 64, 128, and 256.
7. Visualize execution time, accuracy, and GPU memory usage.
3. System Configuration
Parameter	Configuration
Operating System	Windows 11
GPU	NVIDIA GeForce RTX 5060 Ti
GPU Memory	Approximately 15.9 GB
Compute Capability	12.0
Tensor Core Support	Yes
Python	3.12.10
PyTorch	2.12.0.dev20260408+cu128
CUDA Available	True
Dataset	CIFAR-10
System information screenshot

4. Dataset Description
The CIFAR-10 dataset contains 60,000 colour images divided into 10 classes.
- 50,000 training images
- 10,000 test images
- Image dimensions: 32 × 32 pixels
- Colour channels: Red, Green, and Blue
- Number of classes: 10
The training set is used to train the CNN. The test set is used to evaluate its classification accuracy. The dataset is downloaded by torchvision when it is not already available locally. The dataset files are excluded from this Git repository using .gitignore.
5. CNN Model Architecture
A Convolutional Neural Network is implemented using PyTorch. The model contains four convolutional blocks followed by a classification layer.
Layer	Configuration
Convolution Block 1	3 input channels → 64 output channels
Convolution Block 2	64 → 128 channels
Convolution Block 3	128 → 256 channels
Convolution Block 4	256 → 256 channels
Activation	ReLU
Normalization	Batch Normalization
Pooling	Max Pooling
Final Pooling	Adaptive Average Pooling
Output Layer	Fully connected layer with 10 outputs
The model uses the Adam optimizer and Cross Entropy Loss.
6. Concepts Used
6.1 FP32 Training
FP32 represents each floating-point value using 32 bits. It provides stable numerical calculations and is a widely used standard for model training. It can use more memory and may take longer than mixed-precision training on supported GPUs.
6.2 Automatic Mixed Precision (AMP)
AMP automatically selects suitable numerical precision for supported operations. In this experiment, FP16 is used for suitable operations while model parameters remain in FP32.

Benefits:
- Can reduce GPU memory consumption.
- Can improve training speed on supported GPUs.
- Can use GPU Tensor Core capabilities where supported.
6.3 Autocast
autocast automatically selects the data type for eligible operations within its context.
with torch.autocast(device_type="cuda", dtype=torch.float16):
    outputs = model(inputs)
    loss = criterion(outputs, labels)
6.4 GradScaler
FP16 values have a smaller numerical range than FP32 values. During backpropagation, very small gradients may underflow. GradScaler helps reduce this problem by scaling the loss before backpropagation and adjusting the scale during training.
scaler = torch.amp.GradScaler("cuda")

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
7. Implementation and Source Code
Run the commands from the project directory:
cd C:\Users\PowerX\Documents\Experiment8_MixedPrecision
The following sections show the actual source code stored in this repository, followed by the command and related output image.
Step 0: Check the system configuration
File: step0_check.py

This script checks the PyTorch version, CUDA availability, GPU name, compute capability, GPU memory, and likely Tensor Core support.

Source code:
import torch

print("PyTorch version :", torch.__version__)
print("CUDA available  :", torch.cuda.is_available())

if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)

    print("GPU name        :", props.name)
    print("Compute capab.  :", f"{major}.{minor}")
    print("GPU memory (GB) :", round(props.total_memory / 1024**3, 1))

    if major >= 7:
        print("Tensor Cores    : probably yes")
    else:
        print("Tensor Cores    : no")
else:
    print("No CUDA GPU found.")

Execution command:
python step0_check.py
System information screenshot:

Step 1: Common implementation
File: lab_common.py

This is the shared implementation used by the FP32, AMP, and batch-size sweep scripts. It contains dataset loading, preprocessing, CNN architecture, evaluation, training, memory and time measurement, and CSV result saving.

Complete source code:
# lab_common.py - Shared code for Mixed Precision Training

import csv
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

# ---------------- Configuration ----------------

DATASET = "CIFAR10"
EPOCHS = 5
RESULTS_FILE = "results.csv"

FIELDS = [
    "mode", "batch_size", "epochs",
    "avg_epoch_s", "total_s",
    "final_acc", "peak_mem_mb"
]

assert torch.cuda.is_available(), "No CUDA GPU found."

device = torch.device("cuda")
torch.backends.cudnn.benchmark = True

# ---------------- 1. Load Dataset ----------------

def load_data():

    ds_class = getattr(torchvision.datasets, DATASET)

    train_ds = ds_class("./data", train=True, download=True)
    test_ds = ds_class("./data", train=False, download=True)

    def to_tensor(ds):

        x = torch.as_tensor(ds.data)

        if x.ndim == 3:
            x = x.unsqueeze(-1)

        x = x.permute(0, 3, 1, 2).float() / 255.0

        y = torch.as_tensor(ds.targets)

        return x, y

    x_train, y_train = to_tensor(train_ds)
    x_test, y_test = to_tensor(test_ds)

    mean = x_train.mean(dim=(0, 2, 3), keepdim=True)
    std = x_train.std(dim=(0, 2, 3), keepdim=True)

    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    return (
        x_train.to(device),
        y_train.to(device),
        x_test.to(device),
        y_test.to(device)
    )


train_x, train_y, test_x, test_y = load_data()

IN_CH = train_x.shape[1]

# ---------------- 2. CNN Architecture ----------------

def block(c_in, c_out, pool):

    layers = [
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU()
    ]

    if pool:
        layers.append(nn.MaxPool2d(2))

    return layers


class Net(nn.Module):

    def __init__(self, in_ch=3, num_classes=10):

        super().__init__()
        self.features = nn.Sequential(
            *block(in_ch, 64, False),
            *block(64, 128, True),
            *block(128, 256, True),
            *block(256, 256, False),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )

        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):

        return self.classifier(self.features(x))


# ---------------- 3. Test Accuracy ----------------

@torch.no_grad()
def evaluate(model, use_amp):

    model.eval()

    correct = 0

    for i in range(0, len(test_x), 1000):

        x = test_x[i:i + 1000]
        y = test_y[i:i + 1000]

        with torch.autocast(
            "cuda",
            dtype=torch.float16,
            enabled=use_amp
        ):
            pred = model(x).argmax(dim=1)

        correct += (pred == y).sum().item()

    return 100.0 * correct / len(test_x)


# ---------------- 4. Training Function ----------------

def run_experiment(use_amp, batch_size, epochs=EPOCHS, lr=1e-3):

    label = "AMP" if use_amp else "FP32"

    torch.manual_seed(0)
    torch.cuda.empty_cache()

    base_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    model = Net(IN_CH).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr
    )

    scaler = torch.amp.GradScaler(
        "cuda", enabled=use_amp
    )

    n = len(train_x)
    epoch_times = []
    acc = 0.0

    for epoch in range(1, epochs + 1):

        model.train()

        torch.cuda.synchronize()
        start = time.time()

        order = torch.randperm(n, device=device)

        for i in range(0, n, batch_size):

            idx = order[i:i + batch_size]

            x = train_x[idx]
            y = train_y[idx]

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                "cuda",
                dtype=torch.float16,
                enabled=use_amp
            ):
                loss = F.cross_entropy(model(x), y)

            scaler.scale(loss).backward()

            scaler.step(optimizer)
            scaler.update()

        torch.cuda.synchronize()

        epoch_times.append(time.time() - start)

        acc = evaluate(model, use_amp)
        print(
            f"[{label}] batch={batch_size} "
            f"epoch {epoch}/{epochs} "
            f"time={epoch_times[-1]:.2f}s "
            f"loss={loss.item():.3f} "
            f"test acc={acc:.2f}%"
        )

    peak_mb = (
        torch.cuda.max_memory_allocated() - base_mem
    ) / 1024**2

    # Skip first epoch (warm-up)
    avg_time = sum(epoch_times[1:]) / max(len(epoch_times) - 1, 1)

    return {
        "mode": label,
        "batch_size": batch_size,
        "epochs": epochs,
        "avg_epoch_s": round(avg_time, 2),
        "total_s": round(sum(epoch_times), 2),
        "final_acc": round(acc, 2),
        "peak_mem_mb": round(peak_mb)
    }


# ---------------- 5. Save Results ----------------

def save_result(result):

    new_file = not os.path.exists(RESULTS_FILE)

    with open(RESULTS_FILE, "a", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=FIELDS
        )

        if new_file:
            writer.writeheader()

        writer.writerow(result)

Step 2: FP32 baseline training
File: step2_fp32.py

The CNN is trained using standard FP32 precision with batch size 128 for 5 epochs. The result is printed and saved to results.csv.

Source code:
from lab_common import run_experiment, save_result

# Run normal FP32 training
result = run_experiment(
    use_amp=False,
    batch_size=128
)

print("\nFP32 Results:")
print(result)

# Save results
save_result(result)

Execution command:
python step2_fp32.py
Measured results:
Metric	FP32
Batch size	128
Epochs	5
Average epoch time	6.29 s
Total training time	52.46 s
Final test accuracy	66.01%
Peak GPU memory	4958 MB
FP32 training screenshot:

Step 3A: Autocast demonstration
File: step3_see_autocast.py

This script demonstrates the output data type with autocast disabled and enabled.

Source code:
import torch

print("GPU:", torch.cuda.get_device_name(0))

x = torch.randn(4, 4, device="cuda")

print("\nWithout autocast:")
with torch.autocast(device_type="cuda", enabled=False):
    y = x @ x
    print("Input dtype :", x.dtype)
    print("Output dtype:", y.dtype)

print("\nWith autocast:")
with torch.autocast(device_type="cuda", dtype=torch.float16):
    y = x @ x
    print("Input dtype :", x.dtype)
    print("Output dtype:", y.dtype)

Execution command:
python step3_see_autocast.py
Autocast demonstration screenshot:

Step 3B: AMP training
File: step3_amp.py

The same CNN is trained using Automatic Mixed Precision with batch size 128 for 5 epochs. The shared training function enables autocast and GradScaler for this run.

Source code:
from lab_common import run_experiment, save_result

result = run_experiment(
    use_amp=True,
    batch_size=128
)

print("\nAMP Results:")
print(result)
save_result(result)

Execution command:
python step3_amp.py
Measured results:
Metric	AMP
Batch size	128
Epochs	5
Average epoch time	3.51 s
Total training time	41.04 s
Final test accuracy	67.35%
Peak GPU memory	2159 MB
AMP training screenshot:

Step 4: Batch-size sweep
File: step4_sweep.py

This script tests both FP32 and AMP using batch sizes 32, 64, 128, and 256. It also catches GPU out-of-memory errors and clears the CUDA cache if one occurs.

Source code:
from lab_common import run_experiment, save_result

batch_sizes = [32, 64, 128, 256]

for batch_size in batch_sizes:
    for use_amp in [False, True]:
        mode = "AMP" if use_amp else "FP32"

        print(f"\nRunning {mode}, batch size={batch_size}")

        try:
            result = run_experiment(
                use_amp=use_amp,
                batch_size=batch_size
            )

            print(result)
            save_result(result)

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"GPU OUT OF MEMORY: {mode}, batch={batch_size}")
                import torch
                torch.cuda.empty_cache()
            else:
                raise

Execution command:
python step4_sweep.py
Batch sweep screenshot — Part 1:

Batch sweep screenshot — Part 2:

Step 5: Performance comparison and graph generation
File: step5_compare.py

This script reads results.csv, selects the latest result for each precision mode and batch size, prints the comparison, calculates speed-up and memory savings, and generates the comparison chart.

Source code:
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


# Create comparison chart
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

Execution command:
python step5_compare.py
Final comparison output screenshot:

8. Experimental Results
8.1 FP32 and AMP comparison at batch size 128
The following values are from the standalone FP32 and AMP training runs.
Metric	FP32	AMP
Batch size	128	128
Average epoch time	6.29 s	3.51 s
Total training time	52.46 s	41.04 s
Final test accuracy	66.01%	67.35%
Peak GPU memory	4958 MB	2159 MB
Average epoch speed-up

Speed-up = FP32 average epoch time ÷ AMP average epoch time

= 6.29 ÷ 3.51 = 1.79×

Average epoch time reduction

= ((6.29 − 3.51) ÷ 6.29) × 100 = 44.2%

Peak GPU memory reduction

= ((4958 − 2159) ÷ 4958) × 100 = 56.5%

AMP achieved a higher measured test accuracy in this standalone run, with a difference of 1.34 percentage points.
8.2 Batch-size sweep results
The following table contains the latest recorded result for each mode and batch size in the batch sweep.
Batch size	Mode	Average epoch time (s)	Total time (s)	Accuracy (%)	Peak memory (MB)
32	FP32	5.15	34.81	74.05	4955
32	AMP	5.88	36.45	75.00	2095
64	FP32	5.45	29.16	75.72	1017
64	AMP	3.86	22.39	70.91	767
128	FP32	5.84	33.05	63.96	1018
128	AMP	3.52	23.85	66.88	769
256	FP32	6.04	32.51	61.47	1511
256	AMP	3.55	21.21	62.63	769
Note: The standalone batch-128 results in Section 8.1 are separate runs from the batch-128 entries in this sweep. Training runs can produce different measured times and accuracies.
8.3 Graphical analysis
Average execution time:

Test accuracy:

GPU memory consumption:

Overall FP32 and AMP comparison:

8.4 Batch-size observations
- At batch size 32, AMP used less recorded peak GPU memory, but its average epoch time was higher than FP32.
- At batch sizes 64, 128, and 256, AMP had lower average epoch time than FP32 in the recorded sweep.
- AMP used less recorded peak GPU memory for all four batch sizes.
- Accuracy varied across batch sizes and precision modes. Faster training does not necessarily mean higher accuracy.
- Batch size 256 was the largest batch size tested successfully. Larger batch sizes were not evaluated.
9. Discussion
1. What is the main purpose of mixed precision training?
It aims to improve training performance and reduce memory consumption by using lower precision for suitable operations while retaining higher precision where needed.
2. What is the role of autocast?
Autocast automatically selects an appropriate data type for supported operations during the forward pass.
3. Why is GradScaler used?
GradScaler scales the loss to help prevent small FP16 gradients from underflowing during backpropagation.
4. Does AMP always provide higher accuracy?
No. Accuracy depends on the model, dataset, batch size, training process, and numerical behaviour. AMP is mainly used to improve performance and memory efficiency.
5. Why does batch size affect training?
Batch size determines how many samples are processed in one iteration. It affects memory usage, execution time, and training behaviour.
10. Project Structure
Experiment8_MixedPrecision/
│
├── README.md
├── .gitignore
├── lab_common.py
├── results.csv
│
├── step0_check.py
├── step2_fp32.py
├── step3_amp.py
├── step3_see_autocast.py
├── step4_sweep.py
├── step5_compare.py
│
├── graphs/
│   ├── 01_execution_time.png
│   ├── 02_accuracy.png
│   ├── 03_gpu_memory.png
│   └── comparison.png
│
└── screenshots/
    ├── 01_system_info.png
    ├── 02_fp32_training.png
    ├── 03_autocast_demo.png
    ├── 04_amp_training.png
    ├── 05_batch_sweep_part1.png
    ├── 06_batch_sweep_part2.png
    └── 07_comparison_output.png
The data/ and __pycache__/ directories are excluded from version control by .gitignore.
11. Conclusion
This experiment compared standard FP32 training with Automatic Mixed Precision training using a CNN on the CIFAR-10 dataset.

In the standalone batch-size-128 runs, AMP reduced average epoch time from 6.29 seconds to 3.51 seconds and reduced recorded peak GPU memory from 4958 MB to 2159 MB. The measured test accuracy was 67.35% for AMP and 66.01% for FP32.

The batch-size sweep also showed that the effect of AMP depends on the batch size. Overall, the experiment demonstrated how mixed precision can improve training speed and reduce GPU memory usage on a supported GPU, while accuracy should be evaluated for each configuration.
