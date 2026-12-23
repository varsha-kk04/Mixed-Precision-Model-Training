# Experiment 7: Mixed Precision Model Training

## 1. Introduction

Mixed Precision Training is a deep learning technique that combines different numerical precisions to improve training performance and reduce GPU memory usage.

Traditional deep learning training commonly uses 32-bit floating-point precision (FP32). Automatic Mixed Precision (AMP) uses lower precision, such as FP16, for selected operations while keeping other operations in FP32 when needed.

In this experiment, a Convolutional Neural Network (CNN) is trained on the CIFAR-10 dataset using both FP32 and AMP. Their execution time, test accuracy, and GPU memory consumption are compared.

## 2. Objectives

1. Implement a CNN model using PyTorch.
2. Train the model using standard FP32 precision.
3. Use Automatic Mixed Precision with `autocast`.
4. Understand the purpose of `GradScaler`.
5. Compare FP32 and AMP training performance.
6. Evaluate batch sizes 32, 64, 128, and 256.
7. Visualize execution time, accuracy, and GPU memory usage.

## 3. System Configuration

| Parameter | Configuration |
|---|---|
| Operating System | Windows 11 |
| GPU | NVIDIA GeForce RTX 5060 Ti |
| GPU Memory | Approximately 15.9 GB |
| Compute Capability | 12.0 |
| Tensor Core Support | Yes |
| Python | 3.12.10 |
| PyTorch | 2.12.0.dev20260408+cu128 |
| CUDA Available | True |
| Dataset | CIFAR-10 |

### System information

![System information screenshot](screenshots/01_system_info.png)

## 4. Dataset Description

The CIFAR-10 dataset contains 60,000 colour images divided into 10 classes.

- 50,000 training images
- 10,000 test images
- Image dimensions: 32 × 32 pixels
- Colour channels: Red, Green, and Blue
- Number of classes: 10

The training set is used to train the CNN. The test set is used to evaluate its classification accuracy.

The dataset is downloaded by the torchvision dataset loader when it is not already available locally. The dataset files are excluded from this Git repository using `.gitignore`.

## 5. CNN Model Architecture

A Convolutional Neural Network is implemented using PyTorch. The model contains four convolutional blocks followed by a classification layer.

| Layer | Configuration |
|---|---|
| Convolution Block 1 | 3 input channels → 64 output channels |
| Convolution Block 2 | 64 → 128 channels |
| Convolution Block 3 | 128 → 256 channels |
| Convolution Block 4 | 256 → 256 channels |
| Activation | ReLU |
| Normalization | Batch Normalization |
| Pooling | Max Pooling |
| Final Pooling | Adaptive Average Pooling |
| Output Layer | Fully connected layer with 10 outputs |

The model uses the Adam optimizer and Cross Entropy Loss.

## 6. Concepts Used

### 6.1 FP32 Training

FP32 represents each floating-point value using 32 bits.

**Advantages**
- Provides stable numerical calculations.
- Is a widely used standard for model training.

**Limitations**
- Uses more memory than lower-precision representations.
- May take longer than mixed-precision training on supported GPUs.

### 6.2 Automatic Mixed Precision (AMP)

AMP automatically selects suitable numerical precision for supported operations. On this experiment's CUDA setup, it uses FP16 for suitable operations while model parameters remain in FP32.

**Benefits**
- Can reduce GPU memory consumption.
- Can improve training speed on supported GPUs.
- Can make use of GPU Tensor Core hardware where supported.

### 6.3 Autocast

`autocast` automatically selects the data type for eligible operations within its context.

Example:

```python
with torch.autocast(device_type="cuda", dtype=torch.float16):
    outputs = model(inputs)
    loss = criterion(outputs, labels)
```

### 6.4 GradScaler

FP16 values have a smaller numerical range than FP32 values. During backpropagation, very small gradients may underflow.

`GradScaler` helps reduce this problem by scaling the loss before backpropagation and adjusting the scale during training.

Example:

```python
scaler = torch.amp.GradScaler("cuda")

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

## 7. Implementation and Execution

Run the commands from the project directory:

```cmd
cd C:\Users\PowerX\Documents\Experiment8_MixedPrecision
```

### Step 0: Check the system configuration

**File:** `step0_check.py`

This script checks the Python/PyTorch environment, CUDA availability, GPU details, and device properties.

```cmd
python step0_check.py
```

### Step 1: Common implementation

**File:** `lab_common.py`

This file contains shared experiment components, including:

- CIFAR-10 dataset loading and preprocessing
- CNN model definition
- Training and evaluation functions
- FP32 and AMP execution logic
- Execution-time and accuracy measurement
- GPU memory measurement
- Saving measurements to `results.csv`

### Step 2: FP32 baseline training

**File:** `step2_fp32.py`

The CNN was trained using FP32 precision with batch size 128 for 5 epochs.

```cmd
python step2_fp32.py
```

Measured results:

| Metric | FP32 |
|---|---:|
| Batch size | 128 |
| Epochs | 5 |
| Average epoch time | 6.29 s |
| Total training time | 52.46 s |
| Final test accuracy | 66.01% |
| Peak GPU memory | 4958 MB |

#### FP32 training output

![FP32 training screenshot](screenshots/02_fp32_training.png)

### Step 3A: Autocast demonstration

**File:** `step3_see_autocast.py`

This script demonstrates the data type used by eligible operations with and without autocast.

```cmd
python step3_see_autocast.py
```

#### Autocast output

![Autocast demonstration screenshot](screenshots/03_autocast_demo.png)

### Step 3B: AMP training

**File:** `step3_amp.py`

The same CNN was trained using Automatic Mixed Precision with batch size 128 for 5 epochs.

```cmd
python step3_amp.py
```

Measured results:

| Metric | AMP |
|---|---:|
| Batch size | 128 |
| Epochs | 5 |
| Average epoch time | 3.51 s |
| Total training time | 41.04 s |
| Final test accuracy | 67.35% |
| Peak GPU memory | 2159 MB |

#### AMP training output

![AMP training screenshot](screenshots/04_amp_training.png)

### Step 4: Batch-size sweep

**File:** `step4_sweep.py`

Both FP32 and AMP were evaluated using batch sizes 32, 64, 128, and 256. Each configuration was trained for 5 epochs.

```cmd
python step4_sweep.py
```

#### Batch sweep output — part 1

![Batch sweep part 1 screenshot](screenshots/05_batch_sweep_part1.png)

#### Batch sweep output — part 2

![Batch sweep part 2 screenshot](screenshots/06_batch_sweep_part2.png)

### Step 5: Performance comparison and graph generation

**File:** `step5_compare.py`

This script reads `results.csv`, selects the latest result for each precision mode and batch size, calculates comparison metrics, and generates graphs.

```cmd
python step5_compare.py
```

## 8. Experimental Results

### 8.1 FP32 and AMP comparison at batch size 128

The following table shows the standalone FP32 and AMP training runs.

| Metric | FP32 | AMP |
|---|---:|---:|
| Batch size | 128 | 128 |
| Average epoch time | 6.29 s | 3.51 s |
| Total training time | 52.46 s | 41.04 s |
| Final test accuracy | 66.01% | 67.35% |
| Peak GPU memory | 4958 MB | 2159 MB |

**Average epoch speed-up**

Speed-up = FP32 average epoch time ÷ AMP average epoch time

= 6.29 ÷ 3.51

= **1.79×**

**Average epoch time reduction**

= ((6.29 − 3.51) ÷ 6.29) × 100

= **44.2%**

**Peak GPU memory reduction**

= ((4958 − 2159) ÷ 4958) × 100

= **56.5%**

AMP achieved a higher measured test accuracy in this standalone run, with a difference of 1.34 percentage points.

### 8.2 Batch-size sweep results

The following table contains the latest recorded result for each precision mode and batch size in the experiment's batch sweep.

| Batch size | Mode | Average epoch time (s) | Total time (s) | Accuracy (%) | Peak memory (MB) |
|---:|---|---:|---:|---:|---:|
| 32 | FP32 | 5.15 | 34.81 | 74.05 | 4955 |
| 32 | AMP | 5.88 | 36.45 | 75.00 | 2095 |
| 64 | FP32 | 5.45 | 29.16 | 75.72 | 1017 |
| 64 | AMP | 3.86 | 22.39 | 70.91 | 767 |
| 128 | FP32 | 5.84 | 33.05 | 63.96 | 1018 |
| 128 | AMP | 3.52 | 23.85 | 66.88 | 769 |
| 256 | FP32 | 6.04 | 32.51 | 61.47 | 1511 |
| 256 | AMP | 3.55 | 21.21 | 62.63 | 769 |

**Note:** The standalone batch-128 results in Section 8.1 are separate runs from the batch-128 entries in this sweep. Training runs can produce different measured times and accuracies.

### 8.3 Graphical analysis

#### Average execution time

![Average execution time comparison](graphs/01_execution_time.png)

#### Test accuracy

![Test accuracy comparison](graphs/02_accuracy.png)

#### GPU memory consumption

![GPU memory comparison](graphs/03_gpu_memory.png)

#### Overall comparison

![Overall FP32 and AMP comparison](graphs/comparison.png)

### 8.4 Batch-size observations

- At batch size 32, AMP used less recorded peak GPU memory, but its average epoch time was higher than FP32.
- At batch sizes 64, 128, and 256, AMP had lower average epoch time than FP32 in the recorded sweep.
- AMP used less recorded peak GPU memory for all four batch sizes.
- Accuracy varied across batch sizes and precision modes. Faster training does not necessarily mean higher accuracy.
- Batch size 256 was the largest batch size tested successfully in this experiment. Larger batch sizes were not evaluated.

## 9. Execution Comparison Screenshot

![Final comparison output](screenshots/07_comparison_output.png)

## 10. Discussion

### 1. What is the main purpose of mixed precision training?

It aims to improve training performance and reduce memory consumption by using lower precision for suitable operations while retaining higher precision where needed.

### 2. What is the role of autocast?

Autocast automatically selects an appropriate data type for supported operations during the forward pass.

### 3. Why is GradScaler used?

GradScaler scales the loss to help prevent small FP16 gradients from underflowing during backpropagation.

### 4. Does AMP always provide higher accuracy?

No. Accuracy depends on the model, dataset, batch size, training process, and numerical behaviour. AMP is mainly used to improve performance and memory efficiency.

### 5. Why does batch size affect training?

Batch size determines how many samples are processed in one iteration. It affects memory usage, execution time, and training behaviour.

## 11. Project Structure

```text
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
```

The `data/` and `__pycache__/` directories are excluded from version control by `.gitignore`.

## 12. Conclusion

This experiment compared standard FP32 training with Automatic Mixed Precision training using a CNN on the CIFAR-10 dataset.

In the standalone batch-size-128 runs, AMP reduced average epoch time from 6.29 seconds to 3.51 seconds and reduced recorded peak GPU memory from 4958 MB to 2159 MB. The measured test accuracy was 67.35% for AMP and 66.01% for FP32.

The batch-size sweep also showed that the effect of AMP depends on the batch size. Overall, the experiment demonstrated how mixed precision can improve training speed and reduce GPU memory usage on a supported GPU, while accuracy should be evaluated for each configuration.
