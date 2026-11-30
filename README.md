\# Experiment 7: Mixed Precision Model Training



\## 1. Introduction



Mixed Precision Training is a deep learning technique that uses different numerical precisions during model training to improve computational performance and reduce GPU memory consumption.



Normally, deep learning models use 32-bit floating-point (FP32) precision for calculations. Mixed Precision Training uses a combination of FP32 and 16-bit floating-point (FP16) operations.



In this experiment, FP32 training is compared with Automatic Mixed Precision (AMP) using a Convolutional Neural Network (CNN) on the CIFAR-10 dataset.



The experiment evaluates:

\- Training execution time.

\- Test accuracy.

\- GPU memory consumption.

\- Effect of different batch sizes.

\- Performance improvement using Automatic Mixed Precision.



\## 2. Objectives



1\. Implement a CNN model using PyTorch.

2\. Perform baseline training using FP32 precision.

3\. Implement Automatic Mixed Precision using autocast.

4\. Understand the role of GradScaler during mixed precision training.

5\. Compare FP32 and AMP performance.

6\. Evaluate different batch sizes: 32, 64, 128 and 256.

7\. Visualize execution time, accuracy and GPU memory usage.



\## 3. System Configuration



The experiment was performed on the following hardware and software configuration.



| Parameter | Configuration |

|---|---|

| Operating System | Windows 11 |

| GPU | NVIDIA GeForce RTX 5060 Ti |

| GPU Memory | 15.9 GB |

| Compute Capability | 12.0 |

| Tensor Core Support | Yes |

| Python Version | 3.12.10 |

| PyTorch Version | 2.12.0.dev20260408+cu128 |

| CUDA Availability | True |

| Dataset | CIFAR-10 |



\### System Information Screenshot



!\[System Information](screenshots/01\_system\_info.png)



\## 4. Dataset Description



The CIFAR-10 dataset is used for training and testing the CNN model.



It contains 60,000 color images belonging to 10 different classes.



\- 50,000 training images.

\- 10,000 testing images.

\- Image dimensions: 32 × 32 pixels.

\- Three color channels: Red, Green and Blue.

\- Number of classes: 10.



The dataset is divided into training and testing sets to evaluate model performance.



\## 5. CNN Model Architecture



A Convolutional Neural Network (CNN) is implemented using PyTorch.



The model consists of four convolutional blocks.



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

| Output Layer | Fully Connected, 10 classes |



The model uses the Adam optimizer and Cross Entropy Loss for classification.



\## 6. Concepts Used



\### 6.1 FP32 Training



FP32 uses 32-bit floating-point numbers for model calculations.



Advantages:

\- Stable numerical calculations.

\- Good accuracy.

\- Standard training approach.



Disadvantage:

\- Requires more GPU memory compared with mixed precision.

\- Can take more computation time.



\### 6.2 Automatic Mixed Precision (AMP)



AMP automatically selects suitable numerical precision for supported operations.



It uses FP16 for suitable calculations while keeping model parameters in FP32.



Advantages:

\- Reduces GPU memory usage.

\- Can improve training speed.

\- Uses GPU Tensor Core capabilities where supported.



\### 6.3 Autocast



Autocast automatically selects the appropriate precision for supported operations.



Example:



```python

with torch.autocast(device\_type="cuda", dtype=torch.float16):

&#x20;   outputs = model(inputs)

&#x20;   loss = criterion(outputs, labels)

```



\### 6.4 GradScaler



GradScaler helps prevent numerical underflow during FP16 training.



It scales the loss before backpropagation and adjusts the scaling factor during training.



Example:



```python

scaler = torch.amp.GradScaler("cuda")



scaler.scale(loss).backward()

scaler.step(optimizer)

scaler.update()

```



\## 7. Implementation Details



The experiment was implemented using Python and PyTorch.



\### Step 0: System Configuration Check



The GPU, PyTorch version, CUDA availability, compute capability and GPU memory were checked.



File: `step0\_check.py`



Command:



```cmd

python step0\_check.py

```



\### Step 1: Common Implementation



File: `lab\_common.py`



This file contains:

\- CIFAR-10 dataset loading.

\- Data preprocessing.

\- CNN model definition.

\- Training and testing functions.

\- FP32 and AMP execution logic.

\- Training time measurement.

\- Accuracy measurement.

\- GPU memory measurement.

\- Results storage in CSV format.



\### Step 2: FP32 Baseline Training



File: `step2\_fp32.py`



The CNN model was trained using standard FP32 precision with batch size 128 for 5 epochs.



Command:



```cmd

python step2\_fp32.py

```



Observed results:



| Metric | FP32 |

|---|---:|

| Batch Size | 128 |

| Epochs | 5 |

| Average Epoch Time | 6.29 seconds |

| Total Training Time | 52.46 seconds |

| Final Test Accuracy | 66.01% |

| Peak GPU Memory | 4958 MB |



\#### FP32 Execution Screenshot



!\[FP32 Training](screenshots/02\_fp32\_training.png)



\### Step 3: Automatic Mixed Precision Training



This step contains two parts.



\#### Part A: Autocast Demonstration



File: `step3\_see\_autocast.py`



Command:



```cmd

python step3\_see\_autocast.py

```



The output demonstrated the effect of autocast.



\- Without autocast: Output dtype was FP32.

\- With autocast: Output dtype was FP16.



\#### Autocast Screenshot



!\[Autocast Demonstration](screenshots/03\_autocast\_demo.png)



\#### Part B: AMP Training



File: `step3\_amp.py`



The same CNN model was trained using Automatic Mixed Precision with batch size 128 for 5 epochs.



Command:



```cmd

python step3\_amp.py

```



Observed results:



| Metric | AMP |

|---|---:|

| Batch Size | 128 |

| Epochs | 5 |

| Average Epoch Time | 3.51 seconds |

| Total Training Time | 41.04 seconds |

| Final Test Accuracy | 67.35% |

| Peak GPU Memory | 2159 MB |



\#### AMP Execution Screenshot



!\[AMP Training](screenshots/04\_amp\_training.png)



\### Step 4: Batch Size Comparison



File: `step4\_sweep.py`



The experiment was conducted using four batch sizes:



\- 32

\- 64

\- 128

\- 256



Each batch size was tested with both FP32 and AMP.



Command:



```cmd

python step4\_sweep.py

```



The objective was to understand how changing batch size affects execution time, accuracy and memory consumption.



\#### Batch Sweep Execution Screenshots



!\[Batch Sweep Part 1](screenshots/05\_batch\_sweep\_part1.png)



!\[Batch Sweep Part 2](screenshots/06\_batch\_sweep\_part2.png)



\### Step 5: Performance Comparison and Graph Generation



File: `step5\_compare.py`



Command:



```cmd

python step5\_compare.py

```



This program:

\- Reads experimental results from `results.csv`.

\- Keeps the latest result for each mode and batch size.

\- Calculates speed-up.

\- Calculates GPU memory savings.

\- Compares final accuracy.

\- Generates the comparison graph.



The program generates the following graphs.



\## 8. Experimental Results



\### Table 1: System Details



| Parameter | Value |

|---|---|

| GPU | NVIDIA GeForce RTX 5060 Ti |

| GPU Memory | 15.9 GB |

| Compute Capability | 12.0 |

| Tensor Cores | Yes |

| PyTorch | 2.12.0.dev20260408+cu128 |

| Dataset | CIFAR-10 |



\### Table 2: FP32 vs AMP at Batch Size 128



The following values are from the standalone FP32 and AMP training runs.



| Metric | FP32 | AMP |

|---|---:|---:|

| Batch Size | 128 | 128 |

| Average Epoch Time | 6.29 s | 3.51 s |

| Total Training Time | 52.46 s | 41.04 s |

| Final Accuracy | 66.01% | 67.35% |

| Peak GPU Memory | 4958 MB | 2159 MB |



Performance calculations:



\*\*Speed-up\*\*



Speed-up = FP32 Average Epoch Time / AMP Average Epoch Time



= 6.29 / 3.51



= 1

