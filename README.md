# FedDBP: Enhancing Federated Prototype Learning with Dual-Branch Features and Personalized Global Fusion

This repository is the official implementation of the paper: **FedDBP: Enhancing Federated Prototype Learning with Dual-Branch Features and Personalized Global Fusion**.

## 📝 Abstract

Federated prototype learning (FPL), as a solution to heterogeneous federated learning (HFL), effectively alleviates the challenges of data and model heterogeneity. However, existing FPL methods fail to balance the fidelity and discriminability of the feature, and are limited by a single global prototype. 

In this paper, we propose **FedDBP**, a novel FPL method to address the above issues. 
* **Client-side:** We design a **Dual-Branch feature projector** that employs L2 alignment and contrastive learning simultaneously, thereby ensuring both the fidelity and discriminability of local features. 
* **Server-side:** We introduce a **Personalized global prototype fusion** approach that leverages Fisher information to identify the important channels of local prototypes. 

Extensive experiments demonstrate the superiority of FedDBP over ten existing advanced methods.

## 🛠️ Requirements

The code is built on **Python 3.10** and **PyTorch 2.0.1**.

### Installation
We recommend using [Anaconda](https://www.anaconda.com/) to manage the environment. You can install the required dependencies with the following commands:
```bash
# 1. Create the environment from the provided yaml file
conda env create -f environment.yml

# 2. Activate the environment
conda activate feddbp
```

**Note:** Please ensure that `numpy<2.0` is installed, as newer versions may cause compatibility issues with the current codebase.

## 📂 Dataset Preparation

We utilize the **PFLlib** (A Beginner-Friendly and Comprehensive Personalized Federated Learning Library and Benchmark) for dataset generation and partitioning.

### Directory Structure

Please ensure your directory structure is organized as follows before generating data:
```text
FedDBP/
├── dataset/
│   ├── Cifar10/
│   ├── Cifar100/
│   ├── Flowers102/
│   ├── TinyImagenet/
│   ├── generate_Cifar10.py
│   ├── generate_Cifar100.py
│   ├── generate_Flowers102.py
│   └── generate_TinyImagenet.py
├── system/
│   └── ...
└── ...
```

### Generation Steps

1. Navigate to the dataset directory:
```bash
cd dataset
```

2. (Optional) Modify the configuration if needed:
* **Data Split:** Modify `train_ratio` and `alpha` (Dirichlet parameter) in `dataset/utils/dataset_utils.py`.
* **Client Number:** Modify `num_clients` in the respective `dataset/generate_{dataset}.py` file.

3. Run the generation script (e.g., for Cifar10 with Non-IID Dirichlet partition):
```bash
python generate_{dataset}.py noniid - dir
```

## 🚀 Usage

To reproduce the main results of FedDBP, simply run the main script (parameters are set by default):
```bash
python system/main.py
```

### Optional Arguments

You can also customize the training configuration by adding arguments:

* `-data`: The dataset name (e.g., `Cifar10`, `Cifar100`).
* `-algo`: The algorithm name (default: `FedDBP`).
* `-m`: The model backbone (e.g., `HtFE8`).
* `-gr`: Global communication rounds (default: `100`).
* `-nc`: Total number of clients (default: `20`).
* `-lbs`: Local batch size.
* `-lr`: Local learning rate.

**Example with custom arguments:**
```bash
python system/main.py -data {dataset} -algo FedDBP
```

## 📄 Citation
