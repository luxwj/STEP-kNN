# STEP-kNN

[![DOI](https://zenodo.org/badge/1204589752.svg)](https://doi.org/10.5281/zenodo.19466366)

This repository contains the source code for the paper:

> **A General-Purpose K-Nearest Neighbor Method with an Efficient Pruning Strategy for GPUs**  
> *Jue Wang and Fumihiko Ino*  
> *Journal of Parallel and Distributed Computing (2025)*  
> [[Link to paper](https://doi.org/10.1016/j.jpdc.2025.105187)]

## Highlights

- The proposed Sort, TraversE, and then Prune (STEP) method switches between the indexing and exhaustive approaches to improve pruning efficiency with varying data dimensionality.

- Our method exploits the GPU architecture and enables fine-grained parallelism.

- The candidate references in GPU shared memory are updated rapidly with parallel bitonic operations.

## Getting Started

### Prerequisites

- **CMake** >= 3.15
- **C++ compiler** with C++14 support
- **CUDA** (required, with `nvcc`)
- **GPU** with Compute Capability 8.6 (e.g., RTX 3070 or similar) – configurable via `CMAKE_CUDA_ARCHITECTURES`
- **CUDA libraries**: `cublas` and `curand`

### Compilation & execution

```bash
mkdir build
cd build
cmake ..
make
./STEP-kNN
```

## Detailed settings

### Parameters
- `-q`: Path to the file containing queries. Each line should be a query vector splitted by spaces. Example in ./datasets/ANN_SIFT1M_query.txt
- `-r`: Path to the file containing references. Each line should be a reference vector splitted by spaces. Example in ./datasets/ANN_SIFT1M_ref_first_50K.txt
  + When either `-q` or `-r` is absent, the program will generate **both** random queries and references instead.
- `-o`: Path to the output file. Default is `../output.txt`.
- `-d`: Distance function. `L2` for L2 distance and `ANG` for angular distance. Default is `L2`.
- `-k`: Number of neighbors. Ranges between [64, 2048] and better be a multiple of 32. Default is `64`. (STEP will run with k = 64 even when the inputted k < 64.)
- `-all_crds`: A flag that determines if the program will output all coordinates of the nearest neighbors.
  + w/o `-all_crds`: Each query output 2k values: [reference index, reference index, ..., distance, distance, ...]
  + w/ `-all_crds`: Each query output kd values: k neighbors * d dimensions.

### Example

`./STEP-kNN -q ../datasets/ANN_SIFT1M_query.txt -r ../datasets/ANN_SIFT1M_ref_first_50K.txt -o ../output_test.txt -d L2 -k 128 -all_crds`

### Memo

When dimension < HIGH_DIM_THRES, references are stored in SOA pattern, and the number of references is padded to a multiple of 32. Otherwise, references are stored AOSOA pattern (SOA in each cluster).

## Citation

```
@article{wang2025general,
  title={A General-Purpose K-Nearest Neighbor Method with an Efficient Pruning Strategy for GPUs},
  author={Wang, Jue and Ino, Fumihiko},
  journal={Journal of Parallel and Distributed Computing},
  pages={105187},
  year={2025},
  publisher={Elsevier}
}
```
