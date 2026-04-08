 /*
File Name: STEPHighDimHost.cu
*/

#include <cuda_runtime.h>

#include "../parameters.h"
#include "../utils/kNNUtils.cuh"
#include "../utils/bitonicUtils.cuh"
#include "STEP.h"
#include <stdio.h>
#include <cfloat>       // to use FLT_MAX
#include <fstream>
#include <iostream>
#include <iomanip>	// setprecision

#include <cublas_v2.h>      // gemm
#include <cub/warp/warp_merge_sort.cuh>      // CUB warp merge sort

#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>


namespace stepHighDim {
// Global Variables
std::string output_file_name;
int output_all_crds;
int dst_func;
int K;
int dim;
__device__ int output_all_crds_d;
__device__ int dst_func_d;
__device__ int K_d;
__device__ int dim_d;
long long stepRefNum;                 // ref num is also padded, but we don't use the original value here so there's no suffix
long long stepQueryNum;
long long stepQueryNumPadded;
__device__ long long stepRefNum_d;


/* --- variables used in out-of-memory cases --- */
int stepOOCIters;           // computed in stepInitialization_HighDim()
int stepLastIterRefNum;     // computed in stepInitialization_HighDim(), the first stepOOCIters - 1 iters have OUT_OF_CORE_THRES refs, the last iter has stepLastIterRefNum refs
DTYPE *step_local_found_d;            // QUERY_NUM * K * 2 * OOCIters: two elements (distance and ref index)
size_t stepLocalFoundMemSize;
const int n_strm = 3;

// arrays that have n_strm copies: step_ref_d, regular_cluster_size_c, last_cluster_size_c,
// step_ref_dst_d, step_cent_dst_d, step_cluster_list_d
/* --- variables used in out-of-memory cases --- */


half *step_query_d;            // col_major
size_t stepQueryMemSize;     	// Size (in bytes) of query points

// pre-compute the cluster size to avoid redundant calculation
__device__ __constant__ long long regular_cluster_size_c[n_strm], last_cluster_size_c[n_strm];


half *step_ref_d;              // structure of array in each vertex: xxxyyyzzz
size_t stepRefMemSize;

// k nearest points found for every query point, [K points, K points, ..., K points]
DTYPE *step_found_d;            // DTYPE * dim * K: (x1, y1, x2, y2, ...)
size_t stepFoundMemSize;

/* --- gemm --- */
// the distance between queries and centroids are stored in step_cent_dst_d
FP_GPU *step_ref_dst_d;
long long stepRefDstSize;

FP_GPU *step_query_dots_d;           // allocate this for calc_dst_gemm(), used in L2 distance
size_t stepQueryDotsSize;
/* --- gemm --- */

FP_GPU *step_cent_dst_d;        // block count * cluster count
long long stepCentDstSize;
int *step_cluster_list_d;       // block count * cluster count
long long stepClusterListSize;

template<typename T>
__global__ void set_ones_kernel(T* data, const long long size) {
    long long global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    long long total_threads = gridDim.x * blockDim.x;
    for (long long idx = global_tid; idx < size; idx += total_threads)
        data[idx] = (T)1;
}


template<typename T>
__global__ void set_flt_max_kernel(T* data, const long long size) {
    long long global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    long long total_threads = gridDim.x * blockDim.x;
    for (long long idx = global_tid; idx < size; idx += total_threads)
        data[idx] = (T)FLT_MAX;
}

// Initialize necessary memory, step_point_arr_size is already padded
void stepInitialization_HighDim(bool _all_crd, int _dst_func, int _K, int _dim, int _query_number, int step_point_arr_size, std::string _out_file) {
    output_all_crds = (int) _all_crd;
    dst_func = _dst_func;
    K = _K;
    dim = _dim;

    cudaMemcpyToSymbol(output_all_crds_d, &output_all_crds, sizeof(int));
    cudaMemcpyToSymbol(dst_func_d, &dst_func, sizeof(int));
    cudaMemcpyToSymbol(K_d, &K, sizeof(int));
    cudaMemcpyToSymbol(dim_d, &dim, sizeof(int));


    output_file_name = _out_file;
    stepQueryNum = _query_number;
    stepQueryNumPadded = step_query_pad(_query_number);
    int ref_cnt = step_point_arr_size / dim;        // warning: change the regular_cl_size in fused reduction kernel accordingly
    stepRefNum = ref_cnt;

    if (ref_cnt <= OUT_OF_CORE_THRES) {
        stepOOCIters = 1;
    } else {
        stepOOCIters = (ref_cnt + OOC_REF_NUM - 1) / OOC_REF_NUM;
        stepRefNum = OOC_REF_NUM;                   // to calculate the ref array size
        int ref_cnt_last_iter = ref_cnt - (stepOOCIters - 1) * OOC_REF_NUM;
        stepLastIterRefNum = step_ref_pad(ref_cnt_last_iter);
        printf("stepRefNum = %lld, stepLastIterRefNum = %d\n", stepRefNum, stepLastIterRefNum);

        stepLocalFoundMemSize = (unsigned long) STEP_HIGHDIM_QUERY_PER_ITER * K * 2 * n_strm * 2 * sizeof(DTYPE);
        cudaMalloc((void **) &step_local_found_d, stepLocalFoundMemSize);

        // set the first STEP_HIGHDIM_QUERY_PER_ITER * K * 2 * n_strm elements to FLT_MAX
        const long long local_found_set_size = STEP_HIGHDIM_QUERY_PER_ITER * K * 2 * n_strm;
        set_flt_max_kernel<<<((local_found_set_size + 255) / 256), 256>>> (step_local_found_d, local_found_set_size);
    }


    cudaMemcpyToSymbol(stepRefNum_d, &stepRefNum, sizeof(long long));


	stepQueryMemSize = stepQueryNumPadded * dim * sizeof(half);
    stepRefMemSize = stepRefNum * dim * sizeof(half); 
    cudaMalloc((void **) &step_query_d, stepQueryMemSize);

    if (output_all_crds)    stepFoundMemSize = stepQueryNumPadded * K * dim * sizeof(DTYPE);
    else                    stepFoundMemSize = stepQueryNumPadded * K * 2 * sizeof(DTYPE);

/* --- gemm --- */
    stepRefDstSize = (long long) STEP_HIGHDIM_QUERY_PER_ITER * stepRefNum * sizeof(FP_GPU);
    if (stepOOCIters == 1)  cudaMalloc((void **) &step_ref_dst_d, stepRefDstSize);
    else                    cudaMalloc((void **) &step_ref_dst_d, stepRefDstSize * n_strm);
    if (dst_func == L2_DST)
        cudaMalloc((void **) &step_query_dots_d, stepQueryNumPadded * sizeof(FP_GPU));
/* --- gemm --- */

    if (stepOOCIters == 1)  cudaMalloc((void **) &step_ref_d, stepRefMemSize);
    else                    cudaMalloc((void **) &step_ref_d, stepRefMemSize * n_strm);

    cudaMalloc((void **) &step_found_d, stepFoundMemSize);
    stepCentDstSize = (long long) STEP_HIGHDIM_QUERY_PER_ITER * CLUSTER_COUNT * sizeof(FP_GPU);
    if (stepOOCIters == 1)  cudaMalloc((void **) &step_cent_dst_d, stepCentDstSize);
    else                    cudaMalloc((void **) &step_cent_dst_d, stepCentDstSize * n_strm);
    
    cudaError_t err;
    stepClusterListSize = (long long) STEP_HIGHDIM_QUERY_PER_ITER * CLUSTER_COUNT * sizeof(int);
    if (stepOOCIters == 1)  err = cudaMalloc((void **) &step_cluster_list_d, stepClusterListSize);
    else                    err = cudaMalloc((void **) &step_cluster_list_d, stepClusterListSize * n_strm);
    if (err != cudaSuccess) printf("malloc error!\n");
}

// Deallocate all allocated memory
void stepDeinitialization_HighDim() {
    cudaFree(step_query_d);
    cudaFree(step_ref_d);
	cudaFree(step_found_d);
    cudaFree(step_cent_dst_d);
    cudaFree(step_cluster_list_d);

/* --- gemm --- */
    cudaFree(step_ref_dst_d);
    if (dst_func == L2_DST)
        cudaFree(step_query_dots_d);
/* --- gemm --- */

    if (stepOOCIters > 1) cudaFree(step_local_found_d);
}



//data: points in col-major order (dim rows, point count cols)
//dots: result vector (point count rows)
template<typename T, typename U>
__global__ void self_dots_col_major_kernel(T* data, U* dots, int point_count) {
	U accumulator = 0;
    int global_id = blockDim.x * blockIdx.x + threadIdx.x;

    if (global_id < point_count) {
        for (int d = 0; d < dim_d; ++d) {
            U value = data[d * point_count + global_id];
            accumulator += value * value;
        }
        dots[global_id] = accumulator;
    }
}


// Copy input to GPU
template<typename T>
void stepInitialize(T *query_points_trans_h, T *ref_points_local_h) {
    // copy ref points
	cudaMemcpy(step_ref_d, ref_points_local_h, stepRefMemSize, cudaMemcpyHostToDevice);
	cudaMemcpy(step_query_d, query_points_trans_h, stepQueryMemSize, cudaMemcpyHostToDevice);
    
    // pre-compute the cluster sizes
    long long regular_cluster_size_h[1] = {(stepRefNum + CLUSTER_COUNT - 1) / CLUSTER_COUNT};
    long long last_cluster_size_h[1] = {stepRefNum - regular_cluster_size_h[0] * (CLUSTER_COUNT - 1)};
    printf("regular_cluster_size = %lld, last_cluster_size = %lld\n", regular_cluster_size_h[0], last_cluster_size_h[0]);
    if (stepOOCIters > 1) {
        long long ooc_last_iter_regular_cluster_size = (stepLastIterRefNum + CLUSTER_COUNT - 1) / CLUSTER_COUNT;
        long long ooc_last_iter_last_cluster_size = stepLastIterRefNum - ooc_last_iter_regular_cluster_size * (CLUSTER_COUNT - 1);
    printf("For the last ooc_iter, regular_cluster_size = %lld, last_cluster_size = %lld\n", ooc_last_iter_regular_cluster_size, ooc_last_iter_last_cluster_size);
    }

    cudaMemcpyToSymbol(regular_cluster_size_c, regular_cluster_size_h, sizeof(long long), 0, cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(last_cluster_size_c, last_cluster_size_h, sizeof(long long), 0, cudaMemcpyHostToDevice);

    // todo, template
    if (dst_func == L2_DST)
        self_dots_col_major_kernel<<<(stepQueryNumPadded + 255) / 256, 256>>>(step_query_d, step_query_dots_d, stepQueryNum);
}


// initialization for out-of-core cases
template<typename T>
void stepOOCInitialize(T *ref_points_local_h, cudaStream_t strm, int ooc_iter) {
    int cur_ref_num = (stepOOCIters > 1 && ooc_iter == stepOOCIters - 1) ? stepLastIterRefNum : stepRefNum;     // 32*CLUSTER_COUNT-padded

    const int strm_idx = ooc_iter % n_strm;

    // compute the offsets of all stream-related arrays
    half *step_ref_d_strm = step_ref_d + strm_idx * stepRefMemSize / sizeof(half);

    // copy local ref points
	cudaMemcpyAsync(step_ref_d_strm, ref_points_local_h, cur_ref_num * dim * sizeof(T), cudaMemcpyHostToDevice, strm);
    
    // pre-compute the cluster sizes
    long long regular_cluster_size_h[1] = {(cur_ref_num + CLUSTER_COUNT - 1) / CLUSTER_COUNT};
    long long last_cluster_size_h[1] = {cur_ref_num - regular_cluster_size_h[0] * (CLUSTER_COUNT - 1)};
    cudaMemcpyToSymbolAsync(regular_cluster_size_c, regular_cluster_size_h, sizeof(long long), strm_idx * sizeof(long long), cudaMemcpyHostToDevice, strm);
    cudaMemcpyToSymbolAsync(last_cluster_size_c, last_cluster_size_h, sizeof(long long), strm_idx * sizeof(long long), cudaMemcpyHostToDevice, strm);
}

__global__ void ref_reduce_kernel(FP_GPU *step_ref_dst_d, FP_GPU *step_cent_dst_d, int step_ref_num) {
    const int warp_size = 32, warp_cnt = blockDim.x / warp_size;
    const int query_idx = blockIdx.y, warp_id = threadIdx.x / warp_size, lane_id = threadIdx.x & (warp_size - 1);
    const int cluster_idx = blockIdx.x * warp_cnt + warp_id;

    long long ref_point_begin = regular_cluster_size_c[0] * cluster_idx;
    long long sp_point_count = (cluster_idx == CLUSTER_COUNT - 1) ? last_cluster_size_c[0] : regular_cluster_size_c[0];

    FP_GPU dst = FLT_MAX;
    for (int ref_idx = lane_id; ref_idx < sp_point_count; ref_idx += warp_size) {
        long long idx = (long long) query_idx * (long long) step_ref_num + ref_point_begin + (long long) ref_idx;
        FP_GPU cur_dst = step_ref_dst_d[idx];
        dst = min(dst, cur_dst);
    }
    __syncwarp(FULL_MASK);

    for (int offset = warp_size / 2; offset > 0; offset /= 2)  {
        dst = min(dst, __shfl_down_sync(FULL_MASK, dst, offset));
    }
    if (lane_id == 0) step_cent_dst_d[(long long) query_idx * CLUSTER_COUNT + (long long) cluster_idx] = dst;
}


// Each block for one cluster, threads loop over all queries and traverse all references in the cluster
// Each thread for one query in one cluster. Threads in a block have the same cluster idx.
// Assuming step_ref_d is col-major, calculate ref_dots and all_dots, and find the min_dist of each query in this cluster
template<typename T, typename U, int block_size, int regular_cl_size>
__global__ void ref_dst_reduction_fused_kernel_v2(const T* __restrict__ query_dots, const U* __restrict__ step_ref_d, T* __restrict__ step_ref_dst_d, 
    FP_GPU* __restrict__ step_cent_dst_d, int* __restrict__ step_cluster_list_d, const int step_query_num, const int step_ref_num) {
    const int tid = threadIdx.x, cluster_idx = blockIdx.x;

    // references are the same, compute individual ref_min of each query
    // 1. compute block_size ref_dots and store them into sh_mem
    // for each query:
    // 2. load block_size dsts
    // 3. compute block_size ref_dsts
    // 4. store block_size dsts
    // 5. store the results in min_dst & min_idx and update after traversing all refs

    int ref_point_begin = regular_cluster_size_c[0] * cluster_idx;
    int sp_point_count = (cluster_idx == CLUSTER_COUNT - 1) ? last_cluster_size_c[0] : regular_cluster_size_c[0];

    __shared__ FP_GPU s_ref_dsts[block_size][33];   // load 32 cols into sh_mem to avoid uncoalesced access, use size-33 array to avoid bank conflict

    __shared__ FP_GPU s_ref_dots[regular_cl_size];      // compute the ref_dots and store them into sh_mem
    if (dst_func_d == L2_DST) {
        for (int local_ref_idx = tid; local_ref_idx < sp_point_count; local_ref_idx += block_size) {
            T ref_dot = 0;
            int global_ref_idx = ref_point_begin + local_ref_idx;
            for (int d = 0; d < dim_d; ++d) {
                T value = step_ref_d[d * step_ref_num + global_ref_idx];
                ref_dot += value * value;
            }
            s_ref_dots[local_ref_idx] = ref_dot;
        }
        __syncthreads();
    }

    int outer_iter_cnt = (step_query_num + block_size - 1) / block_size;
    for (int outer_iter = 0; outer_iter < outer_iter_cnt; ++outer_iter) {
        int query_idx = outer_iter * block_size + tid;

        FP_GPU min_dst = FLT_MAX;   // the nearest ref of this query
        int min_idx = 0;

        // check if query_idx < step_query_num

        T query_dot = FLT_MAX;
        if (dst_func_d == L2_DST) {
            // 1: load block_size query_dots into registers
            if (query_idx < step_query_num) query_dot = query_dots[query_idx];
        }

        // for every 32 refs:
        int inner_iter_cnt = (sp_point_count + 31) / 32;
        for (int inner_iter = 0; inner_iter < inner_iter_cnt; ++inner_iter) {
            __syncthreads();
            int local_ref_offset = inner_iter * 32;
            // copy ref_dst from global memory to sh_mem, each iter copy block_size / 32 rows, total block_size rows so 32 iters
            int memcpy_iter_cnt = 32;
            for (int memcpy_iter = 0; memcpy_iter < memcpy_iter_cnt; ++memcpy_iter) {
                int s_row = tid / 32 + memcpy_iter * (block_size / 32), s_col = tid & (32 - 1);
                int g_row = outer_iter * block_size + s_row, local_g_col = local_ref_offset + s_col;     // local_g_col: local_ref_idx
                if (g_row < step_query_num && local_g_col < sp_point_count)
                    s_ref_dsts[s_row][s_col] = step_ref_dst_d[g_row * step_ref_num + local_g_col + ref_point_begin];
            }
            __syncthreads();

            // for each ref:
            for (int rr = 0; rr < 32; ++rr) {
                int cur_local_ref_idx = local_ref_offset + rr;
                T cur_query_dst;
                int cur_global_ref_idx;
                if (dst_func_d == L2_DST) {
                    cur_query_dst = query_dot;
                    cur_global_ref_idx = cur_local_ref_idx + ref_point_begin;
                    if (query_idx < step_query_num) {       // else, cur_query_dst = FLT_MAX
                        cur_query_dst += s_ref_dots[cur_local_ref_idx];
                        // 2. load block_size dsts
                        // 3. compute block_size ref_dsts
                        cur_query_dst += s_ref_dsts[tid][rr];       // read ref_dst (-2xy)
                        // 4. store block_size dsts
                        s_ref_dsts[tid][rr] = cur_query_dst;        // write ref_dst
                    }
                } else if (dst_func_d == ANG_DST) {
                    cur_query_dst = FLT_MAX;
                    cur_global_ref_idx = cur_local_ref_idx + ref_point_begin;
                    if (query_idx < step_query_num) {       // else, cur_query_dst = FLT_MAX
                        cur_query_dst = s_ref_dsts[tid][rr];       // read ref_dst (-2xy)
                        cur_query_dst = acos(cur_query_dst);
                        s_ref_dsts[tid][rr] = cur_query_dst;        // write ref_dst
                    }
                }
                if (cur_query_dst < min_dst) {
                    min_dst = cur_query_dst;
                    min_idx = cur_global_ref_idx;
                }
            }
            __syncthreads();

            // copy ref_dst from sh_mem to global memory, each iter copy block_size / 32 rows, total block_size rows so 32 iters
            for (int memcpy_iter = 0; memcpy_iter < memcpy_iter_cnt; ++memcpy_iter) {
                int s_row = tid / 32 + memcpy_iter * (block_size / 32), s_col = tid & (32 - 1);
                int g_row = outer_iter * block_size + s_row, local_g_col = local_ref_offset + s_col;     // local_g_col: local_ref_idx
                if (g_row < step_query_num && local_g_col < sp_point_count)
                    step_ref_dst_d[g_row * step_ref_num + local_g_col + ref_point_begin] = s_ref_dsts[s_row][s_col];
            }
            __syncthreads();
        }

        // write back min_dst and min_idx
        // although uncoalesced access, doesn't affect the performance because of the heavy workload above
        if (query_idx < step_query_num) {
            step_cent_dst_d[query_idx * CLUSTER_COUNT + cluster_idx] = min_dst;
            step_cluster_list_d[query_idx * CLUSTER_COUNT + cluster_idx] = min_idx;
            step_ref_dst_d[query_idx * step_ref_num + min_idx] = FLT_MAX;                           // remove this ref
        }
    }
}





/**
 * @brief First use gemm to compute query-ref dsts (-2xy). Then compute x^2 + y^2.
 * Additionally compute the min_dst in each cluster with a fused kernel (x^2 + y^2 and reduction)
 */
void calc_dst_gemm(cudaStream_t strm, int ooc_iter) {
    // dst_func == L2_DST
    float alpha = -2.0f, beta = 0.0f;   // first compute -2xy
    if (dst_func == ANG_DST) {
        alpha = 1.0f;
        beta = 0.0f;    // angular distance = acos(x_norm * y_norm)
    }
    int strm_idx = ooc_iter % n_strm;
    const int cur_ref_num = (stepOOCIters > 1 && ooc_iter == stepOOCIters - 1) ? stepLastIterRefNum : stepRefNum;     // 32*CLUSTER_COUNT-padded

    // compute the offsets of all stream-related arrays
    half *step_ref_d_strm = step_ref_d + strm_idx * stepRefMemSize / sizeof(half);
    FP_GPU *step_ref_dst_d_strm = step_ref_dst_d + strm_idx * STEP_HIGHDIM_QUERY_PER_ITER * stepRefNum;
    FP_GPU *step_cent_dst_d_strm = step_cent_dst_d + strm_idx * stepCentDstSize / sizeof(FP_GPU);
    int *step_cluster_list_d_strm = step_cluster_list_d + strm_idx * stepClusterListSize / sizeof(int);

    int m, n, k;
    cublasHandle_t cublas_handle;
    cublasCreate(&cublas_handle);

    cublasStatus_t status_set_stream;
    do {
        status_set_stream = cublasSetStream(cublas_handle, strm);            // this causes segmentation fault
    } while (status_set_stream != CUBLAS_STATUS_SUCCESS);

    // query - ref with GEMM
    m = STEP_HIGHDIM_QUERY_PER_ITER, n = cur_ref_num, k = dim;
    // C = alpha * A * B + beta * C
    // L2 distance = ||x - y||^2 = ||x||^2 + ||y||^2 - 2xy
    // pairwise_distances initially has ||x||^2 + ||y||^2, so beta = 1.0
    // The gemm calculates x.y for all x and y, so alpha = -2.0
	// Actually we are computing C^T = B^T * A^T when using row-major order
    cublasStatus_t status_query_ref = cublasSgemmEx(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, n, m, k, &alpha,
        step_ref_d_strm, CUDA_R_16F, n, step_query_d, CUDA_R_16F, m, &beta, step_ref_dst_d_strm, CUDA_R_32F, n);
    if (status_query_ref != CUBLAS_STATUS_SUCCESS) printf("Invalid Sgemm\n");

    // query - ref, step_query_dots_d is pre-computed

    // each block for one cluster, each thread for one query in one cluster
    const int block_dim_x = 128;
    const int regular_cl_size = (step_ref_pad(OUT_OF_CORE_THRES) + CLUSTER_COUNT - 1) / CLUSTER_COUNT;

    ref_dst_reduction_fused_kernel_v2<FP_GPU, half, block_dim_x, regular_cl_size> <<<CLUSTER_COUNT, block_dim_x, 0, strm>>>(
        step_query_dots_d, step_ref_d_strm, step_ref_dst_d_strm, step_cent_dst_d_strm, step_cluster_list_d_strm, stepQueryNumPadded, cur_ref_num);
    cublasDestroy(cublas_handle);
}



/**
 * @brief Process STEP_HIGHDIM_QUERY_PER_ITER queries. First use gemm to compute query-ref dsts (-2xy). Then compute x^2 + y^2.
 * Additionally compute the min_dst in each cluster with a fused kernel (x^2 + y^2 and reduction)
 */
void calc_dst_gemm_query_iter(cudaStream_t strm, int ooc_iter, const int query_offset) {
    // dst_func == L2_DST
    float alpha = -2.0f, beta = 0.0f;   // first compute -2xy
    if (dst_func == ANG_DST) {
        alpha = 1.0f;
        beta = 0.0f;    // angular distance = acos(x_norm * y_norm)
    }
    int strm_idx = ooc_iter % n_strm;
    const int cur_ref_num = (stepOOCIters > 1 && ooc_iter == stepOOCIters - 1) ? stepLastIterRefNum : stepRefNum;     // 32*CLUSTER_COUNT-padded

    // compute the offsets of all stream-related arrays
    half *step_ref_d_strm = step_ref_d + strm_idx * stepRefMemSize / sizeof(half);
    FP_GPU *step_ref_dst_d_strm = step_ref_dst_d + strm_idx * STEP_HIGHDIM_QUERY_PER_ITER * stepRefNum;
    FP_GPU *step_cent_dst_d_strm = step_cent_dst_d + strm_idx * stepCentDstSize / sizeof(FP_GPU);
    int *step_cluster_list_d_strm = step_cluster_list_d + strm_idx * stepClusterListSize / sizeof(int);

    int m, n, k;
    cublasHandle_t cublas_handle;
    cublasCreate(&cublas_handle);

    // todo: sometimes this causes segmentation fault?
    cublasStatus_t status_set_stream;
    do {
        status_set_stream = cublasSetStream(cublas_handle, strm);
    } while (status_set_stream != CUBLAS_STATUS_SUCCESS);

    // query - ref with GEMM
    m = STEP_HIGHDIM_QUERY_PER_ITER, n = cur_ref_num, k = dim;
    // C = alpha * A * B + beta * C
    // L2 distance = ||x - y||^2 = ||x||^2 + ||y||^2 - 2xy
    // pairwise_distances initially has ||x||^2 + ||y||^2, so beta = 1.0
    // The gemm calculates x.y for all x and y, so alpha = -2.0
	// Actually we are computing C^T = B^T * A^T when using row-major order

    // the leading dimension of step_query_d is not m but stepQueryNumPadded
    cublasStatus_t status_query_ref = cublasSgemmEx(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, n, m, k, &alpha,
        step_ref_d_strm, CUDA_R_16F, n, step_query_d + query_offset, CUDA_R_16F, stepQueryNumPadded, &beta, step_ref_dst_d_strm, CUDA_R_32F, n);
    if (status_query_ref != CUBLAS_STATUS_SUCCESS) printf("Invalid Sgemm\n");


    // query - ref, step_query_dots_d is pre-computed

    // each block for one cluster, each thread for one query in one cluster
    const int block_dim_x = 128;
    const int regular_cl_size = (step_ref_pad(OUT_OF_CORE_THRES) + CLUSTER_COUNT - 1) / CLUSTER_COUNT;
    ref_dst_reduction_fused_kernel_v2<FP_GPU, half, block_dim_x, regular_cl_size> <<<CLUSTER_COUNT, block_dim_x, 0, strm>>>(
        step_query_dots_d + query_offset, step_ref_d_strm, step_ref_dst_d_strm, step_cent_dst_d_strm, step_cluster_list_d_strm, STEP_HIGHDIM_QUERY_PER_ITER, cur_ref_num);

    cublasDestroy(cublas_handle);
}


// This kernel is dedicated to sort the clusters because this requires a large amount of shared memory
// Load the distances from step_cent_dst_d, sort the distances, and store them back to step_cent_dst_d
__global__ void step_HighDim_phase1_kernel(const int step_query_num, FP_GPU *step_cent_dst_d, int *step_cluster_list_d) {
    constexpr int warp_size = 32, warp_cnt = STEP_BLOCK_DIM / warp_size;
    const int lane_id = threadIdx.x & (warp_size - 1);
    const int warp_id = threadIdx.x / warp_size;
    const int query_idx = warp_id + warp_cnt * blockIdx.x;

    if (query_idx >= step_query_num)
        return;     // skip the query padding at the end of the array, no warp divergence

    __shared__ FP_GPU s_dst[warp_cnt][CLUSTER_COUNT];
    __shared__ int s_ids[warp_cnt][CLUSTER_COUNT];
    for (int idx = lane_id; idx < CLUSTER_COUNT; idx += warp_size) s_dst[warp_id][idx] = FLT_MAX;
    __syncwarp(FULL_MASK);

    // the threads in a warp access the same query point
    // step 1: determine the order of spheres

    for (int k = lane_id; k < CLUSTER_COUNT; k += warp_size) {
        s_dst[warp_id][k] = step_cent_dst_d[query_idx * CLUSTER_COUNT + k];
        s_ids[warp_id][k] = step_cluster_list_d[query_idx * CLUSTER_COUNT + k];
    }
    __syncwarp(FULL_MASK);

    // sort the clusters with bitonic sort
    // step 1: sort multiple arrays with a size of 64
    for (int cluster_sort_iter = 0; cluster_sort_iter * 64 < CLUSTER_COUNT; ++cluster_sort_iter) {
        // 64 * cluster_sort_iter: offset of each iteration
        int begin_idx = cluster_sort_iter * 64;
        // bitonic_sort_64(s_dst[warp_id] + begin_idx, s_ids[warp_id] + begin_idx);
        bitonic_sort_64_reg(s_dst[warp_id] + begin_idx, s_ids[warp_id] + begin_idx);
    }

    // step 2: rebuild the sorted array, cluster_sort_cur_len is twice the sorted subarrays (so begins from 128)

    // compute bitonic rebuild without w/r registers
    for (int cluster_sort_cur_len = 128; cluster_sort_cur_len <= CLUSTER_COUNT; cluster_sort_cur_len *= 2) {
        for (int i = 0; i * cluster_sort_cur_len < CLUSTER_COUNT; ++i) {
            bitonic_rebuild<FP_GPU, int, false>(s_dst[warp_id] + i * cluster_sort_cur_len, 
            s_ids[warp_id] + i * cluster_sort_cur_len, cluster_sort_cur_len);
        }
    }
    
    __syncwarp(FULL_MASK);

    const int k_bound = min(CLUSTER_COUNT, K_d);
    // the indices are sorted according to the distances
    for (int cluster_idx = lane_id; cluster_idx < k_bound; cluster_idx += 32) {
        // initialization, s_cluster_dst2 is key and s_cluster_ids is value
        // s_cluster_dst2 are the distances from the query to clusters, s_cluster_ids are the cluster indices
        step_cent_dst_d[query_idx * CLUSTER_COUNT + cluster_idx] = s_dst[warp_id][cluster_idx];
        step_cluster_list_d[query_idx * CLUSTER_COUNT + cluster_idx] = s_ids[warp_id][cluster_idx];
    }
}

// prune according to the indices of found points
// reduction is used for each cluster, so we get the exact minimal query-cluster distances, radiuses are redundant
// the initial cluster (ref) indices are represented with negative numbers to eliminate accesses to step_cent_dst_d
//      e.g., ref_min_idx - step_ref_num
// the distances are calculated before hand
// load the query-cent distances from global memory and sort them
template<typename T>
__global__ void step_kNN_HighDim_kernel(const T *ref_points, 
    DTYPE *step_found, const int step_query_num, const int step_ref_num, FP_GPU *step_ref_dst_d, FP_GPU *step_cent_dst_d, int *step_cluster_list_d) {
    constexpr int CAND_LEN = 64;
    const int PADDED_K = (K_d < CAND_LEN ? CAND_LEN : K_d);

    constexpr int warp_size = 32, warp_cnt = STEP_BLOCK_DIM / warp_size;
    const int lane_id = threadIdx.x & (warp_size - 1);
    const int warp_id = threadIdx.x / warp_size;
    const int query_idx = warp_id + warp_cnt * blockIdx.x;
    const bool out_of_core = stepRefNum_d > OUT_OF_CORE_THRES;

    if (query_idx >= step_query_num)
        return;     // skip the query padding at the end of the array, no warp divergence

    const unsigned shmem_FP_size = MAX_K + CAND_LEN;
    const unsigned shmem_int_size = MAX_K + CAND_LEN;

    __shared__ FP_GPU s_dst[warp_cnt][shmem_FP_size];
    __shared__ int s_ids[warp_cnt][shmem_int_size];
    const int k_bound = min(CLUSTER_COUNT, K_d);

    for (int k = lane_id; k < k_bound; k += warp_size) {
        s_dst[warp_id][k] = step_cent_dst_d[query_idx * CLUSTER_COUNT + k];
        s_ids[warp_id][k] = step_cluster_list_d[query_idx * CLUSTER_COUNT + k];
    }
    __syncwarp(FULL_MASK);


    // Bitonic sort: the result array and candidate array are allocated adjacently so that they are treated as one array when merging

    // found point array and local point array are stored consecutively in shared memory (size = 2K)
    // the keys (distances) are initialized to INF
    // found point's local indices & found point's cluster indices, init to (-1, ...)
    // the candidates for a query are stored temporarily in shared memory, init to (-1, ...)
    FP_GPU *s_found_dst2 = s_dst[warp_id];                      // size = PADDED_K + CAND_LEN, each warp has its own pointer
    int *s_found_ids = s_ids[warp_id];                    // size = PADDED_K + CAND_LEN

    int reg_cand_offset = 0;        // broadcast this variable after processed by lane 31

    // Reuse the s_dst and s_ids: the first CLUSTER_COUNT elements are initialized, now deal with the remainings
    for (int found_idx = lane_id + k_bound; found_idx < PADDED_K; found_idx += 32) {
        s_found_dst2[found_idx] = FLT_MAX;
    }

    // total 64 candidates
    s_found_dst2[PADDED_K + lane_id] = FLT_MAX;
    s_found_dst2[PADDED_K + lane_id + 32] = FLT_MAX;

    // step 2: access all spheres following the order, traverse points in the sphere and update found

    FP_GPU global_best_k_dst2 = FLT_MAX;
    if (out_of_core) global_best_k_dst2 = step_found[query_idx * K_d * 2 + (K_d - 1) + K_d];

    // Even when CLUSTER_COUNT > K, we only access the first K clusters thank to the exact minimal query-cent distances
    for (int sp_order = 0; sp_order < k_bound; ++sp_order) {      // sphere order
        __syncwarp(FULL_MASK);
        int cur_sphere_idx = 0;     // assigned in the next if-block

        // prune through check the cluster dst array in global memory
        FP_GPU min_dst2 = step_cent_dst_d[(long long) query_idx * CLUSTER_COUNT + sp_order];
        FP_GPU best_K_dst2 = s_found_dst2[K_d - 1];
        if (best_K_dst2 < min_dst2) {                // pruning the remaining spheres
            break;
        }
        cur_sphere_idx = step_cluster_list_d[query_idx * CLUSTER_COUNT + sp_order] / regular_cluster_size_c[0];

        long long ref_point_begin = regular_cluster_size_c[0] * cur_sphere_idx;
        long long sp_point_count = (cur_sphere_idx == CLUSTER_COUNT - 1) ? last_cluster_size_c[0] : regular_cluster_size_c[0];

        // traverse all point in this sphere and update the three s_found arrays
        // if a candidate is smaller than best_K_dst2, add it to the s_cand (candidate array)
        // - if s_cand is full, store it in register and update afterward
        // - Once s_cand is full, sort s_cand, merge s_found & s_cand, and reorder s_found

        int sp_point_idx = lane_id;       // point idx in the sphere
        for (int iter = 0; iter < (sp_point_count + 31) / 32; ++iter) {     // use iter to update compute sp_point_idx
            FP_GPU best_K_dst2 = s_found_dst2[K_d - 1];

            FP_GPU ref_dst2 = FLT_MAX;
            if (sp_point_idx < sp_point_count) {
                long long idx = (long long) query_idx * step_ref_num + ref_point_begin + sp_point_idx;
                ref_dst2 = step_ref_dst_d[idx];
            }
            
            // bitonic sort: if a candidate is smaller than best_K_dst2, add it to the s_cand
            bool isValid = ref_dst2 < best_K_dst2;
            if (out_of_core) isValid &= (ref_dst2 < global_best_k_dst2);

            unsigned bitPack = __ballot_sync(FULL_MASK, isValid);
            int cand_idx = __popc(bitPack << (31 - lane_id));
            cand_idx = cand_idx + reg_cand_offset - 1;
            if (isValid && cand_idx < CAND_LEN) {      // add to cand array after flushing if cand_idx >= CAND_LEN
                // use cand_idx + K because offset = K
                s_found_ids[cand_idx + PADDED_K] = sp_point_idx + ref_point_begin;
                s_found_dst2[cand_idx + PADDED_K] = ref_dst2;
            }

            __syncwarp(FULL_MASK);

            // check if s_cand is full
            if (lane_id == 31)
                reg_cand_offset = cand_idx + 1;     // the last lane's cand_idx shows the number of candidates
            reg_cand_offset = __shfl_sync(FULL_MASK, reg_cand_offset, 31);

            // if s_cand is full (or it's the last iter), sort s_cand, merge s_found & s_cand and reorder s_found
            if (reg_cand_offset >= CAND_LEN) {
                // step 1-1: sort the CAND_LEN candidates
                // K: offset of the candidate array
                bitonic_sort_64_reg(s_found_dst2 + PADDED_K, s_found_ids + PADDED_K);

                // step 2: merge s_found & s_cand (we don't care the results in s_cand)
                // they are treated as one array with a size of PADDED_K + 64 (PADDED_K + CAND_LEN)
                // the results in s_found are reordered
                bitonic_rebuild_N_64(s_found_dst2, s_found_ids, PADDED_K);

                // flush s_cand (only the distances), total 64 elements
                s_found_dst2[PADDED_K + lane_id] = FLT_MAX;
                s_found_dst2[PADDED_K + lane_id + 32] = FLT_MAX;
                __syncwarp(FULL_MASK);

                // add the remaining candidates into s_cand
                if (isValid && cand_idx >= CAND_LEN) {
                    cand_idx -= CAND_LEN;
                    s_found_ids[PADDED_K + cand_idx] = sp_point_idx + ref_point_begin;
                    s_found_dst2[PADDED_K + cand_idx] = ref_dst2;
                }
                // if s_cand_offset is larger than CAND_LEN, subtract CAND_LEN from it
                if (lane_id == 31) {
                    if (reg_cand_offset >= CAND_LEN) reg_cand_offset -= CAND_LEN;
                }
                reg_cand_offset = __shfl_sync(FULL_MASK, reg_cand_offset, 31);
            }
            sp_point_idx += 32;
        }
    }

    // Flush after processing the last cluster
    // the same as the one in the above loop: sort s_cand, merge s_found & s_cand and reorder s_found

    bitonic_sort_64_reg(s_found_dst2 + PADDED_K, s_found_ids + PADDED_K);
    bitonic_rebuild_N_64(s_found_dst2, s_found_ids, PADDED_K);
    // flush s_cand, skipped
    // add the remaining candidates into s_cand, skipped
    // if s_cand_offset is larger than K, subtract K from it, skipped

    // copy back the found points, outer loop = K, inner loop = dim
    for (int iter = 0; iter < (K_d + 31) / 32; ++iter) {
        int k = iter * 32 + lane_id;
        if (k < K_d) {
            int ref_idx = s_found_ids[k];
            if (ref_idx < 0) ref_idx += step_ref_num;

            if (output_all_crds_d) {
                // output the coordinates of the references
                for (int d = 0; d < dim_d; ++d) {   // transform to array of structure pattern
                    step_found[query_idx * K_d * dim_d + k * dim_d + d] = ref_points[STEP_REF_IDX(ref_idx, d, step_ref_num, dim_d)];
                }

            } else {
                // output the indices of the references

                if (out_of_core) {       // if we are using the out-of-core algorithm
                    step_found[step_query_num * K_d * 2 * n_strm + query_idx * K_d * 2 + k] = ref_idx;
                    step_found[step_query_num * K_d * 2 * n_strm + query_idx * K_d * 2 + k + K_d] = s_found_dst2[k];
                } else {
                    step_found[query_idx * K_d * 2 + k] = ref_idx;
                    step_found[query_idx * K_d * 2 + k + K_d] = s_found_dst2[k];
                }
            }
        }
    }
}



// The results are meanful only when OUTPUT_ALL_COORDS == false
// The input is multiple top-K results, the output is the merged global top-K results
// local_cnt = the number of local top-K results; use ooc_ref_num to compute the global ref_idx
// local_found.size = query_cnt * K * 2 * local_cnt
// In each local kNN result, query_idx * K * 2 + k = k-th ref idx, query_idx * K * 2 + k + K = k-th ref dst
// pad K to 32 to avoid out-of-bound error
__global__ void merge_multiple_topK_kernel(const DTYPE *step_local_found, const int local_cnt, const int ooc_ref_num, DTYPE *step_global_found, const int step_query_num) {
    constexpr int warp_size = 32, warp_cnt = STEP_BLOCK_DIM / warp_size;
    const int lane_id = threadIdx.x & (warp_size - 1);
    const int warp_id = threadIdx.x / warp_size;
    const int query_idx = blockIdx.x;
    __shared__ FP_GPU s_dst[warp_cnt][2 * MAX_K + 1];
    __shared__ int s_ids[warp_cnt][2 * MAX_K + 1];
    FP_GPU *s_found_dst2 = s_dst[warp_id];
    int *s_found_ids = s_ids[warp_id];

    // Initialize the first local kNN results
    for (int found_idx = lane_id; found_idx < K_d; found_idx += warp_size) {
        s_found_dst2[found_idx] = FLT_MAX;
    }
    __syncwarp(FULL_MASK);

    // load the first local kNN result
    for (int k = lane_id; k < K_d; k += warp_size) {
        int found_offset = step_query_num * K_d * 2 * 0 + query_idx * K_d * 2;
        s_found_dst2[k] = step_local_found[found_offset + k + K_d];
        s_found_ids[k] = step_local_found[found_offset + k];
    }
    __syncwarp(FULL_MASK);
    // each time load a local KNN result and merge
    for (int local_res = 1; local_res < local_cnt; ++local_res) {
        __syncwarp(FULL_MASK);

        // init
        for (int found_idx = lane_id; found_idx < K_d; found_idx += warp_size) {
            s_found_dst2[found_idx + K_d] = FLT_MAX;
        }
        __syncwarp(FULL_MASK);

        // load
        for (int k = lane_id; k < K_d; k += warp_size) {
            int found_offset = step_query_num * K_d * 2 * local_res + query_idx * K_d * 2;
            s_found_dst2[k + K_d] = step_local_found[found_offset + k + K_d];
            s_found_ids[k + K_d] = step_local_found[found_offset + k] + ooc_ref_num * local_res;
        }
        const bool trash_higher = true;
        bitonic_rebuild<FP_GPU, int, trash_higher>(s_found_dst2, s_found_ids, K_d * 2);
        __syncwarp(FULL_MASK);
    }
    // store the final global kNN result
    for (int k = lane_id; k < K_d; k += warp_size) {
        step_global_found[query_idx * K_d * 2 + k + K_d] = s_found_dst2[k];
        step_global_found[query_idx * K_d * 2 + k] = s_found_ids[k];
    }
}


// The results are meanful only when OUTPUT_ALL_COORDS == false
// Warning: global here means the global kNN results of the current stream. One last merge operation is requried at the end.
// The input is the global and a local top-K results, the output is the merged global top-K results
// ooc_idx = the index of local top-K results; use ooc_ref_num to compute the global ref_idx
// local_found.size = (query_cnt * K * 2) * n_strm * 2
// the first n_strm segments are the global results of all streams, the second n_strm segments are the local results
// query_idx * K * 2 + k = k-th ref idx, query_idx * K * 2 + k + K = k-th ref dst
// pad K to 32 to avoid out-of-bound error
__global__ void merge_multiple_topK_per_iter_kernel(DTYPE *step_local_found, const int ooc_idx, const int strm_idx, const int n_strm,
    const int ooc_ref_num, const int step_query_num) {
    constexpr int warp_size = 32, warp_cnt = STEP_BLOCK_DIM / warp_size;
    const int lane_id = threadIdx.x & (warp_size - 1);
    const int warp_id = threadIdx.x / warp_size;
    const int query_idx = blockIdx.x;
    __shared__ FP_GPU s_dst[warp_cnt][2 * MAX_K + 1];
    __shared__ int s_ids[warp_cnt][2 * MAX_K + 1];
    FP_GPU *s_found_dst2 = s_dst[warp_id];
    int *s_found_ids = s_ids[warp_id];

    // Initialize the global kNN results
    for (int found_idx = lane_id; found_idx < K_d; found_idx += warp_size) {
        s_found_dst2[found_idx] = FLT_MAX;
    }
    __syncwarp(FULL_MASK);

    // load the global kNN result
    for (int k = lane_id; k < K_d; k += warp_size) {
        int found_offset = step_query_num * K_d * 2 * strm_idx + query_idx * K_d * 2;
        s_found_dst2[k] = step_local_found[found_offset + k + K_d];
        s_found_ids[k] = step_local_found[found_offset + k];
    }
    __syncwarp(FULL_MASK);

    // Initialize the local kNN results
    for (int found_idx = lane_id; found_idx < K_d; found_idx += warp_size) {
        s_found_dst2[found_idx + K_d] = FLT_MAX;
    }
    __syncwarp(FULL_MASK);

    // load the local kNN result
    for (int k = lane_id; k < K_d; k += warp_size) {
        int found_offset = step_query_num * K_d * 2 * (n_strm + strm_idx) + query_idx * K_d * 2;
        s_found_dst2[k + K_d] = step_local_found[found_offset + k + K_d];
        s_found_ids[k + K_d] = step_local_found[found_offset + k] + ooc_ref_num * ooc_idx;
    }
    const bool trash_higher = true;
    bitonic_rebuild<FP_GPU, int, trash_higher>(s_found_dst2, s_found_ids, K_d * 2);
    __syncwarp(FULL_MASK);

    // store the final global kNN result
    for (int k = lane_id; k < K_d; k += warp_size) {
        int found_offset = step_query_num * K_d * 2 * strm_idx + query_idx * K_d * 2;
        step_local_found[found_offset + k + K_d] = s_found_dst2[k];
        step_local_found[found_offset + k] = s_found_ids[k];
    }
}



void stepCompute(cudaStream_t strm, int ooc_iter) {
    dim3 blockDim = dim3(STEP_BLOCK_DIM, 1, 1);     // a warp searches for kNN for a query
    int query_per_block = STEP_BLOCK_DIM / 32;      // STEP_BLOCK_DIM is a multiple of 32
    dim3 gridDim = dim3((stepQueryNumPadded + query_per_block - 1) / query_per_block, 1, 1);

    step_HighDim_phase1_kernel<<<gridDim, blockDim, 0, strm>>>(stepQueryNumPadded, step_cent_dst_d, step_cluster_list_d);
    step_kNN_HighDim_kernel<half> <<<gridDim, blockDim, 0, strm>>>(
        step_ref_d, step_found_d, stepQueryNumPadded, stepRefNum, step_ref_dst_d, step_cent_dst_d, step_cluster_list_d);
}


// Just replace the step_found_d with step_local_found_d + local_found_offset
void stepOOCCompute(cudaStream_t strm, int ooc_iter) {
    dim3 blockDim = dim3(STEP_BLOCK_DIM, 1, 1);     // a warp searches for kNN for a query
    int query_per_block = STEP_BLOCK_DIM / 32;      // STEP_BLOCK_DIM is a multiple of 32
    dim3 gridDim = dim3((stepQueryNumPadded + query_per_block - 1) / query_per_block, 1, 1);

    const int cur_ref_num = (stepOOCIters > 1 && ooc_iter == stepOOCIters - 1) ? stepLastIterRefNum : stepRefNum;

    // compute the offsets of all stream-related arrays (skipped because default is 0)
    const int strm_idx = ooc_iter % n_strm;
    half *step_ref_d_strm = step_ref_d + strm_idx * stepRefMemSize / sizeof(half);
    FP_GPU *step_ref_dst_d_strm = step_ref_dst_d + strm_idx * STEP_HIGHDIM_QUERY_PER_ITER * stepRefNum;
    FP_GPU *step_cent_dst_d_strm = step_cent_dst_d + strm_idx * stepCentDstSize / sizeof(FP_GPU);
    int *step_cluster_list_d_strm = step_cluster_list_d + strm_idx * stepClusterListSize / sizeof(int);
    
    step_HighDim_phase1_kernel<<<gridDim, blockDim, 0, strm>>>(stepQueryNumPadded, step_cent_dst_d_strm, step_cluster_list_d_strm);

    DTYPE *cur_found_d = step_local_found_d + STEP_HIGHDIM_QUERY_PER_ITER * K * 2 * strm_idx;
    step_kNN_HighDim_kernel<half> <<<gridDim, blockDim, 0, strm>>>(
        step_ref_d_strm, cur_found_d, stepQueryNumPadded, cur_ref_num, step_ref_dst_d_strm, step_cent_dst_d_strm, step_cluster_list_d_strm);
}


void stepCompute_query_iter(cudaStream_t strm, int ooc_iter, int query_offset) {
    dim3 blockDim = dim3(STEP_BLOCK_DIM, 1, 1);     // a warp searches for kNN for a query
    int query_per_block = STEP_BLOCK_DIM / 32;      // STEP_BLOCK_DIM is a multiple of 32
    dim3 gridDim = dim3((STEP_HIGHDIM_QUERY_PER_ITER + query_per_block - 1) / query_per_block, 1, 1);
    
    int found_offset = output_all_crds ? query_offset * K * dim : query_offset * K * 2;
    DTYPE *cur_found_d = step_found_d + found_offset;

    step_HighDim_phase1_kernel<<<gridDim, blockDim, 0, strm>>>(STEP_HIGHDIM_QUERY_PER_ITER, step_cent_dst_d, step_cluster_list_d);
    step_kNN_HighDim_kernel<half> <<<gridDim, blockDim, 0, strm>>>(
        step_ref_d, cur_found_d, STEP_HIGHDIM_QUERY_PER_ITER, stepRefNum, step_ref_dst_d, step_cent_dst_d, step_cluster_list_d);
}


// Just replace the step_found_d with step_local_found_d + local_found_offset
void stepOOCCompute_query_iter(cudaStream_t strm, int ooc_iter, const int query_offset) {
    dim3 blockDim = dim3(STEP_BLOCK_DIM, 1, 1);     // a warp searches for kNN for a query
    int query_per_block = STEP_BLOCK_DIM / 32;      // STEP_BLOCK_DIM is a multiple of 32
    dim3 gridDim = dim3((STEP_HIGHDIM_QUERY_PER_ITER + query_per_block - 1) / query_per_block, 1, 1);

    const int cur_ref_num = (stepOOCIters > 1 && ooc_iter == stepOOCIters - 1) ? stepLastIterRefNum : stepRefNum;

    // compute the offsets of all stream-related arrays (skipped because default is 0)
    const int strm_idx = ooc_iter % n_strm;
    half *step_ref_d_strm = step_ref_d + strm_idx * stepRefMemSize / sizeof(half);

    FP_GPU *step_ref_dst_d_strm = step_ref_dst_d + strm_idx * STEP_HIGHDIM_QUERY_PER_ITER * stepRefNum;
    FP_GPU *step_cent_dst_d_strm = step_cent_dst_d + strm_idx * stepCentDstSize / sizeof(FP_GPU);
    int *step_cluster_list_d_strm = step_cluster_list_d + strm_idx * stepClusterListSize / sizeof(int);
    
    step_HighDim_phase1_kernel<<<gridDim, blockDim, 0, strm>>>(STEP_HIGHDIM_QUERY_PER_ITER, step_cent_dst_d_strm, step_cluster_list_d_strm);
    // TODO: offset of local_found, global_best_k_dst2
    DTYPE *cur_found_d = step_local_found_d + STEP_HIGHDIM_QUERY_PER_ITER * K * 2 * strm_idx;
    step_kNN_HighDim_kernel<half> <<<gridDim, blockDim, 0, strm>>>(
        step_ref_d_strm, cur_found_d, STEP_HIGHDIM_QUERY_PER_ITER, cur_ref_num, step_ref_dst_d_strm, step_cent_dst_d_strm, step_cluster_list_d_strm);
}



// deal with half type ref data and/or out-of-core data layout
template<typename T>
void init_ref_points_local(const DTYPE *ref_points_h, T *ref_points_local_h) {
    if (stepOOCIters == 1) {
        for (int ref_idx = 0; ref_idx < stepRefNum; ++ref_idx) {
            for (int d = 0; d < dim; ++d) {
                ref_points_local_h[d * stepRefNum + ref_idx] = ref_points_h[d * stepRefNum + ref_idx];
            }
        }
    } else {        // split the ref_points_local_h into stepOOCIters sections
        int total_ref_cnt = stepRefNum * (stepOOCIters - 1) + stepLastIterRefNum;
            
        for (int ooc_iter = 0; ooc_iter < stepOOCIters; ++ooc_iter) {
            int cur_ref_num = (stepOOCIters > 1 && ooc_iter == stepOOCIters - 1) ? stepLastIterRefNum : stepRefNum;     // 32*CLUSTER_COUNT-padded
            int local_ref_offset = ooc_iter * stepRefNum * dim;
            for (int local_ref_idx = 0; local_ref_idx < cur_ref_num; ++local_ref_idx) {
                int global_ref_idx = ooc_iter * OOC_REF_NUM + local_ref_idx;
                for (int d = 0; d < dim; ++d) {
                    if ((long long) d * total_ref_cnt + global_ref_idx >= (long long) dim * step_ref_pad(stepRefNum))
                        printf("ref_points_h out of bound\n");
                    ref_points_local_h[local_ref_offset + d * cur_ref_num + local_ref_idx] = ref_points_h[d * total_ref_cnt + global_ref_idx];
                }
            }
        }
    }
}


// Compute STEP KNN
float stepKNN_HighDim(DTYPE *query_points_h, FP_GPU *step_centroid_h, FP_GPU *step_rad_h,
    DTYPE *ref_points_h, DTYPE *step_found_h) {
    if (stepOOCIters == 1)  printf("In-core STEP method\n");
    else                    printf("Out-of-core STEP method, ooc_iters = %d\n", stepOOCIters);

    float dur_compute = 0;

    cudaStream_t strms[n_strm];     // only use stream 0 when stepOOCIters == 1
    for (int strm_idx = 0; strm_idx < n_strm; ++strm_idx)
        cudaStreamCreate(&strms[strm_idx]);

    cudaEvent_t step_compute_start, step_compute_stop;    // cuda timer

    int total_ref_cnt = (stepOOCIters > 1) ? stepRefNum * (stepOOCIters - 1) + stepLastIterRefNum : stepRefNum;

    half *ref_points_local_h, *query_points_trans_h;
    cudaMallocHost((void **) &ref_points_local_h, total_ref_cnt * dim * sizeof(half));
    cudaMallocHost((void **) &query_points_trans_h, stepQueryNumPadded * dim * sizeof(half));
    init_ref_points_local(ref_points_h, ref_points_local_h);
    // transpose query
    for (int idx = 0; idx < stepQueryNumPadded; ++idx)
        for (int dim = 0; dim < dim; ++dim)
            query_points_trans_h[dim * stepQueryNumPadded + idx] = (idx < stepQueryNum) ? query_points_h[idx * dim + dim] : -SENTINEL_VAL;


    cudaEventCreate(&step_compute_start);
    cudaEventCreate(&step_compute_stop);
    /* ------ execution begin ------ */
    // Init
    stepInitialize(query_points_trans_h, ref_points_local_h);
    cudaEventRecord(step_compute_start, 0);

    if (stepQueryNum <= STEP_HIGHDIM_QUERY_PER_ITER) {
        // Computation
        if (stepOOCIters == 1) {
            // use gemm to compute query-ref dsts 
            calc_dst_gemm(0, 0);
            stepCompute(0, 0);
        } else {
            // gridDim for merge kernel
            int query_per_block = STEP_BLOCK_DIM / 32;      // STEP_BLOCK_DIM is a multiple of 32, a warp searches for kNN for a query
            dim3 gridDim = dim3((stepQueryNumPadded + query_per_block - 1) / query_per_block, 1, 1);

            // no extra initialization before the first iteration
            calc_dst_gemm(strms[0], 0);
            stepOOCCompute(strms[0], 0);
            merge_multiple_topK_per_iter_kernel<<<gridDim, STEP_BLOCK_DIM>>> (step_local_found_d, 0, (0 % n_strm), n_strm, OOC_REF_NUM, stepQueryNumPadded);
            for (int ooc_iter = 1; ooc_iter < stepOOCIters; ++ooc_iter) {
                stepOOCInitialize(ref_points_local_h + ooc_iter * OOC_REF_NUM * dim, strms[ooc_iter % n_strm], ooc_iter);
                calc_dst_gemm(strms[ooc_iter % n_strm], ooc_iter);
                stepOOCCompute(strms[ooc_iter % n_strm], ooc_iter);
                merge_multiple_topK_per_iter_kernel<<<gridDim, STEP_BLOCK_DIM>>> (step_local_found_d, ooc_iter, (ooc_iter % n_strm), n_strm, OOC_REF_NUM, stepQueryNumPadded);
            }
            // we only need to merge n_strm kNN results at the end
            merge_multiple_topK_kernel<<<gridDim, STEP_BLOCK_DIM>>> (step_local_found_d, n_strm, OOC_REF_NUM, step_found_d, stepQueryNumPadded);
        }
    } else {    // stepQueryNum > STEP_HIGHDIM_QUERY_PER_ITER
        const int query_iter_cnt = stepQueryNumPadded / STEP_HIGHDIM_QUERY_PER_ITER;
        for (int query_iter = 0; query_iter < query_iter_cnt; ++query_iter) {
            int query_offset = query_iter * STEP_HIGHDIM_QUERY_PER_ITER;
            int query_count = STEP_HIGHDIM_QUERY_PER_ITER;

            // Computation
            if (stepOOCIters == 1) {
                // use gemm to compute query-ref dsts 
                calc_dst_gemm_query_iter(0, 0, query_offset);
                stepCompute_query_iter(0, 0, query_offset);
            } else {
                // gridDim for merge kernel
                int query_per_block = STEP_BLOCK_DIM / 32;      // STEP_BLOCK_DIM is a multiple of 32, a warp searches for kNN for a query
                dim3 gridDim = dim3((query_count + query_per_block - 1) / query_per_block, 1, 1);

                // no extra initialization before the first iteration
                calc_dst_gemm_query_iter(strms[0], 0, query_offset);
                stepOOCCompute_query_iter(strms[0], 0, query_offset);
                merge_multiple_topK_per_iter_kernel<<<gridDim, STEP_BLOCK_DIM>>> (step_local_found_d, 0, (0 % n_strm), n_strm, OOC_REF_NUM, STEP_HIGHDIM_QUERY_PER_ITER);
                for (int ooc_iter = 1; ooc_iter < stepOOCIters; ++ooc_iter) {
                    stepOOCInitialize(ref_points_local_h + ooc_iter * OOC_REF_NUM * dim, strms[ooc_iter % n_strm], ooc_iter);
                    calc_dst_gemm_query_iter(strms[ooc_iter % n_strm], ooc_iter, query_offset);
                    stepOOCCompute_query_iter(strms[ooc_iter % n_strm], ooc_iter, query_offset);
                    merge_multiple_topK_per_iter_kernel<<<gridDim, STEP_BLOCK_DIM>>> (step_local_found_d, ooc_iter, (ooc_iter % n_strm), n_strm, OOC_REF_NUM, STEP_HIGHDIM_QUERY_PER_ITER);
                }
                // we only need to merge n_strm kNN results at the end
                int found_offset = output_all_crds ? query_offset * K * dim : query_offset * K * 2;
                merge_multiple_topK_kernel<<<gridDim, STEP_BLOCK_DIM>>> (step_local_found_d, n_strm, OOC_REF_NUM, step_found_d + found_offset, STEP_HIGHDIM_QUERY_PER_ITER);
            }
        }
    }
    
    cudaEventRecord(step_compute_stop, 0);
    cudaEventSynchronize(step_compute_stop);

    // Copy back the result
    size_t stepFoundMemSizeHost;
    if (output_all_crds)    stepFoundMemSizeHost = stepQueryNum * K * dim * sizeof(DTYPE);
    else                    stepFoundMemSizeHost = stepQueryNum * K * 2 * sizeof(DTYPE);
	cudaMemcpy(step_found_h, step_found_d, stepFoundMemSizeHost, cudaMemcpyDeviceToHost);

    /* ------- execution end ------- */
    cudaEventElapsedTime(&dur_compute, step_compute_start, step_compute_stop);
    cudaEventDestroy(step_compute_start);
    cudaEventDestroy(step_compute_stop);

    cudaDeviceSynchronize();

    printf("GPU computation completed! Computation time = %.*fms\n", 4, dur_compute);
    printf("Writing results into %s!\n", output_file_name.c_str());

	std::fstream res_out;
	res_out.open(output_file_name, std::fstream::out | std::fstream::app);
    res_out << "STEP: " << std::fixed << std::setprecision(2) << dur_compute << "ms\n";
    for (int q = 0; q < stepQueryNum; ++q) {
        res_out << "Results of query " << q << ": \n";
        for (int found = 0; found < K; ++found) {
            res_out << "Found " << found << ": ";
            if (output_all_crds) {
                for (int d = 0; d < dim - 1; ++d) {
                    res_out << step_found_h[(q * K + found) * dim + d] << ", ";
                }
                res_out << step_found_h[(q * K + found) * dim + dim - 1] << "\n";

            } else {
                res_out << "index = " << (long long) step_found_h[q * K * 2 + found] << ", distance = " << std::fixed << std::setprecision(2) << step_found_h[q * K * 2 + found + K] << std::endl;
            }
        }
    }

    cudaFreeHost(query_points_trans_h);
    cudaFreeHost(ref_points_local_h);
    return dur_compute;
}

}