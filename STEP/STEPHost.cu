 /*
File Name: STEPHost.cu
*/

#include <cuda_runtime.h>

#include "../parameters.h"
#include "../utils/bitonicUtils.cuh"
#include "STEP.h"
#include <stdio.h>
#include <cfloat>       // to use FLT_MAX
#include <fstream>
#include <iostream>
#include <iomanip>	// setprecision

#include <cub/warp/warp_merge_sort.cuh>      // CUB warp merge sort

namespace stepLowDim {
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
long long stepRefNum;                 // step: Sort, TraversE, and then Prune
long long stepQueryNum;       
DTYPE *step_query_d;
size_t stepQueryMemSize;     	// Size (in bytes) of query points

FP_GPU *step_centroid_d;        // structure of array: x1x2x3...y1y2y3..., accessed with STEP_REF_IDX
size_t stepCentroidMemSize;

__device__ __constant__ FP_GPU step_rad_d[CLUSTER_COUNT];
__device__ __constant__ int step_ptr_d[CLUSTER_COUNT];

size_t stepRadMemSize;
size_t stepPtrMemSize;
DTYPE *step_ref_d;              // structure of array in each vertex: xxxyyyzzz
size_t stepRefMemSize;

// k nearest points found for every query point, [K points, K points, ..., K points]
DTYPE *step_found_d;            // DTYPE * dim * K: (x1, y1, x2, y2, ...)
size_t stepFoundMemSize;

// No matter using shared memory or not, we always allocate space for these two arrays
FP_GPU *step_cent_dst_d;        // block count * cluster count
int *step_cluster_list_d;       // block count * cluster count


// Initialize necessary memory
void stepInitialization(bool _all_crd, int _dst_func, int _K, int _dim, int _query_number, int step_point_arr_size, std::string _out_file) {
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
	stepQueryMemSize = stepQueryNum * dim * sizeof(DTYPE);
    cudaMalloc((void **) &step_query_d, stepQueryMemSize);

    stepCentroidMemSize = CLUSTER_COUNT * dim * sizeof(FP_GPU);
    stepRadMemSize = CLUSTER_COUNT * sizeof(FP_GPU);
    stepPtrMemSize = CLUSTER_COUNT * sizeof(int);
    stepRefNum = step_point_arr_size / dim;
    stepRefMemSize = step_point_arr_size * sizeof(DTYPE);       // if using padding, arr_size is larger than REF_CNT * dim
	if (output_all_crds)    stepFoundMemSize = stepQueryNum * K * dim * sizeof(DTYPE);
    else                    stepFoundMemSize = stepQueryNum * K * 2 * sizeof(DTYPE);

    cudaMalloc((void **) &step_centroid_d, stepCentroidMemSize);
    cudaMalloc((void **) &step_ref_d, stepRefMemSize);
    cudaMalloc((void **) &step_found_d, stepFoundMemSize);
    cudaMalloc((void **) &step_cent_dst_d, stepQueryNum * CLUSTER_COUNT * sizeof(FP_GPU));
    cudaMalloc((void **) &step_cluster_list_d, stepQueryNum * CLUSTER_COUNT * sizeof(int));
}

// Deallocate all allocated memory
void stepDeinitialization() {
    cudaFree(step_query_d);
    cudaFree(step_centroid_d);
    cudaFree(step_ref_d);
	cudaFree(step_found_d);
    cudaFree(step_cent_dst_d);
    cudaFree(step_cluster_list_d);
}

// Copy input to GPU
void stepInitialize(DTYPE *query_points_h, FP_GPU *step_centroid_h, FP_GPU *step_rad_h, int *step_ptr_h,
    DTYPE *ref_points_h) {
	cudaMemcpy(step_query_d, query_points_h, stepQueryMemSize, cudaMemcpyHostToDevice);
	cudaMemcpy(step_centroid_d, step_centroid_h, stepCentroidMemSize, cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(step_rad_d, step_rad_h, stepRadMemSize, 0, cudaMemcpyHostToDevice);
	cudaMemcpyToSymbol(step_ptr_d, step_ptr_h, stepPtrMemSize, 0, cudaMemcpyHostToDevice);
	cudaMemcpy(step_ref_d, ref_points_h, stepRefMemSize, cudaMemcpyHostToDevice);
}


// This kernel is dedicated to sort the clusters because this requires a large amount of shared memory
__global__ void step_phase1_kernel(const long long step_query_num, const DTYPE *query_points, const FP_GPU *step_centroid, 
    FP_GPU *step_cent_dst_d, int *step_cluster_list_d) {
    constexpr int warp_size = 32;
    const int lane_id = threadIdx.x & (warp_size - 1);
    const int warp_id = threadIdx.x / warp_size, warp_cnt = STEP_BLOCK_DIM / warp_size;
    int query_idx = warp_id + warp_cnt * blockIdx.x;

    if (query_idx >= step_query_num)
        return;     // skip the query padding at the end of the array, no warp divergence

    __shared__ FP_GPU s_query_norm[warp_cnt];
    if (dst_func_d == ANG_DST) {
        // compute the query_norm in advance
        FP_GPU query_norm = norm_AOS_warp(query_points, query_idx, dim_d, lane_id, FULL_MASK);
        if (lane_id == 0) s_query_norm[warp_id] = query_norm;
        __syncwarp(FULL_MASK);
    }

    __shared__ FP_GPU s_dst[warp_cnt][CLUSTER_COUNT];
    __shared__ int s_ids[warp_cnt][CLUSTER_COUNT];
    
    // the threads in a warp access the same query point

    // step 1: determine the order of spheres
    int cluster_idx = lane_id;
    while (cluster_idx < CLUSTER_COUNT) {
        // initialization, s_dst is key and s_ids is value
        // s_dst are the distances from the query to clusters, s_ids are the cluster indices
        s_dst[warp_id][cluster_idx] = 0;
        s_ids[warp_id][cluster_idx] = cluster_idx;
        if (dst_func_d == ANG_DST) {
            FP_GPU cent_norm = norm_SOA_seq(step_centroid, cluster_idx, CLUSTER_COUNT, dim_d);  // independent
            s_dst[warp_id][cluster_idx] = ang_dst_AOS_SOA_seq(query_points, s_query_norm[warp_id], query_idx, 
                step_centroid, cent_norm, cluster_idx, CLUSTER_COUNT, dim_d);
        } else if (dst_func_d == L2_DST) {
            #pragma unroll
            for (int d = 0; d < dim_d; ++d) {
                // in each iter, the threads in a warp read the same dim crd of different centroids (SOA)
                s_dst[warp_id][cluster_idx] += SQR((query_points[query_idx * dim_d + d] - step_centroid[STEP_REF_IDX(cluster_idx, d, CLUSTER_COUNT, dim_d)]));
            }
            s_dst[warp_id][cluster_idx] = sqrt(s_dst[warp_id][cluster_idx]);
        }

        // MINDIST, (dist to centroid - rad), results could be negative
        s_dst[warp_id][cluster_idx] -= step_rad_d[cluster_idx];
        cluster_idx += 32;
    }

    __syncwarp(FULL_MASK);

    // sort the clusters with bitonic sort
    // step 1: sort multiple arrays with a size of 64
    #pragma unroll
    for (int cluster_sort_iter = 0; cluster_sort_iter < CLUSTER_COUNT / 64; ++cluster_sort_iter) {
        // 64 * cluster_sort_iter: offset of each iteration
        bitonic_sort_64_reg(s_dst[warp_id] + 64 * cluster_sort_iter, s_ids[warp_id] + 64 * cluster_sort_iter);
    }

    // step 2: rebuild the sorted array, cluster_sort_cur_len is twice the sorted subarrays (so begins from 128)
    #pragma unroll
    for (int cluster_sort_cur_len = 128; cluster_sort_cur_len <= CLUSTER_COUNT; cluster_sort_cur_len *= 2) {
        for (int i = 0; i < CLUSTER_COUNT / cluster_sort_cur_len; ++i) {
            
            bitonic_rebuild<FP_GPU, int, false>(s_dst[warp_id] + i * cluster_sort_cur_len, 
            s_ids[warp_id] + i * cluster_sort_cur_len, cluster_sort_cur_len);
        }
    }

    // copy the updated cluster information to global memory

    cluster_idx = lane_id;    // the indices are sorted according to the distances
    while (cluster_idx < CLUSTER_COUNT) {
        // initialization, s_dst is key and s_ids is value
        // s_dst are the distances from the query to clusters, s_ids are the cluster indices
        step_cent_dst_d[query_idx * CLUSTER_COUNT + cluster_idx] = s_dst[warp_id][cluster_idx];
        step_cluster_list_d[query_idx * CLUSTER_COUNT + cluster_idx] = s_ids[warp_id][cluster_idx];
        cluster_idx += 32;
    }
}



/**
 * @brief Only using the threadIdx.x and blockIdx.x. Use bitonic sorting and merging when updating kNN results
 * The candidate count is fixed to 64
 * 
 * @param query_points Coords are stored like: xyxy, idx * dim + d
 * @param step_centroid Centroids of spheres. coords are stored like: xxyyzz
 * @param step_rad_d Radius of spheres. Not squared.
 * @param step_ptr_d Beginning index of the point coords of sphere i: step_ptr_d[i] * dim
 * @param ref_points Coords of points in spheres, the beginning point index of sphere i is step_ptr_d[i]. SOA, xxxyyyzzz
 * @param step_found Coords of found points are stored in it. Access with STEP_FD_IDX(k,d,K,dim), idx * K * dim + STEP_FD_IDX(k,d,K,dim)
 * @param step_query_num Total query count
 * @param step_ref_num Total ref count
 * @param step_cent_dst_d global array for sorting the clusters
 * @param step_cluster_list_d global array for sorting the clusters
 */
__global__ void step_kNN_bitonic_cand64_kernel(const DTYPE *query_points, const FP_GPU *step_centroid, 
    const DTYPE *ref_points, DTYPE *step_found, const int step_query_num, const int step_ref_num, 
    FP_GPU *step_cent_dst_d, int *step_cluster_list_d) {

    constexpr int CAND_LEN = 64;
    constexpr int K_PLUS_CAND_LEN = MAX_K + CAND_LEN;

    const int lane_id = threadIdx.x & 0x1f;       // & 11111 = 31
    const int warp_id = threadIdx.x / 32;
    const int warp_cnt = STEP_BLOCK_DIM / 32;
    int query_idx = warp_id + warp_cnt * blockIdx.x;

    // K_PLUS_CAND_LEN: first K is the kNN result and the remaining are candidates
    const int larger_shmem_FP_size = CLUSTER_COUNT > K_PLUS_CAND_LEN ? CLUSTER_COUNT : K_PLUS_CAND_LEN;
    // one value array in cluster sorting and two value arrays for kNN results (K_PLUS_CAND_LEN) * 2
    const int larger_shmem_int_size = CLUSTER_COUNT > (K_PLUS_CAND_LEN) * 2 ? CLUSTER_COUNT : (K_PLUS_CAND_LEN) * 2;

    // the amount of shared memory used by each query
    const unsigned num_FP_bytes = larger_shmem_FP_size;
    const unsigned num_int_bytes = larger_shmem_int_size;

    __shared__ FP_GPU s_dst[warp_cnt][num_FP_bytes];
    __shared__ int s_ids[warp_cnt][num_int_bytes];
    __shared__ FP_GPU s_query_norm[warp_cnt];

    // When sorting clusters, we use the first CLUSTER_COUNT positions in each array
    if (query_idx >= step_query_num)
        return;     // skip the query padding at the end of the array, no warp divergence

    if (dst_func_d == ANG_DST) {
        // compute the query_norm in advance
        FP_GPU query_norm = norm_AOS_warp(query_points, query_idx, dim_d, lane_id, FULL_MASK);
        if (lane_id == 0) s_query_norm[warp_id] = query_norm;
        __syncwarp(FULL_MASK);
    }

    // Bitonic sort: the result array and candidate array are allocated adjacently so that they are treated as one array when merging

    // found point array and local point array are stored consecutively in shared memory (size = 2K)
    // the keys (distances) are initialized to INF
    // found point's local indices & found point's cluster indices, init to (-1, ...)
    // the candidates for a query are stored temporarily in shared memory, init to (-1, ...)
    FP_GPU *s_found_dst2 = s_dst[warp_id];                      // size = K_PLUS_CAND_LEN, each warp has its own pointer
    int *s_found_local_ids = s_ids[warp_id];                    // size = K_PLUS_CAND_LEN
    int *s_found_cluster_ids = s_ids[warp_id] + K_PLUS_CAND_LEN;   // size = K_PLUS_CAND_LEN

    __shared__ int s_cand_offset[warp_cnt];          // represent how many elements are in the candidate array, init to 0
    const int PADDED_K = (K_d < CAND_LEN ? CAND_LEN : K_d);          // When K < 64, the array offset is modified

    for (int found_idx = lane_id; found_idx < PADDED_K; found_idx += 32)
        s_found_dst2[found_idx] = FLT_MAX;

    // total 64 candidates
    s_found_dst2[PADDED_K + lane_id] = FLT_MAX;
    s_found_dst2[PADDED_K + lane_id + 32] = FLT_MAX;

    if (lane_id == 0) s_cand_offset[warp_id] = 0;
    __syncwarp(FULL_MASK);

    // step 2: access all spheres following the order, traverse points in the sphere and update found
    for (int sp_order = 0; sp_order < CLUSTER_COUNT; ++sp_order) {      // sphere order
        int cur_sphere_idx = step_cluster_list_d[query_idx * CLUSTER_COUNT + sp_order];
        FP_GPU min_dst2 = step_cent_dst_d[query_idx * CLUSTER_COUNT + sp_order];
        if (min_dst2 < 0) min_dst2 = 0;
        if (dst_func_d == L2_DST) 
            min_dst2 = SQR(min_dst2);

        FP_GPU best_K_dst2 = s_found_dst2[K_d - 1];
        if (best_K_dst2 < min_dst2) {                // pruning the remaining spheres
            break;
        }

        int ref_point_begin = step_ptr_d[cur_sphere_idx];
        // point count in the sphere, calculated using next ref_point_begin
        int sp_point_count = ((cur_sphere_idx == CLUSTER_COUNT - 1 ? step_ref_num: step_ptr_d[cur_sphere_idx + 1]) - ref_point_begin);

        // traverse all point in this sphere and update the three s_found arrays
        // if a candidate is smaller than best_K_dst2, add it to the s_cand (candidate array)
        // - if s_cand is full, store it in register and update afterward
        // - Once s_cand is full, sort s_cand, merge s_found & s_cand, and reorder s_found

        int sp_point_idx = lane_id;       // point idx in the sphere
        for (int iter = 0; iter < (sp_point_count + 31) / 32; ++iter) {     // use iter to update compute sp_point_idx
            FP_GPU ref_dst2 = FLT_MAX;
            if (sp_point_idx < sp_point_count) {
                ref_dst2 = 0;
                if (dst_func_d == ANG_DST) {
                    FP_GPU ref_norm = norm_SOA_seq(ref_points + ref_point_begin * dim_d, sp_point_idx, sp_point_count, dim_d);  // independent
                    ref_dst2 = ang_dst_AOS_SOA_seq(query_points, s_query_norm[warp_id], query_idx, 
                        ref_points + ref_point_begin * dim_d, ref_norm, sp_point_idx, sp_point_count, dim_d);
                } else if (dst_func_d == L2_DST) {
                    for (int d = 0; d < dim_d; ++d) {
                        // in each iter, the threads in a warp read the same dim crd of different ref points (SOA)
                        FP_GPU dst = query_points[query_idx * dim_d + d] - ref_points[ref_point_begin * dim_d + STEP_REF_IDX(sp_point_idx, d, sp_point_count, dim_d)];
                        ref_dst2 += SQR(dst);
                    }
                }
            }
            __syncwarp(FULL_MASK);

            // bitonic sort: if a candidate is smaller than best_K_dst2, add it to the s_cand
            bool isValid = ref_dst2 < best_K_dst2;
            unsigned bitPack = __ballot_sync(FULL_MASK, isValid);
            int cand_idx = __popc(bitPack << (31 - lane_id));
            cand_idx = cand_idx + s_cand_offset[warp_id] - 1;
            if (isValid && cand_idx < CAND_LEN) {      // add to cand array after flushing if cand_idx >= CAND_LEN
                // use cand_idx + K because offset = K
                s_found_local_ids[cand_idx + PADDED_K] = sp_point_idx;
                s_found_cluster_ids[cand_idx + PADDED_K] = cur_sphere_idx;
                s_found_dst2[cand_idx + PADDED_K] = ref_dst2;
            }

            // check if s_cand is full
            if (lane_id == 31)
                s_cand_offset[warp_id] = cand_idx + 1;  // the last lane's cand_idx shows the number of candidates
            __syncwarp(FULL_MASK);                      // the following if-condition won't work without this

            // if s_cand is full (or it's the last iter), sort s_cand, merge s_found & s_cand and reorder s_found
            if (s_cand_offset[warp_id] >= CAND_LEN) {
                // step 1-1: sort the CAND_LEN candidates
                // K: offset of the candidate array
                bitonic_sort_64_reg(s_found_dst2 + PADDED_K, s_found_local_ids + PADDED_K, s_found_cluster_ids + PADDED_K);

                // step 2: merge s_found & s_cand (we don't care the results in s_cand)
                // they are treated as one array with a size of K + 64 (K_PLUS_CAND_LEN)
                // the results in s_found are reordered
                bitonic_rebuild_N_64<FP_GPU, int, int>(s_found_dst2, s_found_local_ids, s_found_cluster_ids, PADDED_K);

                // flush s_cand (only the distances), total 64 elements
                s_found_dst2[PADDED_K + lane_id] = FLT_MAX;
                s_found_dst2[PADDED_K + lane_id + 32] = FLT_MAX;
                __syncwarp(FULL_MASK);

                // add the remaining candidates into s_cand
                if (isValid && cand_idx >= CAND_LEN) {
                    cand_idx -= CAND_LEN;
                    s_found_local_ids[PADDED_K + cand_idx] = sp_point_idx;
                    s_found_cluster_ids[PADDED_K + cand_idx] = cur_sphere_idx;
                    s_found_dst2[PADDED_K + cand_idx] = ref_dst2;
                }
                // if s_cand_offset is larger than CAND_LEN, subtract K from it
                if (lane_id == 31) {
                    if (s_cand_offset[warp_id] >= CAND_LEN) s_cand_offset[warp_id] -= CAND_LEN;
                }
                __syncwarp(FULL_MASK);
                best_K_dst2 = s_found_dst2[K_d - 1];     // update the best_K_dst2
            }
            sp_point_idx += 32;
        }
    }
    
    // Flush after processing the last cluster
    // the same as the one in the above loop: sort s_cand, merge s_found & s_cand and reorder s_found
    bitonic_sort_64_reg(s_found_dst2 + PADDED_K, s_found_local_ids + PADDED_K, s_found_cluster_ids + PADDED_K);
    bitonic_rebuild_N_64<FP_GPU, int, int>(s_found_dst2, s_found_local_ids, s_found_cluster_ids, PADDED_K);
    // flush s_cand, skipped
    // add the remaining candidates into s_cand, skipped
    // if s_cand_offset is larger than K, subtract K from it, skipped

    // copy back the found points, outer loop = K, inner loop = dim
    for (int iter = 0; iter < (K_d + 31) / 32; ++iter) {
        int k = iter * 32 + lane_id;
        if (k < K_d) {
            int ref_idx = s_found_local_ids[k];
            int cluster_idx = s_found_cluster_ids[k];
            int ref_point_begin = step_ptr_d[cluster_idx];
            int sp_point_count = (cluster_idx == CLUSTER_COUNT - 1 ? step_ref_num : step_ptr_d[cluster_idx + 1]) - ref_point_begin;
            if (output_all_crds_d) {
                for (int d = 0; d < dim_d; ++d) {   // transform to array of structure pattern
                    step_found[query_idx * K_d * dim_d + k * dim_d + d] = ref_points[ref_point_begin * dim_d + STEP_REF_IDX(ref_idx, d, sp_point_count, dim_d)];
                }
            } else {
                step_found[query_idx * K_d * 2 + k] = ref_idx + ref_point_begin;
                step_found[query_idx * K_d * 2 + k + K_d] = s_found_dst2[k];
            }
        }
    }
}

void stepCompute() {
    dim3 blockDim = dim3(STEP_BLOCK_DIM, 1, 1);     // a warp searches for kNN for a query
    int query_per_block = STEP_BLOCK_DIM / 32;
    dim3 gridDim = dim3((stepQueryNum + query_per_block - 1) / query_per_block, 1, 1);
    
    // kernel with optimized kNN result update process & shared memory reallocation & fixed candidate size (= 64)
    step_phase1_kernel<<<gridDim, blockDim>>> (stepQueryNum, step_query_d, step_centroid_d, 
        step_cent_dst_d, step_cluster_list_d);
    step_kNN_bitonic_cand64_kernel<<<gridDim, blockDim>>>(step_query_d, step_centroid_d, 
        step_ref_d, step_found_d, stepQueryNum, stepRefNum, step_cent_dst_d, step_cluster_list_d);

}

// Compute STEP KNN
float stepKNN(DTYPE *query_points_h, FP_GPU *step_centroid_h, FP_GPU *step_rad_h, int *step_ptr_h,
    DTYPE *ref_points_h, DTYPE *step_found_h) {
    float dur_compute = 0;
    cudaEvent_t step_compute_start, step_compute_stop;    // cuda timer

    cudaEventCreate(&step_compute_start);
    cudaEventCreate(&step_compute_stop);
    /* ------ execution begin ------ */
    // Init
    stepInitialize(query_points_h, step_centroid_h, step_rad_h, step_ptr_h, ref_points_h);
    
    cudaEventRecord(step_compute_start, 0);
    // Computation
    stepCompute();
    cudaEventRecord(step_compute_stop, 0);
    cudaEventSynchronize(step_compute_stop);

    // Copy back the result
	cudaMemcpy(step_found_h, step_found_d, stepFoundMemSize, cudaMemcpyDeviceToHost);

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
                    res_out << std::fixed << std::setprecision(2) << step_found_h[(q * K + found) * dim + d] << ", ";
                }
                res_out << std::fixed << std::setprecision(2) << step_found_h[(q * K + found) * dim + dim - 1] << "\n";

            } else {
                res_out << (long long) step_found_h[q * K * 2 + found] << ", distance = " << std::fixed << std::setprecision(2) << step_found_h[q * K * 2 + found + K] << std::endl;
            }
        }
    }

	res_out.close();
    return dur_compute;
}

}