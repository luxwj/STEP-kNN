/*
File Name: parameters.h
*/

#ifndef parameters_h
#define parameters_h

// the data type of reference points
#define DTYPE float
#define FP_GPU float                    // float precision on GPU

#define MAX_DIM 1024
#define MAX_K 2048

// distance function = "l2" or "angular"
// l2 distance: sqrt((q[0] - r[0])^2 + (q[1] - r[1])^2)
// angular distance: arccos(cosine similarity) = arccos( (q[0] * r[0] + q[1] * r[1]) / ||q|| * ||r|| )
#define L2_DST 0
#define ANG_DST 1
const static int SENTINEL_VAL = 2048;

// ANN_SIFT1M, float type, Query = 10000, Ref = 1000000, DIM = 128

// type of distributions of randomly generated datasets
enum class E_DISTRIBUTION {
    uniform,
    normal,
};
const static E_DISTRIBUTION DISTRIBUTION = E_DISTRIBUTION::normal;

#define STEP_HIGHDIM_QUERY_PER_ITER 1000     // QUERY_NUMBER mod STEP_HIGHDIM_QUERY_PER_ITER must be 0

// For bounding sphere kernel
#define BOUNDING_SPHERE_BLOCKSIZE 128

/* --- Don't modify the following parameters --- */

// AOS or SOA, pass i = idx, d = current dim, C = count, D = DIM
#define AOS_IDX(i,d,C,D) ((i)*(D)+(d))          // AOS, xyzxyzxyz, i = idx, d = current dim, D = DIM
#define SOA_IDX(i,d,C,D) ((i)+(d)*(C))          // SOA, xxxyyyzzz, i = idx, d = current dim, C = COUNT
#define STEP_REF_IDX SOA_IDX            // reference points

// In general, if DIM >= HIGH_DIM_THRES, we don't use kmeans & bounding sphere but use random split & reduced cluster dst

// // Warning: Make sure there are at least 32 elements in each cluster
// #define CLUSTER_COUNT 512    // must be a multiple of 32, paremeter for kmeans clustering
// #define OUT_OF_CORE_THRES (64*CLUSTER_COUNT)       // use out-of-core step when step_ref_num > out_of_core_threshold
// #define OOC_REF_NUM (32*CLUSTER_COUNT)

#define CLUSTER_COUNT 2048      // maximal power-of-2 regarding the size of shared memory
#define OUT_OF_CORE_THRES (512*CLUSTER_COUNT)       // use out-of-core step when step_ref_num > out_of_core_threshold
#define OOC_REF_NUM (128*CLUSTER_COUNT)


#define HIGH_DIM_THRES 16
#define STEP_BLOCK_DIM 32

#define FULL_MASK 0xffffffff
#define MIN(a,b) ((a) < (b) ? (a) : (b))
#define MAX(a,b) ((a) > (b) ? (a) : (b))
// pad n to a multiple of 32
#define pad_to_32(n) ((n+31)/32*32)
#define pad_to_32CL_CNT(n) ((n+CLUSTER_COUNT*32-1)/(CLUSTER_COUNT*32)*(CLUSTER_COUNT*32))
// #define step_ref_pad(n) pad_to_32(n)
#define step_ref_pad(n) pad_to_32CL_CNT(n)
#define step_query_pad(n) ((n+STEP_HIGHDIM_QUERY_PER_ITER-1)/STEP_HIGHDIM_QUERY_PER_ITER*STEP_HIGHDIM_QUERY_PER_ITER)

#endif /* parameters_h */
