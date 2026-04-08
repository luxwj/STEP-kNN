/*
File Name: main.cpp
*/

// fix errors when linking
#pragma comment(lib, "Ws2_32.lib")

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include <ctype.h>
#include <climits>
#include <vector>
#include <algorithm>
#include <iostream>
#include <fstream>
#include <iomanip>	// setprecision
#include <cuda_runtime.h>

#include "parameters.h"
#include "STEP/STEP.h"
#include "utils/kmeans.h"
#include "utils/numberGenerator.hpp"
#include <vector>        // for declaration of a vector of list
#include <list>
#include <map>

#include "utils/miniball.hpp"

bool USE_FILE_INPUT = false;

std::string query_file_name = "../datasets/ANN_SIFT1M_query.txt";
std::string ref_file_name = "../datasets/ANN_SIFT1M_ref_first_50K.txt";
std::string output_file_name = "../output.txt";
long long query_num = 10000, ref_num = 100000;
int dim = 2;
int K = 64;
int dst_func = L2_DST;
bool output_all_crds = false;

// instantiated in runTest
RNG_virtual *RNG_generator_p;

// allocated in read_file
DTYPE *queryPoints;

// allocated in read_file, for point p_i, refPoints[dim * i + 0] = p_i.x, refPoints[dim * i + 1] = p_i.y
DTYPE *refPoints;

// STEP
FP_GPU *step_centroid_h;        // centroids of spheres, accessed with STEP_REF_IDX
FP_GPU *step_rad_h;             // radiuses of spheres
int *step_ptr_h;                // ptr to the beginning index of point crds, (ptr * dim + bias)
DTYPE *step_points_h;           // ref points in each sphere, accessed with STEP_REF_IDX
int step_centroid_array_size;
int step_rad_array_size;
int step_ptr_array_size;
long long step_points_array_size;     // if padding is true, the pointers to the beginning is 16x
DTYPE *step_found_h;

// Generate input points
void generateRandomPoints(int width, int nPoints, DTYPE*& point_arr, int rand_seed) {
    point_arr = (DTYPE *) malloc(nPoints * dim * sizeof(DTYPE));
    DTYPE p_crd[dim];
    RNG_generator_p->rand_init(rand_seed);
    
    for (int i = 0; i < nPoints; i++) {
        for (int d = 0; d < dim; ++d)
            p_crd[d] = RNG_generator_p->random_one() * width;
        for (int d = 0; d < dim; ++d)
            point_arr[i * dim + d] = p_crd[d];
    }
}

// Deinitialization
void deinitialization() {
    free(queryPoints);
    free(refPoints);
}

void stepInit() {
    int query_per_block = STEP_BLOCK_DIM / 32;
    int max_cuda_query_size = (query_num + query_per_block - 1) / query_per_block * query_per_block;

    step_found_h   = (DTYPE *)malloc(max_cuda_query_size * dim * K * sizeof(DTYPE)) ; // query_num * dim * K * sizeof(DTYPE)
    // size of info array: dim FP_GPUs for centroid, 1 FP_GPU for diameter, 1 int for point array index 
    step_centroid_array_size = dim * CLUSTER_COUNT;
    step_centroid_h = (FP_GPU *) malloc(step_centroid_array_size * sizeof(FP_GPU));
    step_rad_array_size = CLUSTER_COUNT;
    step_rad_h = (FP_GPU *) malloc(step_rad_array_size * sizeof(FP_GPU));
    step_ptr_array_size = CLUSTER_COUNT;
    step_ptr_h = (int *) malloc(step_ptr_array_size * sizeof(int));
    if (dim < HIGH_DIM_THRES)
        step_points_h = (DTYPE *) malloc(dim * ref_num * 2 * sizeof(DTYPE));
    else
        step_points_h = (DTYPE *) malloc((long long) dim * step_ref_pad(ref_num) * sizeof(DTYPE));

    // kmeans clustering
    if (dim < HIGH_DIM_THRES) {
        // To store the points w.r.t. their labels
        std::vector<std::list<DTYPE>> data(CLUSTER_COUNT);

        FP_GPU *data_raw = new FP_GPU[ref_num * dim];
        for (int i = 0; i < ref_num; ++i) {
            for (int d = 0; d < dim; ++d) {         // [x1, y1, x1', y1', x2, y2, x2', y2', ...]
                data_raw[i * dim + d] = (FP_GPU)refPoints[i * dim + d];
            }
        }

        // the point data should be FP_GPU type
        int *labels_raw = new int[ref_num];      // not initializing this array
        gen_kclusters(data_raw, labels_raw, ref_num, CLUSTER_COUNT, dim, dst_func);

        // reorder the points by the label, find the corresponding list, write into SSTREE_DEG new lists
        for (int i = 0; i < ref_num; ++i) {
            int cur_label = labels_raw[i];
            for (int d = 0; d < dim; ++d) {
                data[cur_label].push_back((DTYPE)data_raw[i * dim + d]);
            }
        }
        delete[] labels_raw;
        printf("kmeans clustering done!\n");
        // all points are written into the list, deallocate the array

        // compute bounding spheres
    
        // pad the REFs in each cluster to a multiple of 16 with sentinel values
        step_points_array_size = 0;
        int data_ptr = 0;
        float bs_timer = 0.0, bs_avg_rad = 0.0;
        for (int c = 0; c < CLUSTER_COUNT; ++c) {
            step_ptr_h[c] = data_ptr;       // the beginning index of each cluster

            int count_in_cluster = data[c].size() / dim;
            FP_GPU *point_arr = nullptr; 
            if (count_in_cluster > 0)
                point_arr = new FP_GPU[count_in_cluster * dim];
            int idx = 0;
            for (FP_GPU val : data[c])
                point_arr[idx++] = val;


            // assign values to step_point_h
            int point_arr_size = (count_in_cluster + 15) / 16 * 16;
            for (int i = 0; i < point_arr_size; ++i) {
                for (int d = 0; d < dim; ++d) {
                    step_points_h[data_ptr * dim + STEP_REF_IDX(i, d, point_arr_size, dim)] = 
                        (i < count_in_cluster) ? point_arr[i * dim + d] : -SENTINEL_VAL;
                }
            }
            data_ptr += point_arr_size;
            step_points_array_size += point_arr_size * dim;
            
            // Gaertner's algorithm
            // create an instance of Miniball
            Miniball::Miniball mb(dim, point_arr, count_in_cluster, dst_func);

            bs_timer += mb.get_time() * 1000;       // second -> millisecond

            const FP_GPU* mb_center = mb.center(); 
            const FP_GPU mb_rad = mb.squared_radius();
            for (int d = 0; d < dim; ++d)
                step_centroid_h[STEP_REF_IDX(c, d, CLUSTER_COUNT, dim)] = mb_center[d];
            if (dst_func == L2_DST)
                step_rad_h[c] = sqrt(mb_rad);
            else if (dst_func == ANG_DST)
                step_rad_h[c] = mb_rad;

            bs_avg_rad += mb_rad;
            if (c % 50 == 0) printf("Gaertner's algorithm done for cluster %d!\n", c);
            free(point_arr);
        }
        printf("Gaertner's bounding sphere algorithm done!\n");
        printf("bounding sphere computation time = %.*fms\n", 4, bs_timer);
        printf("bounding sphere average radius = %.*f\n", 4, bs_avg_rad / CLUSTER_COUNT);
    }

    // random clustering and alternative radiuses with min_reduction
    if (dim >= HIGH_DIM_THRES) {  
        // we don't use step_ptr_h in this case
        printf("Skipped the calculation of bounding spheres!\n");
        int ref_cnt_padded = 0;
        if (ref_num > OUT_OF_CORE_THRES) {
            int ooc_iter_cnt = (ref_num+OOC_REF_NUM-1)/OOC_REF_NUM;
            int last_iter_ref_cnt = ref_num - (ooc_iter_cnt-1) * OOC_REF_NUM;
            if (last_iter_ref_cnt <= 0) {
                printf("Error! last_iter_ref_cnt < 0! ooc_iter_cnt = %d, last_iter_ref_cnt = %d\n", ooc_iter_cnt, last_iter_ref_cnt);
                return;
            }
            if (OOC_REF_NUM < last_iter_ref_cnt) {
                printf("Error! OOC_REF_NUM < last_iter_ref_cnt! OOC_REF_NUM = %d, last_iter_ref_cnt = %d\n", OOC_REF_NUM, last_iter_ref_cnt);
                return;
            }
            ref_cnt_padded = (ooc_iter_cnt-1) * OOC_REF_NUM + step_ref_pad(last_iter_ref_cnt);
        } else {
            ref_cnt_padded = step_ref_pad(ref_num);
        }
        for (int ref_idx = 0; ref_idx < ref_cnt_padded; ++ref_idx) {
            for (int d = 0; d < dim; ++d) {
                DTYPE val = (ref_idx < ref_num) ? refPoints[ref_idx * dim + d] : -SENTINEL_VAL;
                step_points_h[STEP_REF_IDX(ref_idx, d, ref_cnt_padded, dim)] = val;
                    
            }
        }
        step_points_array_size = ref_cnt_padded * dim;
    }

    if (dim < HIGH_DIM_THRES)   stepLowDim::stepInitialization(output_all_crds, dst_func, K, dim, query_num, step_points_array_size, output_file_name);
    else                        stepHighDim::stepInitialization_HighDim(output_all_crds, dst_func, K, dim, query_num, step_points_array_size, output_file_name);
}


void load_data() {
    if (USE_FILE_INPUT == false) {
        // RNG instances, uniform = 0, normal = 1
        if (DISTRIBUTION == E_DISTRIBUTION::uniform) {
            printf("uniform distribution\n");
            RNG_generator_p = new KISS_RNG_uniform();
        } else if (DISTRIBUTION == E_DISTRIBUTION::normal) {
            printf("normal distribution\n");
            RNG_generator_p = new RNG_normal();
        }
        // generate query points
        printf("Generating queries\n");
        generateRandomPoints(SENTINEL_VAL, query_num, queryPoints, 123);
        // generate ref points
        printf("Generating references\n");
        generateRandomPoints(SENTINEL_VAL, ref_num, refPoints, 321);
    } else {
        dim = read_file(queryPoints, query_file_name, query_num);
        int ref_dim = read_file(refPoints, ref_file_name, ref_num);
        if (dim != ref_dim) {
            printf("Inconsistent query dim and ref dim!\n");
            return;
        }
    }

    if (dst_func == ANG_DST) {
        // replace (0, 0) with (1, 1)
        for (int i = 0; i < query_num; ++i) {
            float total = 0;
            for (int d = 0; d < dim; ++d)
                total += queryPoints[i * dim + d];
            if (total < std::numeric_limits<FP_GPU>::epsilon())
                for (int d = 0; d < dim; ++d)
                    queryPoints[i * dim + d] = 1;
        }
        for (int i = 0; i < ref_num; ++i) {
            float total = 0;
            for (int d = 0; d < dim; ++d)
                total += refPoints[i * dim + d];
            if (total < std::numeric_limits<FP_GPU>::epsilon())
                for (int d = 0; d < dim; ++d)
                    refPoints[i * dim + d] = 1;
        }

        if (typeid(DTYPE) == typeid(float) || typeid(DTYPE) == typeid(double)) {
            // normalize queries and references
            for (int i = 0; i < query_num; ++i) {
                FP_GPU query_norm = 0;
                for (int d = 0; d < dim; ++d)   query_norm += queryPoints[i * dim + d] * queryPoints[i * dim + d];
                query_norm = sqrt(query_norm);
                for (int d = 0; d < dim; ++d)   queryPoints[i * dim + d] = queryPoints[i * dim + d] / query_norm;
            }
            for (int i = 0; i < ref_num; ++i) {
                FP_GPU ref_norm = 0;
                for (int d = 0; d < dim; ++d)   ref_norm += refPoints[i * dim + d] * refPoints[i * dim + d];
                ref_norm = sqrt(ref_norm);
                for (int d = 0; d < dim; ++d)   refPoints[i * dim + d] = refPoints[i * dim + d] / ref_norm;
            }
        }
    }
    
}

// Run the tests
void runTests() {
	std::fstream res_out;
	res_out.open(output_file_name, std::fstream::out | std::fstream::app);
	res_out << "Query = " << query_num << ", Ref = " << ref_num << ", dim = " << dim << ", K = " << K << std::endl;
    res_out.close();

    double dur;

    // STEP search
    stepInit();

    if (dim < HIGH_DIM_THRES) {
        printf("Entering STEP Low Dim\n");
        dur = stepLowDim::stepKNN(queryPoints, step_centroid_h, step_rad_h, step_ptr_h,
            step_points_h, step_found_h);
    } else {
        printf("Entering STEP High Dim\n");
        dur = stepHighDim::stepKNN_HighDim(queryPoints, step_centroid_h, step_rad_h,
            step_points_h, step_found_h);
    }
    if (dst_func == L2_DST) printf("dst_func: L2 distance, ");
    else if (dst_func == ANG_DST) printf("dst_func: angular distance, ");
    printf("SENTINEL_VAL: %d, dim: %d, K: %d\n", SENTINEL_VAL, dim, K);
    printf("query_points: %lld, ref_points: %lld\n", query_num, ref_num);
    printf("cluster count: %d\n", CLUSTER_COUNT);
    printf("STEP search completed.\n");
    printf("STEP search computation time: %.*fms\n", 4, dur);

    free(step_found_h);
    free(step_centroid_h);
    free(step_rad_h);
    free(step_ptr_h);
    free(step_points_h);
    if (dim < HIGH_DIM_THRES) stepLowDim::stepDeinitialization();
    else stepHighDim::stepDeinitialization_HighDim();
    printf("-----------------\n");


    if (!USE_FILE_INPUT) free(RNG_generator_p);
}

// argv[0] = executable, -k: neighbor count, -q: query file, -r: ref file, -o: output file, -d: distance function, -all_crd: output all coordinates
void parse_params(int argc, char* argv[]) {
    std::map<std::string, std::string> params;
    for (int i = 1; i < argc; ++i) {
        if (argv[i][0] == '-') {
            if (!strcmp(argv[i], "-q")) {
                params["query file"] = std::string(argv[++i]);
            } else if (!strcmp(argv[i], "-r")) {
                params["ref file"] = std::string(argv[++i]);
            } else if (!strcmp(argv[i], "-o")) {
                params["output file"] = std::string(argv[++i]);
            } else if (!strcmp(argv[i], "-d")) {
                params["distance function"] = std::string(argv[++i]);
            } else if (!strcmp(argv[i], "-k")) {
                params["neighbor count"] = std::string(argv[++i]);
            } else if (!strcmp(argv[i], "-all_crds")) {
                params["all crds"] = "1";
            } 
        } else {
            printf("Invalid input parameters!\n-k: neighbor count, -q: query file, -r: ref file, -o: output file, -d: distance function, -all_crd: output all coordinates\n");
            break;
        }
    }   

    if (params.find("query file") == params.end() || params.find("ref file") == params.end()) {
        USE_FILE_INPUT = false;
    } else {
        USE_FILE_INPUT = true;
    }

    // query file
    if (params.find("query file") != params.end()) {
        query_file_name = params["query file"];
        printf("Read query file from %s\n", query_file_name.c_str());
    }
    // ref file
    if (params.find("ref file") != params.end()) {
        ref_file_name = params["ref file"];
        printf("Read ref file from %s\n", ref_file_name.c_str());
    }
    // output file
    if (params.find("output file") != params.end()) {
        output_file_name = params["output file"];
        printf("Write results into %s\n", output_file_name.c_str());
    }
    // K
    if (params.find("neighbor count") != params.end()) {
        K = stod(params["neighbor count"]);
        if (K < 64) {
            printf("Sorry! The CUDA implementation only supports K >= 64, setting K to 64!\n");
            K = 64;
        } 
        printf("Value of K = %d\n", K);
    }
    // distance function
    if (params.find("distance function") != params.end()) {
        std::string tmp_dst_func = params["distance function"];
        if (tmp_dst_func == "L2") {
            dst_func = L2_DST;
            printf("Distance function is L2 distance!\n");
        } else if (tmp_dst_func == "ANG") {
            dst_func = ANG_DST;
            printf("Distance function is angular distance!\n");
        } else {
            printf("Warning, Unknown distance function! Use L2 distance by default!\n");
        }
    }
    // output all crds
    if (params.find("all crds") != params.end()) {
        output_all_crds = true;
        printf("Output all coordinates\n");
    }
}


int main(int argc,char **argv) {
    parse_params(argc, argv);
    load_data();
    runTests();

    deinitialization();
	return 0;
}
