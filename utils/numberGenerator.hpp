/*
File Name: numberGenerator.hpp
*/

#include <climits>
#include <random>   // for normal distribution

#include <vector>
#include <string>   
#include <fstream>  // read from files
#include <sstream>

#include "../parameters.h"

#ifndef numberGenerator_hpp
#define numberGenerator_hpp

class RNG_virtual {
public:
    virtual void rand_init(unsigned long seed) = 0;
    virtual double random_one(bool bound = true) {
        return 0.0;
    }
    virtual void random_one_dim(double *output, bool bound = true) {
        return;
    }
};

// Uniform random number generator using KISS algorithm
// https://gist.github.com/3ki5tj/7b1d51e96d1f9bfb89bc

class KISS_RNG_uniform: public RNG_virtual {
private:
    unsigned long z, w, jsr, jcong; // Seeds
    unsigned long znew() 
        { return (z = 36969 * (z & 0xfffful) + (z >> 16)); }
    unsigned long wnew() 
        { return (w = 18000 * (w & 0xfffful) + (w >> 16)); }
    unsigned long MWC()  
        { return ((znew() << 16) + wnew()); }
    unsigned long SHR3()
        { jsr ^= (jsr << 17); jsr ^= (jsr >> 13); return (jsr ^= (jsr << 5)); }
    unsigned long CONG() 
        { return (jcong = 69069 * jcong + 1234567); }
public:
    void rand_init(unsigned long seed) 
        { z = seed; w = seed; jsr = seed; jcong = seed; }
    unsigned long rand_int_uni()         // [0,2^32-1]
        { return ((MWC() ^ CONG()) + SHR3()); }
    double random_one(bool bound = true)                 // [0,1)
        { return ((double) rand_int_uni() / (double(ULONG_MAX)+1)); }
};

class RNG_normal: public RNG_virtual {
private:
    std::default_random_engine generator;
public:
    void rand_init(unsigned long seed) {
        generator.seed(seed);
    }
    // the mean is 0.5
    // if bound is true, the function will discard values < 0 or >= 1, and regenerate a value
    // notice that (mean = 0.5, sd = 0.2) * W is equivalent to (mean = 0.5 * W, sd = 0.2 * W)
    double random_one(bool bound = true) {
        std::normal_distribution<double> distribution(0.5, 0.2);
        if (!bound)
            return distribution(generator);
        else {
            double number;
            do {
                number = distribution(generator);
            } while (number - __DBL_EPSILON__ < 0.0 || number + __DBL_EPSILON__ >= 1.0);
            return number;
        }
    }
};


// read points (vectors) from a txt file and count the number of points
// use stof to read both short and float numbers
// return the value of dim
template <typename T>
int read_file(T*& points, std::string file_name, long long &point_cnt) {
    int dim = -1;   // get the dim from the first line
    point_cnt = 0;
    std::ifstream ifs;
    std::vector<std::vector<DTYPE>> lines;
    std::string line_str;
    ifs.open(file_name, std::fstream::in);
    if (!ifs.is_open()) {
        printf("Failed to open the file!\n");
        return dim;
    }

    dim = 0;
    while(getline(ifs, line_str)) {
        std::vector<DTYPE> line_vec;
        std::stringstream ss(line_str);
        std::string element;
        while (ss >> element) {
            // std::cout << element << std::endl;
            line_vec.push_back(stof(element));
            if (point_cnt == 0) {
                dim += 1;
            }
                
        }

        lines.push_back(line_vec);
        point_cnt += 1;
    }

    printf("Dim of %s is %d!\n", file_name.c_str(), dim);
    points = (DTYPE *) malloc(point_cnt * dim * sizeof(DTYPE));
    
    for (int line_idx = 0; line_idx < point_cnt; ++line_idx) {
        for (int d = 0; d < dim; ++d) {
            points[line_idx * dim + d] = lines[line_idx][d];
        }
    }
    ifs.close();
    printf("Parsed a file successfully.\n");
    return dim;
}

#endif /* numberGenerator_hpp */