#ifndef UPPER_H
#define UPPER_H
#include "HelperFunctions_d.cuh"
#define MIN(a, b) (((a) < (b)) ? (a) : (b))
#define MAX(a, b) (((a) > (b)) ? (a) : (b))

/*
    Construction algorithm bounds and pruning functions.
*/


__device__ int buildMaxAdjacentSequenceDevice(CSRGraph graph, uint8_t* vertices, uint32_t* permutationDegrees, uint32_t* perm_prime, uint32_t* bucket, uint32_t k, uint32_t i){
    __shared__ int count;
    __shared__ int best_idx;

    for(uint32_t v = threadIdx.x; v < graph.vertexNum; v+=blockDim.x){
        
        if(vertices[v] != 1){
            uint32_t bucket_idx = getDegreeInP(graph, vertices, v);
            atomicAdd(&bucket[bucket_idx], 1); 
        }
        count = 0;
    }
    __syncthreads();
    uint32_t d = getPermutationMin(graph, vertices, permutationDegrees);

    
    for(uint32_t j = 1; j <= k - i; ++j){
        if(threadIdx.x == 0){
            best_idx = -1;
        }
        __syncthreads();
        uint32_t start = MIN(d + j, i);
        for(int idx = start - threadIdx.x; idx >=0; idx -= blockDim.x){
            if(bucket[idx] > 0){
                atomicMax(&best_idx, idx);
                break;
            }
        }
        __syncthreads();
        if(best_idx == -1){
            return -1;
        }
        if(threadIdx.x == 0){
            --bucket[best_idx];
            count += best_idx;
            perm_prime[j-1] = best_idx;
        }
        __syncthreads();
    }
    return count;
}


__device__ void buildMaxDegreeSequence(CSRGraph graph, uint8_t* vertices, uint32_t* permutationDegrees, uint32_t* perm_prime_prime, uint32_t k, uint32_t i){
    uint32_t d = getPermutationMin(graph, vertices, permutationDegrees);
    __syncthreads();
    __shared__ uint32_t best_vertex;
    for(uint32_t j = 1; j <= k-i; ++j){
        if(threadIdx.x == 0) best_vertex = graph.vertexNum;
        __syncthreads();        
        for(uint32_t idx = threadIdx.x; idx < graph.vertexNum; idx += blockDim.x){
            uint32_t v = graph.DecreaseDegree[idx];
            if(vertices[v] != 1 && vertices[v] != 3 && getDegreeInP(graph, vertices, v) <= d + j){
                atomicMin(&best_vertex, idx);
                break;
            }
        }
        __syncthreads();
        if(threadIdx.x == 0){
            uint32_t v = graph.DecreaseDegree[best_vertex];
            vertices[v] = 3;
            perm_prime_prime[j-1] = graph.degree[v];
        }
        __syncthreads();
        
    }
    for(uint32_t vertex = threadIdx.x; vertex < graph.vertexNum; vertex += blockDim.x){
        if(vertices[vertex] == 3)vertices[vertex] = 0;
    }
    __syncthreads();

}

__device__ uint8_t upperBoundPrune(CSRGraph graph, uint32_t* perm_prime, uint32_t* perm_prime_prime, uint8_t* vertices, uint32_t* permutationDegrees, uint32_t k, uint32_t i, uint32_t curDensity, Counters& blockCounters){
    for(uint32_t vertex = threadIdx.x; vertex <= MAX(k - i, i); vertex += blockDim.x){
        perm_prime[vertex] = 0;
        perm_prime_prime[vertex] = 0;
    }
    __syncthreads();
    int first_level = buildMaxAdjacentSequenceDevice(graph, vertices, permutationDegrees, perm_prime, perm_prime_prime, k, i);
    if(first_level == -1) return true;
    buildMaxDegreeSequence(graph, vertices, permutationDegrees, perm_prime_prime, k, i);
    __shared__ uint8_t prune;
    if(threadIdx.x == 0){
        prune = false;
    }
    __syncthreads();
    int E_i = curDensity / 2;
    double E_1 = 0;
    double E_2 = 0;
    int first = 0;
    for(uint32_t j = threadIdx.x; j < k - i; j += blockDim.x){
        if(prune) break;
        double E_total = E_i;
        for(uint32_t e = first; e <= j; ++e){
            E_1 += perm_prime[e];
            E_2 += perm_prime_prime[e];
        }
        first = j + 1;
        double j_C_2 = (j+1) * j / 2;
        E_total += E_1 + MIN(double(E_2 - E_1) / 2, j_C_2);
        double density = graph.gamma * (double((i) + j + 1) * ((i) + j) / 2);
        if(E_total < density){
            prune = true;
            break;
        }
    }
    __syncthreads();
    return prune;


}

/*
    Peeling algorithm bounds and pruning functions.
*/


//one thread executes
__device__ uint32_t Ribeiro_UB(double gamma, uint32_t vertexNum, int32_t* vertexDegrees, int32_t* sortedVertices, int8_t* Xset, uint32_t graphSize, uint32_t numX, uint32_t sumDegreesX) {
    uint32_t UB = numX;
    uint32_t sum_deg = sumDegreesX;
    
    bool start = false;
    double density;
    if(UB > 1){
        density = (double)sum_deg / (UB * (UB - 1));
        if(density >= gamma){
            start = true;
        }
    }
    for(uint32_t j = 0; j < graphSize; ++j){
        uint32_t i = vertexNum - 1 - j;
        uint32_t v = sortedVertices[i];
        if(Xset[v] || vertexDegrees[v] < 0) continue;
        sum_deg += (double)vertexDegrees[v];
        ++UB;
        if(UB < 2) continue;
        density = (double)sum_deg / (UB * (UB - 1));
        if(density >= gamma && !start){
            start = true;
        }
        if(start && density < gamma){
            return UB - 1;
        }            
    }
    if(!start) return 0;
    return UB;
}

//one thread executes
__device__ void PeelingUB(uint32_t vertexNum, int32_t* UB_degrees, int32_t* vertexDegrees, int32_t* sortedVertices, int8_t* Xset, uint32_t graphSize, int32_t numX, int32_t sumDegrees, double gamma, int32_t relax, uint8_t* prune){

    
    
    int32_t* valid_degrees = UB_degrees;
    //vertexNum - graphSize;
    int32_t* excluded_degrees = &UB_degrees[graphSize - numX +1];
    int32_t i_v = 0;
    int32_t i_ex = 0;
    int32_t initial_size = graphSize;
    for(int32_t i =  vertexNum - graphSize; i < vertexNum; ++i){
        int32_t v = sortedVertices[i];
        if(Xset[v]){
            excluded_degrees[i_ex++] = vertexDegrees[v];
        }else{
            valid_degrees[i_v++] = vertexDegrees[v];
        }
    } 
    *prune = true;
    for(uint32_t i = 0; i < relax; ++i){
        if(i == initial_size - numX) break;
        int32_t d = valid_degrees[i];
        sumDegrees -= d * 2;
        --graphSize;
        for(uint32_t j = i+1; j < initial_size - numX  && d > 0; ++j){
            if(valid_degrees[j] > 0){
                --valid_degrees[j];
                --d;
            }
        }
        for(uint32_t j = 0; j < numX && d > 0; ++j){
            if(excluded_degrees[j] > 0){
                --excluded_degrees[j];
                --d;
            }
        }
        double density = (double)sumDegrees / (graphSize * (graphSize - 1));
        if(density >= gamma){
            *prune = false;
            return;
        }
    }
    
    
    
}

#endif