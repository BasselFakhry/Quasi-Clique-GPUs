#ifndef HELPFUNC_H
#define HELPFUNC_H

#include <stdint.h>

/*
    Construction algorithm helper functions.
*/

__device__ uint32_t getPermutationMin(CSRGraph graph, uint8_t* vertices, uint32_t* permutationDegrees){
    __shared__ uint32_t min;

    if(threadIdx.x == 0)min = graph.vertexNum;
    __syncthreads();

    uint32_t local_min = graph.vertexNum;
    

    for(uint32_t v = threadIdx.x; v < graph.vertexNum; v+=blockDim.x){
        if(vertices[v] == 1){
            if(local_min > permutationDegrees[v]) local_min = permutationDegrees[v];
        }
    }
    if(local_min != graph.vertexNum) atomicMin(&min, local_min);
    __syncthreads();
    return min;

}
// executed by one thread
__device__ bool binarySearch(uint32_t * arr, int l, int r, uint32_t x) {
    while (l <= r) {
        int m = l + (r - l) / 2;
  
        if (arr[m] == x)
            return  true;
  
        if (arr[m] < x)
            l = m + 1;
  
        else
            r = m - 1;
    }
  
    return false;
}


// executed by one thread
__device__ uint32_t getDegreeInP(CSRGraph graph, uint8_t* vertices, uint32_t vertex){
    uint32_t degInP = 0;
    for(uint32_t i = graph.srcPtr[vertex]; i < graph.srcPtr[vertex + 1]; ++i){
        uint32_t neighbor = graph.dst[i];
        if(vertices[neighbor] == 1) ++degInP;
    }
    return degInP;
}

// executed by one thread
__device__ void getMin(CSRGraph graph, uint8_t* vertices, uint32_t* permutationDegrees, uint32_t candidate, uint32_t* min_idx, uint32_t* min_d){
    
    for(uint32_t vertex = 0; vertex < graph.vertexNum; ++vertex){
        if(vertices[vertex] == 1){
            uint32_t degInP = permutationDegrees[vertex] + (binarySearch(graph.dst, graph.srcPtr[vertex], graph.srcPtr[vertex + 1], candidate) ? 1:0);
            if(degInP < *min_d){
                *min_d = degInP;
                *min_idx = vertex;
            }else if(degInP == *min_d && vertex > *min_idx){
                *min_idx = vertex;
            }
        }
    }
}

__device__ void getCandidates(CSRGraph graph, uint8_t* vertices, uint32_t* permutationDegrees, uint32_t* numCandidates, uint32_t* density, uint32_t Csize){

    uint32_t localCandidates = 0;
    double gamma = graph.gamma;
    for(uint32_t vertex = threadIdx.x; vertex < graph.vertexNum; vertex += blockDim.x){
        
        
        if(vertices[vertex] == 1) continue;
        uint32_t degInP = getDegreeInP(graph, vertices, vertex);
        double lhs = (double)(2 * (degInP) + (*density)) / (double)((Csize + 1) * Csize );
        if(lhs < gamma) continue;
        uint32_t min_d = graph.vertexNum; 
        uint32_t min_idx = 0;
        getMin(graph, vertices, permutationDegrees, vertex, &min_idx, &min_d);
        if((degInP < min_d) || ((degInP == min_d) && (vertex > min_idx))){
            ++localCandidates;
            vertices[vertex] = 2;
        }
        
        
    }
    atomicAdd(numCandidates, localCandidates);
    __syncthreads();
}

// only one thread should execute this function
__device__ void addCandidate(CSRGraph graph, uint8_t* vertices, uint32_t* permutationDegrees, uint32_t* density, uint32_t* cliqueSize, uint32_t vertex){

    for(uint32_t v = graph.srcPtr[vertex]; v < graph.srcPtr[vertex + 1]; ++v){
        uint32_t neighbor = graph.dst[v];
        if(vertices[neighbor] == 1){
            (*density) += 2;
            ++permutationDegrees[vertex];
            ++permutationDegrees[neighbor];
        }
    }
    ++(*cliqueSize);
    vertices[vertex] = 1;
}


/*
    Peeling algorithm helper functions.
*/

__device__ void sortDegrees(int8_t* Xset, int32_t* vertexDegrees, int32_t* indices, uint32_t vertexNum){

    __syncthreads();
    while(true){
        int changed = 0;
        __syncthreads();
        for(uint32_t i = 2 * threadIdx.x; i < vertexNum - 1; i += 2*blockDim.x){
            int32_t i_th = indices[i];
            int32_t i1_th = indices[i + 1];
            if(vertexDegrees[i_th] > vertexDegrees[i1_th] || (vertexDegrees[i_th] == vertexDegrees[i1_th] && Xset[i_th] && !Xset[i1_th])) {
                indices[i] = i1_th;
                indices[i + 1] = i_th;
                changed = 1;
            }
        }
        __syncthreads();
        for(uint32_t i = 2 * threadIdx.x + 1; i < vertexNum - 1; i += 2*blockDim.x){
            int32_t i_th = indices[i];
            int32_t i1_th = indices[i + 1];
            if(vertexDegrees[i_th] > vertexDegrees[i1_th] || (vertexDegrees[i_th] == vertexDegrees[i1_th] && Xset[i_th] && !Xset[i1_th])) {
                indices[i] = i1_th;
                indices[i + 1] = i_th;
                changed = 1;
            }
        }
        __syncthreads();
        int any = __syncthreads_or(changed);
        if (!any) break;
    }
}



__device__ void Domination(uint32_t vertex, int8_t* D, uint32_t* sumDegreesD, uint32_t* numD, CSRGraph graph, int32_t* vertexDegrees, int8_t* Xset){
    
    // each thread checks neighbors of "vertex"
    for(uint32_t i = threadIdx.x + graph.srcPtr[vertex]; i < graph.srcPtr[vertex + 1]; i += blockDim.x){
        uint32_t neighbor = graph.dst[i];
        if(Xset[neighbor] == 0 && vertexDegrees[neighbor] > 1 && vertexDegrees[neighbor] >= vertexDegrees[vertex]){
            uint8_t dominated = 1;
            uint32_t counter = graph.srcPtr[neighbor];
            uint32_t end = graph.srcPtr[neighbor + 1];
            for(uint32_t j  = graph.srcPtr[vertex]; j < graph.srcPtr[vertex + 1]; ++j){
                uint32_t n = graph.dst[j];
                if(n == neighbor || vertexDegrees[n] < 0) continue;
                if(counter >= end){
                    dominated = 0;
                    break;
                }
                uint32_t neighbor_n = graph.dst[counter]; 
                if(neighbor_n < n){
                    ++counter;
                    while(counter < end){
                        neighbor_n = graph.dst[counter];
                        if(neighbor_n >= n) break;
                        ++counter;
                    }
                    if(neighbor_n > n || neighbor_n == end){
                        dominated = 0;
                        break;
                    }
                    ++counter;
                }else if(neighbor_n == n){
                    ++counter;
                }else{
                    dominated = 0;
                    break;
                }
                
                /*if(n == neighbor) continue;

                if(vertexDegrees[n] > 0){
                    if(!binarySearch(graph.dst, graph.srcPtr[neighbor], graph.srcPtr[neighbor + 1], n)){
                        dominated = 0;
                        break;
                    }
                }*/
            }
            if(dominated){
                D[neighbor] = 1;
                atomicAdd(sumDegreesD, vertexDegrees[neighbor]);
                atomicAdd(numD, 1);
            }
        }
    }
    __syncthreads();

    // each thread checks one of the secondary neighbors
    for(uint32_t i = graph.srcPtr[vertex]; i < graph.srcPtr[vertex + 1]; ++i){
        uint32_t neighbor = graph.dst[i];
        if(vertexDegrees[neighbor] > 1){
            for(uint32_t j = threadIdx.x + graph.srcPtr[neighbor]; j < graph.srcPtr[neighbor + 1]; j += blockDim.x){
                uint32_t neighbor2 = graph.dst[j];
                if(D[neighbor2] || Xset[neighbor2] || vertexDegrees[neighbor2] < 1 || vertexDegrees[neighbor2] < vertexDegrees[vertex]) continue;
                uint8_t dominated = 1;
                uint32_t counter = graph.srcPtr[neighbor2];
                uint32_t end = graph.srcPtr[neighbor2 + 1];
                for(uint32_t k = graph.srcPtr[vertex]; k < graph.srcPtr[vertex + 1]; ++k){
                    uint32_t n = graph.dst[k];
                    if(n == neighbor2 || n == neighbor || vertexDegrees[n] < 0) continue;
                    if(counter >= end){
                        dominated = 0;
                        break;
                    }
                    uint32_t neighbor_n = graph.dst[counter]; 
                    if(neighbor_n < n){
                        ++counter;
                        while(counter < end){
                            neighbor_n = graph.dst[counter];
                            if(neighbor_n >= n) break;
                            ++counter;
                        }
                        if(neighbor_n > n || neighbor_n == end){
                            dominated = 0;
                            break;
                        }
                        ++counter;
                    }else if(neighbor_n == n){
                        ++counter;
                    }else{
                        dominated = 0;
                        break;
                    }
                    /*if(vertexDegrees[n] > 0){
                        if(!binarySearch(graph.dst, graph.srcPtr[neighbor2], graph.srcPtr[neighbor2 + 1], n)){
                            dominated = 0;
                            break;
                        }
                    }*/
                }
                if(dominated){
                    if(D[neighbor2]== 0){
                        D[neighbor2] = 1;
                        atomicAdd(sumDegreesD, vertexDegrees[neighbor2]);
                        atomicAdd(numD, 1);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// executed by one thread
__device__ uint8_t degreeZeero_reduction(CSRGraph graph, int32_t* vertexDegrees, int8_t* Xset, int32_t* sortedVertices, uint32_t* graphSize, uint32_t* numBranches){
    uint32_t smallest_idx = graph.vertexNum - *graphSize;
    uint32_t v = sortedVertices[smallest_idx];
    if(vertexDegrees[v] == 0){        
        if(Xset[v]){
            return 2;
        }else{
            Xset[v] = 1;
            vertexDegrees[v] = -1;
            --(*graphSize);   
            --(*numBranches);         
            return 1;
        }                   
    }
    return 0;
}

__device__ void highDegree_reduction(CSRGraph graph, uint32_t* numX, int32_t* sumDegreesX, uint32_t* numBranches, int32_t* vertexDegrees, int32_t* sortedVertices, int8_t* Xset, uint32_t graphSize, uint32_t K, uint32_t UB){

    int32_t start = graph.vertexNum - 1;
    int32_t l_idx = graph.vertexNum - graphSize;

    uint8_t is_high_degree;
    if(threadIdx.x > start) return;

    for(int32_t r_idx = start - threadIdx.x; r_idx > l_idx; r_idx -= blockDim.x){
        // Bounds check for r_idx before accessing sortedVertices
        if(r_idx < 0 || r_idx >= graph.vertexNum) break;

        is_high_degree = 1;
        uint32_t vertex = sortedVertices[r_idx];

        // Bounds check for vertex before accessing vertexDegrees and Xset
        if(vertex >= graph.vertexNum) break;

        int32_t degree = vertexDegrees[vertex];

        if(degree < 3){
            break;
        }

        if(Xset[vertex]){
            if(r_idx < blockDim.x){
                break;
            }
            continue;
        }

        for(int32_t i = K; i <= UB; ++i){

            if(degree < (int32_t)graphSize - (int32_t)i){
                is_high_degree = 0;
                break;
            }

            // Only process if i <= graphSize to avoid negative indices
            if(i > graphSize){
                is_high_degree = 0;
                break;
            }

            int32_t threshold = degree - (graphSize - i);
            int32_t boundary_idx = l_idx + (int32_t)graphSize - (int32_t)i - 1;

            // Bounds check before accessing array
            if(boundary_idx < 0 || boundary_idx >= graph.vertexNum){
                is_high_degree = 0;
                break;
            }

            uint32_t boundary = sortedVertices[boundary_idx];

            // Bounds check for boundary vertex
            if(boundary >= graph.vertexNum){
                is_high_degree = 0;
                break;
            }

            if(vertexDegrees[boundary] >= threshold){
                is_high_degree = 0;
                break;
            }
        }

        if(!is_high_degree){
            break;
        }

        Xset[vertex] = 1;
        atomicAdd(numX, 1);
        atomicSub(numBranches, 1);
        atomicAdd(sumDegreesX, vertexDegrees[vertex]);
        if(r_idx < blockDim.x){
            break;
        }
    }

}
#endif