#include "Stacks.cuh"
#include "Bounds_d.cuh"

__global__ void LocalStacks_global_kernel(Stacks stacks, CSRGraph graph, uint32_t* maximum, uint8_t* global_vertices, uint32_t* global_d, uint32_t* upperBound, unsigned long long* NODES_PER_SM){
    

    #if USE_COUNTERS
        __shared__ uint32_t sm_id;
        if (threadIdx.x==0){
            sm_id=get_smid();
        }
    #endif
    
    
    
    uint32_t UB = *upperBound;
    int stackTop = -1;
    volatile uint8_t * stackVertices = &stacks.stacks[blockIdx.x * UB * graph.vertexNum];
    volatile uint32_t * stackDegrees = &stacks.stacksPermutationDegrees[blockIdx.x * UB * graph.vertexNum];
    volatile uint32_t * stackCliqueSize = &stacks.stacksCliqueSize[blockIdx.x * UB];
    volatile uint32_t * stackDensity = &stacks.stacksDensity[blockIdx.x * UB];
    volatile uint32_t * stackNumCandidates = &stacks.stacksNumCandidates[blockIdx.x * UB];
    volatile uint32_t * stackCandidatesPtr = &stacks.stacksCandidatesPtr[blockIdx.x * UB];


    uint8_t* g_vertices = &global_vertices[blockIdx.x * graph.vertexNum];
    uint32_t* g_degrees = &global_d[blockIdx.x * (graph.vertexNum + 2 * UB)];
    uint32_t* perm_prime  = &global_d[blockIdx.x * (graph.vertexNum + 2 * UB) + graph.vertexNum];
    uint32_t* perm_prime_prime = &global_d[blockIdx.x * (graph.vertexNum + 2 * UB) + graph.vertexNum + UB];

    
    
    

    __shared__ uint32_t numBranches;
    __shared__ uint32_t path;
    __shared__ uint32_t numBlocks;
    __shared__ uint32_t idx;
    __shared__ uint32_t curSize;
    __shared__ uint32_t curDensity;
    uint8_t levelFound = false;
        
   
    if(threadIdx.x == 0){
        numBranches = graph.vertexNum;
        path = 0;
        idx = blockIdx.x;
        numBlocks = gridDim.x;
        curSize = 0;
        curDensity = 0;
        
    }
    __syncthreads();

    while(!levelFound){
        #if USE_COUNTERS
            if (threadIdx.x==0){
                atomicAdd(&NODES_PER_SM[sm_id],1);
            }
        #endif
        if(numBlocks > numBranches){
            if(numBlocks == gridDim.x){
                __syncthreads();
                if(threadIdx.x == 0){
                    uint32_t bucketSize = (numBlocks + numBranches - 1) / numBranches;
                    path = idx % numBranches;
                    idx = idx / numBranches;
                    numBlocks = bucketSize - (path < (numBlocks % numBranches) ? 1 : 0);
                    g_vertices[path] = 1;
                    curSize = 1;  
                    curDensity = 0;
                    numBranches = 0; 
                }
                __syncthreads();
                getCandidates(graph, g_vertices, g_degrees, &numBranches, &curDensity, curSize); 
                
            }else{
                if(numBranches == 0){
                    atomicMax(maximum, curSize);
                    break;
                }
                if(threadIdx.x == 0){
                    uint32_t bucketSize = (numBlocks + numBranches - 1) / numBranches;
                    path = idx % numBranches;
                    idx = idx / numBranches;
                    numBlocks = bucketSize - (path < (numBlocks % numBranches) ? 1 : 0);
                    uint32_t counter = 0;
                    atomicMax(maximum, curSize);
                    for(uint32_t i = 0; i < graph.vertexNum; ++i){
                        if(g_vertices[i] == 2){
                            if(path == counter){                                
                                addCandidate(graph, g_vertices, g_degrees, &curDensity, &curSize, i);
                            }else{
                                g_vertices[i] = 0;
                            }
                            ++counter;
                        }
                        
                    }
                    numBranches = 0;                    
                }
                __syncthreads();
                
                getCandidates(graph, g_vertices, g_degrees, &numBranches, &curDensity, curSize);                
            }

        }else{
            
            if(numBlocks == gridDim.x){
                for(uint32_t i = threadIdx.x; i < graph.vertexNum; i += blockDim.x){
                    g_vertices[i] = 2;
                    g_degrees[i] = 0;
                }
                if(threadIdx.x == 0){
                    curSize = 0;
                    curDensity = 0;
                }
                __syncthreads();
            }
            
            uint32_t branches = numBranches / numBlocks;
            uint32_t extraBrancheBlocks = numBranches % numBlocks;
            uint32_t start = (idx < extraBrancheBlocks) ? idx * (branches + 1) : (extraBrancheBlocks * (branches + 1) + (idx - extraBrancheBlocks) * branches);
            uint32_t size = (idx < extraBrancheBlocks) ? (branches + 1) : branches;
            

            __shared__ uint32_t first_candidate;
            if(threadIdx.x == 0){
                uint32_t counter = 0;
                atomicMax(maximum, curSize);
                for(uint32_t i = 0; i < graph.vertexNum; ++i){
                    if(g_vertices[i] == 2){
                        if(counter < start || counter >= start + size){
                            g_vertices[i] = 0;
                        }else if(counter == start){
                            first_candidate = i;
                        }
                        ++counter;
                    }
                }
                
                
            }
            
            __syncthreads();
            pushStack(graph.vertexNum, g_vertices, g_degrees, curSize, curDensity, size, first_candidate, stackVertices, stackDegrees, stackCliqueSize, stackDensity, stackNumCandidates, stackCandidatesPtr, &stackTop);
            
            levelFound = true;
            
            
            
        }

    }
    if(levelFound){
        
        __shared__ uint32_t candidate;
        
        
        uint8_t popNextItr = false;
        popStack(graph.vertexNum, &candidate, g_vertices, g_degrees, &curSize, &curDensity, stackVertices, stackDegrees, stackCliqueSize, stackDensity, stackNumCandidates, stackCandidatesPtr, &stackTop);
       
        __syncthreads();
        if(threadIdx.x == 0){
            atomicMax(maximum, curSize + 1);
        }
        __syncthreads();
        do{

            if(popNextItr){
                popStack(graph.vertexNum, &candidate, g_vertices, g_degrees, &curSize, &curDensity, stackVertices, stackDegrees, stackCliqueSize, stackDensity, stackNumCandidates, stackCandidatesPtr, &stackTop);
                
                popNextItr = false;
                __syncthreads();

                #if USE_COUNTERS
                    if (threadIdx.x==0){
                        atomicAdd(&NODES_PER_SM[sm_id],1);
                    }
                #endif                
            }

            __shared__ uint32_t CandidateListSize;
            if(threadIdx.x == 0){
                addCandidate(graph, g_vertices, g_degrees, &curDensity, &curSize, candidate);
                CandidateListSize = 0;
            }
            __syncthreads();
            
            __shared__ uint32_t k;
            if(threadIdx.x ==0) k = atomicOr(maximum, 0) + 1;
            __syncthreads();
            if(curSize < k){
                uint8_t bound =0;// upperBoundPrune(graph , perm_prime, perm_prime_prime, g_vertices, g_degrees, k, curSize, curDensity);
                if(bound){
                    popNextItr = true;
                    continue;
                }
            }
            
            
            getCandidates(graph, g_vertices, g_degrees, &CandidateListSize, &curDensity, curSize);

            if(CandidateListSize == 0){
                popNextItr = true;
            }else if (CandidateListSize == 1){
                
                __syncthreads();
                for(uint32_t v = threadIdx.x; v < graph.vertexNum && CandidateListSize == 1; v+=blockDim.x){
                    if(g_vertices[v] == 2){
                        --CandidateListSize;
                        candidate = v;
                        g_vertices[v] = 0;
                        atomicMax(maximum, curSize + 1);
                    }
                }
                __syncthreads();

                #if USE_COUNTERS
                    if (threadIdx.x==0){
                        atomicAdd(&NODES_PER_SM[sm_id],1);
                    }
                #endif 
            }else{
                __syncthreads();
                __shared__ uint32_t firstPTR;
                if(threadIdx.x == 0){
                    atomicMax(maximum, curSize + 1);
                    uint8_t first_ptr = false;
                    for(uint32_t v = 0; v < graph.vertexNum; ++v){
                        if(g_vertices[v] == 2){
                            if(first_ptr){
                                firstPTR = v;
                                break;
                            }
                            candidate = v;
                            g_vertices[v] = 0;
                            --CandidateListSize;
                            first_ptr = true;                            
                        }
                    }
                    
                }
                __syncthreads();
                
                
                pushStack(graph.vertexNum, g_vertices, g_degrees, curSize, curDensity, CandidateListSize, firstPTR, stackVertices, stackDegrees, stackCliqueSize, stackDensity, stackNumCandidates, stackCandidatesPtr, &stackTop);
                
                for(uint32_t v = threadIdx.x; v < graph.vertexNum; v += blockDim.x){
                    if(g_vertices[v] == 2) g_vertices[v] = 0; 
                }
                __syncthreads();
                #if USE_COUNTERS
                    if (threadIdx.x==0){
                        atomicAdd(&NODES_PER_SM[sm_id],1);
                    }
                #endif            
            }
            
        }while(stackTop != -1);
        
    }

    

}