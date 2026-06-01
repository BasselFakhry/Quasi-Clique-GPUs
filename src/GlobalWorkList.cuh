
#include "BWDWorkList.cuh"
#include "Stacks.cuh"
#include "Bounds_d.cuh"

__global__  void GlobalWorkList_global_kernel(Stacks stacks, uint32_t* maximum, WorkList workList, CSRGraph  graph, uint8_t* global_vertices, uint32_t* global, uint32_t* upperBound, Counters* counters, unsigned long long* NODES_PER_SM){

    Counters blockCounters;
    initializeCounters(&blockCounters);

    #if USE_COUNTERS
        __shared__ long long startingTime;
        __shared__ bool timeOut;
        if (threadIdx.x==0) {
            startingTime = clock64();
            timeOut = false;
        }
        __shared__ uint32_t sm_id;
        if (threadIdx.x==0){
            sm_id=get_smid();
        }
    #endif

    uint32_t UB = *upperBound;
    int stackTop = -1;
    volatile uint8_t * stackVertices = &stacks.stacks[(long long)blockIdx.x * (long long)UB * graph.vertexNum];
    volatile uint32_t * stackDegrees = &stacks.stacksPermutationDegrees[(long long)blockIdx.x * (long long)UB * graph.vertexNum];
    volatile uint32_t * stackCliqueSize = &stacks.stacksCliqueSize[(long long)blockIdx.x * UB];
    volatile uint32_t * stackDensity = &stacks.stacksDensity[(long long)blockIdx.x * UB];
    volatile uint32_t * stackNumCandidates = &stacks.stacksNumCandidates[(long long)blockIdx.x * UB];
    volatile uint32_t * stackCandidatesPtr = &stacks.stacksCandidatesPtr[(long long)blockIdx.x * UB];              
       
    uint8_t* g_vertices = &global_vertices[(long long)blockIdx.x * (long long)graph.vertexNum];
    uint32_t* g_degrees = &global[(long long)blockIdx.x * (long long)(graph.vertexNum + 2 * UB)];
    uint32_t* perm_prime  = &global[(long long)blockIdx.x * (long long)(graph.vertexNum + 2 * UB) + graph.vertexNum];
    uint32_t* perm_prime_prime = &global[(long long)blockIdx.x * (long long)(graph.vertexNum + 2 * UB) + graph.vertexNum + UB];
    
    
    __syncthreads();
    __shared__ uint32_t candidate;
    __shared__ uint32_t curSize;
    __shared__ uint32_t curDensity;
    __shared__ uint32_t numCandidates;
    
    bool dequeueOrPopNextItr = true;
    if(gridDim.x > graph.vertexNum){
        if(blockIdx.x < graph.vertexNum){
            dequeueOrPopNextItr = false;
            if(threadIdx.x == 0){
                curSize = 0;
                curDensity = 0;
                candidate = blockIdx.x;
            }
        }
    }else{
        __shared__ uint32_t first_c;
        if(threadIdx.x == 0){
            first_c = blockIdx.x;
            curSize = 0;
            curDensity = 0;
            numCandidates = 0;
            for(uint32_t v = blockIdx.x; v < graph.vertexNum; v += gridDim.x){
                g_vertices[v] = 2;
                ++numCandidates;
            }            
        }
        __syncthreads();
        startTime(PUSH_TO_STACK,&blockCounters);
        pushStack(graph.vertexNum, g_vertices, g_degrees, curSize, curDensity, numCandidates, first_c, stackVertices, stackDegrees, stackCliqueSize, stackDensity, stackNumCandidates, stackCandidatesPtr, &stackTop);
        endTime(PUSH_TO_STACK,&blockCounters);
    }

    
    while(true){

        if(dequeueOrPopNextItr) {
            if(stackTop != -1) { // Local stack is not empty, pop from the local stack
                startTime(POP_FROM_STACK, &blockCounters);
                popStack(graph.vertexNum, &candidate, g_vertices, g_degrees, &curSize, &curDensity, stackVertices, stackDegrees, stackCliqueSize, stackDensity, stackNumCandidates, stackCandidatesPtr, &stackTop);               
                endTime(POP_FROM_STACK, &blockCounters);

                #if USE_COUNTERS
                    if (threadIdx.x==0){
                        atomicAdd(&NODES_PER_SM[sm_id],1);
                    }
                #endif

                __syncthreads();
            } else { // Local stack is empty, read from the global workList   
                startTime(TERMINATE,&blockCounters);
                startTime(DEQUEUE,&blockCounters);             
                if(!dequeue(g_vertices, g_degrees, &curSize, &curDensity, &numCandidates, &candidate, workList, graph.vertexNum)) {   
                    endTime(TERMINATE,&blockCounters);
                    break;
                }
                __syncthreads();
                endTime(DEQUEUE,&blockCounters);

                #if USE_COUNTERS
                    if (threadIdx.x==0){
                        atomicAdd(&NODES_PER_SM[sm_id],1);
                    }
                #endif

                if (numCandidates == 1){ 
                    if(threadIdx.x == 0) g_vertices[candidate] = 0;
                }else{
                    __syncthreads();

                    startTime(PREPARE_RIGHT_CHILD,&blockCounters);
                    __shared__ uint32_t firstPTR;
                    if(threadIdx.x == 0){
                        for(uint32_t v = candidate + 1 ; v < graph.vertexNum; ++v){
                            if(g_vertices[v] == 2){
                                firstPTR = v;
                                --numCandidates;
                                break;
                            }
                        }
                    }                    
                    __syncthreads();
                    endTime(PREPARE_RIGHT_CHILD,&blockCounters);
                
                    startTime(PUSH_TO_STACK,&blockCounters);
                    pushStack(graph.vertexNum, g_vertices, g_degrees, curSize, curDensity, numCandidates, firstPTR, stackVertices, stackDegrees, stackCliqueSize, stackDensity, stackNumCandidates, stackCandidatesPtr, &stackTop);
                    endTime(PUSH_TO_STACK,&blockCounters);

                    startTime(PREPARE_LEFT_CHILD, &blockCounters);
                    for(uint32_t v = threadIdx.x; v < graph.vertexNum; v += blockDim.x){
                        if(g_vertices[v] == 2) g_vertices[v] = 0; 
                    }
                    __syncthreads();
                    endTime(PREPARE_LEFT_CHILD,&blockCounters);
                }                
            }
            dequeueOrPopNextItr = false;
        }

        __shared__ uint32_t k;
        if(threadIdx.x == 0){
            startTime(EXTEND_CLIQUE,&blockCounters);
            addCandidate(graph, g_vertices, g_degrees, &curDensity, &curSize, candidate);
            endTime(EXTEND_CLIQUE,&blockCounters);

            k = atomicOr(maximum, 0) + 1;
            numCandidates = 0;
            #if USE_COUNTERS
            if (clock64() - startingTime > 5076000000000LL) {
                timeOut = true;
            }
            #endif
        }
        __syncthreads();
        #if USE_COUNTERS
        if (timeOut) {
            stackTop = -1;
            dequeueOrPopNextItr = true;
            continue;
        }
        #endif

        if(curSize < k && curSize > 1){

            startTime(BOUND,&blockCounters);
            uint8_t bound = upperBoundPrune(graph , perm_prime, perm_prime_prime, g_vertices, g_degrees, k, curSize, curDensity, blockCounters);
            endTime(BOUND,&blockCounters);

            if(bound){
                dequeueOrPopNextItr = true;
                continue;
            }
        }

        startTime(GET_CANDIDATES,&blockCounters);
        getCandidates(graph, g_vertices, g_degrees, &numCandidates, &curDensity, curSize);
        endTime(GET_CANDIDATES,&blockCounters);
        
        if(numCandidates == 0){
            dequeueOrPopNextItr = true;
        }else if(numCandidates == 1){
            __syncthreads();
            startTime(PREPARE_LEFT_CHILD, &blockCounters);
            for(uint32_t v = threadIdx.x; v < graph.vertexNum && numCandidates == 1; v+=blockDim.x){
                if(g_vertices[v] == 2){
                    --numCandidates;
                    candidate = v;
                    g_vertices[v] = 0;
                    atomicMax(maximum, curSize + 1);
                }
            }
            __syncthreads();
            endTime(PREPARE_LEFT_CHILD, &blockCounters);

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
                startTime(PREPARE_RIGHT_CHILD, &blockCounters);
                for(uint32_t v = 0; v < graph.vertexNum; ++v){
                    if(g_vertices[v] == 2){
                        if(first_ptr){
                            firstPTR = v;
                            break;
                        }
                        candidate = v;
                        g_vertices[v] = 0;
                        --numCandidates;
                        first_ptr = true;                            
                    }
                }
                endTime(PREPARE_RIGHT_CHILD, &blockCounters);                
            }
            __syncthreads();

            bool enqueueSuccess;
            if(checkThreshold(workList)){
                startTime(ENQUEUE, &blockCounters);
                enqueueSuccess = enqueue(g_vertices, g_degrees, &curSize, &curDensity, &numCandidates, &firstPTR, workList, graph.vertexNum);
            } else  {
                enqueueSuccess = false;
            }

            __syncthreads();

            if(!enqueueSuccess) {
                startTime(PUSH_TO_STACK,&blockCounters);
                pushStack(graph.vertexNum, g_vertices, g_degrees, curSize, curDensity, numCandidates, firstPTR, stackVertices, stackDegrees, stackCliqueSize, stackDensity, stackNumCandidates, stackCandidatesPtr, &stackTop);                    
                endTime(PUSH_TO_STACK,&blockCounters);
            }else{
                endTime(ENQUEUE, &blockCounters);
            }
            
            startTime(PREPARE_LEFT_CHILD, &blockCounters);
            for(uint32_t v = threadIdx.x; v < graph.vertexNum; v += blockDim.x){
                if(g_vertices[v] == 2) g_vertices[v] = 0;
            }
            __syncthreads();
            endTime(PREPARE_LEFT_CHILD, &blockCounters);  
            #if USE_COUNTERS
                if (threadIdx.x==0){
                    atomicAdd(&NODES_PER_SM[sm_id],1);
                }
            #endif


        }

    }
    #if USE_COUNTERS
    if(threadIdx.x == 0) {
        counters[blockIdx.x] = blockCounters;
    }
    #endif
}