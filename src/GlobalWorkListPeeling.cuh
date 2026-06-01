#include "BWDWorkList.cuh"
#include "Stacks.cuh"

__global__  void GlobalWorkList_peeling_kernel(PeelingStacks stacks, double gamma, uint32_t* maximum, uint32_t* lower_bound, uint32_t* upper_bound, WorkListPeeling workList, CSRGraph  graph, int32_t* global_vertices, int8_t* global_X, CountersPeeling* counters, unsigned long long* NODES_PER_SM){

    CountersPeeling blockCounters;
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


    int32_t stack_depth = graph.vertexNum - (*lower_bound + 1);
    int stackTop = -1;
    volatile int8_t * stackX = &stacks.stacksX[(long long)blockIdx.x * (long long)stack_depth * (long long)graph.vertexNum];
    volatile int32_t * stackVertexDegrees = &stacks.stacks[(long long)blockIdx.x * (long long)stack_depth * (long long)graph.vertexNum];
    volatile uint32_t * stackGraphSize = &stacks.stacksGraphSize[(long long)blockIdx.x * (long long)stack_depth];
    volatile uint32_t * stackSumDegrees = &stacks.stacksSumDegrees[(long long)blockIdx.x * (long long)stack_depth];
    volatile uint32_t * stackNumBranches = &stacks.stacksNumBranches[(long long)blockIdx.x * (long long)stack_depth];
    volatile uint32_t * stackNumX = &stacks.stacksNumX[(long long)blockIdx.x * (long long)stack_depth];
    volatile int32_t * stackSumDegreesX = &stacks.stacksSumDegreesX[(long long)blockIdx.x * (long long)stack_depth];

    uint64_t offset_v = (uint64_t)blockIdx.x * (uint64_t)graph.vertexNum * 3;
    uint64_t offset_x = (uint64_t)blockIdx.x * (uint64_t)(graph.vertexNum + 1) * 2;
    int32_t* vertexDegrees = &global_vertices[offset_v];
    int32_t* sortedVertices = &global_vertices[offset_v + graph.vertexNum];
    int32_t* UB_degrees = &global_vertices[offset_v + 2 * graph.vertexNum];
    int8_t* Xset = &global_X[offset_x];
    int8_t* D = &global_X[1 +offset_x + graph.vertexNum];

    for(uint32_t i = threadIdx.x; i < graph.vertexNum; i += blockDim.x){
        sortedVertices[i] = i;
        D[i] = 0;
    }

    __shared__ uint32_t graphSize;
    __shared__ uint32_t numBranches;
    __shared__ uint32_t sumDegrees;
    __shared__ uint32_t numX;
    __shared__ uint32_t vertex;
    __shared__ int32_t sumDegreesX;
    __shared__ double density;
    __shared__ uint32_t K;
    __shared__ uint8_t degreeZeroRule;
    __shared__ uint32_t UB;
    __shared__ uint32_t relax;
    __shared__ uint32_t numD;
    __shared__ uint32_t sumDegreesD;

    uint32_t dequeueOrPopNextItr = true;
    __syncthreads();

    if(blockIdx.x == 0){
        if(threadIdx.x == 0){
            numBranches = graph.vertexNum;
            graphSize = graph.vertexNum;
            sumDegrees = graph.edgeNum * 2;
            numX = 0;
            sumDegreesX = 0;
            UB = *upper_bound;            
        }

        for(uint32_t i = threadIdx.x; i < graph.vertexNum; i += blockDim.x){
            vertexDegrees[i] = graph.degree[i];
            Xset[i] = 0;
        }
        __syncthreads();

        startTime(SORT, &blockCounters);
        // Process the current iteration with current min
        sortDegrees(Xset, vertexDegrees, sortedVertices, graph.vertexNum);
        //sortDegreesCub<64, 16>(Xset, vertexDegrees, sortedVertices, graph.vertexNum);
        endTime(SORT, &blockCounters);

        
        #if !DISABLE_RULES
        startTime(HIGH_DEGREE, &blockCounters);
        // Apply high degree reduction rule
        highDegree_reduction(graph, &numX, &sumDegreesX, &numBranches, vertexDegrees, sortedVertices, Xset, graphSize, K, UB);
        __syncthreads();
        endTime(HIGH_DEGREE, &blockCounters);
        #endif
        
        
        startTime(SORT, &blockCounters);
        if(threadIdx.x == 0){
            numD = 0;
            uint32_t min_idx = graph.vertexNum - graphSize;
            for(uint32_t i = min_idx; i < graph.vertexNum; ++i){
                vertex = sortedVertices[i];
                if(Xset[vertex] == 0 && vertexDegrees[vertex] > -1){
                    sumDegreesD = vertexDegrees[vertex];
                    break;
                }
            }            
            
        }
        __syncthreads();
        endTime(SORT, &blockCounters);
    
        #if !DISABLE_DOMINATION
        startTime(DOMINATION, &blockCounters);
        Domination(vertex, D, &sumDegreesD, &numD, graph, vertexDegrees, Xset);
        endTime(DOMINATION, &blockCounters);
        #endif
        
        if(threadIdx.x == 0){
            --numBranches;
            Xset[vertex] = 1;
        }
        __syncthreads();
        #if USE_COUNTERS
            if (threadIdx.x==0){
                atomicAdd(&NODES_PER_SM[sm_id],1);
            }
        #endif
        if(numBranches > numD){ // More than one branch remains add the to worklist/stack
            bool enqueueSuccess;
            if(checkThreshold(workList)){
                startTime(ENQUEUE_P, &blockCounters);
                enqueueSuccess = enqueue(&numD, &sumDegreesD, D, Xset, vertexDegrees, &graphSize, &sumDegrees, &numBranches, &numX, &sumDegreesX, workList, graph.vertexNum);                      
            } else  {
                enqueueSuccess = false;
            }
            __syncthreads();
            
            if(!enqueueSuccess) {
                startTime(PUSH_TO_STACK_P, &blockCounters);
                // push to stack
                pushStack(numD, sumDegreesD, graph.vertexNum, D, Xset, vertexDegrees, graphSize, sumDegrees, numBranches, numX, sumDegreesX, stackX, stackVertexDegrees, stackGraphSize, stackSumDegrees, stackNumBranches, stackNumX, stackSumDegreesX, &stackTop);
                endTime(PUSH_TO_STACK_P, &blockCounters);
            }else{
                endTime(ENQUEUE_P, &blockCounters);
            }          
            __syncthreads();  
        }else{
            #if !DISABLE_DOMINATION
            startTime(PREPARE_CHILD_P, &blockCounters);
            for(uint32_t i = threadIdx.x; i < graph.vertexNum; i += blockDim.x){
                D[i] = 0;
            }
            __syncthreads();
            endTime(PREPARE_CHILD_P, &blockCounters);
            #endif
        }

        startTime(PEEL, &blockCounters);
        // Peel vertex
        if(threadIdx.x == 0){
            sumDegrees -= 2 * vertexDegrees[vertex];
            vertexDegrees[vertex] = -1;
            --graphSize; 
            density = (double)sumDegrees / ((double)graphSize * (double)(graphSize - 1));
        }
        for(uint32_t i = threadIdx.x + graph.srcPtr[vertex]; i < graph.srcPtr[vertex + 1]; i += blockDim.x){
            uint32_t neighbor = graph.dst[i];
            if(vertexDegrees[neighbor] > 0){
                --vertexDegrees[neighbor];
                if(Xset[neighbor] == 1){
                    atomicSub(&sumDegreesX, 1);
                }                
            }
        }
        dequeueOrPopNextItr = false;
        __syncthreads();
        endTime(PEEL, &blockCounters);
        
    }
    

    while(true){
        
        if(dequeueOrPopNextItr){
            if(stackTop != -1) { // Local stack is not empty, pop from the local stack
                startTime(POP_FROM_STACK_P, &blockCounters);
                popStack(graph.vertexNum, Xset, vertexDegrees, &graphSize, &sumDegrees, &numBranches, &numX, &sumDegreesX, stackX, stackVertexDegrees, stackGraphSize, stackSumDegrees, stackNumBranches, stackNumX, stackSumDegreesX, &stackTop);  
                endTime(POP_FROM_STACK_P, &blockCounters);
                #if USE_COUNTERS
                    if (threadIdx.x==0){
                        atomicAdd(&NODES_PER_SM[sm_id],1);
                    }
                #endif
            }else{
                startTime(TERMINATE_P, &blockCounters);
                startTime(DEQUEUE_P,&blockCounters);
                if(!dequeue(Xset, vertexDegrees, &graphSize, &sumDegrees, &numBranches, &numX, &sumDegreesX, workList, graph.vertexNum)){
                    endTime(TERMINATE_P,&blockCounters);
                    break; // Global worklist is also empty, exit
                }
                __syncthreads();
                endTime(DEQUEUE_P,&blockCounters);
                #if USE_COUNTERS
                    if (threadIdx.x==0){
                        atomicAdd(&NODES_PER_SM[sm_id],1);
                    }
                    if (timeOut) {
                        stackTop = -1;
                        dequeueOrPopNextItr = true;
                        __syncthreads();
                        continue;
                    }
                #endif
                
            }
            dequeueOrPopNextItr = false;
            // calculate numX
            if(threadIdx.x == 0){
                numX = 0;
                numBranches = 0; 
            }
            __syncthreads();

            
            unsigned int countedNumX = 0;
            unsigned int countedNumBranches = 0;
            for(unsigned int i = threadIdx.x; i < graph.vertexNum; i += blockDim.x){
                if(Xset[i] == 1 && vertexDegrees[i] > 0){
                    ++countedNumX;
                }
                if(vertexDegrees[i] > -1 && Xset[i] == 0){
                    ++countedNumBranches;
                }
            }
            if(countedNumX > 0){
                atomicAdd(&numX, countedNumX);
            }
            if(countedNumBranches > 0){
                atomicAdd(&numBranches, countedNumBranches);
            }
            __syncthreads();
            startTime(SORT, &blockCounters);
            // Process the current iteration with current min
            sortDegrees(Xset, vertexDegrees, sortedVertices, graph.vertexNum);
            //sortDegreesCub<64, 16>(Xset, vertexDegrees, sortedVertices, graph.vertexNum);
            __syncthreads();
            if(threadIdx.x == 0){
                numD = 0;                
                uint32_t min_idx = graph.vertexNum - graphSize;                
                for(uint32_t i = min_idx; i < graph.vertexNum; ++i){
                    vertex = sortedVertices[i];
                    if(Xset[vertex] == 0 && vertexDegrees[vertex] > -1){
                        sumDegreesD = vertexDegrees[vertex];
                        break;
                    }
                }                
            }
            __syncthreads();
            endTime(SORT, &blockCounters);

            #if !DISABLE_DOMINATION
            startTime(DOMINATION, &blockCounters);
            Domination(vertex, D, &sumDegreesD, &numD, graph, vertexDegrees, Xset);
            endTime(DOMINATION, &blockCounters);
            #endif
            if(threadIdx.x == 0){
                --numBranches;
                Xset[vertex] = 1;
            }
            __syncthreads();

            

            if(numBranches > numD ){ // More than one branch remains add the to worklist/stack
                bool enqueueSuccess;
                if(checkThreshold(workList)){
                    startTime(ENQUEUE_P, &blockCounters);
                    enqueueSuccess = enqueue(&numD, &sumDegreesD, D, Xset, vertexDegrees, &graphSize, &sumDegrees, &numBranches, &numX, &sumDegreesX, workList, graph.vertexNum);
                } else  {
                    enqueueSuccess = false;
                }
                __syncthreads();

                if(!enqueueSuccess) {
                    startTime(PUSH_TO_STACK_P, &blockCounters);
                    // push to stack
                    pushStack(numD, sumDegreesD, graph.vertexNum, D, Xset, vertexDegrees, graphSize, sumDegrees, numBranches, numX, sumDegreesX, stackX, stackVertexDegrees, stackGraphSize, stackSumDegrees, stackNumBranches, stackNumX, stackSumDegreesX, &stackTop);
                    endTime(PUSH_TO_STACK_P, &blockCounters);
                }else{
                    endTime(ENQUEUE_P, &blockCounters);
                }          
                __syncthreads();  
            }else{
                #if !DISABLE_DOMINATION
                startTime(PREPARE_CHILD_P, &blockCounters);
                for(uint32_t i = threadIdx.x; i < graph.vertexNum; i += blockDim.x){
                    D[i] = 0;
                }
                __syncthreads();
                endTime(PREPARE_CHILD_P, &blockCounters);
                #endif
            }
            
            startTime(PEEL, &blockCounters);
            // Peel vertex
            if(threadIdx.x == 0){              
                sumDegrees -= 2 * vertexDegrees[vertex];
                vertexDegrees[vertex] = -1;
                --graphSize; 
                density = (double)sumDegrees / ((double)graphSize * (double)(graphSize - 1));              
            }
           
            for(uint32_t i = threadIdx.x + graph.srcPtr[vertex]; i < graph.srcPtr[vertex + 1]; i += blockDim.x){
                uint32_t neighbor = graph.dst[i];
                if(vertexDegrees[neighbor] > 0){
                    --vertexDegrees[neighbor];
                    if(Xset[neighbor] == 1){
                        atomicSub(&sumDegreesX, 1);
                    }                
                }
            }
            __syncthreads();
            endTime(PEEL, &blockCounters);
        }
        
       /* #if USE_COUNTERS
        if (threadIdx.x==0 && blockIdx.x==0){
            printf("BlockIdx.x = %d and %lld\n",blockIdx.x, clock64() - startingTime);
        }
        #endif */
        
        // calculate numX
        if(threadIdx.x == 0){
            numX = 0;
            numBranches = 0;
            #if USE_COUNTERS
            if (clock64() - startingTime > 5076000000000LL) {
                //printf("BlockIdx.x = %d and %lld\n",blockIdx.x, clock64() - startingTime);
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
        unsigned int countedNumX = 0;
        unsigned int countedNumBranches = 0;
        for(unsigned int i = threadIdx.x; i < graph.vertexNum; i += blockDim.x){
            if(Xset[i] == 1 && vertexDegrees[i] > -1){
                ++countedNumX;
            }
            if(vertexDegrees[i] > -1 && Xset[i] == 0){
                ++countedNumBranches;
            }
        }
        if(countedNumX > 0){
            atomicAdd(&numX, countedNumX);
        }
        if(countedNumBranches > 0){
            atomicAdd(&numBranches, countedNumBranches);
        }
        __syncthreads();
        
        if(graphSize <= 1){
            dequeueOrPopNextItr = true;
            __syncthreads();
            continue; // Discard this iteration
        }

        if(density >= gamma){
            if(threadIdx.x == 0){
               atomicMax(maximum, graphSize);                               
            }
        }
        __syncthreads();

        if(threadIdx.x == 0){
            K = atomicOr(maximum, 0) + 1;            
        }
        __syncthreads();

        if(graphSize <= K || numBranches == 0){
            dequeueOrPopNextItr = true;
            __syncthreads();
            continue; // Discard this iteration
        }
        
        startTime(SORT, &blockCounters);
        sortDegrees(Xset, vertexDegrees, sortedVertices, graph.vertexNum);
        //sortDegreesCub<64, 16>(Xset, vertexDegrees, sortedVertices, graph.vertexNum);
        endTime(SORT, &blockCounters);

        #if !DISABLE_RULES
        startTime(ZERO_DEGREE, &blockCounters);
        // Apply reduction rules
        if(threadIdx.x == 0){
            degreeZeroRule = 0;
            degreeZeroRule = degreeZeero_reduction(graph, vertexDegrees, Xset, sortedVertices, &graphSize, &numBranches);
        }
        __syncthreads();
        do{           
            if(degreeZeroRule == 0){
                break;
            }else if(degreeZeroRule == 2 || numBranches == 0){
                dequeueOrPopNextItr = true;
                break;
            }

            if(threadIdx.x == 0){
                density = (double)sumDegrees / ((double)graphSize * (double)(graphSize - 1));
                if(density >= gamma){
                    atomicMax(maximum, graphSize);
                }
                K = atomicOr(maximum, 0) + 1;
            }
            __syncthreads();

            if(graphSize <= K){
                dequeueOrPopNextItr = true;
                break; // Discard this iteration
            }

            if(threadIdx.x == 0){
                degreeZeroRule = degreeZeero_reduction(graph, vertexDegrees, Xset, sortedVertices, &graphSize, &numBranches);
            }
            __syncthreads();
            
            
        }while(true);
        endTime(ZERO_DEGREE, &blockCounters);
        if(dequeueOrPopNextItr) continue;
        #endif
        // calculate numX
        if(threadIdx.x == 0){
            numX = 0;
            numBranches = 0;
        }
        __syncthreads();
        countedNumX = 0;
        countedNumBranches = 0;
        for(unsigned int i = threadIdx.x; i < graph.vertexNum; i += blockDim.x){
            if(Xset[i] == 1 && vertexDegrees[i] > -1){
                ++countedNumX;
            }
            if(vertexDegrees[i] > -1 && Xset[i] == 0){
                ++countedNumBranches;
            }

        }
        if(countedNumX > 0){
            atomicAdd(&numX, countedNumX);
        }
        if(countedNumBranches > 0){
            atomicAdd(&numBranches, countedNumBranches);
        }
        __syncthreads();
        
        
        
        #if !DISABLE_PEELING_BOUND
        startTime(PEELING_BOUND, &blockCounters);
        // Compute upper bound
        __shared__ uint8_t prune;
        if(threadIdx.x == 0){
            K = atomicOr(maximum, 0) + 1;
            relax = graphSize > K ? graphSize - K : 0;
            PeelingUB(graph.vertexNum, UB_degrees, vertexDegrees, sortedVertices, Xset, graphSize, numX, sumDegrees, gamma, relax, &prune);
        }
        __syncthreads();
        endTime(PEELING_BOUND, &blockCounters);
        if(prune){
            dequeueOrPopNextItr = true;
            continue; // Discard this iteration
        }
        #endif
        
        #if !DISABLE_RIBEIRO_BOUND
        startTime(RIBEIRO_BOUND, &blockCounters);
        if(threadIdx.x == 0){
            UB = Ribeiro_UB(gamma, graph.vertexNum, vertexDegrees, sortedVertices, Xset, graphSize, numX, sumDegreesX);
            K = atomicOr(maximum, 0) + 1;
        }
        __syncthreads();
        endTime(RIBEIRO_BOUND, &blockCounters);
        if(UB < K){
            dequeueOrPopNextItr = true;
            continue; // Discard this iteration
        } 
        #endif  
        
        #if DISABLE_RIBEIRO_BOUND
            UB = *upper_bound;
        #endif

        #if !DISABLE_RULES
        startTime(HIGH_DEGREE, &blockCounters);
        // Apply high degree reduction rule
        highDegree_reduction(graph, &numX, &sumDegreesX, &numBranches, vertexDegrees, sortedVertices, Xset, graphSize, K, UB);
        __syncthreads();
        endTime(HIGH_DEGREE, &blockCounters);
        #endif
        
        if(numBranches == 0){
            dequeueOrPopNextItr = true;
            continue; // Discard this iteration
        }
        startTime(SORT, &blockCounters);
        // Start Branching
        if(threadIdx.x == 0){

            numD = 0;
            uint32_t min_idx = graph.vertexNum - graphSize;
            
            for(uint32_t i = min_idx; i < graph.vertexNum; ++i){
                vertex = sortedVertices[i];
                if(Xset[vertex] == 0 && vertexDegrees[vertex] > -1){
                    sumDegreesD = vertexDegrees[vertex];
                    break;
                }
            }            
        }
        __syncthreads();
        

        #if !DISABLE_DOMINATION
        endTime(SORT, &blockCounters);
        if(numBranches > 1){
            startTime(DOMINATION, &blockCounters);       
            Domination(vertex, D, &sumDegreesD, &numD, graph, vertexDegrees, Xset);
            endTime(DOMINATION, &blockCounters);
        }
        __syncthreads();
        #endif

        if(threadIdx.x == 0){
            --numBranches;
            Xset[vertex] = 1;
        }
        __syncthreads();

        if(numBranches > numD){ // More than one branch remains add the to worklist/stack
            bool enqueueSuccess;
            if(checkThreshold(workList)){
                startTime(ENQUEUE_P, &blockCounters);
                enqueueSuccess = enqueue(&numD, &sumDegreesD, D, Xset, vertexDegrees, &graphSize, &sumDegrees, &numBranches, &numX, &sumDegreesX, workList, graph.vertexNum);
            } else  {
                enqueueSuccess = false;
            }
            __syncthreads();

            if(!enqueueSuccess) {
                startTime(PUSH_TO_STACK_P, &blockCounters);
                // push to stack
                pushStack(numD, sumDegreesD, graph.vertexNum, D, Xset, vertexDegrees, graphSize, sumDegrees, numBranches, numX, sumDegreesX, stackX, stackVertexDegrees, stackGraphSize, stackSumDegrees, stackNumBranches, stackNumX, stackSumDegreesX, &stackTop);
                endTime(PUSH_TO_STACK_P, &blockCounters);
            }else{
                endTime(ENQUEUE_P, &blockCounters);
            }          
            __syncthreads();  
        }else{

            #if !DISABLE_DOMINATION
            startTime(PREPARE_CHILD_P, &blockCounters);
            for(uint32_t i = threadIdx.x; i < graph.vertexNum; i += blockDim.x){
                D[i] = 0;
            }
            __syncthreads();
            endTime(PREPARE_CHILD_P, &blockCounters);
            #endif
        }

        startTime(PEEL, &blockCounters);
        // Peel vertex
        if(threadIdx.x == 0){
            
            sumDegrees -= 2 * vertexDegrees[vertex];                       
            vertexDegrees[vertex] = -1;
            --graphSize; 
            density = (double)sumDegrees / ((double)graphSize * (double)(graphSize - 1));
        }
        __syncthreads();
        
        for(uint32_t i = threadIdx.x + graph.srcPtr[vertex]; i < graph.srcPtr[vertex + 1]; i += blockDim.x){
            
            uint32_t neighbor = graph.dst[i];
            if(vertexDegrees[neighbor] > 0){
                --vertexDegrees[neighbor];
                if(Xset[neighbor] == 1){
                    atomicSub(&sumDegreesX, 1);
                }                
            }
        }
        __syncthreads();
        endTime(PEEL, &blockCounters);
        #if USE_COUNTERS
            if (threadIdx.x==0){
                atomicAdd(&NODES_PER_SM[sm_id],1);
            }
        #endif
        
    }
    #if USE_COUNTERS
        if(threadIdx.x == 0) {
            counters[blockIdx.x] = blockCounters;
        }
    #endif
}