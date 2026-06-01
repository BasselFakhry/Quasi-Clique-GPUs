#ifndef STACKS_CUH
#define STACKS_CUH

/*
    Construction algorithm stacks.
*/

struct Stacks{
    volatile uint8_t * stacks;
    volatile uint32_t * stacksPermutationDegrees;
    volatile uint32_t * stacksCliqueSize;
    volatile uint32_t * stacksDensity;
    volatile uint32_t * stacksNumCandidates;
    volatile uint32_t * stacksCandidatesPtr;
    int maximum;
};

__device__ void popStack(uint32_t vertexNum, uint32_t* candidate, uint8_t*  vertices, uint32_t* PermutationDegrees, uint32_t* CliqueSize, uint32_t* density, volatile uint8_t * stackVertices, volatile uint32_t * stackPermutationDegrees, 
    volatile uint32_t* stackCliqueSize, volatile uint32_t * stackDensity, volatile uint32_t * stackNumCandidates, volatile uint32_t * stackCandidatesPtr, int * stackTop){
    if(threadIdx.x == 0){
        *density = stackDensity[*stackTop];
        *candidate = stackCandidatesPtr[*stackTop];
        *CliqueSize = stackCliqueSize[*stackTop];
        --stackNumCandidates[*stackTop];
    }
    __syncthreads();

    for(uint32_t vertex = threadIdx.x; vertex < vertexNum; vertex += blockDim.x) {
        PermutationDegrees[vertex] = stackPermutationDegrees[(long long)(*stackTop)*(long long)vertexNum + vertex];
        vertices[vertex] = (stackVertices[(long long)(*stackTop)*(long long)vertexNum + vertex] == 2) ? 0 : stackVertices[(long long)(*stackTop)*(long long)vertexNum + vertex];
    }

    if(stackNumCandidates[*stackTop] == 0){
        --(*stackTop);
    }else{
        __shared__ unsigned int next_c;
        if(threadIdx.x == 0){
            next_c = vertexNum;
        }
        __syncthreads();
        for(uint32_t next = threadIdx.x + *candidate + 1; next < vertexNum; next+= blockDim.x){
            if(stackVertices[(long long)(*stackTop)*(long long)vertexNum + next] == 2){
                atomicMin(&next_c, next);
                break;
            }                    
        }
        __syncthreads();
        if(threadIdx.x == 0){
            stackCandidatesPtr[*stackTop] = next_c;
        }
        
    }
    
}

__device__ void pushStack(uint32_t vertexNum, uint8_t*  vertices, uint32_t* PermutationDegrees, uint32_t CliqueSize, uint32_t density, uint32_t numCandidates, uint32_t firstCandidate, volatile uint8_t * stackVertices, volatile uint32_t * stackPermutationDegrees, 
    volatile uint32_t* stackCliqueSize, volatile uint32_t * stackDensity, volatile uint32_t * stackNumCandidates, volatile uint32_t * stackCandidatesPtr, int * stackTop){
    
    ++(*stackTop);
    for(uint32_t vertex = threadIdx.x; vertex < vertexNum ; vertex += blockDim.x) {
        stackVertices[(long long)(*stackTop)*(long long)vertexNum + vertex] = vertices[vertex]; 
        stackPermutationDegrees[(long long)(*stackTop)*(long long)vertexNum + vertex] =  PermutationDegrees[vertex];
    }
    
    if(threadIdx.x == 0) {
        stackCliqueSize[*stackTop] = CliqueSize;
        stackDensity[*stackTop] = density;
        stackNumCandidates[*stackTop] = numCandidates;
        stackCandidatesPtr[*stackTop] = firstCandidate;
    }
    
    __syncthreads();
}


Stacks allocateStacks(int vertexNum, int numBlocks, uint32_t UB){
    Stacks stacks;

    volatile uint8_t * stacks_d;
    volatile uint32_t * stacksPermutationDegrees_d;
    volatile uint32_t * stacksCliqueSize_d;
    volatile uint32_t * stacksDensity_d;
    volatile uint32_t * stacksNumCandidates_d;
    volatile uint32_t * stacksCandidatesPtr_d;
    
    cudaMalloc((void**) &stacks_d, (UB) * (long long)(vertexNum) * sizeof(uint8_t) * numBlocks);
    cudaMalloc((void**) &stacksPermutationDegrees_d, (long long)(UB) * (vertexNum) * sizeof(uint32_t) * numBlocks);
    cudaMalloc((void**) &stacksCliqueSize_d, (long long)(UB) * sizeof(uint32_t) * numBlocks);
    cudaMalloc((void**) &stacksDensity_d, (long long)(UB) * sizeof(uint32_t) * numBlocks);
    cudaMalloc((void**) &stacksNumCandidates_d, (long long)(UB) * sizeof(uint32_t) * numBlocks);
    cudaMalloc((void**) &stacksCandidatesPtr_d, (long long)(UB) * sizeof(uint32_t) * numBlocks);
    
    cudaMemset((void*) stacks_d, 0, (long long)(UB) * vertexNum * sizeof(uint8_t) * numBlocks);
    cudaMemset((void*) stacksPermutationDegrees_d, 0, (long long)(UB) * vertexNum * sizeof(uint32_t) * numBlocks);

    stacks.stacks = stacks_d;
    stacks.stacksPermutationDegrees = stacksPermutationDegrees_d;
    stacks.stacksCliqueSize = stacksCliqueSize_d;
    stacks.stacksDensity = stacksDensity_d;
    stacks.stacksNumCandidates = stacksNumCandidates_d;
    stacks.stacksCandidatesPtr = stacksCandidatesPtr_d;
    stacks.maximum = 0;

    return stacks;
}


void cudaFreeStacks(Stacks stacks){
    cudaFree((void*)stacks.stacks);
    cudaFree((void*)stacks.stacksPermutationDegrees);
    cudaFree((void*)stacks.stacksCliqueSize);
    cudaFree((void*)stacks.stacksDensity);
    cudaFree((void*)stacks.stacksNumCandidates);
    cudaFree((void*)stacks.stacksCandidatesPtr);
}


/*
    Peeling algorithm stacks.
*/


struct PeelingStacks{
    volatile int8_t * stacksX;
    volatile int32_t * stacks;
    volatile uint32_t * stacksGraphSize;
    volatile uint32_t * stacksSumDegrees;
    volatile uint32_t * stacksNumBranches;
    volatile uint32_t * stacksNumX;
    volatile int32_t * stacksSumDegreesX;
};


__device__ void popStack(uint32_t vertexNum, int8_t* Xset, int32_t* vertexDegrees, uint32_t* graphSize, uint32_t* sumDegrees, uint32_t* numBranches, uint32_t* numX, int32_t* sumDegreesX, volatile int8_t * stackX, volatile int32_t * stackVertexDegrees, 
    volatile uint32_t* stackGraphSize, volatile uint32_t * stackSumDegrees, volatile uint32_t * stackNumBranches, volatile uint32_t * stackNumX, volatile int32_t * stackSumDegreesX, int * stackTop){

    for(uint32_t vertex = threadIdx.x; vertex < vertexNum; vertex += blockDim.x) {
        vertexDegrees[vertex] = stackVertexDegrees[(long long)(*stackTop)*(long long)vertexNum + vertex];
        Xset[vertex] = stackX[(long long)(*stackTop)*vertexNum + vertex];
    }
    __syncthreads();
    if(threadIdx.x == 0){
        *sumDegrees = stackSumDegrees[*stackTop];
        *graphSize = stackGraphSize[*stackTop];
        *numX = stackNumX[*stackTop];
        *sumDegreesX = stackSumDegreesX[*stackTop];
        *numBranches = stackNumBranches[*stackTop];
    }
    --(*stackTop);
    __syncthreads();
    
    
}


__device__ void pushStack(uint32_t numD, uint32_t sumDegreesD, uint32_t vertexNum, int8_t* D, int8_t*  Xset, int32_t* vertexDegrees, uint32_t graphSize, int32_t sumDegrees, uint32_t numBranches, uint32_t numX, uint32_t sumDegreesX, volatile int8_t * stackX, volatile int32_t * stackVertexDegrees, 
    volatile uint32_t* stackGraphSize, volatile uint32_t * stackSumDegrees, volatile uint32_t* stackNumBranches, volatile uint32_t* stackNumX, volatile int32_t* stackSumDegreesX, int * stackTop){

    ++(*stackTop);
    
    __syncthreads();
    for(uint32_t vertex = threadIdx.x; vertex < vertexNum ; vertex += blockDim.x) {
        stackX[(long long)(*stackTop)*(long long)vertexNum + vertex] = D[vertex]? 1 : Xset[vertex]; 
        stackVertexDegrees[(long long)(*stackTop)*(long long)vertexNum + vertex] =  vertexDegrees[vertex];
        D[vertex] = 0;
    }
    __syncthreads();
    if(threadIdx.x == 0) {
        stackGraphSize[*stackTop] = graphSize;
        stackSumDegrees[*stackTop] = sumDegrees;
        stackNumBranches[*stackTop] = numBranches - numD;
        stackNumX[*stackTop] = numX + numD + 1; 
        stackSumDegreesX[*stackTop] = sumDegreesX + sumDegreesD;
    }
    __syncthreads();
}


PeelingStacks allocatePeelingStacks(uint32_t vertexNum, uint32_t numBlocks, uint32_t LB){
    PeelingStacks stacks;

    uint32_t stack_depth = vertexNum - (LB + 1);

    volatile int8_t * stacksX_d;
    volatile int32_t * stacks_d;
    volatile uint32_t * stacksGraphSize_d;
    volatile uint32_t * stacksSumDegrees_d;
    volatile uint32_t * stacksNumBranches_d;
    volatile uint32_t * stacksNumX_d;
    volatile int32_t * stacksSumDegreesX_d;
    
    cudaMalloc((void**) &stacksX_d, (long long)(stack_depth) * (long long)(vertexNum) * sizeof(int8_t) * numBlocks);
    cudaMalloc((void**) &stacks_d, (long long)(stack_depth) * (long long)(vertexNum) * sizeof(int32_t) * numBlocks);
    cudaMalloc((void**) &stacksGraphSize_d, (long long)(stack_depth) * (long long)sizeof(int32_t) * numBlocks);
    cudaMalloc((void**) &stacksSumDegrees_d, (long long)(stack_depth) * (long long)sizeof(uint32_t) * numBlocks);
    cudaMalloc((void**) &stacksNumBranches_d, (long long)(stack_depth) * (long long)sizeof(uint32_t) * numBlocks);
    cudaMalloc((void**) &stacksNumX_d, (long long)(stack_depth) *(long long) sizeof(uint32_t) * numBlocks);
    cudaMalloc((void**) &stacksSumDegreesX_d, (long long)(stack_depth) * (long long)sizeof(int32_t) * numBlocks);
    
    cudaMemset((void*) stacksX_d, 0, (long long)(stack_depth) * (long long)vertexNum * sizeof(int8_t) * numBlocks);
    cudaMemset((void*) stacks_d, 0, (long long)(stack_depth) * (long long)vertexNum * sizeof(int32_t) * numBlocks);

    stacks.stacks = stacks_d;
    stacks.stacksX = stacksX_d;
    stacks.stacksGraphSize = stacksGraphSize_d;
    stacks.stacksSumDegrees = stacksSumDegrees_d;
    stacks.stacksNumBranches = stacksNumBranches_d;
    stacks.stacksNumX = stacksNumX_d;
    stacks.stacksSumDegreesX = stacksSumDegreesX_d;

    return stacks;
}

void cudaFreePeelingStacks(PeelingStacks stacks){
    cudaFree((void*)stacks.stacks);
    cudaFree((void*)stacks.stacksX);
    cudaFree((void*)stacks.stacksGraphSize);
    cudaFree((void*)stacks.stacksSumDegrees);
    cudaFree((void*)stacks.stacksNumBranches);
    cudaFree((void*)stacks.stacksNumX);
    cudaFree((void*)stacks.stacksSumDegreesX);
}
#endif