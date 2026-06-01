#ifndef BWDWORKLIST_H
#define BWDWORKLIST_H
#include "config.h"
typedef unsigned int Ticket;
typedef unsigned long long int HT;

typedef union {
	struct {int numWaiting; int numEnqueued;};
	unsigned long long int combined;
} Counter;

#if __CUDA_ARCH__ < 700
	__device__ __forceinline__ void backoff()
	{
		__threadfence();
	}

	__device__ __forceinline__ void sleepBWD(unsigned int exp)
	{
		__threadfence();
	}
#else
	__device__ __forceinline__ void backoff()
	{
		__threadfence();
	}

	__device__ __forceinline__ void sleepBWD(unsigned int exp)
	{
		__nanosleep(1<<exp);
	}
#endif

__device__ unsigned int* head(HT* head_tail){
	return reinterpret_cast<unsigned int*>(head_tail) + 1;
}

__device__ unsigned int* tail(HT* head_tail) {
	return reinterpret_cast<unsigned int*>(head_tail);
}

/*
	Construction algorithm global work list.
*/

struct WorkList{
	uint32_t size;
	uint32_t threshold;
    volatile uint8_t* listV;
    volatile uint32_t* listD;
    volatile uint32_t* listCliqueSize;
    volatile uint32_t* listDensity;
    volatile uint32_t* listNumCandidates;
    volatile uint32_t* listCandidatesPtr;
    volatile Ticket *tickets;
    HT *head_tail;
	int* count;
	Counter * counter;
};

__device__ bool checkThreshold(WorkList workList){

    __shared__ int numEnqueued;
    if (threadIdx.x == 0){
        numEnqueued = atomicOr(&workList.counter->numEnqueued,0);
    }
    __syncthreads();

    if ( numEnqueued >= workList.threshold){
        return false;
    } else {
        return true;
    }

}

__device__ void waitForTicket(const unsigned int P, const Ticket number, WorkList workList) {
	while (workList.tickets[P] != number)
	{
		backoff();
	}
}

__device__ bool ensureDequeue(WorkList workList){
	int Num = atomicOr(workList.count,0);
	bool ensurance = false;
	while (!ensurance && Num > 0) {
		if (atomicSub(workList.count, 1) > 0) {
			ensurance = true;
		}
		else {
			Num = atomicAdd(workList.count, 1) + 1;
		}
	}

	return ensurance;
}

__device__ bool ensureEnqueue(WorkList workList){
	int Num = atomicOr(workList.count,0);
	bool ensurance = false;
	while (!ensurance && Num < (int)workList.size)
	{
		if (atomicAdd(workList.count, 1) < (int)workList.size)
		{
			ensurance = true;
		}
		else 
		{
			Num = atomicSub(workList.count, 1) - 1;
		}
	}
	
	return ensurance;
}

__device__ void readData(uint8_t* vertices, uint32_t* degrees, uint32_t * cliqueSize, uint32_t* density, uint32_t* numCandidates, uint32_t* candidate, WorkList workList, uint32_t vertexNum){	
	__shared__ unsigned int P;
	unsigned int Pos;
	if (threadIdx.x==0){
        Pos = atomicAdd(head(const_cast<HT*>(workList.head_tail)), 1);
        P = Pos % workList.size;
        waitForTicket(P, 2 * (Pos / workList.size) + 1,workList);
	}
	__syncthreads();

	for(uint32_t vertex = threadIdx.x; vertex < vertexNum; vertex += blockDim.x) {
		vertices[vertex] = workList.listV[(long long)P * (long long)vertexNum + (long long)vertex];
        degrees[vertex] = workList.listD[(long long)P * (long long)vertexNum +(long long) vertex];
	}

    if(threadIdx.x == 0){
        *cliqueSize = workList.listCliqueSize[P];
        *density = workList.listDensity[P];
        *numCandidates = workList.listNumCandidates[P];
        *candidate = workList.listCandidatesPtr[P];
    }
	__syncthreads();
	if (threadIdx.x==0){
	    workList.tickets[P] = 2 * ((long long)(Pos + workList.size) / workList.size);
	}
}

__device__ void putData(uint8_t* vertices, uint32_t* degrees, uint32_t* cliqueSize, uint32_t* density, uint32_t* numCandidates, uint32_t* candidate, WorkList workList, uint32_t vertexNum){
	__shared__ unsigned int P;
	unsigned int Pos;
	unsigned int B;
	if (threadIdx.x==0){
        Pos = atomicAdd(tail(const_cast<HT*>(workList.head_tail)), 1);
        P = Pos % workList.size;
        B = 2 * (Pos /workList.size);
        waitForTicket(P, B, workList);
	}

	__syncthreads();

	for(unsigned int i = threadIdx.x; i < vertexNum; i += blockDim.x) {
		workList.listV[(long long)(P)*(long long)(vertexNum) + i] = vertices[i];
        workList.listD[(long long)(P)*(long long)(vertexNum) + i] = degrees[i];
	}

	if(threadIdx.x == 0) {
		workList.listCliqueSize[P] = *cliqueSize;
        workList.listDensity[P] = *density;
        workList.listNumCandidates[P] = *numCandidates;
        workList.listCandidatesPtr[P] = *candidate;
	}
	__threadfence();
	__syncthreads();
	if (threadIdx.x==0){
		workList.tickets[P] = B + 1;
		atomicAdd(&workList.counter->numEnqueued,1);
	}
}

__device__ inline bool enqueue(uint8_t* vertices, uint32_t* degrees, uint32_t* cliqueSize, uint32_t* density, uint32_t* numCandidates, uint32_t* candidate, WorkList workList, uint32_t vertexNum){
	__shared__  bool writeData;
	if (threadIdx.x==0){
		writeData = ensureEnqueue(workList);
	}

	__syncthreads();
	
	if (writeData)
	{
		putData(vertices, degrees, cliqueSize, density, numCandidates, candidate, workList, vertexNum);
	}
	
	return writeData;
}

__device__ inline bool dequeue(uint8_t* vertices, uint32_t* degrees, uint32_t* cliqueSize, uint32_t* density, uint32_t* numCandidates, uint32_t* candidate, WorkList workList, uint32_t vertexNum){	
	unsigned int expoBackOff = 0;

	__shared__  bool isWorkDone;
	if (threadIdx.x==0){
		isWorkDone = false;
		atomicAdd(&workList.counter->numWaiting,1);
	}
	__syncthreads();

	__shared__  bool hasData;
	while (!isWorkDone) {

		if (threadIdx.x==0){
			hasData = ensureDequeue(workList);
		}
		__syncthreads();

		if (hasData){
			readData(vertices, degrees, cliqueSize, density, numCandidates, candidate, workList, vertexNum);
			if (threadIdx.x==0){
				Counter tempCounter;
				tempCounter.numWaiting = -1;
				tempCounter.numEnqueued = -2;
				atomicAdd(&workList.counter->combined,tempCounter.combined);
			}
			return true;
		}

		if (threadIdx.x==0){
			Counter tempCounter;
			tempCounter.combined = atomicOr(&workList.counter->combined,0);
			if (tempCounter.numWaiting==gridDim.x && tempCounter.numEnqueued==0){
				isWorkDone=true;
			}
		}

		__syncthreads();
		sleepBWD(expoBackOff++);
	}
	return false;
}

WorkList allocateWorkList(uint32_t vertexNum, Config config, uint32_t numBlocks){
	WorkList workList;
	workList.size = config.globalListSize;
	workList.threshold = config.globalListThreshold * workList.size;

	volatile uint8_t* listV_d;
    volatile uint32_t* listD_d;
    volatile uint32_t* listCliqueSize_d;
    volatile uint32_t* listDensity_d;
    volatile uint32_t* listNumCandidates_d;
    volatile uint32_t* listCandidatesPtr_d;
	volatile Ticket *tickets_d;
	HT *head_tail_d;
	int* count_d;
	Counter * counter_d;
	cudaMalloc((void**) &listV_d, (vertexNum) * sizeof(uint8_t) * workList.size);
	cudaMalloc((void**) &listD_d, (vertexNum) * sizeof(uint32_t) * workList.size);
    cudaMalloc((void**) &listCliqueSize_d, sizeof(uint32_t) * workList.size);
    cudaMalloc((void**) &listDensity_d, sizeof(uint32_t) * workList.size);
    cudaMalloc((void**) &listNumCandidates_d, sizeof(uint32_t) * workList.size);
    cudaMalloc((void**) &listCandidatesPtr_d, sizeof(uint32_t) * workList.size);
	cudaMalloc((void**) &tickets_d, sizeof(Ticket) * workList.size);
	cudaMalloc((void**) &head_tail_d, sizeof(HT));
	cudaMalloc((void**) &count_d, sizeof(int));
	cudaMalloc((void**) &counter_d, sizeof(Counter));
	
	workList.listV = listV_d;
	workList.listD = listD_d;
    workList.listCliqueSize = listCliqueSize_d;
    workList.listDensity = listDensity_d;
    workList.listNumCandidates = listNumCandidates_d;
    workList.listCandidatesPtr = listCandidatesPtr_d;
	workList.tickets = tickets_d;
	workList.head_tail = head_tail_d;
	workList.count=count_d;
	workList.counter = counter_d;

	HT head_tail = 0x0ULL;
	Counter counter;
	counter.combined = 0;
	cudaMemcpy(head_tail_d,&head_tail,sizeof(HT),cudaMemcpyHostToDevice);
	cudaMemset((void*)&tickets_d[0], 0, workList.size * sizeof(Ticket));
	cudaMemset(count_d, 0, sizeof(int));
	cudaMemcpy(counter_d, &counter ,sizeof(Counter),cudaMemcpyHostToDevice);

	return workList;
}

void cudaFreeWorkList(WorkList workList){
	cudaFree((void*)workList.listV);
    cudaFree((void*)workList.listD);
    cudaFree((void*)workList.listCliqueSize);
    cudaFree((void*)workList.listDensity);
    cudaFree((void*)workList.listNumCandidates);
    cudaFree((void*)workList.listCandidatesPtr);	
    cudaFree(workList.head_tail);
	cudaFree(workList.counter);
	cudaFree(workList.count);
}


/*
	Peeling algorithm global work list.
*/

struct WorkListPeeling{
	uint32_t size;
	uint32_t threshold;
    volatile int8_t* listX;
    volatile int32_t* listD;
    volatile uint32_t* listGraphSize;
    volatile uint32_t* listSumDegrees;
    volatile uint32_t* listNumBranches;
    volatile uint32_t* listNumX;
	volatile int32_t* listSumDegreesX;
    volatile Ticket *tickets;
    HT *head_tail;
	int* count;
	Counter * counter;
};


__device__ bool checkThreshold(WorkListPeeling workList){

    __shared__ int numEnqueued;
    if (threadIdx.x == 0){
        numEnqueued = atomicOr(&workList.counter->numEnqueued,0);
    }
    __syncthreads();

    if ( numEnqueued >= workList.threshold){
        return false;
    } else {
        return true;
    }

}


__device__ void waitForTicket(const unsigned int P, const Ticket number, WorkListPeeling workList) {
	while (workList.tickets[P] != number)
	{
		backoff();
	}
}

__device__ bool ensureDequeue(WorkListPeeling workList){
	int Num = atomicOr(workList.count,0);
	bool ensurance = false;
	while (!ensurance && Num > 0) {
		if (atomicSub(workList.count, 1) > 0) {
			ensurance = true;
		}
		else {
			Num = atomicAdd(workList.count, 1) + 1;
		}
	}

	return ensurance;
}

__device__ bool ensureEnqueue(WorkListPeeling workList){
	int Num = atomicOr(workList.count,0);
	bool ensurance = false;
	while (!ensurance && Num < (int)workList.size)
	{
		if (atomicAdd(workList.count, 1) < (int)workList.size)
		{
			ensurance = true;
		}
		else 
		{
			Num = atomicSub(workList.count, 1) - 1;
		}
	}
	
	return ensurance;
}

__device__ void readData(int8_t* Xset, int32_t* vertexDegrees, uint32_t * graphSize, uint32_t* sumDegrees, uint32_t* numBranches, uint32_t* numX, int32_t* sumDegreesX, WorkListPeeling workList, uint32_t vertexNum){	
	__shared__ unsigned int P;
	unsigned int Pos;
	if (threadIdx.x==0){
        Pos = atomicAdd(head(const_cast<HT*>(workList.head_tail)), 1);
        P = Pos % workList.size;
        waitForTicket(P, 2 * (Pos / workList.size) + 1,workList);
	}
	__syncthreads();

	for(uint32_t vertex = threadIdx.x; vertex < vertexNum; vertex += blockDim.x) {
		vertexDegrees[vertex] = workList.listD[(long long)P * (long long)vertexNum + (long long)vertex];
        Xset[vertex] = workList.listX[(long long)P * (long long)vertexNum +(long long) vertex];
	}

    if(threadIdx.x == 0){
        *graphSize = workList.listGraphSize[P];
        *sumDegrees = workList.listSumDegrees[P];
        *numBranches = workList.listNumBranches[P];
        *numX = workList.listNumX[P];
		*sumDegreesX = workList.listSumDegreesX[P];
    }
	__syncthreads();
	if (threadIdx.x==0){
	    workList.tickets[P] = 2 * ((long long)(Pos + workList.size) / workList.size);
	}
}


__device__ void putData(uint32_t* numD, uint32_t* sumDegreesD, int8_t* D, int8_t* Xset, int32_t* vertexDegrees, uint32_t* graphSize, uint32_t* sumDegrees, uint32_t* numBranches, uint32_t* numX, int32_t* sumDegreesX, WorkListPeeling workList, uint32_t vertexNum){
	__shared__ unsigned int P;
	unsigned int Pos;
	unsigned int B;
	if (threadIdx.x==0){
        Pos = atomicAdd(tail(const_cast<HT*>(workList.head_tail)), 1);
        P = Pos % workList.size;
        B = 2 * (Pos /workList.size);
        waitForTicket(P, B, workList);
	}
	
	
	__syncthreads();
	for(unsigned int i = threadIdx.x; i < vertexNum; i += blockDim.x) {
		workList.listD[(long long)(P)*(long long)(vertexNum) + i] = vertexDegrees[i];
		workList.listX[(long long)(P)*(long long)(vertexNum) + i] = D[i] ? 1 : Xset[i];
		D[i] = 0;
	}
	__syncthreads();

	if(threadIdx.x == 0) {
		
		workList.listGraphSize[P] = *graphSize;
        workList.listSumDegrees[P] = *sumDegrees;
        workList.listNumBranches[P] = *numBranches - *numD;
        workList.listNumX[P] = *numX + *numD + 1;
		workList.listSumDegreesX[P] = *sumDegreesX + *sumDegreesD;
	}
	__threadfence();
	__syncthreads();
	if (threadIdx.x==0){
		workList.tickets[P] = B + 1;
		atomicAdd(&workList.counter->numEnqueued,1);
	}
}

__device__ inline bool enqueue(uint32_t* numD, uint32_t* sumDegreesD, int8_t* D, int8_t* Xset, int32_t* vertexDegrees, uint32_t* graphSize, uint32_t* sumDegrees, uint32_t* numBranches, uint32_t* numX, int32_t* sumDegreesX, WorkListPeeling workList, uint32_t vertexNum){
	__shared__  bool writeData;
	if (threadIdx.x==0){
		writeData = ensureEnqueue(workList);
	}

	__syncthreads();
	
	if (writeData)
	{
		putData(numD, sumDegreesD, D, Xset, vertexDegrees, graphSize, sumDegrees, numBranches, numX, sumDegreesX, workList, vertexNum);
	}
	
	return writeData;
}

__device__ inline bool dequeue(int8_t* Xset, int32_t* vertexDegrees, uint32_t* graphSize, uint32_t* sumDegrees, uint32_t* numBranches, uint32_t* numX, int32_t* sumDegreesX, WorkListPeeling workList, uint32_t vertexNum){	
	unsigned int expoBackOff = 0;

	__shared__  bool isWorkDone;
	if (threadIdx.x==0){
		isWorkDone = false;
		atomicAdd(&workList.counter->numWaiting,1);
	}
	__syncthreads();

	__shared__  bool hasData;
	while (!isWorkDone) {

		if (threadIdx.x==0){
			hasData = ensureDequeue(workList);
		}
		__syncthreads();

		if (hasData){
			readData(Xset, vertexDegrees, graphSize, sumDegrees, numBranches, numX, sumDegreesX, workList, vertexNum);
			if (threadIdx.x==0){
				Counter tempCounter;
				tempCounter.numWaiting = -1;
				tempCounter.numEnqueued = -2;
				atomicAdd(&workList.counter->combined,tempCounter.combined);
			}
			return true;
		}

		if (threadIdx.x==0){
			Counter tempCounter;
			tempCounter.combined = atomicOr(&workList.counter->combined,0);
			if (tempCounter.numWaiting==gridDim.x && tempCounter.numEnqueued==0){
				isWorkDone=true;
			}
		}

		__syncthreads();
		sleepBWD(expoBackOff++);
	}
	return false;
}

WorkListPeeling allocateWorkListPeeling(uint32_t vertexNum, Config config, uint32_t numBlocks){
	WorkListPeeling workList;
	workList.size = config.globalListSize;
	workList.threshold = config.globalListThreshold * workList.size;

    volatile int8_t* listX_d;
    volatile int32_t* listD_d;
    volatile uint32_t* listGraphSize_d;
    volatile uint32_t* listSumDegrees_d;
    volatile uint32_t* listNumBranches_d;
    volatile uint32_t* listNumX_d;
	volatile int32_t* listSumDegreesX_d;

	volatile Ticket *tickets_d;
	HT *head_tail_d;
	int* count_d;
	Counter * counter_d;
	cudaMalloc((void**) &listX_d, (vertexNum) * sizeof(int8_t) * workList.size);
	cudaMalloc((void**) &listD_d, (vertexNum) * sizeof(int32_t) * workList.size);
    cudaMalloc((void**) &listGraphSize_d, sizeof(uint32_t) * workList.size);
    cudaMalloc((void**) &listSumDegrees_d, sizeof(uint32_t) * workList.size);
    cudaMalloc((void**) &listNumBranches_d, sizeof(uint32_t) * workList.size);
    cudaMalloc((void**) &listNumX_d, sizeof(uint32_t) * workList.size);
	cudaMalloc((void**) &listSumDegreesX_d, sizeof(int32_t) * workList.size);
	cudaMalloc((void**) &tickets_d, sizeof(Ticket) * workList.size);
	cudaMalloc((void**) &head_tail_d, sizeof(HT));
	cudaMalloc((void**) &count_d, sizeof(int));
	cudaMalloc((void**) &counter_d, sizeof(Counter));
	
	workList.listX = listX_d;
	workList.listD = listD_d;
    workList.listGraphSize = listGraphSize_d;
    workList.listSumDegrees = listSumDegrees_d;
    workList.listNumBranches = listNumBranches_d;
    workList.listNumX = listNumX_d;
	workList.listSumDegreesX = listSumDegreesX_d;
	workList.tickets = tickets_d;
	workList.head_tail = head_tail_d;
	workList.count = count_d;
	workList.counter = counter_d;

	HT head_tail = 0x0ULL;
	Counter counter;
	counter.combined = 0;
	cudaMemcpy(head_tail_d,&head_tail,sizeof(HT),cudaMemcpyHostToDevice);
	cudaMemset((void*)&tickets_d[0], 0, workList.size * sizeof(Ticket));
	cudaMemset(count_d, 0, sizeof(int));
	cudaMemcpy(counter_d, &counter ,sizeof(Counter),cudaMemcpyHostToDevice);

	return workList;
}

void cudaFreeWorkListPeeling(WorkListPeeling workList){
	cudaFree((void*)workList.listX);
    cudaFree((void*)workList.listD);
    cudaFree((void*)workList.listGraphSize);
    cudaFree((void*)workList.listSumDegrees);
    cudaFree((void*)workList.listNumBranches);
    cudaFree((void*)workList.listNumX);
	cudaFree((void*)workList.listSumDegreesX);	
    cudaFree(workList.head_tail);
	cudaFree(workList.counter);
	cudaFree(workList.count);
}


#endif