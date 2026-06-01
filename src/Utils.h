#ifndef AUX_H
#define AUX_H
#include "CSRGraph.h"
#include "config.h"
void setBlockDimAndUseGlobalMemory_construction(Config &config, CSRGraph graph, int maxSharedMemPerSM, long long maxGlobalMemory, int maxNumThreadsPerSM, int maxThreadsPerBlock, int numOfMultiProcessors, int UB);
void setBlockDimAndUseGlobalMemory_peeling(Config &config, CSRGraph graph, int maxSharedMemPerSM, long long maxGlobalMemory, int maxNumThreadsPerSM, int maxThreadsPerBlock, int numOfMultiProcessors, int LB);
void printNodesSeq(Config config, uint64_t num_nodes);
#endif