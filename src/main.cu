#include "libraries.h"
#include "CSRGraph.h"
#include "QClique.h"
#include "CSRGraphRep.cuh"
#include "HelperFunctions_d.cuh"
#include "config.h"
#include "Utils.h"
#include "Counters.cuh"
#include "GlobalWorkList.cuh"
#include "GlobalWorkListPeeling.cuh"
#include "LocalStacks.cuh"


#define CUDA_CHECK(call) do {                                   \
  cudaError_t err = (call);                                     \
  if (err != cudaSuccess) {                                     \
    std::cerr << "CUDA error: " << cudaGetErrorString(err)      \
              << " in " << #call << "\n";                       \
    std::exit(1);                                               \
  }                                                             \
} while (0)


int main(int argc, char *argv[]){
    Config config = parseArgs(argc,argv);
    printf("\nGraph file: %s\n",config.graphFileName);
    double gamma;
    CSRGraph graph = createCSRGraphFromFile(config.graphFileName);
    gamma = config.g;
    printf("Gamma: %f\n",gamma);
    std::cout<<"Graph size: "<<graph.vertexNum<<std::endl;
    std::chrono::time_point<std::chrono::system_clock> begin, end;
    std::chrono::duration<double> elapsed_seconds_max;
    
    std::chrono::time_point<std::chrono::system_clock> begin_lb_peel, end_lb_peel, begin_lb_cons, end_lb_cons;
    std::chrono::duration<double> elapsed_seconds_lb_peel, elapsed_seconds_lb_cons;
    
    
    uint32_t upperBound = newUB(graph, gamma);
    begin_lb_peel = std::chrono::high_resolution_clock::now();
    uint32_t initialLowerMin = LowerBoundMin(graph, gamma);
    end_lb_peel = std::chrono::high_resolution_clock::now();

    auto elapsed_ms_lb_peel =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            end_lb_peel - begin_lb_peel
        );

    begin_lb_cons = std::chrono::high_resolution_clock::now();
    uint32_t initialLowerMax = LowerBoundMax(graph, gamma);
    end_lb_cons = std::chrono::high_resolution_clock::now();

    auto elapsed_ms_lb_cons =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            end_lb_cons - begin_lb_cons
        );

    std::cout << "Initial Lower Bound (Greedy Peeling): "
            << initialLowerMin
            << "; computed in "
            << elapsed_ms_lb_peel.count()
            << " ms." << std::endl;

    std::cout << "Initial Lower Bound (Greedy Construction): "
            << initialLowerMax
            << "; computed in "
            << elapsed_ms_lb_cons.count()
            << " ms." << std::endl;
    
    uint32_t initialLower = std::max(initialLowerMin, initialLowerMax);
    double density = 2.0 * graph.edgeNum / (double)(graph.vertexNum * (graph.vertexNum-1));
    if(density >= gamma){
        std::cout<<"The whole graph is a quasi-clique."<<std::endl;
        graph.del();
        return 0;
    }
    #if !DISABLE_PEELING_BOUND
    if(initialPeelingUB(graph, gamma, initialLower+1)){
        std::cout<<"Quasi-clique size: "<<initialLower<<std::endl;
        std::cout<<"Optimistic Peeling Bound states that there is no better solution than the lower bound, so it is optimal."<<std::endl;
        graph.del();
        return 0;
    }
    #endif
    #if !DISABLE_RIBEIRO_BOUND
    if(upperBound == initialLower){
        std::cout<<"Quasi-clique size: "<<upperBound<<std::endl;
        std::cout<<"The lower bound is equal to the upper bound, so it is optimal."<<std::endl;
        graph.del();
        return 0;
    }
    #endif
    if(config.instance == HYBRID){
        if(initialLower > graph.vertexNum - (initialLower + 1)){
            config.instance = PEELING;
        }else{
            config.instance = CONSTRUCTION;
        }
    }
    std::cout<<"Upper bound: "<<upperBound<<std::endl;
    if(config.version == SEQUENTIAL){
        
        if(config.instance == PEELING){
            std::cout<<"Running Sequential Peeling Algorithm"<<std::endl;
            begin = std::chrono::system_clock::now();
            uint32_t solution = PeelingClique(graph, gamma, initialLower, config);
            end = std::chrono::system_clock::now();
            elapsed_seconds_max = end - begin;
            std::cout<<"Quasi-Clique size: "<<solution<<std::endl;
            std::cout<<"Time elapsed: "<<elapsed_seconds_max.count()<<std::endl;
        }else if(config.instance == CONSTRUCTION){
            std::cout<<"Running Sequential Construction Algorithm"<<std::endl;
            uint8_t* cFound = (uint8_t*)calloc(1, sizeof(uint8_t));         
            begin = std::chrono::system_clock::now();
            Permutation* solution = QuasiClique(graph, gamma, upperBound, cFound, config);        
            end = std::chrono::system_clock::now();
            elapsed_seconds_max = end - begin; 
            std::cout<<"Quasi-Clique size: "<<solution->v.size()<<std::endl;
            std::cout<<"Time elapsed: "<<elapsed_seconds_max.count()<<std::endl;
            delete solution;
            free(cFound);
        }       
    }else{

        // Collecting device properties
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        int deviceCount = 0;
        CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
        if (deviceCount == 0) {
            std::cerr << "No CUDA devices found.\n";
            return 1;
        }
        int dev = 0;
        CUDA_CHECK(cudaSetDevice(dev));
        CUDA_CHECK(cudaFree(0)); // init context
        int numSMs = 0, maxThreadsPerSM = 0, maxThreadsPerBlock = 0, maxBlocksPerSM = 0, maxSharedMemPerMultiProcessor = 0, maxConstantMem = 0;
        long long maxGlobalMemory = prop.totalGlobalMem;
        CUDA_CHECK(cudaDeviceGetAttribute(&maxThreadsPerBlock,cudaDevAttrMaxThreadsPerBlock,dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&maxThreadsPerSM, cudaDevAttrMaxThreadsPerMultiProcessor, dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&maxSharedMemPerMultiProcessor, cudaDevAttrMaxSharedMemoryPerMultiprocessor,dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&maxBlocksPerSM, cudaDevAttrMaxBlocksPerMultiprocessor,dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&maxConstantMem, cudaDevAttrTotalConstantMemory, dev));

        // Allocating device graph
        CSRGraph graph_d = allocateGraph(graph, gamma);

        // Configuring resources        
        cudaFuncAttributes attr;
        if(config.instance == CONSTRUCTION){
            cudaFuncGetAttributes(&attr, GlobalWorkList_global_kernel);
            setBlockDimAndUseGlobalMemory_construction(config, graph, maxSharedMemPerMultiProcessor, maxGlobalMemory, maxThreadsPerSM, maxThreadsPerBlock, numSMs, upperBound);
        }else if(config.instance == PEELING){
            cudaFuncGetAttributes(&attr, GlobalWorkList_peeling_kernel);
            setBlockDimAndUseGlobalMemory_peeling(config, graph, maxSharedMemPerMultiProcessor, maxGlobalMemory, maxThreadsPerSM, maxThreadsPerBlock, numSMs, initialLower);
        }
        int numThreadsPerBlock = config.blockDim;
        int numBlocksPerSm; 
        
        if(config.instance == CONSTRUCTION){
            if(config.globalListSize == 0){
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocksPerSm, LocalStacks_global_kernel, numThreadsPerBlock, 0);
            }else{
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocksPerSm, GlobalWorkList_global_kernel, numThreadsPerBlock, 0);
            }
        }else if(config.instance == PEELING){
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocksPerSm, GlobalWorkList_peeling_kernel, numThreadsPerBlock, 0);
        }
        
        
        unsigned int tempNumBlocks;
        if(config.numBlocks){
            tempNumBlocks = config.numBlocks;
        } else {
            tempNumBlocks = numBlocksPerSm*numSMs;
            config.numBlocks = tempNumBlocks;
        }
        int numBlocks = tempNumBlocks;

        uint32_t* upperBound_d;
        cudaMalloc((void**) &upperBound_d, sizeof(uint32_t));
        cudaMemcpy(upperBound_d, &upperBound, sizeof(uint32_t), cudaMemcpyHostToDevice);

        if(config.instance == CONSTRUCTION){
            std::cout<<"Running Parallel Construction Algorithm"<<std::endl;
            // Allocating device stacks
            Stacks stacks_d = allocateStacks(graph.vertexNum, numBlocks, upperBound);

            // Allocating device worklist if needed
            WorkList workList_d;     
            if(config.version == HYBRID){
                workList_d =  allocateWorkList(graph.vertexNum, config, numBlocks);
            }

            // Allocating other device memory
            uint32_t* maximum;        
            uint8_t* globalMemVertices;
            uint32_t* globalMem;
            
            
            uint64_t unsigned_int_mem = 0, uint8_t_mem = 0;
            
            uint8_t_mem = graph.vertexNum * numBlocks;
            unsigned_int_mem = (graph.vertexNum + 2 * upperBound) * numBlocks;
            cudaMalloc((void**) &globalMemVertices, sizeof(uint8_t) * uint8_t_mem);
            cudaMalloc((void**) &globalMem, sizeof(uint32_t) * unsigned_int_mem);
            cudaMalloc((void**) &maximum, sizeof(uint32_t));            
            cudaMemset((void*) globalMemVertices, 0, sizeof(uint8_t) * uint8_t_mem);
            cudaMemset((void*) globalMem, 0, sizeof(uint32_t) * unsigned_int_mem);                   
            cudaMemcpy(maximum, &initialLower, sizeof(uint32_t), cudaMemcpyHostToDevice);
            

            printf("numSMs = %d\n\n", numSMs);
            printf("maxThreadsPerSM = %d\n\n", maxThreadsPerSM);
            
            unsigned long long * NODES_PER_SM_d;
            Counters* counters_d;
            #if USE_COUNTERS
                cudaMalloc((void**)&counters_d, numBlocks*sizeof(Counters));
                unsigned long long * NODES_PER_SM;
                NODES_PER_SM = (unsigned long long *)malloc(sizeof(unsigned long long)*numSMs);
                for (unsigned int i = 0;i<numSMs;++i){
                    NODES_PER_SM[i]=0;
                }
                cudaMalloc((void**)&NODES_PER_SM_d, numSMs*sizeof(unsigned long long));
                cudaMemcpy(NODES_PER_SM_d, NODES_PER_SM, numSMs*sizeof(unsigned long long), cudaMemcpyHostToDevice);
            #endif

            cudaEvent_t start, stop;
            cudaDeviceSynchronize();
            cudaEventCreate(&start);
            cudaEventCreate(&stop);
            // Launching kernel
            if(config.globalListSize == 0){
                cudaEventRecord(start);
                LocalStacks_global_kernel<<<numBlocks, numThreadsPerBlock>>>(stacks_d, graph_d, maximum, globalMemVertices, globalMem, upperBound_d, NODES_PER_SM_d);
            }else if(config.version == HYBRID){
                cudaEventRecord(start);     
                GlobalWorkList_global_kernel<<<numBlocks, numThreadsPerBlock>>>(stacks_d, maximum, workList_d, graph_d, globalMemVertices, globalMem, upperBound_d, counters_d, NODES_PER_SM_d);
            }
            
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            cudaError_t err = cudaDeviceSynchronize();
            if (err != cudaSuccess) {
                std::cerr << "CUDA error after kernel launch: " << cudaGetErrorString(err) << "\n";
                return 1;
            }

            // Retrieving results
            uint32_t solution = 0;
            cudaMemcpy(&solution, maximum, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            std::cout<<"Quasi-Clique size: "<<solution<<std::endl;
            float milliseconds = 0;
            cudaEventElapsedTime(&milliseconds, start, stop);
            printf("Elapsed time: %fms \n", milliseconds);

            // Cleaning up
            #if USE_COUNTERS
                printCountersInFile(config,counters_d,numBlocks);
                printNodesPerSM(config,NODES_PER_SM_d,numSMs);
                free(NODES_PER_SM);
                cudaFree(NODES_PER_SM_d);
                cudaFree(counters_d);
            #endif
            cudaFreeGraph(graph_d);
            cudaFreeStacks(stacks_d);
            cudaFree(maximum);
            cudaFree(counters_d);
            if(config.version == HYBRID){
                cudaFreeWorkList(workList_d);     
            }  
            cudaFree(globalMemVertices);
            cudaFree(globalMem);
        }else if(config.instance == PEELING){
            
            std::cout<<"Running Parallel Peeling Algorithm"<<std::endl;

            // Allocating device stacks
            PeelingStacks stacks_d = allocatePeelingStacks(graph.vertexNum, numBlocks, initialLower);

            // Allocating device worklist if needed
            WorkListPeeling workList_d;     
            if(config.version == HYBRID){
                workList_d =  allocateWorkListPeeling(graph.vertexNum, config, numBlocks);
            }
            
            // Allocating other device memory
            uint32_t* maximum;        
            int8_t* globalMemX;
            int32_t* globalMemVertices;
            uint32_t* upperBound_d;
            uint32_t* lb_d;
            
            std::cout<<"Launching "<<numBlocks<<" blocks with "<<numThreadsPerBlock<<" threads per block"<<std::endl;
                        
            uint64_t int8_mem = (graph.vertexNum+1) * numBlocks * 2;
            uint64_t int_mem = (long long)(graph.vertexNum) * 3 * numBlocks;
            cudaMalloc((void**) &globalMemX, sizeof(int8_t) * int8_mem);
            cudaMalloc((void**) &globalMemVertices, sizeof(int32_t) * int_mem);
            cudaMemset((void*) globalMemX, 0, sizeof(int8_t) * int8_mem);
            cudaMemset((void*) globalMemVertices, 0, sizeof(int32_t) * int_mem);
                
            
            
            cudaMalloc((void**) &upperBound_d, sizeof(uint32_t));
            cudaMalloc((void**) &maximum, sizeof(uint32_t));
            cudaMalloc((void**) &lb_d, sizeof(uint32_t));
            
            cudaMemcpy(upperBound_d, &upperBound, sizeof(uint32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(maximum, &initialLower, sizeof(uint32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(lb_d, &initialLower, sizeof(uint32_t), cudaMemcpyHostToDevice);

            //Shared Memory Debugging

            
            printf("numSMs = %d\n\n", numSMs);
            printf("maxThreadsPerSM = %d\n\n", maxThreadsPerSM);

            unsigned long long * NODES_PER_SM_d;
            CountersPeeling* counters_d;
            #if USE_COUNTERS
                cudaMalloc((void**)&counters_d, numBlocks*sizeof(CountersPeeling));
                unsigned long long * NODES_PER_SM;
                NODES_PER_SM = (unsigned long long *)malloc(sizeof(unsigned long long)*numSMs);
                for (unsigned int i = 0;i<numSMs;++i){
                    NODES_PER_SM[i]=0;
                }
                cudaMalloc((void**)&NODES_PER_SM_d, numSMs*sizeof(unsigned long long));
                cudaMemcpy(NODES_PER_SM_d, NODES_PER_SM, numSMs*sizeof(unsigned long long), cudaMemcpyHostToDevice);
            #endif

            cudaEvent_t start, stop;
            cudaDeviceSynchronize();
            cudaEventCreate(&start);
            cudaEventCreate(&stop);
            // Launching kernel
        
            if(config.version == HYBRID){
                cudaEventRecord(start);     
                GlobalWorkList_peeling_kernel<<<numBlocks, numThreadsPerBlock>>>(stacks_d, gamma, maximum, lb_d, upperBound_d, workList_d, graph_d, globalMemVertices, globalMemX, counters_d, NODES_PER_SM_d);
            }
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            cudaError_t err = cudaDeviceSynchronize();
            if (err != cudaSuccess) {
                std::cerr << "CUDA error after kernel launch: " << cudaGetErrorString(err) << "\n";
                return 1;
            }
           
            // Retrieving results
            uint32_t solution = 0;
            cudaMemcpy(&solution, maximum, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            std::cout<<"Quasi-Clique size: "<<solution<<std::endl;
            float milliseconds = 0;
            cudaEventElapsedTime(&milliseconds, start, stop);
            printf("Elapsed time: %fms \n", milliseconds);

            #if USE_COUNTERS
                printCountersInFile(config,counters_d,numBlocks);
                printNodesPerSM_P(config,NODES_PER_SM_d,numSMs);
                free(NODES_PER_SM);
                cudaFree(NODES_PER_SM_d);
                cudaFree(counters_d);
            #endif
            cudaFreeGraph(graph_d);
            cudaFreePeelingStacks(stacks_d);
            cudaFree(maximum);
            cudaFree(counters_d);
            if(config.version == HYBRID){
                cudaFreeWorkListPeeling(workList_d);     
            }  

            cudaFree(globalMemVertices);
            cudaFree(globalMemX);
            cudaFree(upperBound_d);
            cudaFree(lb_d);
        }
        cudaFree(upperBound_d);

    }
    graph.del();
    
    
    
    return 0;
}
