#include "Utils.h"
#define MIN(a, b) (((a) < (b)) ? (a) : (b))
#define MAX(a, b) (((a) > (b)) ? (a) : (b))


void setBlockDimAndUseGlobalMemory_construction(Config &config, CSRGraph graph, int maxSharedMemPerSM, long long maxGlobalMemory, int maxNumThreadsPerSM, int maxThreadsPerBlock, int numOfMultiProcessors, int UB)
{
    int thresholdBlocksNum = maxNumThreadsPerSM*numOfMultiProcessors/maxThreadsPerBlock;
    if (config.numBlocks) {
        if ((maxNumThreadsPerSM*numOfMultiProcessors/64) < config.numBlocks) {
            fprintf(stderr, "\nPlease choose numBlocks less than or equal to : %d\n", maxNumThreadsPerSM*numOfMultiProcessors/64);
            exit(0);
        }
    }
    if (config.blockDim) {
        if (config.blockDim<64 || config.blockDim>maxThreadsPerBlock) {
             fprintf(stderr, "\nPlease choose an appropriate blockDim between : 64 and %d\n", maxThreadsPerBlock);
            exit(0);
        }
    }
    
	long long numBlocks = (maxNumThreadsPerSM / maxThreadsPerBlock) * numOfMultiProcessors;

	if (config.numBlocks)
	{
        if (config.blockDim) {
            uint32_t maxNumBlocksForThisDim = (maxNumThreadsPerSM/config.blockDim)*numOfMultiProcessors;
            if (maxNumBlocksForThisDim<config.numBlocks || (maxNumBlocksForThisDim/config.numBlocks)>=2) {
                fprintf(stderr, "\nPlease choose an appropriate combination for numBlocks and blockDim.\n");
                exit(0);
            }
        }
		numBlocks = (long long)config.numBlocks;
	}
    
    

	long long minStackSize;
	if (config.blockDim && !config.numBlocks)
	{
		numBlocks = (maxNumThreadsPerSM / config.blockDim) * numOfMultiProcessors;
		minStackSize = (
            (long long)(UB)*(
                (long long)(graph.vertexNum)*(long long)sizeof(uint32_t)
                + (long long)(graph.vertexNum)*(long long)sizeof(uint8_t)
                + (long long)(4)*(long long)sizeof(uint32_t)
            )
        )*(long long)numBlocks;
	}
	else
	{
		minStackSize = (
            (long long)(UB)*(
                (long long)(graph.vertexNum)*(long long)sizeof(uint32_t)
                + (long long)(graph.vertexNum)*(long long)sizeof(uint8_t)
                + (long long)(4)*(long long)sizeof(uint32_t)
            )
        )*(long long)numBlocks;
	}

	long long globalListSize;
	if (config.version == PARALLEL)
	{
        if (config.globalListSize>-1) {
            globalListSize = (long long)config.globalListSize * ((long long)(graph.vertexNum)*(long long)sizeof(uint32_t) + (long long)(graph.vertexNum)*(long long)sizeof(uint8_t) + (long long)(4)*(long long)sizeof(uint32_t));
        } else {
            globalListSize = (long long)524288 * ((long long)(graph.vertexNum)*(long long)sizeof(uint32_t) + (long long)(graph.vertexNum)*(long long)sizeof(uint8_t) + (long long)(4)*(long long)sizeof(uint32_t));
        }
	}
	else
	{
		globalListSize = 0;
	}

	long long consumedGlobalMem = (long long)(1024 * 1024 * 1024 * 2.5) + globalListSize;
	long long availableGlobalMem = maxGlobalMemory - consumedGlobalMem;

	long long maxNumBlocksGlobalMem =
        MIN((long long)availableGlobalMem / (
            (long long)(UB)*(
                (long long)(graph.vertexNum)*(long long)sizeof(uint32_t)
                + (long long)(graph.vertexNum)*(long long)sizeof(uint8_t)
                + (long long)(4)*(long long)sizeof(uint32_t)
            )
        ), maxNumThreadsPerSM * numOfMultiProcessors / 64);

	if ((long long)(consumedGlobalMem + minStackSize) > maxGlobalMemory && maxNumBlocksGlobalMem<1)
	{
        if (config.globalListSize>-1) {
            if (config.globalListSize>0) {
                fprintf(stderr, "\nPlease choose a WorkList Size smaller than : %d \n", config.globalListSize);
            } else {
                fprintf(stderr, "\nCan't fit in current GPU memory!\n");
            }
            exit(0);
        }
	}
    
    if ((long long)(consumedGlobalMem + minStackSize) > maxGlobalMemory)
	{
        if (config.globalListSize>-1) {
            config.numBlocks = maxNumBlocksGlobalMem;
        } else {
            
            bool customizedVersion = false;

            if (config.numBlocks) {
                // reduces worklist till numBlocks fits
                long long tempAvailableGlobalMem;
                long long tempMaxNumBlocksGlobalMem;
                long long tempGlobalListSize;
                config.globalListSize = 524288;
                while (maxNumBlocksGlobalMem<config.numBlocks && config.globalListSize>1) {
                    tempGlobalListSize = globalListSize/2;
                    tempAvailableGlobalMem = availableGlobalMem + tempGlobalListSize;
                    tempMaxNumBlocksGlobalMem = (long long)tempAvailableGlobalMem /(
                                                    (long long)(UB)*(
                                                        (long long)(graph.vertexNum)*(long long)sizeof(uint32_t)
                                                        + (long long)(graph.vertexNum)*(long long)sizeof(uint8_t)
                                                        + (long long)(4)*(long long)sizeof(uint32_t)
                                                    )
                                                );
                    availableGlobalMem = tempAvailableGlobalMem;
                    maxNumBlocksGlobalMem = tempMaxNumBlocksGlobalMem;
                    globalListSize = tempGlobalListSize;
                    config.globalListSize = config.globalListSize/2;
                }

                if (maxNumBlocksGlobalMem<1) {                    
                    fprintf(stderr, "\nCan't fit in current GPU memory!\n");                    
                    exit(0);
                } else if (maxNumBlocksGlobalMem<config.numBlocks) {
                    config.numBlocks = maxNumBlocksGlobalMem;
                }
                customizedVersion = true;

            } else if (config.blockDim) {
                long long tempAvailableGlobalMem;
                long long tempMaxNumBlocksGlobalMem;
                long long tempGlobalListSize;
                config.globalListSize = 524288;
                while (maxNumBlocksGlobalMem<numBlocks && config.globalListSize>1) {
                    tempGlobalListSize = globalListSize/2;
                    tempAvailableGlobalMem = availableGlobalMem + tempGlobalListSize;
                    tempMaxNumBlocksGlobalMem = (long long)tempAvailableGlobalMem /(
                                                    (long long)(UB)*(
                                                        (long long)(graph.vertexNum)*(long long)sizeof(uint32_t)
                                                        + (long long)(graph.vertexNum)*(long long)sizeof(uint8_t)
                                                        + (long long)(4)*(long long)sizeof(uint32_t)
                                                    )
                                                );
                    availableGlobalMem = tempAvailableGlobalMem;
                    maxNumBlocksGlobalMem = tempMaxNumBlocksGlobalMem;
                    globalListSize = tempGlobalListSize;
                    config.globalListSize = config.globalListSize/2;
                }

                if (maxNumBlocksGlobalMem<1) {
                    fprintf(stderr, "\nCan't fit in current GPU memory!\n");
                    exit(0);
                } else if (maxNumBlocksGlobalMem<numBlocks) {
                    config.numBlocks = maxNumBlocksGlobalMem;
                }
                customizedVersion = true;
            }

            if (!customizedVersion) {
                long long tempAvailableGlobalMem;
                long long tempMaxNumBlocksGlobalMem;
                long long tempGlobalListSize;
                config.globalListSize = 524288;
                while (maxNumBlocksGlobalMem<thresholdBlocksNum && config.globalListSize>0) {
                    tempGlobalListSize = globalListSize/2;
                    tempAvailableGlobalMem = availableGlobalMem + tempGlobalListSize;
                    tempMaxNumBlocksGlobalMem = (long long)tempAvailableGlobalMem /(
                                                    (long long)(UB)*(
                                                        (long long)(graph.vertexNum)*(long long)sizeof(uint32_t)
                                                        + (long long)(graph.vertexNum)*(long long)sizeof(uint8_t)
                                                        + (long long)(4)*(long long)sizeof(uint32_t)
                                                    )
                                                );
                    if ((tempMaxNumBlocksGlobalMem<2)
                        || (tempMaxNumBlocksGlobalMem>maxNumBlocksGlobalMem+0.1*maxNumBlocksGlobalMem))
                    {
                        availableGlobalMem = tempAvailableGlobalMem;
                        maxNumBlocksGlobalMem = tempMaxNumBlocksGlobalMem;
                        globalListSize = tempGlobalListSize;
                        config.globalListSize = config.globalListSize/2;
                    } else {
                        break;
                    }
                }

                if (maxNumBlocksGlobalMem<1) {
                    fprintf(stderr, "\nCan't fit in current GPU memory!\n");
                    exit(0);
                } else if (maxNumBlocksGlobalMem<thresholdBlocksNum) {
                    config.numBlocks = maxNumBlocksGlobalMem;
                }
            }
        }
	}
    
    if (config.globalListSize == -1) {
        config.globalListSize = 524288;
    }

    long long minBlockDimGlobalMem;
    minBlockDimGlobalMem = maxNumThreadsPerSM * numOfMultiProcessors / maxNumBlocksGlobalMem;
    minBlockDimGlobalMem = pow(2, floor(log2((double)minBlockDimGlobalMem)));
    long long minBlockDim = MIN(1024, minBlockDimGlobalMem);
    
    for (long long i = 64; i < 1024; i *= 2)
	{
		if (maxNumThreadsPerSM * numOfMultiProcessors / i <= maxNumBlocksGlobalMem)
		{
			minBlockDim = i;
			break;
		}
	}
    uint32_t maxNumBlocks = maxNumThreadsPerSM*numOfMultiProcessors / minBlockDim;
    if (maxNumBlocks>thresholdBlocksNum && maxNumBlocksGlobalMem<maxNumBlocks) {
        minBlockDim*=2;
        maxNumBlocks = maxNumThreadsPerSM*numOfMultiProcessors / minBlockDim;
    }
    maxNumBlocks = MIN(maxNumBlocks, maxNumBlocksGlobalMem);

    printf("globalListSize = %d\n", config.globalListSize);
    printf("maxNumBlocksGlobalMem = %lld\n",maxNumBlocksGlobalMem);
    printf("minBlockDim = %lld\n",minBlockDim);
    printf("maxNumBlocks = %d\n",maxNumBlocks);

	long long optimalBlockDim = minBlockDim;
	

	printf("\nOptimal BlockDim : %lld\n", optimalBlockDim);
	fflush(stdout);

	if (config.blockDim==0)
	{
        if (config.numBlocks) {
            config.blockDim = maxNumThreadsPerSM*numOfMultiProcessors / config.numBlocks;
            config.blockDim = pow(2, floor(log2((double)config.blockDim)));
            config.blockDim = MIN(1024, config.blockDim);
            if (config.blockDim < minBlockDim || config.numBlocks>maxNumBlocks)
            {
                fprintf(stderr, "\nPlease choose numBlocks less than or equal to : %d\n", maxNumBlocks);
                exit(0);
            }
        } else {
            config.blockDim = optimalBlockDim;
        }
	} 
    else if (config.blockDim < minBlockDim)
    {
        fprintf(stderr, "\nPlease choose a BlockDim greater than or equal to : %lld\n", minBlockDim);
        exit(0);
    }

}


void setBlockDimAndUseGlobalMemory_peeling(Config &config, CSRGraph graph, int maxSharedMemPerSM, long long maxGlobalMemory, int maxNumThreadsPerSM, int maxThreadsPerBlock, int numOfMultiProcessors, int LB)
{
    int thresholdBlocksNum = maxNumThreadsPerSM*numOfMultiProcessors/maxThreadsPerBlock;
    if (config.numBlocks) {
        if ((maxNumThreadsPerSM*numOfMultiProcessors/64) < config.numBlocks) {
            fprintf(stderr, "\nPlease choose numBlocks less than or equal to : %d\n", maxNumThreadsPerSM*numOfMultiProcessors/64);
            exit(0);
        }
    }
    if (config.blockDim) {
        if (config.blockDim<64 || config.blockDim>maxThreadsPerBlock) {
            fprintf(stderr, "\nPlease choose an appropriate blockDim between : %d and %d\n",64, maxThreadsPerBlock);
            exit(0);
        }
    }
    
	long long numBlocks = (maxNumThreadsPerSM / maxThreadsPerBlock) * numOfMultiProcessors;

	if (config.numBlocks)
	{
        if (config.blockDim) {
            uint32_t maxNumBlocksForThisDim = (maxNumThreadsPerSM/config.blockDim)*numOfMultiProcessors;
            if (maxNumBlocksForThisDim<config.numBlocks || (maxNumBlocksForThisDim/config.numBlocks)>=2) {
                fprintf(stderr, "\nPlease choose an appropriate combination for numBlocks and blockDim.\n");
                exit(0);
            }
        }
		numBlocks = (long long)config.numBlocks;
	}
    
    long long tree_depth = graph.vertexNum - (LB+1);
	long long minStackSize;
	if (config.blockDim && !config.numBlocks)
	{
		numBlocks = (maxNumThreadsPerSM / config.blockDim) * numOfMultiProcessors;
		minStackSize = (
            (long long)(tree_depth)*(
                (long long)(graph.vertexNum)*(long long)sizeof(int32_t)
                + (long long)(graph.vertexNum)*(long long)sizeof(int8_t)
                + (long long)(5)*(long long)sizeof(uint32_t)
            )
        )*(long long)numBlocks;
	}
	else
	{
		minStackSize = (
            (long long)(tree_depth)*(
                (long long)(graph.vertexNum)*(long long)sizeof(int32_t)
                + (long long)(graph.vertexNum)*(long long)sizeof(int8_t)
                + (long long)(5)*(long long)sizeof(uint32_t)
            )
        )*(long long)numBlocks;
	}

	long long globalListSize;
	if (config.version == PARALLEL)
	{
        if (config.globalListSize>-1) {
            globalListSize = (long long)config.globalListSize * ((long long)(graph.vertexNum)*(long long)sizeof(int32_t) + (long long)(graph.vertexNum)*(long long)sizeof(int8_t) + (long long)(5)*(long long)sizeof(uint32_t));
        } else {
            globalListSize = (long long)524288 * ((long long)(graph.vertexNum)*(long long)sizeof(int32_t) + (long long)(graph.vertexNum)*(long long)sizeof(int8_t) + (long long)(5)*(long long)sizeof(uint32_t));
        }
	}
	else
	{
		globalListSize = 0;
	}

	long long consumedGlobalMem = (long long)(1024 * 1024 * 1024 * 2.5) + globalListSize;
	long long availableGlobalMem = maxGlobalMemory - consumedGlobalMem;
    
	long long maxNumBlocksGlobalMem =
        MIN((long long)availableGlobalMem / (
            (long long)(tree_depth)*(
                (long long)(graph.vertexNum)*(long long)sizeof(int32_t)
                + (long long)(graph.vertexNum)*(long long)sizeof(int8_t)
                + (long long)(5)*(long long)sizeof(uint32_t)
            )
        ), maxNumThreadsPerSM * numOfMultiProcessors / 64);
    
	if ((long long)(consumedGlobalMem + minStackSize) > maxGlobalMemory && maxNumBlocksGlobalMem<1)
	{
        if (config.globalListSize>-1) {
            if (config.globalListSize>0) {
                fprintf(stderr, "\nPlease choose a WorkList Size smaller than : %d \n", config.globalListSize);
            } else {
                fprintf(stderr, "\nCan't fit in current GPU memory!\n");
            }
            exit(0);
        }
	}
    
    if ((long long)(consumedGlobalMem + minStackSize) > maxGlobalMemory)
	{
        if (config.globalListSize>-1) {
            config.numBlocks = maxNumBlocksGlobalMem;
        } else {
            
            bool customizedVersion = false;

            if (config.numBlocks) {
                // reduces worklist till numBlocks fits
                long long tempAvailableGlobalMem;
                long long tempMaxNumBlocksGlobalMem;
                long long tempGlobalListSize;
                config.globalListSize = 524288;
                while (maxNumBlocksGlobalMem<config.numBlocks && config.globalListSize>1) {
                    tempGlobalListSize = globalListSize/2;
                    tempAvailableGlobalMem = availableGlobalMem + tempGlobalListSize;
                    tempMaxNumBlocksGlobalMem = (long long)tempAvailableGlobalMem /(
                                                    (long long)(tree_depth)*(
                                                        (long long)(graph.vertexNum)*(long long)sizeof(int32_t)
                                                        + (long long)(graph.vertexNum)*(long long)sizeof(int8_t)
                                                        + (long long)(5)*(long long)sizeof(uint32_t)
                                                    )
                                                );
                    availableGlobalMem = tempAvailableGlobalMem;
                    maxNumBlocksGlobalMem = tempMaxNumBlocksGlobalMem;
                    globalListSize = tempGlobalListSize;
                    config.globalListSize = config.globalListSize/2;
                }

                if (maxNumBlocksGlobalMem<1) {                    
                    fprintf(stderr, "\nCan't fit in current GPU memory!\n");                    
                    exit(0);
                } else if (maxNumBlocksGlobalMem<config.numBlocks) {
                    config.numBlocks = maxNumBlocksGlobalMem;
                }
                customizedVersion = true;

            } else if (config.blockDim) {
                long long tempAvailableGlobalMem;
                long long tempMaxNumBlocksGlobalMem;
                long long tempGlobalListSize;
                config.globalListSize = 524288;
                while (maxNumBlocksGlobalMem<numBlocks && config.globalListSize>1) {
                    tempGlobalListSize = globalListSize/2;
                    tempAvailableGlobalMem = availableGlobalMem + tempGlobalListSize;
                    tempMaxNumBlocksGlobalMem = (long long)tempAvailableGlobalMem /(
                                                    (long long)(tree_depth)*(
                                                        (long long)(graph.vertexNum)*(long long)sizeof(int32_t)
                                                        + (long long)(graph.vertexNum)*(long long)sizeof(int8_t)
                                                        + (long long)(5)*(long long)sizeof(uint32_t)
                                                    )
                                                );
                    availableGlobalMem = tempAvailableGlobalMem;
                    maxNumBlocksGlobalMem = tempMaxNumBlocksGlobalMem;
                    globalListSize = tempGlobalListSize;
                    config.globalListSize = config.globalListSize/2;
                }

                if (maxNumBlocksGlobalMem<1) {
                    fprintf(stderr, "\nCan't fit in current GPU memory!\n");
                    exit(0);
                } else if (maxNumBlocksGlobalMem<numBlocks) {
                    config.numBlocks = maxNumBlocksGlobalMem;
                }
                customizedVersion = true;
            }

            if (!customizedVersion) {
                long long tempAvailableGlobalMem;
                long long tempMaxNumBlocksGlobalMem;
                long long tempGlobalListSize;
                config.globalListSize = 524288;
                while (maxNumBlocksGlobalMem<thresholdBlocksNum && config.globalListSize>0) {
                    tempGlobalListSize = globalListSize/2;
                    tempAvailableGlobalMem = availableGlobalMem + tempGlobalListSize;
                    tempMaxNumBlocksGlobalMem = (long long)tempAvailableGlobalMem /(
                                                    (long long)(tree_depth)*(
                                                        (long long)(graph.vertexNum)*(long long)sizeof(int32_t)
                                                        + (long long)(graph.vertexNum)*(long long)sizeof(int8_t)
                                                        + (long long)(5)*(long long)sizeof(uint32_t)
                                                    )
                                                );
                    if ((tempMaxNumBlocksGlobalMem<2)
                        || (tempMaxNumBlocksGlobalMem>maxNumBlocksGlobalMem+0.1*maxNumBlocksGlobalMem))
                    {
                        availableGlobalMem = tempAvailableGlobalMem;
                        maxNumBlocksGlobalMem = tempMaxNumBlocksGlobalMem;
                        globalListSize = tempGlobalListSize;
                        config.globalListSize = config.globalListSize/2;
                    } else {
                        break;
                    }
                }

                if (maxNumBlocksGlobalMem<1) {
                    fprintf(stderr, "\nCan't fit in current GPU memory!\n");
                    exit(0);
                } else if (maxNumBlocksGlobalMem<thresholdBlocksNum) {
                    config.numBlocks = maxNumBlocksGlobalMem;
                }
            }
        }
	}
    
    if (config.globalListSize == -1) {
        config.globalListSize = 524288;
    }
    long long minBlockDimGlobalMem;
    minBlockDimGlobalMem = maxNumThreadsPerSM * numOfMultiProcessors / maxNumBlocksGlobalMem;
    minBlockDimGlobalMem = pow(2, floor(log2((double)minBlockDimGlobalMem)));
    long long minBlockDim = MIN(1024, minBlockDimGlobalMem);
    
    for (long long i = 64; i < 1024; i *= 2)
	{
		if (maxNumThreadsPerSM * numOfMultiProcessors / i <= maxNumBlocksGlobalMem)
		{
			minBlockDim = i;
			break;
		}
	}
    uint32_t maxNumBlocks = maxNumThreadsPerSM*numOfMultiProcessors / minBlockDim;
    if (maxNumBlocks>thresholdBlocksNum && maxNumBlocksGlobalMem<maxNumBlocks) {
        minBlockDim*=2;
        maxNumBlocks = maxNumThreadsPerSM*numOfMultiProcessors / minBlockDim;
    }
    maxNumBlocks = MIN(maxNumBlocks, maxNumBlocksGlobalMem);

    printf("globalListSize = %d\n", config.globalListSize);
    printf("maxNumBlocksGlobalMem = %lld\n",maxNumBlocksGlobalMem);
    printf("minBlockDim = %lld\n",minBlockDim);
    printf("maxNumBlocks = %d\n",maxNumBlocks);
	
    long long optimalBlockDim = minBlockDim;
        

    printf("\nOptimal BlockDim : %lld\n", optimalBlockDim);
	fflush(stdout);

	if (config.blockDim==0)
	{
        if (config.numBlocks) {
            config.blockDim = maxNumThreadsPerSM*numOfMultiProcessors / config.numBlocks;
            config.blockDim = pow(2, floor(log2((double)config.blockDim)));
            config.blockDim = MIN(1024, config.blockDim);
            if (config.blockDim < minBlockDim || config.numBlocks>maxNumBlocks)
            {
                fprintf(stderr, "\nPlease choose numBlocks less than or equal to : %d\n", maxNumBlocks);
                exit(0);
            }
        } else {
            config.blockDim = optimalBlockDim;
        }
	} 
    else if (config.blockDim < minBlockDim)
    {
        fprintf(stderr, "\nPlease choose a BlockDim greater than or equal to : %lld\n", minBlockDim);
        exit(0);
    }

}

void printNodesSeq(Config config, uint64_t num_nodes){
    char filename[100];
    strcpy(filename,config.graphFileName);

    char * token = strtok(filename, "/");
    // loop through the string to extract all other tokens
    char * outputfile;
    while( token != NULL ) {
        outputfile = token;
        token = strtok(NULL, "/");
    }

    char outputFilename[500];
    if(config.instance == CONSTRUCTION)
        strcpy(outputFilename,"NodesSeqCons/");
    else if(config.instance == PEELING)
        strcpy(outputFilename,"NodesSeqPeel/");
    
    char temp[500];
    strcpy(temp, outputfile);

    // find the last dot
    char* dot = strrchr(temp, '.');

    char gammaStr[50];
    sprintf(gammaStr, "_%.2f", config.g);

    if (dot != NULL) {
        *dot = '\0';                 
        strcat(temp, gammaStr);     
        strcat(temp, ".csv");       
    } else {
        strcat(temp, gammaStr);
        strcat(temp, ".csv");
    }
    strcat(outputFilename, temp);

    struct stat st = {0};
    if(config.instance == CONSTRUCTION){
        if (stat("NodesSeqCons", &st) == -1) {
            mkdir("NodesSeqCons", 0777);
        }
    } else if(config.instance == PEELING){
         if (stat("NodesSeqPeel", &st) == -1) {
            mkdir("NodesSeqPeel", 0777);
        }
    }
    
    std::ofstream csvFile(outputFilename);

    csvFile << "num_nodes\n";
    csvFile << num_nodes << "\n";

    csvFile.close();

}