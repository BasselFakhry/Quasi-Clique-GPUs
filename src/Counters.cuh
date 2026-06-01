#ifndef COUNTERS_H
#define COUNTERS_H


#include "config.h"

enum CounterName { ENQUEUE=0, DEQUEUE, BOUND, EXTEND_CLIQUE, GET_CANDIDATES, PREPARE_LEFT_CHILD, PREPARE_RIGHT_CHILD, PUSH_TO_STACK, POP_FROM_STACK, TERMINATE, NUM_COUNTERS};

struct Counters {
    unsigned long long tmp[NUM_COUNTERS];
    unsigned long long totalTime[NUM_COUNTERS];
};

enum CounterNamePeeling {ENQUEUE_P = 0, DEQUEUE_P, PEELING_BOUND, RIBEIRO_BOUND, SORT, HIGH_DEGREE, ZERO_DEGREE, PEEL, DOMINATION, PREPARE_CHILD_P, PUSH_TO_STACK_P, POP_FROM_STACK_P, TERMINATE_P, NUM_COUNTERS_P};

struct CountersPeeling {
    unsigned long long tmp[NUM_COUNTERS_P];
    unsigned long long totalTime[NUM_COUNTERS_P];
};


static __device__ void initializeCounters(Counters* counters) {
    #if USE_COUNTERS
    if(threadIdx.x == 0) {
        for(unsigned int i = 0; i < NUM_COUNTERS; ++i) {
            counters->totalTime[i] = 0;
        }
    }
    #endif
}

static __device__ void initializeCounters(CountersPeeling* counters) {
    #if USE_COUNTERS
    if(threadIdx.x == 0) {
        for(unsigned int i = 0; i < NUM_COUNTERS_P; ++i) {
            counters->totalTime[i] = 0;
        }
    }
    #endif
}

static __device__ void startTime(CounterName counterName, Counters* counters) {
#if USE_COUNTERS
    if(threadIdx.x == 0) {
        counters->tmp[counterName] = clock64();
    }
#endif
}

static __device__ void startTime(CounterNamePeeling counterName, CountersPeeling* counters) {
#if USE_COUNTERS
    if(threadIdx.x == 0) {
        counters->tmp[counterName] = clock64();
    }
#endif
}

static __device__ void endTime(CounterName counterName, Counters* counters) {
#if USE_COUNTERS
    if(threadIdx.x == 0) {
        counters->totalTime[counterName] += clock64() - counters->tmp[counterName];
    }
#endif
}

static __device__ void endTime(CounterNamePeeling counterName, CountersPeeling* counters) {
#if USE_COUNTERS
    if(threadIdx.x == 0) {
        counters->totalTime[counterName] += clock64() - counters->tmp[counterName];
    }
#endif
}

void printCountersInFile(Config config, Counters * counters_d, unsigned int numBlocks){

    Counters * counters;
    counters = (Counters *)malloc(sizeof(Counters)*numBlocks);
    cudaMemcpy(counters, counters_d, sizeof(Counters)*numBlocks, cudaMemcpyDeviceToHost);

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
    strcpy(outputFilename, "Counters/");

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

    mkdir("Counters", 0777);

    FILE *output_file = fopen(outputFilename, "w");

    fprintf(output_file,"BLOCK_NO,ENQUEUE,DEQUEUE,BOUND,EXTEND_CLIQUE,GET_CANDIDATES,PREPARE_LEFT_CHILD,PREPARE_RIGHT_CHILD,PUSH_TO_STACK,POP_FROM_STACK,TERMINATE\n");
 
    for(unsigned int i = 0;i<numBlocks;++i){
        fprintf(output_file,"%u",i);
        for(unsigned int j = 0;j<NUM_COUNTERS;++j){
            fprintf(output_file,",%llu",counters[i].totalTime[j]);
        }
        fprintf(output_file,"\n");
    }

    free(counters);
    fclose(output_file);
}

void printCountersInFile(Config config, CountersPeeling * counters_d, unsigned int numBlocks){

    CountersPeeling * counters;
    counters = (CountersPeeling *)malloc(sizeof(CountersPeeling)*numBlocks);
    cudaMemcpy(counters, counters_d, sizeof(CountersPeeling)*numBlocks, cudaMemcpyDeviceToHost);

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
    strcpy(outputFilename, "Counters_P/");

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

    mkdir("Counters_P", 0777);

    FILE *output_file = fopen(outputFilename, "w");
    fprintf(output_file,"BLOCK_NO,ENQUEUE,DEQUEUE,PEELING_BOUND,RIBEIRO_BOUND,SORT,HIGH_DEGREE,ZERO_DEGREE,PEEL,DOMINATION,PREPARE_CHILD,PUSH_TO_STACK,POP_FROM_STACK,TERMINATE\n");
 
    for(unsigned int i = 0;i<numBlocks;++i){
        fprintf(output_file,"%u",i);
        for(unsigned int j = 0;j<NUM_COUNTERS_P;++j){
            fprintf(output_file,",%llu",counters[i].totalTime[j]);
        }
        fprintf(output_file,"\n");
    }

    free(counters);
    fclose(output_file);
}

__device__ int get_smid(void) {
    uint ret;
    asm("mov.u32 %0, %smid;" : "=r"(ret) );
    return ret;
}

void printNodesPerSM(Config config, unsigned long long * NODES_PER_SM,  int numOfSMs){

    unsigned long long * NODES_PER_SM_host;
    NODES_PER_SM_host = (unsigned long long *)malloc(sizeof(unsigned long long)*numOfSMs);
    cudaMemcpy(NODES_PER_SM_host, NODES_PER_SM, sizeof(unsigned long long)*numOfSMs, cudaMemcpyDeviceToHost);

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
    strcpy(outputFilename,"NodesPerSM/");
    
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

    mkdir("NodesPerSM", 0777);

    FILE *output_file = fopen(outputFilename, "w");

	for(unsigned int i = 0;i<numOfSMs;++i){
		char str[100] = "SM_";
		fprintf(output_file,"SM_%u",i+1);
		if (i < numOfSMs - 1){
			fprintf(output_file,",");
		}
	}
	fprintf(output_file,"\n");
 
    for(unsigned int i = 0;i<numOfSMs;++i){
		fprintf(output_file,"%llu",NODES_PER_SM_host[i]);
		if (i < numOfSMs - 1){
			fprintf(output_file,",");
		}
    }

    free(NODES_PER_SM_host);
    fclose(output_file);
}

void printNodesPerSM_P(Config config, unsigned long long * NODES_PER_SM,  int numOfSMs){

    unsigned long long * NODES_PER_SM_host;
    NODES_PER_SM_host = (unsigned long long *)malloc(sizeof(unsigned long long)*numOfSMs);
    cudaMemcpy(NODES_PER_SM_host, NODES_PER_SM, sizeof(unsigned long long)*numOfSMs, cudaMemcpyDeviceToHost);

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
    strcpy(outputFilename,"NodesPerSM_P/");
    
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

    mkdir("NodesPerSM_P", 0777);

    FILE *output_file = fopen(outputFilename, "w");

	for(unsigned int i = 0;i<numOfSMs;++i){
		char str[100] = "SM_";
		fprintf(output_file,"SM_%u",i+1);
		if (i < numOfSMs - 1){
			fprintf(output_file,",");
		}
	}
	fprintf(output_file,"\n");
 
    for(unsigned int i = 0;i<numOfSMs;++i){
		fprintf(output_file,"%llu",NODES_PER_SM_host[i]);
		if (i < numOfSMs - 1){
			fprintf(output_file,",");
		}
    }

    free(NODES_PER_SM_host);
    fclose(output_file);
}





#endif