#include "CSRGraph.h"

CSRGraph allocateGraph(CSRGraph graph, double gamma){
    CSRGraph Graph;

    uint32_t* dst_d;
    uint32_t* srcPtr_d;
    int* degree_d;
    uint32_t* DecreaseDegree_d;
    cudaMalloc((void**) &dst_d,sizeof(uint32_t)*2*graph.edgeNum);
    cudaMalloc((void**) &srcPtr_d,sizeof(uint32_t)*(graph.vertexNum+1));
    cudaMalloc((void**) &degree_d,sizeof(int)*graph.vertexNum);
    cudaMalloc((void**) &DecreaseDegree_d,sizeof(uint32_t)*graph.vertexNum);

    Graph.vertexNum = graph.vertexNum;
    Graph.edgeNum = graph.edgeNum;
    Graph.gamma = gamma;
    Graph.dst = dst_d;
    Graph.srcPtr = srcPtr_d;
    Graph.degree = degree_d;
    Graph.DecreaseDegree = DecreaseDegree_d;
    
    cudaMemcpy(dst_d,graph.dst,sizeof(uint32_t)*2*graph.edgeNum,cudaMemcpyHostToDevice);
    cudaMemcpy(srcPtr_d,graph.srcPtr,sizeof(uint32_t)*(graph.vertexNum+1),cudaMemcpyHostToDevice);
    cudaMemcpy(degree_d,graph.degree,sizeof(int)*graph.vertexNum,cudaMemcpyHostToDevice);
    cudaMemcpy(DecreaseDegree_d,graph.DecreaseDegree,sizeof(uint32_t)*graph.vertexNum,cudaMemcpyHostToDevice);

    return Graph;
}

void cudaFreeGraph(CSRGraph graph){
    cudaFree(graph.dst);
    cudaFree(graph.srcPtr);
    cudaFree(graph.degree);
    cudaFree(graph.DecreaseDegree);
}