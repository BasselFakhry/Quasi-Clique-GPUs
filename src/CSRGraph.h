#ifndef CSRGraph_H
#define CSRGraph_H
#include "libraries.h"
struct CSRGraph{
    unsigned int* srcPtr;
    unsigned int* dst;
    int* degree;
    unsigned int* DecreaseDegree;
    unsigned int vertexNum;
    unsigned int edgeNum;
    double gamma;
    void create(unsigned int xn,unsigned int xm); // Initializes the graph rep
    void copy(CSRGraph graph);
    void deleteVertex(unsigned int v);
    unsigned int findMaxDegree();
    void printGraph();
    void del();
};
int comp(const void *elem1, const void *elem2);
CSRGraph createCSRGraphFromFile(const char *filename);

#endif