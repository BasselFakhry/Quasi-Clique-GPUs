#ifndef GET_C
#define GET_C
#include "CSRGraph.h"

struct IntermediateGraph{
    std::vector<int> vertexDegrees;
    std::vector<bool> X;
    int32_t sumDegrees;
    uint32_t graphSize;
    uint32_t numX;
    uint32_t sumDegreesX;
};

struct Permutation{
    std::vector<int> v;
    std::vector<int> degV;
    unsigned int density;
};

unsigned int getPermutationMin(Permutation perm);
unsigned int getDegreeInPermutation(Permutation perm, CSRGraph graph, int v);
std::vector<int> getCandidates(CSRGraph graph, Permutation Permutation, double gamma);
uint8_t Dominates(CSRGraph graph, std::vector<int> vertexDegrees, uint32_t v, std::vector<unsigned int> neigbors_v, uint32_t u);
uint8_t degreeZero_reduction(CSRGraph graph, IntermediateGraph& node, std::vector<unsigned int> sortedVertices);
uint32_t highDegree_reduction(CSRGraph graph, IntermediateGraph& node, std::vector<unsigned int> sortedVertices, uint32_t K, uint32_t UB);

#endif