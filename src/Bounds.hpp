#pragma once
#include "HelperFunctions.hpp"

std::vector<int> buildMaxAdjacentSequence(CSRGraph graph, Permutation perm_i, unsigned int k);
std::vector<int> buildMaxDegreeSequence(CSRGraph graph, Permutation perm_i, unsigned int k);

uint8_t lowerBoundPrune(unsigned int k, CSRGraph graph, Permutation perm, double gamma);

unsigned int newUB(CSRGraph graph, double gamma);
unsigned int LowerBoundMin(CSRGraph graph, double gamma);
unsigned int LowerBoundMax(CSRGraph graph, double gamma);
int8_t PeelingUB(std::vector<int> vertexDegrees, std::vector<unsigned int> sortedVertices, std::vector<bool> X, uint32_t graphSize, uint32_t sumDegrees, double gamma, uint32_t relax);
uint8_t RibeiroUB(std::vector<int> vertexDegrees, std::vector<unsigned int> sortedVertices, std::vector<bool> X, uint32_t graphSize, uint32_t K, double gamma, uint32_t& UB);
bool initialPeelingUB(CSRGraph graph, double gamma, unsigned int K);