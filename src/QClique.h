#ifndef CLIQ_H
#define CLIQ_H
#include  "Bounds.hpp"
#include "config.h"
#include "Utils.h"
Permutation* QuasiClique(CSRGraph graph, double gamma, unsigned int upperBound, uint8_t* cFound, Config config);
void QCRecurse(CSRGraph graph, double gamma, Permutation perm, Permutation* solution, unsigned int upperBound, uint8_t* cFound, uint64_t& num_nodes, const std::chrono::steady_clock::time_point& startTime);
void Peel(CSRGraph graph, double gamma, IntermediateGraph node, uint32_t& K, uint64_t& num_nodes, const std::chrono::steady_clock::time_point& startTime);
uint32_t PeelingClique(CSRGraph graph, double gamma, uint32_t LB, Config config);
#endif