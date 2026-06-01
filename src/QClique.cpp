#include "QClique.h"
void QCRecurse(CSRGraph graph, double gamma, Permutation perm, Permutation* solution, unsigned int upperBound, uint8_t* cFound, uint64_t& num_nodes, const std::chrono::steady_clock::time_point& startTime){
    if(*cFound) return; //Upper bound clique already found
    #if USE_COUNTERS
        ++num_nodes;
        auto now = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - startTime);

        if(elapsed.count() >= 3600){
            return;
        }
    #endif
    // Dealing with Lower Bounds
    if(perm.density > 0){
        unsigned int k = solution->v.size() + 1;
        if(lowerBoundPrune(k, graph, perm, gamma)) return;
    }

    std::vector<int> candidates = getCandidates(graph, perm, gamma);
    if(candidates.empty()) return;

    for(unsigned int i = 0; i < candidates.size(); ++i){
        int c = candidates[i];
        int degC = 0;
        Permutation perm_prime;
        perm_prime.v = perm.v;
        perm_prime.degV = perm.degV;
        unsigned int start = graph.srcPtr[c];
        unsigned int end = graph.srcPtr[c+1];        
        for(unsigned int v = 0; v < perm.v.size(); ++v){
            int neigh = perm.v[v];
            if(std::binary_search(graph.dst + start, graph.dst + end, neigh)){ 
                ++degC;
                ++perm_prime.degV[v];
            }
        }
        perm_prime.density = perm.density + 2 * degC;
        perm_prime.v.push_back(c);
        perm_prime.degV.push_back(degC);
        
        if (perm_prime.v.size() > solution->v.size()){
            solution->v = perm_prime.v;
            solution->degV = perm_prime.v;
            solution->density = perm_prime.density;
            if(solution->v.size() == upperBound){
                *cFound = 1;
                return;
            } 
            
        }
        QCRecurse(graph, gamma, perm_prime, solution, upperBound, cFound, num_nodes, startTime);
    }
}

Permutation* QuasiClique(CSRGraph graph, double gamma, unsigned int upperBound, uint8_t* cFound, Config config){
    auto startTime = std::chrono::steady_clock::now();
    Permutation* solution = new Permutation();
    uint64_t num_nodes;
    #if USE_COUNTERS
        num_nodes = 0;
    #endif
    solution->density = 0;
    solution->degV = std::vector<int>(0);
    solution->v = std::vector<int>(0);
    
    for(unsigned int vertex = 0; vertex < graph.vertexNum; ++vertex){
        if(*cFound) return solution;
        Permutation begin;
        begin.v = std::vector<int>(1,vertex);
        begin.degV = std::vector<int>(1,0);
        begin.density = 0;
        if (begin.v.size() > solution->v.size()){
            solution->v = begin.v;
            solution->degV = begin.degV;
            solution->density = begin.density;
            if(solution->v.size() == upperBound) return solution;
        }
        QCRecurse(graph, gamma, begin, solution, upperBound, cFound, num_nodes, startTime);
    }
    #if USE_COUNTERS
        printNodesSeq(config, num_nodes);
    #endif
    return solution;
}




void Peel(CSRGraph graph, double gamma, IntermediateGraph node, uint32_t& K, uint64_t& num_nodes, const std::chrono::steady_clock::time_point& startTime){
    #if USE_COUNTERS
        ++num_nodes;
        auto now = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - startTime);

        if(elapsed.count() >= 3600){
            return;
        }
    #endif
    
    double density = (double)node.sumDegrees / (node.graphSize * (node.graphSize - 1));
    if(density >= gamma){
        if(node.graphSize >= K){
            K = node.graphSize + 1;
        }
        return;
    }
    if(node.graphSize <= K){
        return;
    }
    

    std::vector<unsigned int> sortedVertices(graph.vertexNum);
    std::iota(sortedVertices.begin(), sortedVertices.end(), 0);

    //By CHATGPT
    std::sort(sortedVertices.begin(), sortedVertices.end(), 
        [&](int i, int j) {
            auto da = node.vertexDegrees[i];
            auto db = node.vertexDegrees[j];

            if (da != db) return da < db;

            // tie on degree: put X==0 before X==1
            auto xa = node.X[i];
            auto xb = node.X[j];
            if (xa != xb) return xa < xb;   // 0 < 1

            // final tie-break for stable deterministic ordering
            return i < j;
        });
    
    // Apply reduction rules exhaustively
    uint8_t degreeZeroRed = degreeZero_reduction(graph, node, sortedVertices);
    do{
        if(degreeZeroRed == 0){
            break;
        }else if(degreeZeroRed == 2){
            return;
        }
        density = (double)node.sumDegrees / (node.graphSize * (node.graphSize - 1));
        if(density >= gamma){
            if(node.graphSize >= K){
                K = node.graphSize + 1;
            }
            return;
        }
        if(node.graphSize <= K){
            return;
        }
        degreeZeroRed = degreeZero_reduction(graph, node, sortedVertices);
    }while(true);
    
    
    



    // Check for Bounds
    uint32_t relax = node.graphSize - K;
    uint32_t UB = 0;
    if(PeelingUB(node.vertexDegrees, sortedVertices, node.X, node.graphSize, node.sumDegrees, gamma, relax)){       
        return;
    }
    if(RibeiroUB(node.vertexDegrees, sortedVertices, node.X, node.graphSize, K, gamma, UB)){
        return;
    }
    
    uint32_t excluded = highDegree_reduction(graph, node, sortedVertices, K, UB);
    
    
    
    
    std::vector<bool> D(graph.vertexNum, false);
    for(unsigned int i = graph.vertexNum - node.graphSize; i < graph.vertexNum; ++i){
        uint32_t v = sortedVertices[i];
        if(!node.X[v]) continue;
        uint32_t domCount = 0;
        std::vector<unsigned int> neighbors;
        for(unsigned int j = graph.srcPtr[v]; j < graph.srcPtr[v + 1]; ++j){
            int neigh = graph.dst[j];
            if(node.vertexDegrees[neigh] > 0){
                neighbors.push_back(neigh); 
            }
        }
        // Check which vertices dominate v
        for(uint32_t neigh : neighbors){
            if(Dominates(graph, node.vertexDegrees, v, neighbors, neigh)){
                D[neigh] = true;
                ++domCount;
            }
            // check the second neighborghood of v
            for(unsigned int k = graph.srcPtr[neigh]; k < graph.srcPtr[neigh + 1]; ++k){
                int neigh2 = graph.dst[k];
                if(node.vertexDegrees[neigh2] > 0 && !D[neigh2]){
                    if(Dominates(graph, node.vertexDegrees, v, neighbors, neigh2)){
                        D[neigh2] = true;
                        ++domCount;
                    }
                }
            }
        }
    }
    

    for(unsigned int i = graph.vertexNum - node.graphSize; i < graph.vertexNum; ++i){
        uint32_t v = sortedVertices[i];
        uint32_t domCount = 0;
        if(node.X[v]) continue; // Already removed
        
        
        std::vector<unsigned int> neighbors;
        for(unsigned int j = graph.srcPtr[v]; j < graph.srcPtr[v + 1]; ++j){
            int neigh = graph.dst[j];
            if(node.vertexDegrees[neigh] > 0){
                neighbors.push_back(neigh);
            }
        }
        // Check which vertices dominate v 
        for(uint32_t neigh : neighbors){
            if(Dominates(graph, node.vertexDegrees, v, neighbors, neigh)){
                D[neigh] = true;
                ++domCount;
            }
            // check the second neighborghood of v
            for(unsigned int k = graph.srcPtr[neigh]; k < graph.srcPtr[neigh + 1]; ++k){
                int neigh2 = graph.dst[k];
                if(node.vertexDegrees[neigh2] > 0 && !D[neigh2]){
                    if(Dominates(graph, node.vertexDegrees, v, neighbors, neigh2)){
                        D[neigh2] = true;
                        ++domCount;
                    }
                }
            }
        }
        
        
        
        IntermediateGraph child;
        child.graphSize = node.graphSize - 1;
        child.sumDegrees = node.sumDegrees - 2 * node.vertexDegrees[v];
        node.X[v] = true;
        child.X = node.X;
        child.vertexDegrees = node.vertexDegrees;
        child.vertexDegrees[v] = -1; // Mark as removed
        for(unsigned int j = graph.srcPtr[v]; j < graph.srcPtr[v + 1]; ++j){
            unsigned int neigh = graph.dst[j];            
            if(child.vertexDegrees[neigh] > 0){
                --child.vertexDegrees[neigh];            
            }
        }
        Peel(graph, gamma, child, K, num_nodes, startTime);
        for (unsigned int d = 0; d < graph.vertexNum; ++d) {
            if(D[d]){
                D[d] = false;
                node.X[d] = true;
            }
        }
    }
    
}


uint32_t PeelingClique(CSRGraph graph, double gamma, uint32_t LB, Config config){
    auto startTime = std::chrono::steady_clock::now();
    unsigned int K = LB + 1;
    uint64_t num_nodes;
    #if USE_COUNTERS
        num_nodes = 0;
    #endif
    IntermediateGraph root_node;
    root_node.graphSize = graph.vertexNum;
    root_node.sumDegrees = graph.edgeNum * 2;
    root_node.vertexDegrees = std::vector<int>(graph.degree, graph.degree + graph.vertexNum);
    root_node.X = std::vector<bool>(graph.vertexNum, false);
    
    Peel(graph, gamma, root_node, K, num_nodes, startTime);

    #if USE_COUNTERS
        printNodesSeq(config, num_nodes);
    #endif
    return K - 1;
}



