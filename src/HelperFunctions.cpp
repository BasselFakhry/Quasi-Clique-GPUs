#include "HelperFunctions.hpp"

/*
    Construction algorithm helper functions.
*/
unsigned int getPermutationMin(Permutation perm){
    unsigned int min = perm.degV[0];
    unsigned int min_idx = 0;
    for(unsigned int i = 1; i < perm.v.size(); ++i){
        if(perm.degV[i] < min || (perm.degV[i] == min && perm.v[i] > perm.v[min_idx])){
            min = perm.degV[i];
            min_idx = perm.v[i];  
        }
    }
    return min;
}

unsigned int getDegreeInPermutation(Permutation perm, CSRGraph graph, int v){
    unsigned int deg = 0;
    unsigned int start = graph.srcPtr[v];
    unsigned int end = graph.srcPtr[v+1];
        
    for(unsigned int i = 0; i < perm.v.size(); ++i){
        deg += std::binary_search(graph.dst + start, graph.dst + end, perm.v[i]);
    }
    return deg;
}
std::vector<int> getCandidates(CSRGraph graph, Permutation perm, double gamma){
    std::vector<int> candidates;
    unsigned int sizeP = perm.v.size();
    std::vector<uint8_t> inPerm(graph.vertexNum, 0);
    for(unsigned int v : perm.v) inPerm[v] = 1;

    for(unsigned int i = 0; i < graph.vertexNum; ++i){
        if(inPerm[i] == 0){         
            unsigned int degP = 0;
            unsigned int start = graph.srcPtr[i];
            unsigned int end = graph.srcPtr[i + 1];
            
            int curMin = 0;
            int curMinD = INT32_MAX;

            for(unsigned int j = 0; j < perm.v.size(); ++j){
                unsigned int p = perm.v[j];
                if(std::binary_search(graph.dst + start, graph.dst + end, p)){
                    if((perm.degV[j] + 1 < curMinD) || (perm.degV[j] + 1 == curMinD && p > curMin)){
                        curMin = p;
                        curMinD = perm.degV[j] + 1;
                    }
                    ++degP;
                }else if(perm.degV[j] < curMinD || perm.degV[j] == curMinD && p > curMin){
                    curMin = p;
                    curMinD = perm.degV[j];
                }
                
            }

            if((double)(perm.density + degP*2) / ((sizeP+1)*sizeP) < gamma) continue;
            if(curMinD > degP || (curMinD == degP && i > curMin)) candidates.push_back(i);
            
        }
    }
    return candidates;
}


/*
    Peeling algorithm helper functions.
*/

uint8_t Dominates(CSRGraph graph, std::vector<int> vertexDegrees, uint32_t v, std::vector<unsigned int> neigbors_v, uint32_t u){
    if(vertexDegrees[u] < vertexDegrees[v]){
        return 0;
    }
    std::unordered_set<int> U_neighborSet;
    for(unsigned int i = graph.srcPtr[u]; i < graph.srcPtr[u + 1]; ++i){
        int neigh = graph.dst[i];
        if(vertexDegrees[neigh] > 0){
            U_neighborSet.insert(neigh);
        }
    }
    for(int neigh : neigbors_v){
        if(neigh == u) continue;
        if(U_neighborSet.find(neigh) == U_neighborSet.end()){
            return 0;
        }
    }    
    return 1;
}
uint8_t degreeZero_reduction(CSRGraph graph, IntermediateGraph& node, std::vector<unsigned int> sortedVertices){
    uint32_t smallest_idx = sortedVertices.size() - node.graphSize;
    if(node.vertexDegrees[sortedVertices[smallest_idx]] == 0){
        uint32_t v = sortedVertices[smallest_idx];
        if(node.X[v]){
            return 2;
        }else{
            node.X[v] = true;
            --node.graphSize;
            node.vertexDegrees[v] = -1;
            return 1;
        }   
    }
    return 0;
}
uint32_t highDegree_reduction(CSRGraph graph, IntermediateGraph& node, std::vector<unsigned int> sortedVertices, uint32_t K, uint32_t UB){
    uint32_t r_idx = graph.vertexNum - 1;
    uint32_t l_idx = graph.vertexNum - node.graphSize;
    uint32_t num_high_degree = 0;
    while(r_idx > l_idx){
        uint32_t vertex = sortedVertices[r_idx];
        if(node.vertexDegrees[vertex] < 3){
            break;
        }
        if(node.X[vertex]){
            --r_idx;
            continue;
        }
        uint8_t is_high_degree = 1;

        for(uint32_t i = K; i <= UB; ++i){
            uint32_t degree = node.vertexDegrees[vertex];
            if(i > node.graphSize){
                // i is larger than current graph size, skip this iteration
                continue;
            }
            if(degree < node.graphSize - i){
                is_high_degree = 0;
                break;
            }
            uint32_t threshold = degree - (node.graphSize - i);
            // replace the whole loop with a simple one check
            uint32_t boundary = sortedVertices[l_idx + (node.graphSize - i) - 1];
            if(node.vertexDegrees[boundary] >= threshold){
                is_high_degree = 0;
                break;
            }
        }
        if(!is_high_degree){
            break;
        }
        node.X[vertex] = true;
        ++num_high_degree;
        if(r_idx == 0){
            break;
        }
    }
    return num_high_degree;
}