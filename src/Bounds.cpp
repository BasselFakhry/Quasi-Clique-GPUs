#include "Bounds.hpp"

/*
    Construction algorithm bounds and pruning functions.
*/

std::vector<int> buildMaxAdjacentSequence(CSRGraph graph, Permutation perm_i, unsigned int k){
    std::vector<int> result;
    std::unordered_set<int> inPerm(perm_i.v.begin(), perm_i.v.end());
    unsigned int i = perm_i.v.size();
    std::vector<int> bucket(i+1, 0);
    for(unsigned int f = 0; f < graph.vertexNum; ++f){
        if(inPerm.find(f) == inPerm.end()){
            unsigned int bucket_idx = getDegreeInPermutation(perm_i, graph, f);//getDegreeInPermutationParallel(perm_i, graph, f)
            ++bucket[bucket_idx];
        }
    }
    unsigned int d = getPermutationMin(perm_i);
    unsigned int count = 0;
    for(unsigned int j = 1; j <= k - i; ++j){
        unsigned int start = std::min(d + j,i);
        for(int idx = start; idx >= 0; --idx){
            if(bucket[idx] > 0){
                --bucket[idx];
                result.push_back(idx);
                count += idx;
                break;
            }else if(idx == 0){
                result.push_back(-1);
                return result;
            }
        }
    }
    result.push_back(count);
    return result;
}



std::vector<int> buildMaxDegreeSequence(CSRGraph graph, Permutation perm_i, unsigned int k){
    std::vector<int> result;
    std::unordered_set<int> inPerm(perm_i.v.begin(), perm_i.v.end());
    unsigned int d = getPermutationMin(perm_i);
    unsigned int i = perm_i.v.size();
    unsigned int count = 0;
    for(unsigned int j = 1; j <= k - i; ++j){
        for(unsigned int idx = 0; idx < graph.vertexNum; ++idx){
            unsigned int v = graph.DecreaseDegree[idx];
            if(inPerm.find(v) == inPerm.end() && getDegreeInPermutation(perm_i, graph, v) <= d + j){
                result.push_back(graph.degree[v]);
                count += graph.degree[v];
                inPerm.insert(v);
                break;
            }
        }
    }
    result.push_back(count);
    return result;
}


uint8_t lowerBoundPrune(unsigned int k, CSRGraph graph, Permutation perm, double gamma){
    std::vector<int> perm_prime = buildMaxAdjacentSequence(graph, perm, k); //Permutation prime
    int E_prime = perm_prime.back();
    if(E_prime == -1) return true; 
    perm_prime.pop_back();

    std::vector<int> perm_prime_prime = buildMaxDegreeSequence(graph, perm, k); //Permutation prime prime
    int E_prime_prime = perm_prime_prime.back();
    perm_prime_prime.pop_back();
    if(perm_prime.size() != perm_prime_prime.size()){
        std::cout<<"Error in building sequences"<<std::endl;
        exit(1);
    }
    

    int E_i = perm.density / 2;
    double E_total = E_i;
    int E_1 = 0;
    int E_2 = 0;
    int perm_size = perm.v.size();
    for(unsigned int i = 0; i < perm_prime.size(); ++i){
        E_total = E_i;
        E_1 += perm_prime[i];
        E_2 += perm_prime_prime[i];
        double j_C_2 = (i+1) * i / 2;
        E_total += E_1 + std::min(double(E_2 - E_1) / 2, j_C_2);
        double density = gamma * (double(perm_size + i + 1) * (perm_size + i) / 2);
        if(E_total < density) return true; // Cannot reach size k
    }
    return false; // Can reach size ks

}

/*
    Peeling algorithm bounds and pruning functions.
*/

int8_t PeelingUB(std::vector<int> vertexDegrees, std::vector<unsigned int> sortedVertices, std::vector<bool> X, uint32_t graphSize, uint32_t sumDegrees, double gamma, uint32_t relax){
    std::vector<int> valid_degrees;
    std::vector<int> excluded_degrees;
    for(uint32_t i = vertexDegrees.size() - graphSize; i < vertexDegrees.size(); ++i){
        if(X[sortedVertices[i]]){
            excluded_degrees.push_back(vertexDegrees[sortedVertices[i]]);
        }else{
            valid_degrees.push_back(vertexDegrees[sortedVertices[i]]);
        }
    }
    for(uint32_t i = 0; i < relax; ++i){
        if(i == valid_degrees.size()){
            break;
        }
        sumDegrees -= valid_degrees[i] * 2;
        --graphSize;
        uint32_t d = valid_degrees[i];
        for(uint32_t j = i+1; j < valid_degrees.size() && d > 0; ++j){
            if(valid_degrees[j] > 0){
                --valid_degrees[j];
                --d;
            }
        }
        for(uint32_t j = 0; j < excluded_degrees.size() && d > 0; ++j){
            if(excluded_degrees[j] > 0){
                --excluded_degrees[j];
                --d;
            }
        }
        double density = (double)sumDegrees / (graphSize * (graphSize - 1));
        if(density >= gamma) return false;
    }
    return true;

}


uint8_t RibeiroUB(std::vector<int> vertexDegrees, std::vector<unsigned int> sortedVertices, std::vector<bool> X, uint32_t graphSize, uint32_t K, double gamma, uint32_t& UB){
    uint64_t required_bucket = 0;
    UB = 0;
    for(uint32_t i = 0; i < vertexDegrees.size(); ++i){
        if(vertexDegrees[i] >= 0 && X[i]){
            ++UB;
            required_bucket += vertexDegrees[i];
        }
    }
    bool start = false;
    double density  = 0.0;
    if(UB > 1){
        density = (double)required_bucket / ((uint64_t)UB * (uint64_t)(UB - 1));
        if(density >= gamma){
            start = true;
        }
    }
    

    for(int32_t j = 0; j < graphSize; ++j){
        uint32_t i = vertexDegrees.size() - 1 - j;
        uint32_t v = sortedVertices[i];
        if(X[v] || vertexDegrees[v] < 0) continue;
        required_bucket += vertexDegrees[v];
        ++UB;
        if(UB < 2) continue;
        density = (double)required_bucket / ((uint64_t)UB * (uint64_t)(UB - 1));

        if(density >= gamma && !start){
            start = true;
            continue;
        }

        if(start && density < gamma){
            // UB is currently the size that FAILED.
            // The valid bound is UB - 1.
            UB = UB - 1;            
            if(UB >= K){
                return false; // Valid solution of size >= K is possible
            }else{                
                return true; // Prune: Max possible size is < K              
            }
        }

    }
    if(!start){
        return true;      
    }
    
    return false;
}

/*
    Initial approximations of the maximum quasi-clique size.
*/

unsigned int newUB(CSRGraph graph, double gamma){
    unsigned int k = 1;
    double count = 0;
    for(unsigned int i = 0; i < graph.vertexNum; ++i){
        count += graph.degree[graph.DecreaseDegree[i]];
        if(count /((double)k * (k - 1)) < gamma ) return k - 1;
        ++k;
    }
    return k-1;
}

unsigned int LowerBoundMin(CSRGraph graph, double gamma){
    std::vector<int> vertexDegrees(graph.vertexNum);
    unsigned densitySum = 0;
    for(unsigned int i = 0; i < graph.vertexNum; ++i){
        vertexDegrees[i] = graph.degree[i];
        densitySum += graph.degree[i];
    }
    
    unsigned int graphSize = graph.vertexNum;


    do{
        if((double)densitySum/((double)graphSize * (graphSize - 1)) >=  gamma){
            return graphSize;
        }
        // get the min degree vertex
        unsigned int minVertex = 0;
        unsigned int minDegree = graph.vertexNum;
        for(unsigned int i = 0; i < graph.vertexNum; ++i){
            if(vertexDegrees[i] < minDegree && vertexDegrees[i] != -1){
                minDegree = vertexDegrees[i];
                minVertex = i;
            }
            if(minDegree == 0) break;
        }
        densitySum -= 2 * minDegree;
        vertexDegrees[minVertex] = -1;
        --graphSize;
        for(unsigned int i = 0; i < graph.degree[minVertex]; ++i){
            unsigned int neighbor = graph.dst[graph.srcPtr[minVertex] + i];
            if(vertexDegrees[neighbor] != -1){
                --vertexDegrees[neighbor];
            }
        }
    }while(graphSize > 0);

}

unsigned int LowerBoundMax(CSRGraph graph, double gamma){
    
    unsigned int currentSize = 0;
    unsigned int currentDensity = 0;
    std::vector<bool> inPermutation(graph.vertexNum,false);
    unsigned best_clique_size = 0;
    while(true){
        //Find the next vertex to add
        unsigned int bestVertex = graph.vertexNum;
        unsigned int bestDegreeInPerm = 0;
        unsigned int bestOverallDegree = 0;
        for(unsigned int v = 0; v < graph.vertexNum; ++v){
            if(inPermutation[v]) continue;
            unsigned int degreeInPerm = 0;
            for(unsigned int i = 0; i < graph.degree[v]; ++i){
                unsigned int neighbor = graph.dst[graph.srcPtr[v] + i];
                if(inPermutation[neighbor]){
                    ++degreeInPerm;
                }
            }
            if(degreeInPerm > bestDegreeInPerm || (degreeInPerm == bestDegreeInPerm && graph.degree[v] > bestOverallDegree)){
                bestDegreeInPerm = degreeInPerm;
                bestOverallDegree = graph.degree[v];
                bestVertex = v;
            }
        }
        if(bestVertex == graph.vertexNum) break; //No more vertices to add
        inPermutation[bestVertex] = true;
        currentDensity += 2*bestDegreeInPerm;
        ++currentSize;
        if((double)currentDensity/((double)currentSize * (currentSize - 1)) >= gamma){
            best_clique_size = currentSize - 1;
        }
    }
    return best_clique_size;
}

bool initialPeelingUB(CSRGraph graph, double gamma, unsigned int K){
    IntermediateGraph node;
    node.graphSize = graph.vertexNum;
    node.sumDegrees = graph.edgeNum * 2;
    node.vertexDegrees = std::vector<int>(graph.degree, graph.degree + graph.vertexNum);
    node.X = std::vector<bool>(graph.vertexNum, false);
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
            return 0;
        }
        double density = (double)node.sumDegrees / (node.graphSize * (node.graphSize - 1));
        if(density >= gamma){
            if(node.graphSize >= K){
                K = node.graphSize + 1;
            }
            return 0;
        }
        if(node.graphSize <= K){
            return 0;
        }
        degreeZeroRed = degreeZero_reduction(graph, node, sortedVertices);
    }while(true);
    // Check for Bounds
    uint32_t relax = node.graphSize - K;
    uint32_t UB = 0;
    if(PeelingUB(node.vertexDegrees, sortedVertices, node.X, node.graphSize, node.sumDegrees, gamma, relax)){       
        return 1;
    }else{
        return 0;
    }
}    