#include "CSRGraph.h"


void CSRGraph::create(unsigned int xn,unsigned int xm){
    vertexNum =xn;
    edgeNum =xm;

    dst = (unsigned int*)malloc(sizeof(unsigned int)*2*edgeNum);
    srcPtr = (unsigned int*)malloc(sizeof(unsigned int)*(vertexNum+1));
    degree = (int*)malloc(sizeof(int)*vertexNum);
	DecreaseDegree = (unsigned int*)malloc(sizeof(unsigned int)*vertexNum);
    for(unsigned int i=0;i<vertexNum;i++){
        degree[i]=0;
    }
}

void CSRGraph::copy(CSRGraph g){
    vertexNum =g.vertexNum;
    edgeNum =g.edgeNum;

    dst = (unsigned int*)malloc(sizeof(unsigned int)*2*edgeNum);
    srcPtr = (unsigned int*)malloc(sizeof(unsigned int)*(vertexNum+1));
    degree = (int*)malloc(sizeof(int)*vertexNum);

    for(unsigned int i = 0;i<vertexNum;i++){
        srcPtr[i] = g.srcPtr[i];
        degree[i] = g.degree[i];
    }
    srcPtr[vertexNum] = g.srcPtr[vertexNum];

    for(unsigned int i=0;i<2*edgeNum;i++){
        dst[i] = g.dst[i];
    }

}

void CSRGraph::deleteVertex(unsigned int v){
    assert(v < vertexNum);
    assert(srcPtr[v]+degree[v] <= 2*edgeNum);
    for(int i = srcPtr[v];i<srcPtr[v]+degree[v];i++){
        int neighbor = dst[i];
        assert(neighbor < vertexNum);
        int last = srcPtr[neighbor]+degree[neighbor];
        assert(last <= 2*edgeNum);
        for(int j = srcPtr[neighbor];j<last;j++){
            if(dst[j]==v){
                dst[j] = dst[last-1];
                if(degree[neighbor]!=-1){
                    degree[neighbor]--;
                }
            }
        } 
    }
    degree[v]=-1;
}

unsigned int CSRGraph::findMaxDegree(){
    unsigned int max = 0;
    unsigned int maxd = 0;
    for(unsigned int i=0;i<vertexNum;i++){
        if(degree[i]>maxd){
            maxd = degree[i];
            max = i;
        }
    }
    return max;
}

void CSRGraph::printGraph(){
    std::cout<<"\nDegree Array : ";
    for(unsigned int i=0;i<vertexNum;i++){
        std::cout<<degree[i]<<" ";
    }

    std::cout<<"\nsrcPtration Array : ";
    for(unsigned int i=0;i<vertexNum;i++){
        std::cout<<srcPtr[i]<<" ";
    }

    std::cout<<"\nCGraph Array : ";
    for(unsigned int i=0;i<edgeNum*2;i++){
        std::cout<<dst[i]<<" ";
    }
    std::cout<<"\n";
}

void CSRGraph::del(){
    free(dst);
    dst = NULL;
    free(srcPtr);
    srcPtr = NULL;
    free(degree);
    degree = NULL;
	free(DecreaseDegree);
	DecreaseDegree = NULL;
}

int comp(const void *elem1, const void *elem2)
{
	int f = *((int *)elem1);
	int s = *((int *)elem2);
	if (f > s)
		return 1;
	if (f < s)
		return -1;
	return 0;
}

CSRGraph createCSRGraphFromFile(const char *filename)
{

	CSRGraph graph;
	unsigned int vertexNum;
	unsigned int edgeNum;

	FILE *fp;
	fp = fopen(filename, "r");

	fscanf(fp, "%u%u", &vertexNum, &edgeNum);

	graph.create(vertexNum, edgeNum);

	unsigned int **edgeList = (unsigned int **)malloc(sizeof(unsigned int *) * 2);
	edgeList[0] = (unsigned int *)malloc(sizeof(unsigned int) * edgeNum);
	edgeList[1] = (unsigned int *)malloc(sizeof(unsigned int) * edgeNum);

	for (unsigned int i = 0; i < edgeNum; i++)
	{
		unsigned int v0, v1;
		fscanf(fp, "%u%u", &v0, &v1);
		edgeList[0][i] = v0;
		edgeList[1][i] = v1;
	}

	fclose(fp);

	// Gets the degrees of vertices
	for (unsigned int i = 0; i < edgeNum; i++)
	{
		assert(edgeList[0][i] < vertexNum);
		graph.degree[edgeList[0][i]]++;
		if (edgeList[1][i] >= vertexNum)
		{
			printf("\n%d\n", edgeList[1][i]);
		}
		assert(edgeList[1][i] < vertexNum);
		graph.degree[edgeList[1][i]]++;
	}
	// Fill srcPtration array
	unsigned int nextIndex = 0;
	unsigned int *srcPtr2 = (unsigned int *)malloc(sizeof(unsigned int) * vertexNum);
	for (int i = 0; i < vertexNum; i++)
	{
		graph.srcPtr[i] = nextIndex;
		srcPtr2[i] = nextIndex;
		nextIndex += graph.degree[i];
	}
	graph.srcPtr[vertexNum] = edgeNum * 2;
	// fill Graph Array
	for (unsigned int i = 0; i < edgeNum; i++)
	{
		assert(edgeList[0][i] < vertexNum);
		assert(srcPtr2[edgeList[0][i]] < 2 * edgeNum);
		graph.dst[srcPtr2[edgeList[0][i]]] = edgeList[1][i];
		srcPtr2[edgeList[0][i]]++;
		assert(edgeList[1][i] < vertexNum);
		assert(srcPtr2[edgeList[1][i]] < 2 * edgeNum);
		graph.dst[srcPtr2[edgeList[1][i]]] = edgeList[0][i];
		srcPtr2[edgeList[1][i]]++;
	}

	free(srcPtr2);
	free(edgeList[0]);
	edgeList[0] = NULL;
	free(edgeList[1]);
	edgeList[1] = NULL;
	free(edgeList);
	edgeList = NULL;

	for (unsigned int vertex = 0; vertex < graph.vertexNum; ++vertex)
	{
		qsort(&graph.dst[graph.srcPtr[vertex]], graph.degree[vertex], sizeof(int), comp);
	}
	std::unordered_map<unsigned int, std::vector<unsigned int>> degreeMap;
	for (unsigned int v = 0; v < graph.vertexNum; ++v){
		degreeMap[graph.degree[v]].push_back(v);
	}
	int counter = graph.vertexNum - 1;
	for(unsigned int d = 0; d < graph.vertexNum; ++d){
		if(degreeMap.find(d) != degreeMap.end()){
			for(unsigned int v : degreeMap[d]){
				graph.DecreaseDegree[counter--] = v;				
			}
		}
		if(counter == -1) break;
	}

	return graph;
}