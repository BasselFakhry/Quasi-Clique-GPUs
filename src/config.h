#ifndef CONFIG_H
#define CONFIG_H
#include "libraries.h"


static void usage()
{
    fprintf(stderr,
            "\n"
            "Arguments :\n"
            
            "\n"
            "   -f <Graph File Name>                Used to pass file name containing the graph.\n"
            "                                  - Default : GraphInput.txt\n"
            "\n"
            "   -g <gamma>                       Used to set parameter on which density based \n"
            "                                  quasi-clique run on. Should be a decimal between 0 and 1.\n"
            "                                  - Default : 1\n"
            "\n"
            "   -v <Version>                        Used to set the version of the code to run.\n"
            "                                  - Options : parallel, sequential\n"
            "                                  - Default : parallel\n"
            "\n"
            "   -i <Instance>                        Used to set the instance of the algorithm to run.\n"
            "                                  - Options : hybrid, peeling, construction\n"
            "                                  - Default : hybrid\n"
            "\n"
            "   -d <Use Global Memory>              Used to determine if the code should use \n"
            "                                  global memory for the vertex degree arrays\n"
            "                                  (Mentioned in Referenced Paper). Is either 0 \n"
            "                                  or 1. If not provided by the user it will be \n"
            "                                  determined by the code according to the \n"
            "                                  abilities of the gpu and the size of the graph.\n"
            "\n"
            "   -q <Global Work List Size>          Used to set the global work list size. Must\n"
            "                                  be and Integer and a power of 2\n"
            "                                  - Default : 2^19\n"
            "\n"
            "   -t <Global Work List Threshold>    Used to set the global work list threashold.\n"
            "                                  Must be a Float between 0.0 and 1.0 . It represent\n"
            "                                  a percentage of the global work list.\n"
            "                                  - Default : 1.0\n"
            "\n"
            "   -b <Block Dimension>                Used to set the block dimension to be used\n"
            "                                  by the GPU. Must be an Integer. If not set by \n"
            "                                  the user it will be determined by the code \n"
            "                                  according to the abilities of the gpu and the\n"
            "                                  size of the graph.\n"
            "\n"
            "   -n <Number of Blocks>               Used to determine the numer of blocks for \n"
            "                                  the gpu to run. Must be an Integer. If not \n"
            "                                  determined by the user it will be determined \n"
            "                                  by the code according to the abilities of the\n"
            "                                  gpu and the size of the graph.\n"
            "\n"
            "\n");
}
enum Version
{
    PARALLEL,
    SEQUENTIAL,
};

enum Instance
{
    HYBRID,
    PEELING,
    CONSTRUCTION,
};

static Version parseVersion(const char *s)
{
    if (strcmp(s, "parallel") == 0)
    {
        return PARALLEL;
    }
    else if (strcmp(s, "sequential") == 0)
    {
        return SEQUENTIAL;
    }
    else
    {
        fprintf(stderr, "Unrecognized -v option: %s\n", s);
        exit(0);
    }
}

static Instance parseInstance(const char *s)
{
    if (strcmp(s, "hybrid") == 0)
    {
        return HYBRID;
    }
    else if (strcmp(s, "peeling") == 0)
    {
        return PEELING;
    }
    else if (strcmp(s, "construction") == 0)
    {
        return CONSTRUCTION;
    }
    else
    {
        fprintf(stderr, "Unrecognized -i option: %s\n", s);
        exit(0);
    }
}



static const char *asString(Version version)
{
    switch (version)
    {
    case PARALLEL:
        return "parallel";
    case SEQUENTIAL:
        return "sequential";
    default:
        fprintf(stderr, "Unrecognized version\n");
        exit(0);
    }
}

static const char *asString(Instance instance)
{
    switch (instance)
    {
    case HYBRID:
        return "hybrid";
    case PEELING:
        return "peeling";
    case CONSTRUCTION:
        return "construction";
    default:
        fprintf(stderr, "Unrecognized instance\n");
        exit(0);
    }
}

struct Config
{
    Version version;
    Instance instance;
    double g;
    unsigned int numBlocks;
    unsigned int blockDim;
    unsigned int globalListSize;
    bool userDefMemory;
    bool useGlobalMemory;
    float globalListThreshold;
    const char *graphFileName;
};


static Config parseArgs(int argc, char **argv)
{
    Config config;
    config.version = PARALLEL;
    config.instance = CONSTRUCTION;
    config.g= 1.0;
    config.blockDim = 0;
    config.numBlocks = 0;
    config.userDefMemory = false;
    config.useGlobalMemory = false;
    config.globalListSize = 1 << 19;
    config.globalListThreshold = 1.0;
    config.graphFileName = "GraphInput.txt";

    int opt;
    while ((opt = getopt(argc, argv, "v:i:f:d:v:q:t:g:b:n:h")) >= 0)
    {
        switch (opt)
        {
        case 'v':
            config.version = parseVersion(optarg);
            break;
        case 'i':
            config.instance = parseInstance(optarg);
            break;
        case 'f':
            config.graphFileName = optarg;
            break;
        case 'g':
            config.g = atof(optarg);
            break;
        case 'd':
            config.userDefMemory = true;
            config.useGlobalMemory = atoi(optarg);
            break;
        case 'q':
            config.globalListSize = atoi(optarg);
            break;
        case 't':
            config.globalListThreshold = atof(optarg);
            break;
        case 'b':
            config.blockDim = atoi(optarg);
            break;
        case 'n':
            config.numBlocks = atoi(optarg);
            break;
        case 'h':
            usage();
            exit(0);
        default:
            fprintf(stderr, "\nUnrecognized option!\n");
            exit(0);
        }
    }

    return config;
}

#endif