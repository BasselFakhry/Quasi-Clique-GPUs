USE_COUNTERS=0
DISABLE_PEELING_BOUND=0
DISABLE_RIBEIRO_BOUND=0
DISABLE_DOMINATION=0
DISABLE_RULES=0

DEFS = \
    -DUSE_COUNTERS=$(USE_COUNTERS) \
    -DDISABLE_PEELING_BOUND=$(DISABLE_PEELING_BOUND) \
	-DDISABLE_RIBEIRO_BOUND=$(DISABLE_RIBEIRO_BOUND) \
    -DDISABLE_DOMINATION=$(DISABLE_DOMINATION) \
    -DDISABLE_RULES=$(DISABLE_RULES)

NVCC = nvcc
CXX = g++

CUDA_FLAGS = -maxrregcount=31 -w -arch=sm_80 -O2
CXX_FLAGS = -O2 -std=c++11 -w

LDFLAGS = -lcudart

TARGET = mqc

CUDA_SRCS = main.cu
CPP_SRCS = CSRGraph.cpp HelperFunctions.cpp Bounds.cpp QClique.cpp Utils.cpp

CUDA_OBJS = $(CUDA_SRCS:.cu=.o)
CPP_OBJS = $(CPP_SRCS:.cpp=.o)
OBJS = $(CUDA_OBJS) $(CPP_OBJS)

HEADERS = libraries.h CSRGraph.h HelperFunctions.hpp Bounds.hpp QClique.h Utils.h config.h

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) -o $@ $^ $(LDFLAGS)

%.o: %.cu $(HEADERS)
	$(NVCC) $(CUDA_FLAGS) $(DEFS) -c $< -o $@

%.o: %.cpp $(HEADERS)
	$(CXX) $(CXX_FLAGS) $(DEFS) -c $< -o $@

clean:
	rm -f $(TARGET) $(OBJS)