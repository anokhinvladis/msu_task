ARCH = sm_60
HOST_COMP = mpicc
NVCC ?= nvcc
CXXFLAGS ?= -O2 -std=c++11
NVCCFLAGS ?= -O3 -std=c++11
MPI_DEFINES = -DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1
HYBRID_SOURCE = ../stage3/poisson_hybrid.cpp

export OMPI_CC = gcc

.PHONY: all
all: bin/serial bin/omp bin/mpi bin/hybrid bin/cuda

bin:
	mkdir -p $@

bin/serial: poisson.cpp | bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) -o $@

bin/omp: poisson.cpp | bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp $< $(LDFLAGS) -o $@

bin/mpi: $(HYBRID_SOURCE) | bin
	$(HOST_COMP) $(CPPFLAGS) $(MPI_DEFINES) $(CXXFLAGS) $< $(LDFLAGS) -lstdc++ -lm -o $@

bin/hybrid: $(HYBRID_SOURCE) | bin
	$(HOST_COMP) $(CPPFLAGS) $(MPI_DEFINES) $(CXXFLAGS) -fopenmp $< $(LDFLAGS) -lstdc++ -lm -o $@

.PHONY: FORCE
bin/cuda: poisson_cuda.cu FORCE | bin
	$(NVCC) $(CPPFLAGS) $(MPI_DEFINES) $(NVCCFLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) $< $(LDFLAGS) -lstdc++ -lm -o $@
