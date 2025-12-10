# Makefile for CPU + GPU sudoku solvers (uses gcc as the host compiler for C++)
# Usage:
#   make gpu        # build GPU executable (nvcc required)
#   make cpu        # build CPU executable (uses gcc -x c++)
#   make both       # build both executables
#   make run-gpu    # build + run GPU executable
#   make run-cpu    # build + run CPU executable
#   make run-both   # build + run BOTH concurrently (background)
#   make clean      # remove binaries

# Tools (override on command line if needed: e.g. make NVCC=/usr/local/cuda/bin/nvcc)
NVCC ?= nvcc
GCC  ?= gcc

NVCCFLAGS ?= -O3
CXXFLAGS  ?= -O3 -std=c++17

GPU_SRC := kernel.cu
CPU_SRC := cpu.cpp

GPU_BIN := gpu_solver
CPU_BIN := cpu_solver

.PHONY: all gpu cpu both run-gpu run-cpu run-both clean

all: both

gpu: $(GPU_BIN)

cpu: $(CPU_BIN)

both: gpu cpu

$(GPU_BIN): $(GPU_SRC)
	@echo "Building GPU solver -> $(GPU_BIN)"
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(CPU_BIN): $(CPU_SRC)
	@echo "Building CPU solver -> $(CPU_BIN) using $(GCC)"
	$(GCC) -x c++ $(CXXFLAGS) $< -o $@ -lstdc++

run-gpu: gpu
	@echo "Running GPU solver..."
	./$(GPU_BIN)

run-cpu: cpu
	@echo "Running CPU solver..."
	./$(CPU_BIN)


run-both: both
	@echo "Running GPU and CPU solvers concurrently..."
	./$(GPU_BIN) & ./$(CPU_BIN) & wait

clean:
	@echo "Cleaning..."
	-rm -f $(GPU_BIN) $(CPU_BIN)
