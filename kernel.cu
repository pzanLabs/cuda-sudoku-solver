#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <iomanip>

#define N 9
#define BOARD_SIZE 81
#define SQRT_N 3

// Memory Capacity
#define MAX_BOARDS 5000000 
#define BFS_THREADS_PER_BLOCK 256
#define DFS_THREADS_PER_BLOCK 64
#define BFS_DEPTH_LIMIT 15

#define CUDACHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        exit(EXIT_FAILURE); \
    } \
} while(0)


// Check if placing 'val' at 'idx' is valid on board
__device__ inline bool is_valid(const unsigned char* board, int idx, unsigned char val) {
    int r = idx / N;
    int c = idx % N;

    // row
    for (int k = 0; k < N; ++k) {
        if (board[r * N + k] == val) return false;
    }
    // col
    for (int k = 0; k < N; ++k) {
        if (board[k * N + c] == val) return false;
    }
    // box
    int startRow = (r / SQRT_N) * SQRT_N;
    int startCol = (c / SQRT_N) * SQRT_N;
    for (int i = 0; i < SQRT_N; ++i) {
        for (int j = 0; j < SQRT_N; ++j) {
            if (board[(startRow + i) * N + (startCol + j)] == val) return false;
        }
    }
    return true;
}

// Validate a whole board
__device__ bool board_valid(const unsigned char* board) {
    for (int k = 0; k < BOARD_SIZE; ++k) {
        unsigned char v = board[k];
        if (v != 0) {
            int r = k / N;
            int c = k % N;
            // row
            for (int cc = 0; cc < N; ++cc) {
                if (cc != c && board[r * N + cc] == v) return false;
            }
            // col
            for (int rr = 0; rr < N; ++rr) {
                if (rr != r && board[rr * N + c] == v) return false;
            }
            // box
            int startRow = (r / SQRT_N) * SQRT_N;
            int startCol = (c / SQRT_N) * SQRT_N;
            for (int i = 0; i < SQRT_N; ++i) {
                for (int j = 0; j < SQRT_N; ++j) {
                    int rr = startRow + i;
                    int cc = startCol + j;
                    int idx = rr * N + cc;
                    if (idx != k && board[idx] == v) return false;
                }
            }
        }
    }
    return true;
}

// Reserve a slot in d_count but do not allow it to exceed MAX_BOARDS
// Returns the reserved index, or -1 on failure
__device__ inline int reserve_slot_bounded(int* d_count) {
    int old = atomicAdd(d_count, 0);
    while (true) {
        if (old >= MAX_BOARDS) return -1;
        int prev = atomicCAS(d_count, old, old + 1);
        if (prev == old) return old;
        old = prev;
    }
}


// BFS Kernel: expand boards [startIdx, endIdx)
// d_boards: big array of boards stored contiguous as unsigned char
__global__ void kernel_bfs_expand(unsigned char* d_boards, int startIdx, int endIdx, int* d_count) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = startIdx + tid; i < endIdx; i += stride) {
        unsigned char* parent = d_boards + (size_t)i * BOARD_SIZE;

        if (!board_valid(parent)) continue;

        int emptyPos = -1;
        for (int k = 0; k < BOARD_SIZE; ++k) {
            if (parent[k] == 0) {
                emptyPos = k;
                break;
            }
        }
        if (emptyPos == -1) {
            continue;
        }

        for (unsigned char v = 1; v <= 9; ++v) {
            if (is_valid(parent, emptyPos, v)) {
                int childIdx = reserve_slot_bounded(d_count);
                if (childIdx == -1) {
                    continue;
                }
                unsigned char* child = d_boards + (size_t)childIdx * BOARD_SIZE;
                for (int k = 0; k < BOARD_SIZE; ++k) {
                    child[k] = parent[k];
                }
                child[emptyPos] = v;
            }
        }
    }
}

// DFS Kernel: each thread takes a board and runs an iterative backtracking solver
// d_solution: place final solved board here (first solver to set d_found wins)
__global__ void kernel_dfs_solve(unsigned char* d_boards, int startIdx, int endIdx, unsigned char* d_solution, int* d_found) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = startIdx + tid; i < endIdx; i += stride) {
        if (atomicAdd(d_found, 0) != 0) return;

        unsigned char localBoard[BOARD_SIZE];
        unsigned char emptyIndices[BOARD_SIZE];
        unsigned char valStack[BOARD_SIZE];
        int nEmpty = 0;

        unsigned char* globalSrc = d_boards + (size_t)i * BOARD_SIZE;
        for (int k = 0; k < BOARD_SIZE; ++k) {
            unsigned char val = globalSrc[k];
            localBoard[k] = val;
            valStack[k] = 0;
            if (val == 0) emptyIndices[nEmpty++] = (unsigned char)k;
        }

        if (nEmpty == 0) {
            if (board_valid(localBoard)) {
                if (atomicExch(d_found, 1) == 0) {
                    for (int k = 0; k < BOARD_SIZE; ++k) d_solution[k] = localBoard[k];
                }
                return;
            }
            else {
                continue;
            }
        }

        // Iterative backtracking using stacks
        int stackPtr = 0;
        while (stackPtr >= 0) {
            if (atomicAdd(d_found, 0) != 0) return;

            if (stackPtr == nEmpty) {
                if (atomicExch(d_found, 1) == 0) {
                    for (int k = 0; k < BOARD_SIZE; ++k) d_solution[k] = localBoard[k];
                }
                return;
            }

            int cellIdx = emptyIndices[stackPtr];
            unsigned char startVal = valStack[stackPtr] + 1;
            bool moved = false;

            for (unsigned char v = startVal; v <= 9; ++v) {
                if (is_valid(localBoard, cellIdx, v)) {
                    localBoard[cellIdx] = v;
                    valStack[stackPtr] = v;
                    stackPtr++;
                    moved = true;
                    break;
                }
            }

            if (!moved) {
                // backtrack
                localBoard[cellIdx] = 0;
                valStack[stackPtr] = 0;
                stackPtr--;
            }
        }
    }
}

void print_board(const unsigned char* board) {
    for (int i = 0; i < N; ++i) {
        if (i % 3 == 0) std::cout << "+-------+-------+-------+\n";
        for (int j = 0; j < N; ++j) {
            if (j % 3 == 0) std::cout << "| ";
            unsigned char val = board[i * N + j];
            std::cout << (val == 0 ? '.' : char('0' + val)) << " ";
        }
        std::cout << "|\n";
    }
    std::cout << "+-------+-------+-------+\n";
}

bool load_board(const char* filename, unsigned char* h_board) {
    std::ifstream file(filename);
    if (!file.is_open()) return false;
    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    int count = 0;
    for (char c : content) {
        if (c == '.' || c == '0') {
            if (count < BOARD_SIZE) h_board[count++] = 0;
        }
        else if (c >= '1' && c <= '9') {
            if (count < BOARD_SIZE) h_board[count++] = (unsigned char)(c - '0');
        }
        if (count == BOARD_SIZE) break;
    }
    return count == BOARD_SIZE;
}

int main() {
    const char* INPUT_FILE = "hard.txt";

    // Host board
    unsigned char h_board[BOARD_SIZE];
    if (!load_board(INPUT_FILE, h_board)) {
        std::cerr << "Error reading board or invalid format. Use 81 chars (1-9 or . or 0 for empty). "
            << "Tried to load: " << INPUT_FILE << std::endl;
        return 1;
    }
    std::cout << "Input Board (" << INPUT_FILE << "):\n";
    print_board(h_board);

    // Device allocations
    unsigned char* d_boards = nullptr;
    int* d_count = nullptr;
    int* d_found = nullptr;
    unsigned char* d_solution = nullptr;

    size_t boardMemSize = (size_t)MAX_BOARDS * BOARD_SIZE * sizeof(unsigned char);
    CUDACHECK(cudaMalloc(&d_boards, boardMemSize));
    CUDACHECK(cudaMalloc(&d_count, sizeof(int)));
    CUDACHECK(cudaMalloc(&d_found, sizeof(int)));
    CUDACHECK(cudaMalloc(&d_solution, BOARD_SIZE * sizeof(unsigned char)));

    CUDACHECK(cudaMemset(d_boards, 0, boardMemSize));

    // Initialize
    int initialCount = 1;
    int zero = 0;
    CUDACHECK(cudaMemcpy(d_boards, h_board, BOARD_SIZE * sizeof(unsigned char), cudaMemcpyHostToDevice));
    CUDACHECK(cudaMemcpy(d_count, &initialCount, sizeof(int), cudaMemcpyHostToDevice));
    CUDACHECK(cudaMemcpy(d_found, &zero, sizeof(int), cudaMemcpyHostToDevice));

    // Get device limits to cap grid size
    cudaDeviceProp prop;
    CUDACHECK(cudaGetDeviceProperties(&prop, 0));
    int maxGridX = prop.maxGridSize[0];

    // timer
    auto host_start = std::chrono::steady_clock::now();

    cudaEvent_t gpu_start, gpu_stop;
    CUDACHECK(cudaEventCreate(&gpu_start));
    CUDACHECK(cudaEventCreate(&gpu_stop));
    CUDACHECK(cudaEventRecord(gpu_start)); 

    // BFS Phase
    int bfsStart = 0;
    int bfsEnd = 1;
    std::cout << "\nStarting BFS Expansion (Max Depth: " << BFS_DEPTH_LIMIT << ")...\n";

    for (int depth = 0; depth < BFS_DEPTH_LIMIT; ++depth) {
        int currentCount = 0;
        CUDACHECK(cudaMemcpy(&currentCount, d_count, sizeof(int), cudaMemcpyDeviceToHost));

        bfsEnd = currentCount;
        int boardsToProcess = bfsEnd - bfsStart;
        if (boardsToProcess <= 0) {
            std::cout << "No boards to process at depth " << depth << ".\n";
            break;
        }

        long long neededBlocks = (boardsToProcess + BFS_THREADS_PER_BLOCK - 1) / BFS_THREADS_PER_BLOCK;
        int numBlocks = (int)neededBlocks;
        if (numBlocks > maxGridX) numBlocks = maxGridX;

        kernel_bfs_expand << <numBlocks, BFS_THREADS_PER_BLOCK >> > (d_boards, bfsStart, bfsEnd, d_count);
        CUDACHECK(cudaDeviceSynchronize());

        int newCount = 0;
        CUDACHECK(cudaMemcpy(&newCount, d_count, sizeof(int), cudaMemcpyDeviceToHost));

        std::cout << "Depth " << depth << ": Processed " << boardsToProcess
            << " boards. Total boards generated: " << newCount << "\n";

        if (newCount >= (MAX_BOARDS - 100000)) {
            std::cout << "Warning: Approaching memory limit (" << newCount << " boards). Switching to DFS early.\n";
            bfsStart = bfsEnd;
            break;
        }

        bfsStart = bfsEnd;
    }

    // DFS Phase: process boards in [bfsStart, finalCount)
    int finalCount = 0;
    CUDACHECK(cudaMemcpy(&finalCount, d_count, sizeof(int), cudaMemcpyDeviceToHost));
    int dfsStart = bfsStart;
    int dfsCount = finalCount - dfsStart;

    std::cout << "\nSwitching to DFS. Processing " << dfsCount << " boards in parallel...\n";

    if (dfsCount > 0) {
        long long neededBlocks = (dfsCount + DFS_THREADS_PER_BLOCK - 1) / DFS_THREADS_PER_BLOCK;
        int numBlocks = (int)neededBlocks;
        if (numBlocks > maxGridX) numBlocks = maxGridX;

        kernel_dfs_solve << <numBlocks, DFS_THREADS_PER_BLOCK >> > (d_boards, dfsStart, finalCount, d_solution, d_found);
        CUDACHECK(cudaDeviceSynchronize());
    }
    else {
        std::cout << "No frontier boards to DFS; finishing.\n";
    }

    CUDACHECK(cudaDeviceSynchronize());
    CUDACHECK(cudaEventRecord(gpu_stop));
    CUDACHECK(cudaEventSynchronize(gpu_stop));

    float gpu_ms = 0.f;
    CUDACHECK(cudaEventElapsedTime(&gpu_ms, gpu_start, gpu_stop));

    auto host_end = std::chrono::steady_clock::now();
    auto host_ms = std::chrono::duration_cast<std::chrono::milliseconds>(host_end - host_start).count();

    // print results
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "\nTiming:\n";
    std::cout << "  Host elapsed time : " << (host_ms / 1000.0) << " s (" << host_ms << " ms)\n";
    std::cout << "  GPU elapsed time  : " << (gpu_ms / 1000.0f) << " s (" << gpu_ms << " ms)\n";

    CUDACHECK(cudaEventDestroy(gpu_start));
    CUDACHECK(cudaEventDestroy(gpu_stop));


    // Output Results
    int found = 0;
    CUDACHECK(cudaMemcpy(&found, d_found, sizeof(int), cudaMemcpyDeviceToHost));
    if (found) {
        CUDACHECK(cudaMemcpy(h_board, d_solution, BOARD_SIZE * sizeof(unsigned char), cudaMemcpyDeviceToHost));
        std::cout << "\nSolution Found:\n";
        print_board(h_board);
    }
    else {
        std::cout << "\nNo solution found.\n";
    }

    cudaFree(d_boards);
    cudaFree(d_count);
    cudaFree(d_found);
    cudaFree(d_solution);

    return 0;
}
