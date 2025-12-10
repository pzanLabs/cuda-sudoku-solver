# CUDA Sudoku Solver 

The GPU solver is a hybrid parallel solver implemented in CUDA. It follows a two-phase approach:

1. **Breadth-First Search (BFS) frontier expansion** on the GPU:
   - Starting from the input board, the code expands the current frontier by finding the first empty cell in each board and generating valid child boards (one per valid digit).
   - Expansion is parallelized across many GPU threads; newly generated boards are appended to a global device array.
   - The BFS phase runs for a configurable number of rounds (to control memory growth), and avoids expanding boards that are already invalid.

2. **Depth-First Search (DFS) per-board solver on the GPU**:
   - After BFS stops (either hitting a depth limit or memory/heuristic trigger), the solver runs a backtracking (iterative DFS) solver **in parallel**, one GPU thread per frontier board.
   - The DFS solver uses local per-thread storage and stops early when any thread finds a valid complete solution. The first solution found is copied back to the host.

Memory is carefully considered (boards are stored as 1-byte-per-cell `unsigned char` arrays), atomic operations are used to reserve child slots safely, and device-host synchronization is minimized to reduce overhead. Timing code records both GPU device elapsed time and host wall-clock time.

## Prerequisites
- NVIDIA GPU + CUDA Toolkit (for GPU build).
- `nvcc` available in PATH (CUDA in WSL or native Linux).
- `gcc` (used as the C++ compiler driver in this project). `g++` is not required.
- `make` (optional but recommended).


## Files
- `kernel.cu`  — CUDA GPU solver source (expects a hardcoded input file path inside).
- `cpu.cpp`    — CPU C++ solver (fast MRV + bitmask solver).
- `Makefile`   — build/run helper (targets: `gpu`, `cpu`, `both`, `run-gpu`, `run-cpu`, `run-both`).
- `hard.txt`   — (example) input file with 81 characters (digits `1-9` and `.` or `0` for empty). Put your example here or edit the hardcoded path in the source.

## How to build and run (using the Makefile)
Open a terminal in the project folder and run:

- Build GPU only:
```bash
make gpu
```

- Build CPU only:

```bash
make cpu
```

- Build both:

```bash
make both
```

- Build and run GPU only:

```bash
make run-gpu
```

- Build and run CPU only:

```bash
make run-cpu
```

- Build and run both concurrently

```bash
make run-both
```