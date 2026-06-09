

#include <iostream>
#include <vector>
#include <atomic>
#include <omp.h>
#include <chrono>

using namespace std;

// ==========================================
// Global Variables (Matching Original Code)
// ==========================================

int rows = 10;
int cols = 10;

const int TASK_CUTOFF_DEPTH = 5; // Switch to serial after this depth
const bool SHOW_PATHS = false;   // Disable printing during benchmarking

std::atomic<long> totalPaths(0);

int dx[] = {-1, 1, 0, 0};
int dy[] = {0, 0, -1, 1};


int** allocateMatrix(int r, int c) {
    int** mat = new int*[r];
    for (int i = 0; i < r; i++) {
        mat[i] = new int[c];
    }
    return mat;
}

void freeMatrix(int** mat, int r) {
    for (int i = 0; i < r; i++) {
        delete[] mat[i];
    }
    delete[] mat;
}

// Deep copy: dest must be already allocated
void copyMatrix(int** source, int** dest) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            dest[i][j] = source[i][j];
        }
    }
}

void clearMatrix(int** mat) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            mat[i][j] = 0;
        }
    }
}

// ==========================================
// Core Functions (Matching Original Logic)
// ==========================================

void createMaze(int** maze) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            maze[i][j] = 1; // 1 = Path
        }
    }
}

void addObstacles(int** maze) {
    // Add a simple deterministic pattern of walls
    for (int i = 0; i < rows; i++) {
        if (i % 2 != 0) {
            for (int j = 1; j < cols - 1; j += 2) {
                maze[i][j] = 0; // 0 = Wall
            }
        }
    }
    // Ensure start and end are open
    maze[0][0] = 1;
    maze[rows-1][cols-1] = 1;
}

void displayMaze(int** maze, int** visited) {
    if (!SHOW_PATHS) return;

    // Critical section to prevent garbled output in parallel mode
    #pragma omp critical
    {
        cout << "Path found:" << endl;
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                if (visited[i][j] == 1)
                    cout << " * ";
                else if (maze[i][j] == 0)
                    cout << " # ";
                else
                    cout << " . ";
            }
            cout << endl;
        }
        cout << endl;
    }
}

bool isValidMove(int x, int y, int** maze, int** visited) {
    if (x >= 0 && x < rows && y >= 0 && y < cols) {
        if (maze[x][y] == 1 && visited[x][y] == 0) {
            return true;
        }
    }
    return false;
}

// ==========================================
// 1. Serial Solver (Optimized Backtracking)
// ==========================================
// Uses single 'visited' instance to save memory (unlike original code that copied everywhere)
void solveSerial(int x, int y, int endX, int endY, int** maze, int** visited) {
    if (x == endX && y == endY) {
        visited[x][y] = 1;
        displayMaze(maze, visited);
        totalPaths++;
        visited[x][y] = 0;
        return;
    }

    visited[x][y] = 1;

    for (int dir = 0; dir < 4; dir++) {
        int nx = x + dx[dir];
        int ny = y + dy[dir];

        if (isValidMove(nx, ny, maze, visited)) {
            solveSerial(nx, ny, endX, endY, maze, visited);
        }
    }

    visited[x][y] = 0; // Backtrack
}

// ==========================================
// 2. Parallel Solver (Task Based + Cutoff)
// ==========================================
void solveParallel(int x, int y, int endX, int endY, int** maze, int** visited, int depth) {
    
    if (x == endX && y == endY) {
        visited[x][y] = 1;
        displayMaze(maze, visited);
        totalPaths++;
        return;
    }

    visited[x][y] = 1;

    // Assignment & Orchestration: Cut-off Strategy
    // If deep in recursion, switch to serial to avoid overhead of allocating int** copies
    if (depth > TASK_CUTOFF_DEPTH) {
        // We use the current 'visited' for the serial part.
        // We need to check neighbors here to bridge into solveSerial
        for (int dir = 0; dir < 4; dir++) {
            int nx = x + dx[dir];
            int ny = y + dy[dir];
            if (isValidMove(nx, ny, maze, visited)) {
                solveSerial(nx, ny, endX, endY, maze, visited);
            }
        }
        visited[x][y] = 0;
        return;
    }

    // Decomposition: Create Tasks for branches
    for (int dir = 0; dir < 4; dir++) {
        int nx = x + dx[dir];
        int ny = y + dy[dir];

        if (isValidMove(nx, ny, maze, visited)) {
            // Mapping: Create a deep copy for the new task
            // We MUST copy because 'visited' is a pointer, and tasks run asynchronously.
            int** childVisited = allocateMatrix(rows, cols);
            copyMatrix(visited, childVisited);

            
            #pragma omp task firstprivate(childVisited)
            {
                solveParallel(nx, ny, endX, endY, maze, childVisited, depth + 1);
                
                // Cleanup inside the task after it finishes
                freeMatrix(childVisited, rows);
            }
        }
    }
    
    // Note: We don't strictly need to 'visited[x][y] = 0' here because 
    // in the parallel part, 'visited' is a local copy for this task/tree-node
    // and will be freed by the caller/wrapper.
}


int main() {

    int** maze = allocateMatrix(rows, cols);
    int** visited = allocateMatrix(rows, cols);
    
    createMaze(maze);
    addObstacles(maze);
    clearMatrix(visited);

    cout << "Starting Maze Solver (using int**)..." << endl;
    cout << "Maze Size: " << rows << "x" << cols << endl;
    cout << "Display Paths: " << (SHOW_PATHS ? "Enabled" : "Disabled") << endl;

    // -------------------------------------------------
    // Phase 1: Serial Execution
    // -------------------------------------------------
    cout << "\n--- Phase 1: Serial Execution ---" << endl;
    totalPaths = 0;
    clearMatrix(visited);

    auto startSerial = chrono::high_resolution_clock::now();
    
    solveSerial(0, 0, rows - 1, cols - 1, maze, visited);
    
    auto endSerial = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> serialDuration = endSerial - startSerial;
    
    cout << "Serial Total Paths: " << totalPaths << endl;
    cout << "Serial Time: " << serialDuration.count() << " ms" << endl;

    // -------------------------------------------------
    // Phase 2: Parallel Execution
    // -------------------------------------------------
    cout << "\n--- Phase 2: Parallel Execution ---" << endl;
    cout << "Max Threads: " << omp_get_max_threads() << endl;
    
    totalPaths = 0;
    clearMatrix(visited);

    auto startParallel = chrono::high_resolution_clock::now();

    #pragma omp parallel
    {
        #pragma omp single
        {
            // Initial call needs a copy that the first task owns
            int** initialVisited = allocateMatrix(rows, cols);
            copyMatrix(visited, initialVisited); // copy logic requires source/dest
            
            // We can just use the empty 'visited' as source, or manually clear initialVisited
            clearMatrix(initialVisited); 

            solveParallel(0, 0, rows - 1, cols - 1, maze, initialVisited, 0);
            

            #pragma omp taskwait
            freeMatrix(initialVisited, rows);
        }
    }

    auto endParallel = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> parallelDuration = endParallel - startParallel;

    cout << "Parallel Total Paths: " << totalPaths << endl;
    cout << "Parallel Time: " << parallelDuration.count() << " ms" << endl;

    // -------------------------------------------------
    // Phase 3: Results
    // -------------------------------------------------
    cout << "\n================================" << endl;
    if (parallelDuration.count() > 0) {
        double speedup = serialDuration.count() / parallelDuration.count();
        cout << "Speedup: " << speedup << "x" << endl;
    }
    cout << "================================" << endl;


    freeMatrix(maze, rows);
    freeMatrix(visited, rows);

    return 0;
}