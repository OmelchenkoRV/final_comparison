// app/services/brute_force_avx512.c
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <immintrin.h>
#include <stdio.h>
#include <time.h>
#include <string.h>
#include <stdlib.h>

#ifdef _MSC_VER
#include <malloc.h>
#include <windows.h>
#define aligned_alloc(alignment, size) _aligned_malloc(size, alignment)
#define aligned_free(ptr) _aligned_free(ptr)
#else
#include <stdlib.h>
#include <sys/time.h>
#define aligned_free(ptr) free(ptr)
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    float it_profit;
    float provider_profit;
} Solution;

typedef struct {
    Solution* solutions;
    size_t capacity;
    size_t size;
    #ifdef _OPENMP
    omp_lock_t lock;
    #endif
} SolutionArray;

// Function to get current time in seconds
double get_current_time() {
    #ifdef _MSC_VER
    LARGE_INTEGER frequency, counter;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / frequency.QuadPart;
    #else
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
    #endif
}

// Function to format time duration
void format_time(double seconds, char* buffer, size_t buffer_size) {
    if (seconds < 60) {
        snprintf(buffer, buffer_size, "%.1fs", seconds);
    } else if (seconds < 3600) {
        int mins = (int)(seconds / 60);
        double secs = seconds - mins * 60;
        snprintf(buffer, buffer_size, "%dm %.0fs", mins, secs);
    } else {
        int hours = (int)(seconds / 3600);
        int mins = (int)((seconds - hours * 3600) / 60);
        snprintf(buffer, buffer_size, "%dh %dm", hours, mins);
    }
}

// Function to format large numbers with separators
void format_number(size_t number, char* buffer, size_t buffer_size) {
    char temp[32];
    int len, commas, total_len, src, dst, count;
    
    sprintf(temp, "%zu", number);

    len = strlen(temp);
    commas = (len - 1) / 3;
    total_len = len + commas;

    if ((int)buffer_size <= total_len) total_len = (int)buffer_size - 1;

    buffer[total_len] = '\0';

    src = len - 1;
    dst = total_len - 1;
    count = 0;

    while (src >= 0) {
        buffer[dst--] = temp[src--];
        count++;
        if (count == 3 && src >= 0) {
            buffer[dst--] = ',';
            count = 0;
        }
    }
}

// Sophisticated progress bar function
void print_progress_bar(size_t current, size_t total, double elapsed_time) {
    const int bar_width = 40;
    float progress = (float)current / total;
    int pos = (int)(bar_width * progress);
    double speed, eta;
    char current_str[32], total_str[32], speed_str[32];
    char elapsed_str[16], eta_str[16];
    int i;

    // Calculate statistics
    speed = current / elapsed_time;
    eta = progress > 0 ? (1.0 - progress) * elapsed_time / progress : 0;

    // Format numbers
    format_number(current, current_str, sizeof(current_str));
    format_number(total, total_str, sizeof(total_str));
    format_number((size_t)speed, speed_str, sizeof(speed_str));

    // Format time
    format_time(elapsed_time, elapsed_str, sizeof(elapsed_str));
    format_time(eta, eta_str, sizeof(eta_str));

    // Print progress bar
    printf("\r");

    // Bar
    printf("[");
    for (i = 0; i < bar_width; i++) {
        if (i < pos) printf("=");
        else if (i == pos) printf(">");
        else printf(" ");
    }
    printf("]");

    // Percentage
    printf(" %5.1f%%", progress * 100.0);

    // Progress counter
    printf(" | %s/%s", current_str, total_str);

    // Speed
    printf(" | %s it/s", speed_str);

    // Time info
    printf(" | Elapsed: %s, ETA: %s", elapsed_str, eta_str);

    fflush(stdout);
}

// Function to initialize solution array
SolutionArray* create_solution_array(size_t initial_capacity) {
    SolutionArray* array = malloc(sizeof(SolutionArray));
    array->solutions = malloc(sizeof(Solution) * initial_capacity);
    array->capacity = initial_capacity;
    array->size = 0;
    #ifdef _OPENMP
    omp_init_lock(&array->lock);
    #endif
    return array;
}

// Add solution to array (thread-safe)
void add_solution(SolutionArray* array, Solution sol) {
    #ifdef _OPENMP
    omp_set_lock(&array->lock);
    #endif
    {
        if (array->size >= array->capacity) {
            array->capacity *= 2;
            array->solutions = realloc(array->solutions, sizeof(Solution) * array->capacity);
        }
        array->solutions[array->size++] = sol;
    }
    #ifdef _OPENMP
    omp_unset_lock(&array->lock);
    #endif
}

// Evaluate objectives using AVX-512
void evaluate_objectives_avx512(
    const float* position,
    const float* avg_orders,
    const float* price,
    const float* discount_rates,
    const float* p_matrix,
    const float* s_matrix,
    int k,
    int m,
    float* it_profit,
    float* provider_profit
) {
    // Initialize AVX-512 registers
    __m512 sum_it = _mm512_setzero_ps();
    __m512 sum_prov = _mm512_setzero_ps();
    int i = 0;
    int idx, service_idx;
    __m512 pos;
    __mmask16 mask;
    int j;
    float temp_it = 0.0f, temp_prov = 0.0f;
    float base, discounted, revenue, cost, profit;
    int service, provider;

    // Process 16 elements at a time with AVX-512
    for (; i <= k * m - 16; i += 16) {
        // Load position data
        pos = _mm512_loadu_ps(&position[i]);

        // Create mask for active elements (position > 0.5)
        mask = _mm512_cmp_ps_mask(pos, _mm512_set1_ps(0.5f), _CMP_GT_OQ);

        if (_mm512_kortestz(mask, mask)) {
            continue;  // Skip if no active elements
        }

        // Calculate indices - Windows-specific version
        for (j = 0; j < 16; j++) {
            if (mask & (1 << j)) {
                idx = i + j;
                service_idx = idx / m;

                // Calculate IT profit
                base = price[service_idx] * avg_orders[service_idx];
                discounted = base * (1.0f - discount_rates[idx]);
                sum_it = _mm512_mask_add_ps(sum_it, 1 << j, sum_it, _mm512_set1_ps(discounted));

                // Calculate provider profit
                revenue = p_matrix[idx] * (1.0f - discount_rates[idx]) * avg_orders[service_idx];
                cost = s_matrix[idx] * avg_orders[service_idx] * 0.7f;
                profit = revenue - cost;
                sum_prov = _mm512_mask_add_ps(sum_prov, 1 << j, sum_prov, _mm512_set1_ps(profit));
            }
        }
    }

    // Process remaining elements
    for (; i < k * m; i++) {
        if (position[i] > 0.5f) {
            service = i / m;
            provider = i % m;

            base = price[service] * avg_orders[service];
            discounted = base * (1.0f - discount_rates[i]);
            temp_it += discounted;

            revenue = p_matrix[i] * (1.0f - discount_rates[i]) * avg_orders[service];
            cost = s_matrix[i] * avg_orders[service] * 0.7f;
            temp_prov += (revenue - cost);
        }
    }

    // Reduce AVX-512 register to scalar
    *it_profit = _mm512_reduce_add_ps(sum_it) + temp_it;
    *provider_profit = _mm512_reduce_add_ps(sum_prov) + temp_prov;

    *it_profit = fmaxf(1.0f, *it_profit);
    *provider_profit = fmaxf(1.0f, *provider_profit);
}

// Comparison function for qsort by IT profit (descending)
int compare_by_it_profit(const void* a, const void* b) {
    Solution* sa = (Solution*)a;
    Solution* sb = (Solution*)b;
    
    // Sort in descending order
    if (sa->it_profit > sb->it_profit) return -1;
    if (sa->it_profit < sb->it_profit) return 1;
    
    // If IT profits equal, sort by provider profit descending
    if (sa->provider_profit > sb->provider_profit) return -1;
    if (sa->provider_profit < sb->provider_profit) return 1;
    
    return 0;
}

// Kung's algorithm for optimal Pareto filtering in 2D
// This is O(n log n) for 2 objectives
SolutionArray* kung_filter_2d(Solution* solutions, size_t size) {
    SolutionArray* pareto;
    float max_provider_profit;
    size_t i;
    
    if (size == 0) return create_solution_array(0);
    
    // Sort solutions by first objective (IT profit) in descending order
    qsort(solutions, size, sizeof(Solution), compare_by_it_profit);
    
    // The Pareto filter in sorted order
    pareto = create_solution_array(1024);
    max_provider_profit = -INFINITY;
    
    for (i = 0; i < size; i++) {
        // Since IT profits are sorted in descending order, we only need to check
        // if provider profit is better than all previous non-dominated solutions
        if (solutions[i].provider_profit > max_provider_profit) {
            add_solution(pareto, solutions[i]);
            max_provider_profit = solutions[i].provider_profit;
        }
    }
    
    return pareto;
}

// Progressive Pareto filtering with batching
SolutionArray* progressive_pareto_filter(
    const float* avg_orders,
    const float* price,
    const float* discount_rates,
    const float* p_matrix,
    const float* s_matrix,
    int k,
    int m,
    size_t total,
    size_t batch_size
) {
    SolutionArray* pareto;
    double last_progress_time, start_time;
    size_t progress_interval;
    size_t batch_start, batch_end, current_batch_size;
    Solution* batch_solutions;
    size_t batch_idx;
    float* position;
    long long mask_idx;
    size_t idx;
    float it_profit, provider_profit;
    Solution sol;
    double current_time, elapsed;
    SolutionArray* batch_pareto;
    size_t total_size;
    Solution* merged_solutions;
    SolutionArray* merged_pareto;
    double final_elapsed;
    
    pareto = create_solution_array(1024);
    
    // Process in smaller batches to avoid memory issues
    last_progress_time = get_current_time();
    start_time = last_progress_time;
    progress_interval = total / 200;  // Update every 0.5%
    if (progress_interval < 5000) progress_interval = 5000;
    if (progress_interval > total / 10) progress_interval = total / 10;
    
    for (batch_start = 0; batch_start < total; batch_start += batch_size) {
        batch_end = (batch_start + batch_size < total) ? batch_start + batch_size : total;
        current_batch_size = batch_end - batch_start;
        
        batch_solutions = malloc(current_batch_size * sizeof(Solution));
        if (!batch_solutions) {
            fprintf(stderr, "Memory allocation failed!\n");
            exit(1);
        }
        
        batch_idx = 0;
        
        #ifdef _OPENMP
        #pragma omp parallel private(position, mask_idx, idx, it_profit, provider_profit, sol, current_time, elapsed)
        #endif
        {
            position = aligned_alloc(64, k * m * sizeof(float));
            
            #ifdef _OPENMP
            #pragma omp for
            #endif
            // Use long long for MSVC OpenMP compatibility
            for (mask_idx = (long long)batch_start; mask_idx < (long long)batch_end; mask_idx++) {
                // Decode mask into position array
                for (idx = 0; idx < k * m; idx++) {
                    position[idx] = ((size_t)mask_idx >> idx) & 1 ? 1.0f : 0.0f;
                }
                
                // Evaluate objectives
                evaluate_objectives_avx512(position, avg_orders, price, discount_rates,
                                         p_matrix, s_matrix, k, m, &it_profit, &provider_profit);
                
                // Store in batch array
                sol.it_profit = it_profit;
                sol.provider_profit = provider_profit;
                
                #ifdef _OPENMP
                #pragma omp critical
                #endif
                {
                    batch_solutions[batch_idx++] = sol;
                }
                
                // Update progress periodically from master thread
                #ifdef _OPENMP
                if (omp_get_thread_num() == 0 && mask_idx % progress_interval == 0) {
                #else
                if (mask_idx % progress_interval == 0) {
                #endif
                    current_time = get_current_time();
                    if (current_time - last_progress_time > 0.5) {  // Update at most every 0.5 seconds
                        elapsed = current_time - start_time;
                        print_progress_bar((size_t)mask_idx, total, elapsed);
                        last_progress_time = current_time;
                    }
                }
            }
            
            aligned_free(position);
        }
        
        // Filter this batch using Kung's algorithm
        batch_pareto = kung_filter_2d(batch_solutions, current_batch_size);
        
        // Merge with global Pareto front
        if (pareto->size == 0) {
            // First batch, just copy
            free(pareto->solutions);
            free(pareto);
            pareto = batch_pareto;
        } else {
            // Merge two Pareto fronts
            total_size = pareto->size + batch_pareto->size;
            merged_solutions = malloc(total_size * sizeof(Solution));
            
            // Copy both arrays
            memcpy(merged_solutions, pareto->solutions, pareto->size * sizeof(Solution));
            memcpy(merged_solutions + pareto->size, batch_pareto->solutions, batch_pareto->size * sizeof(Solution));
            
            // Filter merged array
            merged_pareto = kung_filter_2d(merged_solutions, total_size);
            
            // Replace old pareto with merged result
            free(pareto->solutions);
            free(pareto);
            pareto = merged_pareto;
            
            // Clean up
            free(merged_solutions);
            free(batch_pareto->solutions);
            free(batch_pareto);
        }
        
        free(batch_solutions);
    }
    
    // Ensure progress bar reaches 100%
    final_elapsed = get_current_time() - start_time;
    print_progress_bar(total, total, final_elapsed);
    printf("\n\n");  // Two new lines after progress bar
    
    return pareto;
}

// Parallel brute force using AVX-512 with progressive Pareto filtering
static PyObject* brute_force_avx512(PyObject* self, PyObject* args) {
    PyArrayObject *py_price, *py_support_cost, *py_daily_orders;
    int n_days, num_providers;
    float* price, *support_cost, *daily_orders;
    int k, m, problem_size;
    float* avg_orders;
    int i, day, j, idx;
    float sum;
    float* discount_rates, *p_matrix, *s_matrix;
    size_t total;
    char total_str[32];
    size_t batch_size;
    SolutionArray* pareto;
    PyObject* result;
    PyObject* tuple;
    size_t pareto_idx;

    if (!PyArg_ParseTuple(args, "O!O!O!ii",
                          &PyArray_Type, &py_price,
                          &PyArray_Type, &py_support_cost,
                          &PyArray_Type, &py_daily_orders,
                          &n_days, &num_providers)) {
        return NULL;
    }

    // Get array data
    price = (float*)PyArray_DATA(py_price);
    support_cost = (float*)PyArray_DATA(py_support_cost);
    daily_orders = (float*)PyArray_DATA(py_daily_orders);

    k = (int)PyArray_DIM(py_price, 0);
    m = num_providers;
    problem_size = k * m;

    // Calculate average orders
    avg_orders = malloc(k * sizeof(float));
    for (i = 0; i < k; i++) {
        sum = 0.0f;
        for (day = 0; day < n_days; day++) {
            sum += daily_orders[day * k + i];
        }
        avg_orders[i] = sum / n_days;
    }

    // Create problem data matrices
    discount_rates = malloc(k * m * sizeof(float));
    p_matrix = malloc(k * m * sizeof(float));
    s_matrix = malloc(k * m * sizeof(float));

    srand(42);  // For reproducibility
    srand(42);  // For reproducibility
    for (i = 0; i < k; i++) {
        for (j = 0; j < m; j++) {
            idx = i * m + j;
            discount_rates[idx] = ((float)rand() / RAND_MAX) * 0.1f;
            s_matrix[idx] = support_cost[i] * (0.9f + 0.2f * ((float)rand() / RAND_MAX));
            p_matrix[idx] = price[i] * (0.95f + 0.1f * ((float)rand() / RAND_MAX));
        }
    }

    // Calculate total combinations
    total = 1ULL << problem_size;

    // Print initial information
    format_number(total, total_str, sizeof(total_str));
    printf("Running AVX-512 brute force for %d services × %d providers\n", k, m);
    printf("Total combinations: %s\n\n", total_str);

    // Choose appropriate batch size based on problem size
    batch_size = 1 << 20;  // 1 million combinations per batch
    if (total < batch_size) batch_size = total;

    // Use progressive filtering
    pareto = progressive_pareto_filter(
        avg_orders, price, discount_rates, p_matrix, s_matrix,
        k, m, total, batch_size
    );

    // Convert to Python list of tuples
    result = PyList_New((Py_ssize_t)pareto->size);
    for (pareto_idx = 0; pareto_idx < pareto->size; pareto_idx++) {
        tuple = PyTuple_New(2);
        PyTuple_SetItem(tuple, 0, PyFloat_FromDouble(pareto->solutions[pareto_idx].it_profit));
        PyTuple_SetItem(tuple, 1, PyFloat_FromDouble(pareto->solutions[pareto_idx].provider_profit));
        PyList_SetItem(result, (Py_ssize_t)pareto_idx, tuple);
    }

    // Cleanup
    free(avg_orders);
    free(discount_rates);
    free(p_matrix);
    free(s_matrix);
    free(pareto->solutions);
    free(pareto);

    return result;
}

static PyMethodDef methods[] = {
    {"brute_force_avx512", brute_force_avx512, METH_VARARGS, "AVX-512 optimized brute force"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef bruteforce_avx512_module = {
    PyModuleDef_HEAD_INIT,
    "bruteforce_avx512",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit_bruteforce_avx512(void) {
    import_array();
    return PyModule_Create(&bruteforce_avx512_module);
}