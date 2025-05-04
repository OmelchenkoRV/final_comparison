// app/services/brute_force_avx512.c
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <immintrin.h>
#include <stdio.h>
#include <time.h>
#include <string.h>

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
    snprintf(temp, sizeof(temp), "%zu", number);

    int len = strlen(temp);
    int commas = (len - 1) / 3;
    int total_len = len + commas;

    if (total_len >= buffer_size) total_len = buffer_size - 1;

    buffer[total_len] = '\0';

    int src = len - 1;
    int dst = total_len - 1;
    int count = 0;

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

    // Calculate statistics
    double speed = current / elapsed_time;
    double eta = progress > 0 ? (1.0 - progress) * elapsed_time / progress : 0;

    // Format numbers
    char current_str[32], total_str[32], speed_str[32];
    format_number(current, current_str, sizeof(current_str));
    format_number(total, total_str, sizeof(total_str));
    format_number((size_t)speed, speed_str, sizeof(speed_str));

    // Format time
    char elapsed_str[16], eta_str[16];
    format_time(elapsed_time, elapsed_str, sizeof(elapsed_str));
    format_time(eta, eta_str, sizeof(eta_str));

    // Print progress bar
    printf("\r");

    // Bar
    printf("[");
    int i;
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
    // Process 16 elements at a time with AVX-512
    for (; i <= k * m - 16; i += 16) {
        // Load position data
        __m512 pos = _mm512_loadu_ps(&position[i]);

        // Create mask for active elements (position > 0.5)
        __mmask16 mask = _mm512_cmp_ps_mask(pos, _mm512_set1_ps(0.5f), _CMP_GT_OQ);

        if (_mm512_kortestz(mask, mask)) {
            continue;  // Skip if no active elements
        }

        // Calculate indices - Windows-specific version
        int j;
        for (j = 0; j < 16; j++) {
            if (mask & (1 << j)) {
                int idx = i + j;
                int service_idx = idx / m;

                // Calculate IT profit
                float base = price[service_idx] * avg_orders[service_idx];
                float discounted = base * (1.0f - discount_rates[idx]);
                sum_it = _mm512_mask_add_ps(sum_it, 1 << j, sum_it, _mm512_set1_ps(discounted));

                // Calculate provider profit
                float revenue = p_matrix[idx] * (1.0f - discount_rates[idx]) * avg_orders[service_idx];
                float cost = s_matrix[idx] * avg_orders[service_idx] * 0.7f;
                float profit = revenue - cost;
                sum_prov = _mm512_mask_add_ps(sum_prov, 1 << j, sum_prov, _mm512_set1_ps(profit));
            }
        }
    }

    // Process remaining elements
    float temp_it = 0.0f, temp_prov = 0.0f;
    for (; i < k * m; i++) {
        if (position[i] > 0.5f) {
            int service = i / m;
            int provider = i % m;

            float base = price[service] * avg_orders[service];
            float discounted = base * (1.0f - discount_rates[i]);
            temp_it += discounted;

            float revenue = p_matrix[i] * (1.0f - discount_rates[i]) * avg_orders[service];
            float cost = s_matrix[i] * avg_orders[service] * 0.7f;
            temp_prov += (revenue - cost);
        }
    }

    // Reduce AVX-512 register to scalar
    *it_profit = _mm512_reduce_add_ps(sum_it) + temp_it;
    *provider_profit = _mm512_reduce_add_ps(sum_prov) + temp_prov;

    *it_profit = fmaxf(1.0f, *it_profit);
    *provider_profit = fmaxf(1.0f, *provider_profit);
}

// Parallel brute force using AVX-512 and OpenMP
static PyObject* brute_force_avx512(PyObject* self, PyObject* args) {
    PyArrayObject *py_price, *py_support_cost, *py_daily_orders;
    int n_days, num_providers;

    if (!PyArg_ParseTuple(args, "O!O!O!ii",
                          &PyArray_Type, &py_price,
                          &PyArray_Type, &py_support_cost,
                          &PyArray_Type, &py_daily_orders,
                          &n_days, &num_providers)) {
        return NULL;
    }

    // Get array data
    float* price = (float*)PyArray_DATA(py_price);
    float* support_cost = (float*)PyArray_DATA(py_support_cost);
    float* daily_orders = (float*)PyArray_DATA(py_daily_orders);

    int k = (int)PyArray_DIM(py_price, 0);
    int m = num_providers;
    int problem_size = k * m;

    // Calculate average orders
    float* avg_orders = malloc(k * sizeof(float));
    for (int i = 0; i < k; i++) {
        float sum = 0.0f;
        for (int day = 0; day < n_days; day++) {
            sum += daily_orders[day * k + i];
        }
        avg_orders[i] = sum / n_days;
    }

    // Create problem data matrices
    float* discount_rates = malloc(k * m * sizeof(float));
    float* p_matrix = malloc(k * m * sizeof(float));
    float* s_matrix = malloc(k * m * sizeof(float));

    srand(42);  // For reproducibility
    for (int i = 0; i < k; i++) {
        for (int j = 0; j < m; j++) {
            int idx = i * m + j;
            discount_rates[idx] = ((float)rand() / RAND_MAX) * 0.1f;
            s_matrix[idx] = support_cost[i] * (0.9f + 0.2f * ((float)rand() / RAND_MAX));
            p_matrix[idx] = price[i] * (0.95f + 0.1f * ((float)rand() / RAND_MAX));
        }
    }

    // Calculate total combinations
    size_t total = 1ULL << problem_size;

    // Print initial information
    char total_str[32];
    format_number(total, total_str, sizeof(total_str));
    printf("Running AVX-512 brute force for %d services × %d providers\n", k, m);
    printf("Total combinations: %s\n\n", total_str);

    // Create solution array
    SolutionArray* solutions = create_solution_array(1024);

    // Variables for progress tracking
    size_t progress_interval = total / 200;  // Update every 0.5%
    if (progress_interval < 5000) progress_interval = 5000;  // At least every 5k
    if (progress_interval > total / 10) progress_interval = total / 10;  // At most 10 updates

    size_t processed = 0;
    double start_time = get_current_time();

    // OpenMP parallel processing
    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    {
        float* position = aligned_alloc(64, k * m * sizeof(float));

        // MSVC OpenMP requires signed integer loop variable
        intptr_t mask;
        #ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1024)
        #endif
        for (mask = 0; mask < (intptr_t)total; mask++) {
            // Decode mask into position array
            int idx;
            for (idx = 0; idx < k * m; idx++) {
                position[idx] = ((mask >> idx) & 1) ? 1.0f : 0.0f;
            }

            // Evaluate objectives
            float it_profit, provider_profit;
            evaluate_objectives_avx512(position, avg_orders, price, discount_rates,
                                     p_matrix, s_matrix, k, m, &it_profit, &provider_profit);

            Solution sol = {it_profit, provider_profit};
            add_solution(solutions, sol);

            // Update progress (thread-safe)
            #ifdef _OPENMP
            #pragma omp atomic
            #endif
            processed++;

            // Print progress periodically from master thread only
            #ifdef _OPENMP
            if (omp_get_thread_num() == 0 && processed % progress_interval == 0) {
            #else
            if (processed % progress_interval == 0) {
            #endif
                double elapsed = get_current_time() - start_time;
                print_progress_bar(processed, total, elapsed);
            }
        }

        aligned_free(position);
    }

    // Ensure progress bar reaches 100%
    double final_elapsed = get_current_time() - start_time;
    print_progress_bar(total, total, final_elapsed);
    printf("\n\n");  // Two new lines after progress bar

    // Filter for Pareto front
    SolutionArray* pareto = create_solution_array(solutions->size);

    for (size_t i = 0; i < solutions->size; i++) {
        Solution p = solutions->solutions[i];
        int dominated = 0;

        for (size_t j = 0; j < solutions->size; j++) {
            if (i == j) continue;

            Solution q = solutions->solutions[j];
            if ((q.it_profit >= p.it_profit && q.provider_profit >= p.provider_profit) &&
                (q.it_profit > p.it_profit || q.provider_profit > p.provider_profit)) {
                dominated = 1;
                break;
            }
        }

        if (!dominated) {
            pareto->solutions[pareto->size++] = p;
        }
    }

    // Convert to Python list of tuples
    PyObject* result = PyList_New(pareto->size);
    for (size_t i = 0; i < pareto->size; i++) {
        PyObject* tuple = PyTuple_New(2);
        PyTuple_SetItem(tuple, 0, PyFloat_FromDouble(pareto->solutions[i].it_profit));
        PyTuple_SetItem(tuple, 1, PyFloat_FromDouble(pareto->solutions[i].provider_profit));
        PyList_SetItem(result, i, tuple);
    }

    // Cleanup
    free(avg_orders);
    free(discount_rates);
    free(p_matrix);
    free(s_matrix);
    free(solutions->solutions);
    free(solutions);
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