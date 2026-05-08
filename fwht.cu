#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <cuda.h>

double now_ms()
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return 1000.0 * ts.tv_sec + ts.tv_nsec / 1000000.0;
}

void cpu_fwht(int *a, int n)
{
  int h, i, j;
  for (h = 1; h < n; h *= 2)
  {
    for (i = 0; i < n; i += 2 * h)
    {
      for (j = i; j < i + h; ++j)
      {
        int x = a[j];
        int y = a[j + h];
        a[j] = x + y;
        a[j + h] = x - y;
      }
    }
  }
}

__global__ void fwht_stage_basic_kernel(int *a, int h)
{
  int base = blockIdx.x * 2 * h;
  int j;
  for (j = threadIdx.x; j < h; j += blockDim.x)
  {
    int left = base + j;
    int right = left + h;
    int x = a[left];
    int y = a[right];
    a[left] = x + y;
    a[right] = x - y;
  }
}

__global__ void fwht_stage_optimized_kernel(int *a, int h, int total_chunks, int chunks_per_block)
{
  extern __shared__ int s[];
  int local = threadIdx.x;
  int chunk_in_block = local / (2 * h);
  int offset = local % (2 * h);
  int chunk = blockIdx.x * chunks_per_block + chunk_in_block;
  int valid = chunk < total_chunks;

  if (valid)
  {
    int global_index = chunk * 2 * h + offset;
    s[local] = a[global_index];
  }

  __syncthreads();

  if (valid)
  {
    int global_index = chunk * 2 * h + offset;
    int shared_base = chunk_in_block * 2 * h;

    if (offset < h)
      a[global_index] = s[shared_base + offset] + s[shared_base + offset + h];
    else
      a[global_index] = s[shared_base + offset - h] - s[shared_base + offset];
  }
}

void cuda_fwht_basic(int *a_h, int n, int t)
{
  int *a_d;
  int h;
  int bytes = n * sizeof(int);

  cudaMalloc((void **)&a_d, bytes);
  cudaMemcpy(a_d, a_h, bytes, cudaMemcpyHostToDevice);

  for (h = 1; h < n; h *= 2)
  {
    int numBlocks = n / (2 * h);
    int numThreads = (h < t) ? h : t;
    fwht_stage_basic_kernel<<<numBlocks, numThreads>>>(a_d, h);
    cudaDeviceSynchronize();
  }

  cudaMemcpy(a_h, a_d, bytes, cudaMemcpyDeviceToHost);
  cudaFree(a_d);
}

void cuda_fwht_optimized(int *a_h, int n, int t)
{
  int *a_d;
  int h;
  int bytes = n * sizeof(int);

  cudaMalloc((void **)&a_d, bytes);
  cudaMemcpy(a_d, a_h, bytes, cudaMemcpyHostToDevice);

  for (h = 1; h < n; h *= 2)
  {
    int total_chunks = n / (2 * h);

    if (h < t / 2)
    {
      int chunks_per_block = t / (2 * h);
      int numThreads = chunks_per_block * 2 * h;
      int numBlocks = (total_chunks + chunks_per_block - 1) / chunks_per_block;
      fwht_stage_optimized_kernel<<<numBlocks, numThreads, numThreads * sizeof(int)>>>(a_d, h, total_chunks, chunks_per_block);
    }
    else
    {
      int numBlocks = total_chunks;
      int numThreads = (h < t) ? h : t;
      fwht_stage_basic_kernel<<<numBlocks, numThreads>>>(a_d, h);
    }

    cudaDeviceSynchronize();
  }

  cudaMemcpy(a_h, a_d, bytes, cudaMemcpyDeviceToHost);
  cudaFree(a_d);
}

int compare_arrays(int *a, int *b, int n)
{
  int i;
  for (i = 0; i < n; ++i)
  {
    if (a[i] != b[i])
    {
      printf("Mismatch at index %d: expected %d but got %d\n", i, a[i], b[i]);
      return 0;
    }
  }
  return 1;
}

void print_array(const char *name, int *a, int n)
{
  int i;
  printf("%s: ", name);
  for (i = 0; i < n; ++i)
    printf("%d ", a[i]);
  printf("\n");
}

void copy_array(int *dst, int *src, int n)
{
  int i;
  for (i = 0; i < n; ++i)
    dst[i] = src[i];
}

void fill_input(int *a, int n)
{
  int i;
  for (i = 0; i < n; ++i)
    a[i] = (i % 8) - 4;
}

int run_tests()
{
  int sizes[] = {8, 16, 1024, 4096, 16384, 65536, 262144};
  int numSizes = 7;
  int t = 256;
  int s;

  cudaFree(0);
  printf("Correctness tests\n");

  for (s = 0; s < numSizes; ++s)
  {
    int n = sizes[s];
    int *input = (int *)malloc(n * sizeof(int));
    int *cpu_output = (int *)malloc(n * sizeof(int));
    int *gpu_basic = (int *)malloc(n * sizeof(int));
    int *gpu_opt = (int *)malloc(n * sizeof(int));
    int basic_ok, opt_ok;

    fill_input(input, n);

    copy_array(cpu_output, input, n);
    copy_array(gpu_basic, input, n);
    copy_array(gpu_opt, input, n);

    cpu_fwht(cpu_output, n);
    cuda_fwht_basic(gpu_basic, n, t);
    cuda_fwht_optimized(gpu_opt, n, t);

    basic_ok = compare_arrays(cpu_output, gpu_basic, n);
    opt_ok = compare_arrays(cpu_output, gpu_opt, n);

    if (n <= 16)
    {
      print_array("Input    ", input, n);
      print_array("CPU      ", cpu_output, n);
      print_array("GPU basic", gpu_basic, n);
      print_array("GPU opt  ", gpu_opt, n);
    }

    if (!basic_ok || !opt_ok)
    {
      printf("n = %d -> basic %s, optimized %s\n",
             n,
             basic_ok ? "PASS" : "FAIL",
             opt_ok ? "PASS" : "FAIL");
      free(input);
      free(cpu_output);
      free(gpu_basic);
      free(gpu_opt);
      return 1;
    }

    printf("n = %d -> basic PASS, optimized PASS\n", n);

    free(input);
    free(cpu_output);
    free(gpu_basic);
    free(gpu_opt);

  }

  printf("All tests passed\n");
  return 0;
}

int run_benchmarks()
{
  int sizes[] = {8, 16, 1024, 4096, 16384, 65536, 262144};
  int numSizes = 7;
  int t = 256;
  int trials = 5;
  int s;

  cudaFree(0);

  printf("Average over %d runs\n", trials);
  printf("n\tCPU(ms)\tCUDA basic(ms)\tCUDA opt(ms)\tBasic\tOpt\n");

  for (s = 0; s < numSizes; ++s)
  {
    int n = sizes[s];
    int *input = (int *)malloc(n * sizeof(int));
    int *cpu_output = (int *)malloc(n * sizeof(int));
    int *gpu_basic = (int *)malloc(n * sizeof(int));
    int *gpu_opt = (int *)malloc(n * sizeof(int));
    double start, cpu_ms, basic_ms, opt_ms;
    double cpu_total = 0.0;
    double basic_total = 0.0;
    double opt_total = 0.0;
    int basic_ok, opt_ok;
    int trial;

    fill_input(input, n);

    copy_array(cpu_output, input, n);
    copy_array(gpu_basic, input, n);
    copy_array(gpu_opt, input, n);

    cpu_fwht(cpu_output, n);
    cuda_fwht_basic(gpu_basic, n, t);
    cuda_fwht_optimized(gpu_opt, n, t);

    basic_ok = compare_arrays(cpu_output, gpu_basic, n);
    opt_ok = compare_arrays(cpu_output, gpu_opt, n);

    if (n <= 16)
    {
      print_array("Input    ", input, n);
      print_array("CPU      ", cpu_output, n);
      print_array("GPU basic", gpu_basic, n);
      print_array("GPU opt  ", gpu_opt, n);
    }

    if (!basic_ok || !opt_ok)
    {
      printf("%d\t-\t-\t\t-\t\t%s\t%s\n",
             n,
             basic_ok ? "PASS" : "FAIL",
             opt_ok ? "PASS" : "FAIL");
      free(input);
      free(cpu_output);
      free(gpu_basic);
      free(gpu_opt);
      return 1;
    }

    for (trial = 0; trial < trials; ++trial)
    {
      copy_array(cpu_output, input, n);
      copy_array(gpu_basic, input, n);
      copy_array(gpu_opt, input, n);

      start = now_ms();
      cpu_fwht(cpu_output, n);
      cpu_total += now_ms() - start;

      start = now_ms();
      cuda_fwht_basic(gpu_basic, n, t);
      basic_total += now_ms() - start;

      start = now_ms();
      cuda_fwht_optimized(gpu_opt, n, t);
      opt_total += now_ms() - start;
    }

    cpu_ms = cpu_total / trials;
    basic_ms = basic_total / trials;
    opt_ms = opt_total / trials;

    printf("%d\t%.3f\t%.3f\t\t%.3f\t\t%s\t%s\n",
           n, cpu_ms, basic_ms, opt_ms,
           basic_ok ? "PASS" : "FAIL",
           opt_ok ? "PASS" : "FAIL");

    free(input);
    free(cpu_output);
    free(gpu_basic);
    free(gpu_opt);
  }

  return 0;
}

int main(int argc, char **argv)
{
  if (argc > 1 && strcmp(argv[1], "--test") == 0)
    return run_tests();

  return run_benchmarks();
}
