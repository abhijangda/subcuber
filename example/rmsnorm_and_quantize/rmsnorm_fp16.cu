#include <climits>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

#include "src/cuda/kernels/elementwise/rmsnorm_fp16.cuh"
#include "cutlass/util/command_line.h"
#include "cutlass/util/device_memory.h"

namespace {

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::cerr << cudaGetErrorString(status) << '\n';
    std::exit(1);
  }
}

__global__ void initialize(__half* input, __half* weight, int rows, int hidden, int stride) {
  size_t const i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size_t(rows) * stride) return;
  unsigned bits = unsigned(i) * 747796405u + 2891336453u;
  bits = ((bits >> ((bits >> 28) + 4)) ^ bits) * 277803737u;
  bits ^= bits >> 22;
  // Binary fractions make sums of squares exact for the benchmark widths.
  float x = float(int(bits % 49) - 24) / 16.0f;
  size_t const row = i / stride;
  if (row == 0) x = 0;
  if (row == 1) x *= 0x1p-19f;
  if (row == 2) x *= 0x1p14f;
  input[i] = __float2half_rn(x);
  if (i < size_t(hidden)) weight[i] = __float2half_rn(float(int(i % 65) - 32) / 32.0f);
}

__global__ void reference_rms(float* inverse, __half const* input, int rows,
                              int hidden, int stride, float epsilon) {
  int const row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  double sum = 0;
  for (int col = 0; col < hidden; ++col) {
    double x = __half2float(input[size_t(row) * stride + col]);
    sum += x * x;
  }
  inverse[row] = rsqrtf(float(sum) / hidden + epsilon);
}

__global__ void verify(unsigned* errors, __half const* output, __half const* input,
                       __half const* weight, float const* inverse, int rows, int hidden,
                       int stride, bool strassen) {
  size_t const i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  int const width = strassen ? hidden / 2 : hidden;
  size_t const plane = size_t(strassen ? rows / 2 : rows) * width;
  if (i >= plane) return;
  int const row = i / width, col = i % width;
  auto normalize = [&](int r, int c) {
    float x = __half2float(input[size_t(r) * stride + c]);
    float norm = __half2float(__float2half_rn(x * inverse[r]));
    return __half2float(__float2half_rn(norm * __half2float(weight[c])));
  };
  auto compare = [&](int matrix, float value) {
    __half const actual = output[matrix * plane + i];
    __half const expected = __float2half_rn(value);
    if (__half_as_ushort(actual) != __half_as_ushort(expected) && atomicAdd(errors, 1u) == 0) {
      printf("Mismatch at plane %d row %d column %d: %g != %g\n",
             matrix, row, col, __half2float(actual), __half2float(expected));
    }
  };
  float const a0 = normalize(row, col);
  compare(0, a0);
  if (!strassen) return;
  float const a1 = normalize(row, col + width);
  float const a2 = normalize(row + rows / 2, col);
  float const a3 = normalize(row + rows / 2, col + width);
  float const s1 = a2 + a3;
  float const s2 = s1 - a0;
  compare(1, a1);
  compare(2, a3);
  compare(3, a0 - a2);
  compare(4, s1);
  compare(5, s2);
  compare(6, a1 - s2);
}

} // namespace

int main(int argc, char const** argv) {
  cutlass::CommandLine command(argc, argv);
  if (command.check_cmd_line_flag("help")) {
    std::cout << "Usage: rmsnorm_fp16 [--strassen] [--rows=8192] [--hidden=8192] "
                 "[--warmup=500] [--iterations=5000] [--buffers=10] [--device=0] "
                 "[--check=1] [--input-padding=0] [--epsilon=1e-6]\n";
    return 0;
  }
  bool const strassen = command.check_cmd_line_flag("strassen");
  int rows = 8192, hidden = 8192, iterations = 5000, warmup = 500, buffers = 10;
  int device = 0, verify_output = 1, padding = 0;
  float epsilon = 1.0e-6f;
  command.get_cmd_line_argument("rows", rows);
  command.get_cmd_line_argument("hidden", hidden);
  command.get_cmd_line_argument("iterations", iterations);
  command.get_cmd_line_argument("warmup", warmup);
  command.get_cmd_line_argument("buffers", buffers);
  command.get_cmd_line_argument("device", device);
  command.get_cmd_line_argument("check", verify_output);
  command.get_cmd_line_argument("input-padding", padding);
  command.get_cmd_line_argument("epsilon", epsilon);
  if (rows <= 0 || (strassen && rows % 2) || hidden <= 0 || hidden % 16 ||
      padding < 0 || padding % 8 || padding > INT_MAX - hidden ||
      !std::isfinite(epsilon) || epsilon <= 0 || buffers <= 0 || iterations < 0 || warmup < 0) {
    std::cerr << "Invalid shape, padding, epsilon, buffer count, or iteration count\n";
    return 1;
  }
  check(cudaSetDevice(device));
  cudaDeviceProp properties;
  check(cudaGetDeviceProperties(&properties, device));
  int const stride = hidden + padding;
  size_t const elements = size_t(rows) * hidden;
  size_t const input_size = size_t(rows) * stride;
  size_t const plane = strassen ? elements / 4 : elements;
  size_t const output_size = strassen ? plane * 7 : plane;
  if ((input_size + 255) / 256 > size_t(properties.maxGridSize[0]) ||
      input_size + hidden + output_size > properties.totalGlobalMem / sizeof(__half) / buffers) {
    std::cerr << "Requested benchmark exceeds device grid or memory limits\n";
    return 1;
  }
  cutlass::device_memory::allocation<__half> input(input_size * buffers);
  cutlass::device_memory::allocation<__half> weight(size_t(hidden) * buffers);
  cutlass::device_memory::allocation<__half> output(output_size * buffers);
  cudaStream_t stream;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  auto const kernel = strassen ? strassen::elementwise::launch_rmsnorm_fp16_strassen_a
                               : strassen::elementwise::launch_rmsnorm_fp16;
  auto launch = [&](int b) {
    check(kernel(output.get() + b * output_size, input.get() + b * input_size,
                 weight.get() + size_t(b) * hidden, rows, hidden, epsilon, stream, stride));
  };
  std::cout << properties.name << ": FP16 RMSNorm" << (strassen ? " + Strassen A" : "")
            << " [" << rows << ", " << hidden << "], " << buffers << " buffers\n";
  check(cudaMemsetAsync(output.get(), 0xff, output_size * buffers * sizeof(__half), stream));
  for (int b = 0; b < buffers; ++b) {
    initialize<<<(input_size + 255) / 256, 256, 0, stream>>>(
        input.get() + b * input_size, weight.get() + size_t(b) * hidden, rows, hidden, stride);
    check(cudaGetLastError());
    launch(b);
  }
  if (verify_output) {
    cutlass::device_memory::allocation<float> inverse(rows);
    cutlass::device_memory::allocation<unsigned> errors(1);
    check(cudaMemsetAsync(errors.get(), 0, sizeof(unsigned), stream));
    reference_rms<<<(rows + 127) / 128, 128, 0, stream>>>(
        inverse.get(), input.get(), rows, hidden, stride, epsilon);
    check(cudaGetLastError());
    for (int b = 0; b < buffers; ++b) {
      verify<<<(plane + 255) / 256, 256, 0, stream>>>(errors.get(), output.get() + b * output_size,
          input.get() + b * input_size, weight.get() + size_t(b) * hidden, inverse.get(),
          rows, hidden, stride, strassen);
      check(cudaGetLastError());
    }
    check(cudaStreamSynchronize(stream));
    unsigned count;
    check(cudaMemcpy(&count, errors.get(), sizeof(count), cudaMemcpyDeviceToHost));
    if (count) {
      std::cerr << count << " FP16 mismatches\n";
      return 1;
    }
    std::cout << "PASS: " << output_size << " FP16 values per buffer match scalar reference\n";
  }
  if (iterations > 0) {
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int i = 0; i < warmup; ++i) launch(i % buffers);
    check(cudaEventRecord(start, stream));
    for (int i = 0; i < iterations; ++i) launch((size_t(warmup) + i) % buffers);
    check(cudaEventRecord(stop, stream));
    check(cudaEventSynchronize(stop));
    float elapsed;
    check(cudaEventElapsedTime(&elapsed, start, stop));
    double const us = elapsed * 1000.0 / iterations;
    size_t const bytes = (elements + hidden + output_size) * sizeof(__half);
    std::cout << std::fixed << std::setprecision(3) << "Average: " << us << " us; effective bandwidth: "
              << bytes / (us * 1.0e6) << " TB/s (" << iterations << " iterations, "
              << warmup << " warmups)\n";
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
  }
  check(cudaStreamSynchronize(stream));
  check(cudaStreamDestroy(stream));
}
