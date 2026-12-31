#pragma once

#include <cmath>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strassen::elementwise {
namespace detail {

struct alignas(16) Half8 {
	// Unlike __half2, the raw pair is trivially copyable, preserving vector loads/stores.
	__half2_raw pairs[4];
};

__device__ __forceinline__ float rms_square_sum(Half8 x) {
	float even = 0.0f, odd = 0.0f;
#pragma unroll
	for (int i = 0; i < 4; ++i) {
		float2 const v = __half22float2(x.pairs[i]);
		even += v.x * v.x;
		odd += v.y * v.y;
	}
	return even + odd;
}

template <int Threads, int Rows>
__device__ __forceinline__ void reduce_rms(float (&sums)[Rows], int hidden, float epsilon) {
	constexpr int Warps = Threads / 32;
	static_assert(Threads >= 32 && Threads <= 1024 && (Threads & (Threads - 1)) == 0);
	__shared__ float partials[Rows][Warps];
	int const lane = threadIdx.x % 32;
#pragma unroll
	for (int offset = 16; offset > 0; offset /= 2) {
#pragma unroll
		for (int r = 0; r < Rows; ++r) {
			sums[r] += __shfl_down_sync(0xffffffff, sums[r], offset);
		}
	}
	if (lane == 0) {
#pragma unroll
		for (int r = 0; r < Rows; ++r) partials[r][threadIdx.x / 32] = sums[r];
	}
	__syncthreads();
	// Each warp completes the reduction so no second block barrier is needed.
#pragma unroll
	for (int r = 0; r < Rows; ++r) {
		float sum = partials[r][lane % Warps];
#pragma unroll
		for (int offset = Warps / 2; offset > 0; offset /= 2) {
			sum += __shfl_xor_sync(0xffffffff, sum, offset);
		}
		sums[r] = rsqrtf(sum / hidden + epsilon);
	}
}

__device__ __forceinline__ Half8 normalize_fp16(Half8 x, Half8 weight, float inv_rms) {
	Half8 result;
#pragma unroll
	for (int i = 0; i < 4; ++i) {
		float2 const v = __half22float2(x.pairs[i]);
		result.pairs[i] = __hmul2(__floats2half2_rn(v.x * inv_rms, v.y * inv_rms), weight.pairs[i]);
	}
	return result;
}

__device__ __forceinline__ void store_strassen_a_fp16(
		Half8* output, int64_t plane, Half8 a0, Half8 a1, Half8 a2, Half8 a3) {
	output[0] = a0;
	output[plane] = a1;
	output[2 * plane] = a3;
	Half8 a02, s1, s2, a1s2;
#pragma unroll
	for (int i = 0; i < 4; ++i) {
		float2 const tl = __half22float2(a0.pairs[i]);
		float2 const tr = __half22float2(a1.pairs[i]);
		float2 const bl = __half22float2(a2.pairs[i]);
		float2 const br = __half22float2(a3.pairs[i]);
		// S2 and A1S2 use the unrounded sums, as in the FP16 GEMM collective.
		float2 const sum = make_float2(bl.x + br.x, bl.y + br.y);
		float2 const diff = make_float2(sum.x - tl.x, sum.y - tl.y);
		a02.pairs[i] = __hsub2(a0.pairs[i], a2.pairs[i]);
		s1.pairs[i] = __float22half2_rn(sum);
		s2.pairs[i] = __float22half2_rn(diff);
		a1s2.pairs[i] = __floats2half2_rn(tr.x - diff.x, tr.y - diff.y);
	}
	output[3 * plane] = a02;
	output[4 * plane] = s1;
	output[5 * plane] = s2;
	output[6 * plane] = a1s2;
}

template <bool Strassen, int Threads, int Tiles, bool Full>
__global__ void rmsnorm_fp16_kernel(
		__half* __restrict__ output, __half const* __restrict__ input,
		__half const* __restrict__ weight, int hidden, int64_t input_stride, float epsilon) {
	constexpr int Rows = Strassen ? 2 : 1;
	int const half_vectors = Full ? Tiles * Threads : hidden / 16;
	int const row = blockIdx.x;
	int64_t const plane = int64_t(gridDim.x) * half_vectors;
	auto const* weights = reinterpret_cast<Half8 const*>(weight);
	auto* out = reinterpret_cast<Half8*>(output) + int64_t(row) * half_vectors * (Strassen ? 1 : 2);
	auto const* src = reinterpret_cast<Half8 const*>(input + row * input_stride);
	int64_t const pair_stride = gridDim.x * (input_stride / 8);
	float sums[Rows] = {};
	// Keep the row(s) in registers for common widths. Tiles == 0 is the
	// bounded-register fallback for arbitrary numbers of vectors.
	Half8 cached[Tiles ? Tiles : 1][Rows][2];
	int const tiles = Tiles ? Tiles : (half_vectors + Threads - 1) / Threads;
#pragma unroll
	for (int tile = 0; tile < tiles; ++tile) {
		int const col = tile * Threads + threadIdx.x;
		if (Full || col < half_vectors) {
#pragma unroll
			for (int r = 0; r < Rows; ++r) {
				Half8 const left = src[r * pair_stride + col];
				Half8 const right = src[r * pair_stride + half_vectors + col];
				sums[r] += rms_square_sum(left) + rms_square_sum(right);
				if constexpr (Tiles) {
					cached[tile][r][0] = left;
					cached[tile][r][1] = right;
				}
			}
		}
	}
	reduce_rms<Threads>(sums, half_vectors * 16, epsilon);
#pragma unroll
	for (int tile = 0; tile < tiles; ++tile) {
		int const col = tile * Threads + threadIdx.x;
		if (Full || col < half_vectors) {
			Half8 const w0 = weights[col], w1 = weights[half_vectors + col];
			Half8 values[Rows][2];
#pragma unroll
			for (int r = 0; r < Rows; ++r) {
				Half8 const left = Tiles ? cached[tile][r][0] : src[r * pair_stride + col];
				Half8 const right = Tiles ? cached[tile][r][1] : src[r * pair_stride + half_vectors + col];
				values[r][0] = normalize_fp16(left, w0, sums[r]);
				values[r][1] = normalize_fp16(right, w1, sums[r]);
			}
			if constexpr (Strassen) {
				store_strassen_a_fp16(out + col, plane,
						values[0][0], values[0][1], values[1][0], values[1][1]);
			} else {
				out[col] = values[0][0];
				out[half_vectors + col] = values[0][1];
			}
		}
	}
}

template <bool Strassen>
inline cudaError_t launch_rmsnorm_fp16_impl(__half* output, __half const* input,
		__half const* weight, int rows, int hidden, float epsilon, cudaStream_t stream,
		int64_t input_stride) {
	if (input_stride == 0) input_stride = hidden;
	if (rows < 0 || (Strassen && rows % 2 != 0) || hidden <= 0 || hidden % 16 != 0 ||
			input_stride < hidden || input_stride % 8 != 0 || !std::isfinite(epsilon) || epsilon <= 0) {
		return cudaErrorInvalidValue;
	}
	if (rows == 0) return cudaSuccess;
	if (!input || !weight || !output || reinterpret_cast<uintptr_t>(input) % 16 != 0 ||
			reinterpret_cast<uintptr_t>(weight) % 16 != 0 || reinterpret_cast<uintptr_t>(output) % 16 != 0) {
		return cudaErrorInvalidValue;
	}
	int const blocks = Strassen ? rows / 2 : rows;
	auto launch = [&]<int Threads, int Tiles, bool Full = false>() {
		rmsnorm_fp16_kernel<Strassen, Threads, Tiles, Full><<<blocks, Threads, 0, stream>>>(
				output, input, weight, hidden, input_stride, epsilon);
	};
	if (hidden <= 1024) launch.template operator()<64, 1>();
	else if (hidden <= 2048) launch.template operator()<128, 1>();
	else if (hidden <= 4096) launch.template operator()<256, 1>();
	else if (hidden < 8192) launch.template operator()<256, 2>();
	else if (hidden == 8192) launch.template operator()<128, 4, true>();
	else if (hidden < 16384) launch.template operator()<512, 2>();
	else if (hidden == 16384) launch.template operator()<256, 4, true>();
	else launch.template operator()<512, 0>();
	return cudaGetLastError();
}

} // namespace detail

// FP16 [rows, hidden] with a shared [hidden] weight. Non-overlapping 16-byte
// aligned buffers, hidden divisible by 16, input_stride in multiples of 8 elements.
inline cudaError_t launch_rmsnorm_fp16(__half* output, __half const* input,
		__half const* weight, int rows, int hidden, float epsilon = 1.0e-6f,
		cudaStream_t stream = nullptr, int64_t input_stride = 0) {
	return detail::launch_rmsnorm_fp16_impl<false>(
			output, input, weight, rows, hidden, epsilon, stream, input_stride);
}

// Same inputs, even rows. Seven contiguous [rows/2, hidden/2] planes:
// A0, A1, A3, A0-A2, S1=A2+A3, S2=S1-A0, A1-S2.
inline cudaError_t launch_rmsnorm_fp16_strassen_a(__half* output, __half const* input,
		__half const* weight, int rows, int hidden, float epsilon = 1.0e-6f,
		cudaStream_t stream = nullptr, int64_t input_stride = 0) {
	return detail::launch_rmsnorm_fp16_impl<true>(
			output, input, weight, rows, hidden, epsilon, stream, input_stride);
}

} // namespace strassen::elementwise
