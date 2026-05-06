#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <THC/THCAtomics.cuh>

#include <iostream>
#include <stdlib.h>
#include <algorithm>   // [NEW] for std::min


__device__ float bilinear_sampling(
    const float *&bottom_data, const int &height, const int &width,
    const int &num_embeds, const float &h_im, const float &w_im,
    const int &base_ptr
) {
  const int h_low = floorf(h_im);
  const int w_low = floorf(w_im);
  const int h_high = h_low + 1;
  const int w_high = w_low + 1;

  const float lh = h_im - h_low;
  const float lw = w_im - w_low;
  const float hh = 1 - lh, hw = 1 - lw;

  const int w_stride = num_embeds;
  const int h_stride = width * w_stride;
  const int h_low_ptr_offset = h_low * h_stride;
  const int h_high_ptr_offset = h_low_ptr_offset + h_stride;
  const int w_low_ptr_offset = w_low * w_stride;
  const int w_high_ptr_offset = w_low_ptr_offset + w_stride;

  float v1 = 0;
  if (h_low >= 0 && w_low >= 0) {
    const int ptr1 = h_low_ptr_offset + w_low_ptr_offset + base_ptr;
    v1 = bottom_data[ptr1];
  }
  float v2 = 0;
  if (h_low >= 0 && w_high <= width - 1) {
    const int ptr2 = h_low_ptr_offset + w_high_ptr_offset + base_ptr;
    v2 = bottom_data[ptr2];
  }
  float v3 = 0;
  if (h_high <= height - 1 && w_low >= 0) {
    const int ptr3 = h_high_ptr_offset + w_low_ptr_offset + base_ptr;
    v3 = bottom_data[ptr3];
  }
  float v4 = 0;
  if (h_high <= height - 1 && w_high <= width - 1) {
    const int ptr4 = h_high_ptr_offset + w_high_ptr_offset + base_ptr;
    v4 = bottom_data[ptr4];
  }

  const float w1 = hh * hw, w2 = hh * lw, w3 = lh * hw, w4 = lh * lw;

  const float val = (w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4);
  return val;
}


__device__ void bilinear_sampling_grad(
    const float *&bottom_data, const float &weight,
    const int &height, const int &width,
    const int &num_embeds, const float &h_im, const float &w_im,
    const int &base_ptr,
    const float &grad_output,
    float *&grad_mc_ms_feat, float *grad_sampling_location, float *grad_weights) {
  const int h_low = floorf(h_im);
  const int w_low = floorf(w_im);
  const int h_high = h_low + 1;
  const int w_high = w_low + 1;

  const float lh = h_im - h_low;
  const float lw = w_im - w_low;
  const float hh = 1 - lh, hw = 1 - lw;

  const int w_stride = num_embeds;
  const int h_stride = width * w_stride;
  const int h_low_ptr_offset = h_low * h_stride;
  const int h_high_ptr_offset = h_low_ptr_offset + h_stride;
  const int w_low_ptr_offset = w_low * w_stride;
  const int w_high_ptr_offset = w_low_ptr_offset + w_stride;

  const float w1 = hh * hw, w2 = hh * lw, w3 = lh * hw, w4 = lh * lw;
  const float top_grad_mc_ms_feat = grad_output * weight;
  float grad_h_weight = 0, grad_w_weight = 0;

  float v1 = 0;
  if (h_low >= 0 && w_low >= 0) {
    const int ptr1 = h_low_ptr_offset + w_low_ptr_offset + base_ptr;
    v1 = bottom_data[ptr1];
    grad_h_weight -= hw * v1;
    grad_w_weight -= hh * v1;
    atomicAdd(grad_mc_ms_feat + ptr1, w1 * top_grad_mc_ms_feat);
  }
  float v2 = 0;
  if (h_low >= 0 && w_high <= width - 1) {
    const int ptr2 = h_low_ptr_offset + w_high_ptr_offset + base_ptr;
    v2 = bottom_data[ptr2];
    grad_h_weight -= lw * v2;
    grad_w_weight += hh * v2;
    atomicAdd(grad_mc_ms_feat + ptr2, w2 * top_grad_mc_ms_feat);
  }
  float v3 = 0;
  if (h_high <= height - 1 && w_low >= 0) {
    const int ptr3 = h_high_ptr_offset + w_low_ptr_offset + base_ptr;
    v3 = bottom_data[ptr3];
    grad_h_weight += hw * v3;
    grad_w_weight -= lh * v3;
    atomicAdd(grad_mc_ms_feat + ptr3, w3 * top_grad_mc_ms_feat);
  }
  float v4 = 0;
  if (h_high <= height - 1 && w_high <= width - 1) {
    const int ptr4 = h_high_ptr_offset + w_high_ptr_offset + base_ptr;
    v4 = bottom_data[ptr4];
    grad_h_weight += lw * v4;
    grad_w_weight += lh * v4;
    atomicAdd(grad_mc_ms_feat + ptr4, w4 * top_grad_mc_ms_feat);
  }

  const float val = (w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4);
  atomicAdd(grad_weights, grad_output * val);
  atomicAdd(grad_sampling_location, width * grad_w_weight * top_grad_mc_ms_feat);
  atomicAdd(grad_sampling_location + 1, height * grad_h_weight * top_grad_mc_ms_feat);
}


// ============================================================================
// [CHANGED] kernel: (1) num_kernels -> int64_t
//                 (2) add base_idx so idx stays the original global linear idx
//                 (3) grid-stride loop allows block cap without dropping work
// All decode/index/compute logic remains identical to the original.
// ============================================================================

__global__ void deformable_aggregation_kernel(
    const int64_t num_kernels,          // [CHANGED]
    const int64_t base_idx,             // [NEW] global idx start for this launch
    float* output,
    const float* mc_ms_feat,
    const int* spatial_shape,
    const int* scale_start_index,
    const float* sample_location,
    const float* weights,
    int batch_size,
    int num_cams,
    int num_feat,
    int num_embeds,
    int num_scale,
    int num_anchors,
    int num_pts,
    int num_groups
) {
    // [CHANGED] grid-stride loop
    for (int64_t linear = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         linear < num_kernels;
         linear += (int64_t)blockDim.x * gridDim.x) {

        int64_t idx = base_idx + linear;  // [CHANGED] idx = original global idx

        // --------- Logic below matches the original ---------
        const float weight = *(weights + idx / (num_embeds / num_groups));
        const int channel_index = (int)(idx % num_embeds);
        idx /= num_embeds;
        const int scale_index = (int)(idx % num_scale);
        idx /= num_scale;

        const int cam_index = (int)(idx % num_cams);
        idx /= num_cams;
        const int pts_index = (int)(idx % num_pts);
        idx /= num_pts;

        int anchor_index = (int)(idx % num_anchors);
        idx /= num_anchors;
        const int batch_index = (int)(idx % batch_size);

        anchor_index = batch_index * num_anchors + anchor_index;
        const int loc_offset = ((anchor_index * num_pts + pts_index) * num_cams + cam_index) << 1;

        const float loc_w = sample_location[loc_offset];
        if (loc_w <= 0 || loc_w >= 1) continue;
        const float loc_h = sample_location[loc_offset + 1];
        if (loc_h <= 0 || loc_h >= 1) continue;

        int cam_scale_index = cam_index * num_scale + scale_index;
        const int value_offset = (batch_index * num_feat + scale_start_index[cam_scale_index]) * num_embeds + channel_index;

        cam_scale_index = cam_scale_index << 1;
        const int h = spatial_shape[cam_scale_index];
        const int w = spatial_shape[cam_scale_index + 1];

        const float h_im = loc_h * h - 0.5f;
        const float w_im = loc_w * w - 0.5f;

        atomicAdd(
            output + anchor_index * num_embeds + channel_index,
            bilinear_sampling(mc_ms_feat, h, w, num_embeds, h_im, w_im, value_offset) * weight
        );
    }
}


__global__ void deformable_aggregation_grad_kernel(
    const int64_t num_kernels,          // [CHANGED]
    const int64_t base_idx,             // [NEW]
    const float* mc_ms_feat,
    const int* spatial_shape,
    const int* scale_start_index,
    const float* sample_location,
    const float* weights,
    const float* grad_output,
    float* grad_mc_ms_feat,
    float* grad_sampling_location,
    float* grad_weights,
    int batch_size,
    int num_cams,
    int num_feat,
    int num_embeds,
    int num_scale,
    int num_anchors,
    int num_pts,
    int num_groups
) {
    // [CHANGED] grid-stride loop
    for (int64_t linear = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         linear < num_kernels;
         linear += (int64_t)blockDim.x * gridDim.x) {

        int64_t idx = base_idx + linear;  // [CHANGED] global idx

        // --------- Logic below matches the original ---------
        const int weights_ptr = (int)(idx / (num_embeds / num_groups));
        const int channel_index = (int)(idx % num_embeds);
        idx /= num_embeds;
        const int scale_index = (int)(idx % num_scale);
        idx /= num_scale;

        const int cam_index = (int)(idx % num_cams);
        idx /= num_cams;
        const int pts_index = (int)(idx % num_pts);
        idx /= num_pts;

        int anchor_index = (int)(idx % num_anchors);
        idx /= num_anchors;
        const int batch_index = (int)(idx % batch_size);

        anchor_index = batch_index * num_anchors + anchor_index;
        const int loc_offset = ((anchor_index * num_pts + pts_index) * num_cams + cam_index) << 1;

        const float loc_w = sample_location[loc_offset];
        if (loc_w <= 0 || loc_w >= 1) continue;
        const float loc_h = sample_location[loc_offset + 1];
        if (loc_h <= 0 || loc_h >= 1) continue;

        const float grad = grad_output[anchor_index * num_embeds + channel_index];

        int cam_scale_index = cam_index * num_scale + scale_index;
        const int value_offset = (batch_index * num_feat + scale_start_index[cam_scale_index]) * num_embeds + channel_index;

        cam_scale_index = cam_scale_index << 1;
        const int h = spatial_shape[cam_scale_index];
        const int w = spatial_shape[cam_scale_index + 1];

        const float h_im = loc_h * h - 0.5f;
        const float w_im = loc_w * w - 0.5f;

        const float weight = weights[weights_ptr];
        float *grad_weights_ptr = grad_weights + weights_ptr;
        float *grad_location_ptr = grad_sampling_location + loc_offset;

        bilinear_sampling_grad(
            mc_ms_feat, weight, h, w, num_embeds, h_im, w_im,
            value_offset,
            grad,
            grad_mc_ms_feat, grad_location_ptr, grad_weights_ptr
        );
    }
}


// ============================================================================
// [CHANGED] launcher: (1) num_kernels uses int64_t to avoid overflow
//                    (2) chunk by batch + anchor_chunk, pass base_idx to kernel
//                    (3) block cap + grid-stride loop to cover all work
// Important: weights pointer is NOT offset; weights_ptr semantics stay original.
// ============================================================================

void deformable_aggregation(
    float* output,
    const float* mc_ms_feat,
    const int* spatial_shape,
    const int* scale_start_index,
    const float* sample_location,
    const float* weights,
    int batch_size,
    int num_cams,
    int num_feat,
    int num_embeds,
    int num_scale,
    int num_anchors,
    int num_pts,
    int num_groups
) {
    const int threads = 128;

    // [NEW] Chunk size: perf/scalability only, no math change
    const int anchor_chunk = 16;

    // [NEW] Inner elements per anchor (pts, cams, scale, embeds)
    const int64_t inner = (int64_t)num_pts * num_cams * num_scale * num_embeds;

    // [NEW] Cap blocks; grid-stride loop prevents misses
    const int max_blocks = 4096;

    for (int b = 0; b < batch_size; ++b) {
        for (int a0 = 0; a0 < num_anchors; a0 += anchor_chunk) {
            const int a_cnt = std::min(anchor_chunk, num_anchors - a0);

            // This launch covers all inner elements of anchors [a0, a0+a_cnt) for batch b
            const int64_t num_kernels = (int64_t)a_cnt * inner;  // [CHANGED] int64_t
            const int64_t base_idx = ((int64_t)b * num_anchors + a0) * inner;  // [NEW] global idx start

            const int64_t blocks64 = (num_kernels + threads - 1) / threads;
            const int blocks = (int)std::min<int64_t>(blocks64, (int64_t)max_blocks);

            deformable_aggregation_kernel<<<blocks, threads>>>(
                num_kernels, base_idx, output,
                mc_ms_feat, spatial_shape, scale_start_index, sample_location, weights,
                batch_size, num_cams, num_feat, num_embeds, num_scale, num_anchors, num_pts, num_groups
            );
        }
    }
}


void deformable_aggregation_grad(
  const float* mc_ms_feat,
  const int* spatial_shape,
  const int* scale_start_index,
  const float* sample_location,
  const float* weights,
  const float* grad_output,
  float* grad_mc_ms_feat,
  float* grad_sampling_location,
  float* grad_weights,
  int batch_size,
  int num_cams,
  int num_feat,
  int num_embeds,
  int num_scale,
  int num_anchors,
  int num_pts,
  int num_groups
) {
    const int threads = 128;
    const int anchor_chunk = 16;
    const int64_t inner = (int64_t)num_pts * num_cams * num_scale * num_embeds;
    const int max_blocks = 4096;

    for (int b = 0; b < batch_size; ++b) {
        for (int a0 = 0; a0 < num_anchors; a0 += anchor_chunk) {
            const int a_cnt = std::min(anchor_chunk, num_anchors - a0);

            const int64_t num_kernels = (int64_t)a_cnt * inner;
            const int64_t base_idx = ((int64_t)b * num_anchors + a0) * inner;

            const int64_t blocks64 = (num_kernels + threads - 1) / threads;
            const int blocks = (int)std::min<int64_t>(blocks64, (int64_t)max_blocks);

            deformable_aggregation_grad_kernel<<<blocks, threads>>>(
                num_kernels, base_idx,
                mc_ms_feat, spatial_shape, scale_start_index, sample_location, weights,
                grad_output, grad_mc_ms_feat, grad_sampling_location, grad_weights,
                batch_size, num_cams, num_feat, num_embeds, num_scale, num_anchors, num_pts, num_groups
            );
        }
    }
}
