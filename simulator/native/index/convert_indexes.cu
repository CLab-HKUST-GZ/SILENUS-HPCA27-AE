#include <assert.h>
#include <climits>
#include <vector>
#include <stdio.h>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda.h>

__device__ inline int find_first_ge(const int* __restrict__ arr, int size, int target) {
    int left = 0, right = size;
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (__ldg(&arr[mid]) >= target) right = mid;
        else left = mid + 1;
    }
    return left;
}
__device__ inline int find_first_lt_desc(const int* __restrict__ arr, int size, int target) {
    int left = 0, right = size;
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (__ldg(&arr[mid]) < target) right = mid;
        else left = mid + 1;
    }
    return left;
}
__device__ inline void save_blocks(int* block_offset, int range_start, int range_end, int block_size, int& tmp_blk_cnt, int end_m, int max_blocks) {
    for (int idx = range_start; idx < range_end; idx += block_size) {
        if (idx < end_m && tmp_blk_cnt < max_blocks) {
            block_offset[tmp_blk_cnt++] = idx;
        }
    }
}
__global__ void convert_vertical_slash_indexes_block_kernel(
    const int* __restrict__ seqlens,           
    const int* __restrict__ vertical_indexes,  
    const int* __restrict__ slash_indexes,     
    int* __restrict__ block_count,             
    int* __restrict__ block_offset,            
    int* __restrict__ column_count,            
    int* __restrict__ column_index,            
    int N_HEADS, int N_ROWS, int BLOCK_SIZE_M, int BLOCK_SIZE_N,
    int NNZ_V, int NNZ_S, int MAX_COLS, int MAX_BLOCKS,
    const int* __restrict__ slash_block_modes, 
    const int* __restrict__ stair_modes,       
    const int* __restrict__ frame_ranges,   
    int last_text_range,   
    int N_FRAMES, int ref_block_idx
) {
    const int batch_idx = blockIdx.y;
    const int head_idx = blockIdx.x;
    const int group_idx = blockIdx.z;

    int seqlen = __ldg(&seqlens[batch_idx]);
    int block_idx_m = group_idx * blockDim.x + threadIdx.x;
    int start_m = block_idx_m * BLOCK_SIZE_M;
    if (start_m >= seqlen) return;
    int end_m = start_m + BLOCK_SIZE_M;

    int slash_block_mode = __ldg(&slash_block_modes[head_idx]);
    int stair_mode = __ldg(&stair_modes[head_idx]);

    int batch_head_offset = batch_idx * N_HEADS + head_idx;
    
    const int* global_v = vertical_indexes + batch_head_offset * NNZ_V;
    const int* global_s = slash_indexes + batch_head_offset * NNZ_S;

    int row_offset = batch_head_offset * N_ROWS + block_idx_m;
    block_count += row_offset;
    block_offset += row_offset * MAX_BLOCKS;
    column_count += row_offset;
    column_index += row_offset * MAX_COLS; 
    int tmp_blk_cnt = 0;

    if(end_m>=last_text_range){
        save_blocks(block_offset, 0, end_m, BLOCK_SIZE_N, tmp_blk_cnt, end_m, MAX_BLOCKS);
        block_count[0] = tmp_blk_cnt;
        column_count[0] = 0;
        return;
    }


    int offset_start = 0, offset_end = 0;
    bool enable_shift_start = false, enable_shift_end = false;
    int s_idx_stair_start = 2147483647; 
    bool use_stair_seq = false;

    
    if ((slash_block_mode == 1 || stair_mode == 1) && N_FRAMES > 0) {
        int found_start_frame = -1;
        for (int i = 0; i < N_FRAMES; ++i) {
            int f_start = __ldg(&frame_ranges[i * 2 + 0]), f_end = __ldg(&frame_ranges[i * 2 + 1]);
            if (start_m >= f_start && start_m < f_end) {
                if (i != ref_block_idx) {
                    found_start_frame = i;
                    int ref_len = __ldg(&frame_ranges[ref_block_idx * 2 + 1]) - __ldg(&frame_ranges[ref_block_idx * 2 + 0]);
                    offset_start = (i - ref_block_idx) * ref_len;
                    s_idx_stair_start = f_start + BLOCK_SIZE_M;
                    if (i > 0) s_idx_stair_start = __ldg(&frame_ranges[(i-1)*2]) + BLOCK_SIZE_M;
                    if (slash_block_mode == 1) enable_shift_start = true;
                }
                break;
            }
        }
        for (int i = 0; i < N_FRAMES; ++i) {
            int f_start = __ldg(&frame_ranges[i * 2 + 0]), f_end = __ldg(&frame_ranges[i * 2 + 1]);
            if (end_m > f_start && end_m <= f_end) {
                if (i != ref_block_idx && i != found_start_frame) {
                    int ref_len = __ldg(&frame_ranges[ref_block_idx * 2 + 1]) - __ldg(&frame_ranges[ref_block_idx * 2 + 0]);
                    offset_end = (i - ref_block_idx) * ref_len;
                    enable_shift_end = true;
                }
                break;
            }
        }
    }

    int ptr_a = 0, ptr_b = 0, ptr_c = 0;
    if (enable_shift_start) ptr_b = find_first_ge(global_v, NNZ_V, -offset_start);
    if (enable_shift_end) ptr_c = find_first_ge(global_v, NNZ_V, -offset_end);

    int val_a, val_b, val_c; 
    int v_idx; 
    #define FETCH_NEXT_V_IDX() { \
        val_a = (ptr_a < NNZ_V) ? __ldg(&global_v[ptr_a]) : 2147483647; \
        val_b = 2147483647; \
        if (enable_shift_start && ptr_b < NNZ_V) { \
            int raw_v = __ldg(&global_v[ptr_b]); \
            if (raw_v == 2147483647) ptr_b = NNZ_V; \
            else { \
                long long cand = (long long)raw_v + offset_start; \
                if (cand >= seqlen) ptr_b = NNZ_V;   \
                else if (cand >= 0) val_b = (int)cand; \
                else ptr_b++; \
            } \
        } \
        val_c = 2147483647; \
        if (enable_shift_end && ptr_c < NNZ_V) { \
            int raw_v = __ldg(&global_v[ptr_c]); \
            if (raw_v == 2147483647) ptr_c = NNZ_V; \
            else { \
                long long cand = (long long)raw_v + offset_end; \
                if (cand >= seqlen) ptr_c = NNZ_V;   \
                else if (cand >= 0) val_c = (int)cand; \
                else ptr_c++; \
            } \
        } \
        int min_val = min(val_a, min(val_b, val_c)); \
        if (min_val != 2147483647) { \
            if (val_a == min_val) ptr_a++; \
            if (val_b == min_val) ptr_b++; \
            if (val_c == min_val) ptr_c++; \
            v_idx = min_val; \
        } else { \
            v_idx = 2147483647; \
            ptr_a = NNZ_V; ptr_b = NNZ_V; ptr_c = NNZ_V; \
        } \
    }

    FETCH_NEXT_V_IDX(); 

    int tmp_col_cnt = 0;
    

    int s = find_first_lt_desc(global_s, NNZ_S, end_m);
    int s_idx = -1;
    if (s < NNZ_S) {
        int fetched_s = __ldg(&global_s[s]);
        if (fetched_s >= 0) { 
            s_idx = max(end_m - fetched_s, BLOCK_SIZE_M);
            s++;
            if (stair_mode == 1 && s_idx > s_idx_stair_start) {
                use_stair_seq = true;
                s_idx = s_idx_stair_start;
            }
        }
    }
    if (s_idx == -1) s_idx = end_m + BLOCK_SIZE_M;
    
    int range_start = s_idx - BLOCK_SIZE_M, range_end = s_idx;
    bool s_idx_end = false;

    while (1) {
        if (v_idx < range_end) {
            if (v_idx < range_start && v_idx < start_m && tmp_col_cnt < MAX_COLS) column_index[tmp_col_cnt++] = v_idx;
            FETCH_NEXT_V_IDX();
        } 
        else {
            if (stair_mode == 1 && use_stair_seq) {
                if (s_idx < end_m) s_idx += BLOCK_SIZE_M;
                else {
                    save_blocks(block_offset, range_start, range_end, BLOCK_SIZE_N, tmp_blk_cnt, end_m, MAX_BLOCKS);
                    s_idx += BLOCK_SIZE_M;
                    break;
                }
            } else if (s_idx_end == false && s < NNZ_S) {
                int fetched_s = __ldg(&global_s[s++]);
                if (fetched_s < 0) { 
                    s_idx_end = true;
                } else {
                    s_idx = max(end_m - fetched_s, BLOCK_SIZE_M);
                    if (stair_mode == 1 && s_idx >= s_idx_stair_start) {
                        use_stair_seq = true;
                        s_idx = s_idx_stair_start;
                    }
                }
            } else {
                if (stair_mode == 1 && s_idx_stair_start != 2147483647) {
                    use_stair_seq = true;
                    s_idx = s_idx_stair_start;
                } else {
                    save_blocks(block_offset, range_start, range_end, BLOCK_SIZE_N, tmp_blk_cnt, end_m, MAX_BLOCKS);
                    int sentinel = start_m; 
                    while (v_idx < sentinel) {
                        if (tmp_col_cnt < MAX_COLS) column_index[tmp_col_cnt++] = v_idx;
                        FETCH_NEXT_V_IDX();
                    }
                    break;
                }
            }

            if (s_idx > range_end + BLOCK_SIZE_M) {
                 save_blocks(block_offset, range_start, range_end, BLOCK_SIZE_N, tmp_blk_cnt, end_m, MAX_BLOCKS);
                 range_start = s_idx - BLOCK_SIZE_M;
                 range_end = s_idx;
            } else if (s_idx > range_end) {
                range_end += BLOCK_SIZE_M;
            }
        }
    }
    block_count[0] = tmp_blk_cnt;
    column_count[0] = tmp_col_cnt;
}

std::vector<at::Tensor> convert_indexes_forward(
    torch::Tensor seqlens, torch::Tensor v_idx, torch::Tensor s_idx,
    torch::Tensor block_count, torch::Tensor block_offset,
    torch::Tensor column_count, torch::Tensor column_index,
    int N_HEADS, int N_ROWS, int BLOCK_SIZE_M, int BLOCK_SIZE_N,
    int NNZ_V, int NNZ_S, int MAX_COLS, int MAX_BLOCKS,
    torch::Tensor slash_block_modes, torch::Tensor stair_modes,
    torch::Tensor frame_ranges, int last_text_range,  int N_FRAMES, int ref_block_idx
) {
    int BATCH = v_idx.size(0);
    dim3 grid(N_HEADS, BATCH, (N_ROWS + 31) / 32);
    dim3 block(32);
    
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    
    convert_vertical_slash_indexes_block_kernel<<<grid, block, 0, stream>>>(
        seqlens.data_ptr<int>(), v_idx.data_ptr<int>(), s_idx.data_ptr<int>(),
        block_count.data_ptr<int>(), block_offset.data_ptr<int>(),
        column_count.data_ptr<int>(), column_index.data_ptr<int>(),
        N_HEADS, N_ROWS, BLOCK_SIZE_M, BLOCK_SIZE_N,
        NNZ_V, NNZ_S, MAX_COLS, MAX_BLOCKS,
        slash_block_modes.data_ptr<int>(), stair_modes.data_ptr<int>(),
        frame_ranges.numel() > 0 ? frame_ranges.data_ptr<int>() : nullptr, 
        last_text_range,
        N_FRAMES, ref_block_idx
    );

    cudaStreamSynchronize(stream);
    return {block_count, block_offset, column_count, column_index};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("convert_indexes_forward", &convert_indexes_forward, "Core Index Compiler");
}