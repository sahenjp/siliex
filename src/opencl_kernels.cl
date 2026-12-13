#ifdef AMD_WAVE_SIZE
// Relaxed math permits the compiler to assume finite values.
#define REDUCE_MIN (-FLT_MAX)
#else
#define REDUCE_MIN (-INFINITY)
#endif

#if defined(AMD_WAVE_SIZE) && WG_SIZE >= AMD_WAVE_SIZE
#define GEMV_HINT __attribute__((work_group_size_hint(WG_SIZE, 1, 1)))
#else
#define GEMV_HINT
#endif

inline float f16_bits_to_f32(ushort h) {
    uint sign = ((uint)(h & 0x8000u)) << 16;
    uint exp  = (h >> 10) & 0x1Fu;
    uint mant = h & 0x03FFu;
    uint f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return as_float(f);
}

inline float wg_reduce(float val, __local float* smem, uint lid) {
    smem[lid] = val;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint off = WG_SIZE / 2; off > 0; off >>= 1) {
        if (lid < off) smem[lid] += smem[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float total = smem[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return total;
}

GEMV_HINT __kernel void gemv_f32(__global float* out, __global const float* w, __global const float* x, uint rows, uint cols) {
    __local float smem[WG_SIZE];
    uint row = get_group_id(0);
    uint lid = get_local_id(0);
    if (row >= rows) return;
    __global const float* rw = w + (ulong)row * cols;
    float sum = 0.0f;
    for (uint c = lid; c < cols; c += WG_SIZE) sum = fma(rw[c], x[c], sum);
    float total = wg_reduce(sum, smem, lid);
    if (lid == 0) out[row] = total;
}

GEMV_HINT __kernel void gemv_f16(__global float* out, __global const ushort* w, __global const float* x, uint rows, uint cols) {
    __local float smem[WG_SIZE];
    uint row = get_group_id(0);
    uint lid = get_local_id(0);
    if (row >= rows) return;
    __global const ushort* rw = w + (ulong)row * cols;
    float sum = 0.0f;
    for (uint c = lid; c < cols; c += WG_SIZE) sum = fma(f16_bits_to_f32(rw[c]), x[c], sum);
    float total = wg_reduce(sum, smem, lid);
    if (lid == 0) out[row] = total;
}

GEMV_HINT __kernel void gemv_q8_0(__global float* out, __global const uchar* w, __global const float* x, uint rows, uint cols) {
    __local float smem[WG_SIZE];
    uint row = get_group_id(0);
    uint lid = get_local_id(0);
    if (row >= rows) return;
    uint nb = cols / 32;
    __global const uchar* rw = w + (ulong)row * nb * 34;
    float sum = 0.0f;
    for (uint c = lid; c < cols; c += WG_SIZE) {
        uint b = c >> 5;
        uint i = c & 31u;
        __global const uchar* blk = rw + (ulong)b * 34;
        ushort dh = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = f16_bits_to_f32(dh);
        sum = fma(d * (float)((__global const char*)(blk + 2))[i], x[c], sum);
    }
    float total = wg_reduce(sum, smem, lid);
    if (lid == 0) out[row] = total;
}

GEMV_HINT __kernel void gemv_q4_0(__global float* out, __global const uchar* w, __global const float* x, uint rows, uint cols) {
    __local float smem[WG_SIZE];
    uint row = get_group_id(0);
    uint lid = get_local_id(0);
    if (row >= rows) return;
    uint nb = cols / 32;
    __global const uchar* rw = w + (ulong)row * nb * 18;
    float sum = 0.0f;
    for (uint c = lid; c < cols; c += WG_SIZE) {
        uint b = c >> 5;
        uint i = c & 31u;
        uint qhalf = i >> 4;
        uint qidx = i & 15u;
        __global const uchar* blk = rw + (ulong)b * 18;
        ushort dh = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = f16_bits_to_f32(dh);
        uchar byte = blk[2 + qidx];
        int q = qhalf == 0 ? (int)(byte & 0x0Fu) : (int)(byte >> 4);
        sum = fma(d * (float)(q - 8), x[c], sum);
    }
    float total = wg_reduce(sum, smem, lid);
    if (lid == 0) out[row] = total;
}

GEMV_HINT __kernel void gemv_q4_k(__global float* out, __global const uchar* w, __global const float* x, uint rows, uint cols) {
    __local float smem[WG_SIZE];
    uint row = get_group_id(0);
    uint lid = get_local_id(0);
    if (row >= rows) return;
    uint nb = cols / 256;
    __global const uchar* rw = w + (ulong)row * nb * 144;
    float sum = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        __global const uchar* blk = rw + (ulong)b * 144;
        float d    = f16_bits_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
        float dmin = f16_bits_to_f32((ushort)blk[2] | ((ushort)blk[3] << 8));
        __global const uchar* sc = blk + 4;
        __global const uchar* qs = blk + 16;
        __global const float* xb = x + (ulong)b * 256;
        for (uint logical = lid; logical < 64; logical += WG_SIZE) {
            uint cpair = logical >> 5;
            uint l = logical & 31u;
            for (uint pass = 0; pass < 2; ++pass) {
                uint c = 2 * pass + cpair;
                int j0 = 2 * (int)c;
                int j1 = j0 + 1;
                uchar sc0, m0, sc1, m1;
                if (j0 < 4) { sc0 = sc[j0] & 63u; m0 = sc[j0 + 4] & 63u; }
                else { sc0 = (sc[j0 + 4] & 0x0Fu) | ((sc[j0 - 4] >> 6) << 4); m0 = (sc[j0 + 4] >> 4) | ((sc[j0] >> 6) << 4); }
                if (j1 < 4) { sc1 = sc[j1] & 63u; m1 = sc[j1 + 4] & 63u; }
                else { sc1 = (sc[j1 + 4] & 0x0Fu) | ((sc[j1 - 4] >> 6) << 4); m1 = (sc[j1 + 4] >> 4) | ((sc[j1] >> 6) << 4); }
                uchar byte = qs[32 * c + l];
                uint xidx = 64 * c + l;
                sum = fma(d * (float)sc0 * (float)(byte & 0x0Fu) - dmin * (float)m0, xb[xidx], sum);
                sum = fma(d * (float)sc1 * (float)(byte >> 4) - dmin * (float)m1, xb[xidx + 32], sum);
            }
        }
    }
    float total = wg_reduce(sum, smem, lid);
    if (lid == 0) out[row] = total;
}

GEMV_HINT __kernel void gemv_q6_k(__global float* out, __global const uchar* w, __global const float* x, uint rows, uint cols) {
    __local float smem[WG_SIZE];
    uint row = get_group_id(0);
    uint lid = get_local_id(0);
    if (row >= rows) return;
    uint nb = cols / 256;
    __global const uchar* rw = w + (ulong)row * nb * 210;
    float sum = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        __global const uchar* blk = rw + (ulong)b * 210;
        float d = f16_bits_to_f32((ushort)blk[208] | ((ushort)blk[209] << 8));
        __global const float* xb = x + (ulong)b * 256;
        for (uint logical = lid; logical < 64; logical += WG_SIZE) {
            uint ppair = logical >> 5;
            uint l = logical & 31u;
            for (uint h = 0; h < 2; ++h) {
                __global const uchar* ql = blk + 64 * h;
                __global const uchar* qh = blk + 128 + 32 * h;
                __global const char* sc = (__global const char*)(blk + 192 + 8 * h);
                for (uint pass = 0; pass < 2; ++pass) {
                    uint part = 2 * pass + ppair;
                    int q;
                    if (part == 0) q = (int)((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4));
                    else if (part == 1) q = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4));
                    else if (part == 2) q = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4));
                    else q = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4));
                    uint is = (l >> 4) + 2 * part;
                    uint xidx = 128 * h + 32 * part + l;
                    sum = fma(d * (float)(sc[is] * (q - 32)), xb[xidx], sum);
                }
            }
        }
    }
    float total = wg_reduce(sum, smem, lid);
    if (lid == 0) out[row] = total;
}


__kernel void embed_f32(__global float* out, __global const float* w, uint16 tokens, uint16 tail, uint cols, uint batch, uint first) {
    uint gid = get_global_id(0);
    uint t = gid / cols;
    if (t >= batch) return;
    uint token = t < 16 ? tokens[t] : tail[t - 16];
    out += (ulong)first * cols;
    uint c = gid % cols;
    out[gid] = w[(ulong)token * cols + c];
}

__kernel void embed_f16(__global float* out, __global const ushort* w, uint16 tokens, uint16 tail, uint cols, uint batch, uint first) {
    uint gid = get_global_id(0);
    uint t = gid / cols;
    if (t >= batch) return;
    uint token = t < 16 ? tokens[t] : tail[t - 16];
    out += (ulong)first * cols;
    uint c = gid % cols;
    out[gid] = f16_bits_to_f32(w[(ulong)token * cols + c]);
}

__kernel void embed_q8_0(__global float* out, __global const uchar* w, uint16 tokens, uint16 tail, uint cols, uint batch, uint first) {
    uint gid = get_global_id(0);
    uint t = gid / cols;
    if (t >= batch) return;
    uint token = t < 16 ? tokens[t] : tail[t - 16];
    out += (ulong)first * cols;
    uint c = gid % cols;
    uint nb = cols / 32u;
    __global const uchar* blk = w + (ulong)token * nb * 34u + (c >> 5) * 34u;
    float d = f16_bits_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
    out[gid] = d * (float)((__global const char*)(blk + 2))[c & 31u];
}

__kernel void embed_q4_0(__global float* out, __global const uchar* w, uint16 tokens, uint16 tail, uint cols, uint batch, uint first) {
    uint gid = get_global_id(0);
    uint t = gid / cols;
    if (t >= batch) return;
    uint token = t < 16 ? tokens[t] : tail[t - 16];
    out += (ulong)first * cols;
    uint c = gid % cols;
    uint nb = cols / 32u;
    __global const uchar* blk = w + (ulong)token * nb * 18u + (c >> 5) * 18u;
    float d = f16_bits_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
    uint i = c & 31u;
    uchar byte = blk[2u + (i & 15u)];
    int q = (i < 16u) ? (int)(byte & 15u) : (int)(byte >> 4);
    out[gid] = d * (float)(q - 8);
}

inline void q4k_scale_min(__global const uchar* sc, uint j, uint* scale, uint* minv) {
    uchar s0, m0;
    if (j < 4u) {
        s0 = sc[j] & 63u;
        m0 = sc[j + 4u] & 63u;
    } else {
        s0 = (sc[j + 4u] & 15u) | ((sc[j - 4u] >> 6) << 4);
        m0 = (sc[j + 4u] >> 4) | ((sc[j] >> 6) << 4);
    }
    *scale = s0;
    *minv = m0;
}

__kernel void embed_q4_k(__global float* out, __global const uchar* w, uint16 tokens, uint16 tail, uint cols, uint batch, uint first) {
    uint gid = get_global_id(0);
    uint t = gid / cols;
    if (t >= batch) return;
    uint token = t < 16 ? tokens[t] : tail[t - 16];
    out += (ulong)first * cols;
    uint c = gid % cols;
    uint nb = cols / 256u;
    uint b = c >> 8;
    uint within = c & 255u;
    __global const uchar* blk = w + (ulong)token * nb * 144u + (ulong)b * 144u;
    float d = f16_bits_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
    float dm = f16_bits_to_f32((ushort)blk[2] | ((ushort)blk[3] << 8));
    uint j = within >> 5;
    uint l = within & 31u;
    uint scv, mv;
    q4k_scale_min(blk + 4, j, &scv, &mv);
    uchar byte = blk[16u + 32u * (j >> 1) + l];
    uint q = (j & 1u) == 0u ? (byte & 15u) : (byte >> 4);
    out[gid] = (d * (float)scv * (float)q - dm * (float)mv);
}

__kernel void embed_q5_k(__global float* out, __global const uchar* w, uint16 tokens, uint16 tail, uint cols, uint batch, uint first) {
    uint gid = get_global_id(0);
    uint t = gid / cols;
    if (t >= batch) return;
    uint token = t < 16 ? tokens[t] : tail[t - 16];
    out += (ulong)first * cols;
    uint c = gid % cols;
    uint nb = cols / 256u;
    uint b = c >> 8;
    uint within = c & 255u;
    __global const uchar* blk = w + (ulong)token * nb * 176u + (ulong)b * 176u;
    float d = f16_bits_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
    float dm = f16_bits_to_f32((ushort)blk[2] | ((ushort)blk[3] << 8));
    uint j = within >> 5;
    uint l = within & 31u;
    uint scv, mv;
    q4k_scale_min(blk + 4, j, &scv, &mv);
    uchar byte = blk[48u + 32u * (j >> 1) + l];
    uint q = (j & 1u) == 0u ? (byte & 15u) : (byte >> 4);
    q |= ((blk[16u + l] >> j) & 1u) << 4;
    out[gid] = (d * (float)scv * (float)q - dm * (float)mv);
}

__kernel void embed_q6_k(__global float* out, __global const uchar* w, uint16 tokens, uint16 tail, uint cols, uint batch, uint first) {
    uint gid = get_global_id(0);
    uint t = gid / cols;
    if (t >= batch) return;
    uint token = t < 16 ? tokens[t] : tail[t - 16];
    out += (ulong)first * cols;
    uint c = gid % cols;
    uint nb = cols / 256u;
    uint b = c >> 8;
    uint within = c & 255u;
    __global const uchar* blk = w + (ulong)token * nb * 210u + (ulong)b * 210u;
    float d = f16_bits_to_f32((ushort)blk[208] | ((ushort)blk[209] << 8));
    uint h = within >> 7;
    uint rem = within & 127u;
    uint part = rem >> 5;
    uint l = rem & 31u;
    __global const uchar* ql = blk + 64u * h;
    __global const uchar* qh = blk + 128u + 32u * h;
    int q;
    if (part == 0u) q = (int)((ql[l] & 15u) | (((qh[l] >> 0) & 3u) << 4));
    else if (part == 1u) q = (int)((ql[l + 32u] & 15u) | (((qh[l] >> 2) & 3u) << 4));
    else if (part == 2u) q = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4));
    else q = (int)((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 3u) << 4));
    uint is = (l >> 4) + 2u * part;
    float sc = (float)((__global const char*)(blk + 192u + 8u * h))[is];
    out[gid] = d * sc * (float)(q - 32);
}

// Resident projections use 32-value activation blocks. The scaled integer
// sum supplies Q4_K's affine correction without a second dot product.
typedef struct {
    float d;
    float sum;
    char qs[32];
} Q8_1;

inline int sum_i4(int4 x) { return x.s0 + x.s1 + x.s2 + x.s3; }
inline int sum_i16(int16 x) {
    return sum_i4(x.s0123 + x.s4567 + x.s89ab + x.scdef);
}
inline float max_f16(float16 x) {
    float4 v = fmax(fmax(x.s0123, x.s4567), fmax(x.s89ab, x.scdef));
    return fmax(fmax(v.s0, v.s1), fmax(v.s2, v.s3));
}

inline void store_q8_1(__global Q8_1* dst, float16 a, float16 b) {
    float absmax = max_f16(fmax(fabs(a), fabs(b)));
    float d = absmax / 127.0f;
    float inv = absmax > 0.0f ? 127.0f / absmax : 0.0f;
    char16 qa = convert_char16_sat_rte(a * inv);
    char16 qb = convert_char16_sat_rte(b * inv);
    dst->d = d;
    dst->sum = d * (float)sum_i16(convert_int16(qa) + convert_int16(qb));
    vstore16(qa, 0, dst->qs);
    vstore16(qb, 1, dst->qs);
}

__kernel void quantize_q8_1_f32(__global Q8_1* out, __global const float* x, uint blocks) {
    uint i = get_global_id(0);
    if (i < blocks) store_q8_1(out + i, vload16(2 * i, x), vload16(2 * i + 1, x));
}

__kernel void rmsnorm_q8_1_f32(__global float* out, __global Q8_1* quant,
                              __global const float* x, __global const float* w,
                              uint n, float eps, uint first) {
    __local float totals[8];
    __local float smem[WG_SIZE];
    uint token = get_group_id(0);
    uint lid = get_local_id(0);
    x += (ulong)(first + token) * n;
    out += (ulong)token * n;
    quant += (ulong)token * (n / 32);
    float4 square = 0.0f;
    for (uint i = lid; i < n / 4; i += WG_SIZE) {
        float4 a = vload4(i, x);
        square = fma(a, a, square);
    }
    smem[lid] = square.s0 + square.s1 + square.s2 + square.s3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < min(8, WG_SIZE)) {
        float sum = 0.0f;
        for (uint i = lid; i < WG_SIZE; i += min(8, WG_SIZE)) sum += smem[i];
        // Use a separate region so the other leaders can finish reading smem.
        totals[lid] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum = 0.0f;
    for (uint i = 0; i < min(8, WG_SIZE); ++i) sum += totals[i];
    float scale = rsqrt(sum / (float)n + eps);
    for (uint block = lid; block < n / 32; block += WG_SIZE) {
        float16 a = vload16(2 * block, x) * scale * vload16(2 * block, w);
        float16 b = vload16(2 * block + 1, x) * scale * vload16(2 * block + 1, w);
        vstore16(a, 2 * block, out);
        vstore16(b, 2 * block + 1, out);
        store_q8_1(quant + block, a, b);
    }
}

// LayerNorm mirrors the host two-pass reference: mean, then variance of the
// centered values, so greedy parity is preserved bit-for-bit in structure.
__kernel void layernorm_q8_1_f32(__global float* out, __global Q8_1* quant,
                                __global const float* x, __global const float* w,
                                __global const float* b, uint n, float eps, uint first) {
    __local float totals[8];
    __local float smem[WG_SIZE];
    uint token = get_group_id(0);
    uint lid = get_local_id(0);
    x += (ulong)(first + token) * n;
    out += (ulong)token * n;
    quant += (ulong)token * (n / 32);
    float4 sum4 = 0.0f;
    for (uint i = lid; i < n / 4; i += WG_SIZE) {
        float4 a = vload4(i, x);
        sum4 += a;
    }
    smem[lid] = sum4.s0 + sum4.s1 + sum4.s2 + sum4.s3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < min(8, WG_SIZE)) {
        float sum = 0.0f;
        for (uint i = lid; i < WG_SIZE; i += min(8, WG_SIZE)) sum += smem[i];
        totals[lid] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float mean = 0.0f;
    for (uint i = 0; i < min(8, WG_SIZE); ++i) mean += totals[i];
    mean /= (float)n;
    float4 square = 0.0f;
    for (uint i = lid; i < n / 4; i += WG_SIZE) {
        float4 d = vload4(i, x) - mean;
        square = fma(d, d, square);
    }
    smem[lid] = square.s0 + square.s1 + square.s2 + square.s3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < min(8, WG_SIZE)) {
        float sum = 0.0f;
        for (uint i = lid; i < WG_SIZE; i += min(8, WG_SIZE)) sum += smem[i];
        totals[lid] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum = 0.0f;
    for (uint i = 0; i < min(8, WG_SIZE); ++i) sum += totals[i];
    float scale = rsqrt(sum / (float)n + eps);
    for (uint block = lid; block < n / 32; block += WG_SIZE) {
        float16 a = (vload16(2 * block, x) - mean) * scale * vload16(2 * block, w);
        float16 c = (vload16(2 * block + 1, x) - mean) * scale * vload16(2 * block + 1, w);
        if (b) {
            a += vload16(2 * block, b);
            c += vload16(2 * block + 1, b);
        }
        vstore16(a, 2 * block, out);
        vstore16(c, 2 * block + 1, out);
        store_q8_1(quant + block, a, c);
    }
}

__kernel void add_pos_emb_f32(__global float* x, __global const float* pos,
                              uint cols, uint batch, uint base) {
    uint i = get_global_id(0);
    uint token = i / cols;
    if (token >= batch) return;
    uint c = i % cols;
    x[i] += pos[(ulong)(base + token) * cols + c];
}

__kernel void gelu_q8_1_f32(__global float* x, __global Q8_1* quant,
                            uint n, uint batch) {
    uint gid = get_global_id(0);
    uint blocks = (n + 31) / 32;
    uint token = gid / blocks;
    if (token >= batch) return;
    uint block = gid % blocks;
    __global float* xt = x + (ulong)token * n;
    uint i = block * 32;
    if (i + 32 <= n) {
        float16 a = vload16(0, xt + i);
        float16 b = vload16(1, xt + i);
        a = 0.5f * a * (1.0f + tanh(0.7978846f * (a + 0.044715f * a * a * a)));
        b = 0.5f * b * (1.0f + tanh(0.7978846f * (b + 0.044715f * b * b * b)));
        vstore16(a, 0, xt + i);
        vstore16(b, 1, xt + i);
        store_q8_1(quant + (ulong)token * blocks + block, a, b);
    } else {
        for (; i < n; ++i) {
            float v = xt[i];
            xt[i] = 0.5f * v * (1.0f + tanh(0.7978846f * (v + 0.044715f * v * v * v)));
        }
    }
}

__kernel void rmsnorm_qk_heads_f32(__global float* q, __global const float* qw,
                                    __global float* k, __global const float* kw,
                                    uint nh, uint head_dim, float eps) {
    uint head = get_group_id(0);
    uint kv = head >= nh;
    __global float* x = (kv ? k : q) + (ulong)(kv ? head - nh : head) * head_dim;
    __global const float* w = kv ? kw : qw;
    __local float sums[WG_SIZE];
    uint lid = get_local_id(0);
    float sum = 0.0f;
    for (uint i = lid; i < head_dim; i += WG_SIZE) sum = fma(x[i], x[i], sum);
    float scale = rsqrt(wg_reduce(sum, sums, lid) / (float)head_dim + eps);
    for (uint i = lid; i < head_dim; i += WG_SIZE) x[i] *= scale * w[i];
}

__kernel void split_qkv_f32(__global float* q, __global float* k, __global float* v,
                           __global const float* packed, uint q_dim, uint kv_dim, uint batch) {
    uint i = get_global_id(0);
    uint width = q_dim + 2 * kv_dim;
    uint token = i / width;
    if (token >= batch) return;
    uint c = i % width;
    if (c < q_dim) q[(ulong)token * q_dim + c] = packed[i];
    else if (c < q_dim + kv_dim) k[(ulong)token * kv_dim + c - q_dim] = packed[i];
    else v[(ulong)token * kv_dim + c - q_dim - kv_dim] = packed[i];
}

__kernel void silu_mul_q8_1_f32(__global float* gate, __global const float* up,
                                __global Q8_1* quant, uint n, uint batch, uint packed) {
    uint gid = get_global_id(0);
    uint blocks = (n + 31) / 32;
    uint token = gid / blocks;
    if (token >= batch) return;
    uint block = gid % blocks;
    __global const float* gt = gate + (ulong)token * n * (packed ? 2 : 1);
    __global const float* ut = packed ? gt + n : up + (ulong)token * n;
    __global float* dst = gate + (ulong)token * n * (packed ? 2 : 1);
    uint i = block * 32;
    if (i + 32 <= n) {
        float16 a = vload16(0, gt + i);
        float16 b = vload16(1, gt + i);
        a = a / (1.0f + native_exp(-a)) * vload16(0, ut + i);
        b = b / (1.0f + native_exp(-b)) * vload16(1, ut + i);
        vstore16(a, 0, dst + i);
        vstore16(b, 1, dst + i);
        store_q8_1(quant + (ulong)token * blocks + block, a, b);
    } else {
        for (; i < n; ++i) {
            float x = gt[i];
            dst[i] = x / (1.0f + exp(-x)) * ut[i];
        }
    }
}

inline char16 unpack_q4k(__global const uchar* w, uint sub, float* scale, float* minval) {
    uint j = sub >> 1;
    uint sc, mn;
    q4k_scale_min(w + 4, j, &sc, &mn);
    *scale = vload_half(0, (__global const half*)w) * (float)sc;
    *minval = vload_half(1, (__global const half*)w) * (float)mn;
    uchar16 q = as_uchar16(vload4(0, (__global const uint*)(w + 16 + 32 * (j >> 1) + 16 * (sub & 1))));
    return as_char16((q >> (4 * (j & 1))) & (uchar16)15);
}

inline char16 unpack_q5k(__global const uchar* w, uint sub, float* scale, float* minval) {
    uint j = sub >> 1;
    uint sc, mn;
    q4k_scale_min(w + 4, j, &sc, &mn);
    *scale = vload_half(0, (__global const half*)w) * (float)sc;
    *minval = vload_half(1, (__global const half*)w) * (float)mn;
    uchar16 low = vload16(sub & 1, w + 48 + 32 * (j >> 1));
    uchar16 hi = vload16(sub & 1, w + 16);
    return as_char16(((low >> (4 * (j & 1))) & (uchar16)15) |
                     (((hi >> j) & (uchar16)1) << 4));
}

// Nonresident callers already have FP32 activations on the host.
GEMV_HINT __kernel void gemv_q5k_f32(__global float* out, __global const uchar* w,
                           __global const float* x, uint rows, uint cols) {
    __local float sums[WG_SIZE];
    uint row = get_group_id(0);
    uint lid = get_local_id(0);
    if (row >= rows) return;
    uint blocks = cols / 256;
    w += (ulong)row * blocks * 176;
    float sum = 0.0f;
    for (uint sub = lid; sub < blocks * 16; sub += WG_SIZE) {
        float d, m;
        char16 q = unpack_q5k(w + (sub / 16) * 176, sub % 16, &d, &m);
        float16 wx = convert_float16(q) * d - m;
        float16 a = vload16(sub, x);
        sum += dot(wx.s0123, a.s0123) + dot(wx.s4567, a.s4567)
             + dot(wx.s89ab, a.s89ab) + dot(wx.scdef, a.scdef);
    }
    float total = wg_reduce(sum, sums, lid);
    if (lid == 0) out[row] = total;
}

inline char16 unpack_q6k(__global const uchar* w, uint sub, float* scale, float* minval) {
    uint half_block = sub >> 3;
    uint part = (sub >> 1) & 3;
    uint offset = 16 * (sub & 1);
    uchar16 lo = vload16(0, w + 64 * half_block + 32 * (part & 1) + offset);
    uchar16 hi = vload16(0, w + 128 + 32 * half_block + offset);
    *scale = vload_half(104, (__global const half*)w) * (float)((__global const char*)w)[192 + sub];
    *minval = 0.0f;
    return as_char16(((lo >> (4 * (part >> 1))) & (uchar16)15) |
                     (((hi >> (2 * part)) & (uchar16)3) << 4)) - (char16)32;
}

inline char16 unpack_q8_0(__global const uchar* w, uint sub, float* scale, float* minval) {
    w += (sub >> 1) * 34;
    *scale = vload_half(0, (__global const half*)w);
    *minval = 0.0f;
    return vload16(sub & 1, (__global const char*)w + 2);
}

#define MAT_LANES (MAT_WG < MATRIX_LANES ? MAT_WG : MATRIX_LANES)

// One lane processes 16 weights. A set of lanes sums one output row,
// and all rows in the work-group can share the staged activation tile.
#define PROJECT_QUANT(NAME, UNPACK, STRIDE, TILE, AFFINE)                        \
__kernel void NAME(__global float* out, __global const uchar* w,                 \
                   __global const Q8_1* x, __global const float* bias,           \
                   __global const float* residual, uint rows, uint cols,       \
                   uint batch, uint cache, __local Q8_1* sx) {                  \
    __local float sums[(TILE) * MAT_WG];                                        \
    uint lid = get_local_id(0);                                                 \
    uint lane = lid % MAT_LANES;                                                \
    uint rows_per_group = MAT_WG / MAT_LANES;                                    \
    uint row_groups = (rows + rows_per_group - 1) / rows_per_group;              \
    uint row = (get_group_id(0) % row_groups) * rows_per_group + lid / MAT_LANES; \
    uint first = (get_group_id(0) / row_groups) * (TILE);                        \
    uint active = min((uint)(TILE), batch - first);                             \
    uint blocks = cols / 32;                                                    \
    x += (ulong)first * blocks;                                                 \
    if (cache) {                                                               \
        for (uint i = lid; i < active * blocks; i += MAT_WG) sx[i] = x[i];       \
        barrier(CLK_LOCAL_MEM_FENCE);                                          \
    }                                                                          \
    float accum[TILE] = {0};                                                    \
    if (row < rows) {                                                          \
        uint row_bytes = (STRIDE) == 34 ? blocks * 34 : blocks / 8 * (STRIDE);                        \
        __global const uchar* row_w = w + (ulong)row * row_bytes;         \
        for (uint sub = lane; sub < 2 * blocks; sub += MAT_LANES) {              \
            uint block_bytes = (sub / 16) * (STRIDE) * ((STRIDE) == 34 ? 8 : 1); \
            float dw, mw;                                                      \
            char16 qw = UNPACK(row_w + block_bytes, sub & 15, &dw, &mw);         \
            int16 iw = convert_int16(qw);                                       \
            for (uint b = 0; b < (TILE); ++b) {                                  \
                if (b >= active) break;                                        \
                uint ai = b * blocks + (sub >> 1);                              \
                float d, corr = 0.0f;                                          \
                char16 qa;                                                     \
                if (cache) {                                                   \
                    qa = vload16(sub & 1, sx[ai].qs);                            \
                    d = sx[ai].d;                                              \
                    if ((AFFINE) && !(sub & 1)) corr = sx[ai].sum;                              \
                } else {                                                       \
                    qa = vload16(sub & 1, x[ai].qs);                             \
                    d = x[ai].d;                                               \
                    if ((AFFINE) && !(sub & 1)) corr = x[ai].sum;                               \
                }                                                              \
                int dot = sum_i16(iw * convert_int16(qa));                      \
                accum[b] = fma(dw * d, (float)dot, accum[b] - mw * corr);        \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    for (uint b = 0; b < (TILE); ++b) sums[b * MAT_WG + lid] = accum[b];          \
    barrier(CLK_LOCAL_MEM_FENCE);                                              \
    if (lane == 0 && row < rows) {                                              \
        float offset = bias ? bias[row] : 0.0f;                                 \
        for (uint b = 0; b < active; ++b) {                                     \
            __local const float* result = sums + b * MAT_WG + lid;              \
            float total = 0.0f;                                                \
            for (uint j = 0; j < MAT_LANES; ++j) total += result[j];             \
            ulong i = (ulong)(first + b) * rows + row;                          \
            out[i] = total + offset + (residual ? residual[i] : 0.0f);           \
        }                                                                      \
    }                                                                          \
}

PROJECT_QUANT(project_q4k, unpack_q4k, 144, 1, 1)
PROJECT_QUANT(gemv_q5_k, unpack_q5k, 176, 1, 1)
PROJECT_QUANT(project_q6k, unpack_q6k, 210, 1, 0)
PROJECT_QUANT(project_q8, unpack_q8_0, 34, 1, 0)
PROJECT_QUANT(project_q4k_batch, unpack_q4k, 144, PREFILL_TILE, 1)
PROJECT_QUANT(project_q5k_batch, unpack_q5k, 176, PREFILL_TILE, 1)
PROJECT_QUANT(project_q6k_batch, unpack_q6k, 210, PREFILL_TILE, 0)
PROJECT_QUANT(project_q8_batch, unpack_q8_0, 34, PREFILL_TILE, 0)

#if ENABLE_TILED_GEMM
// Each work-item computes four rows for eight tokens. Stage the reconstructed
// weights and Q8_1 activations in K-major order for register-blocked FMAs.
#define PROJECT_GEMM(NAME, UNPACK, STRIDE)                                     \
__kernel void NAME(__global float* out, __global const uchar* w,               \
                   __global const Q8_1* x, __global const float* bias,         \
                   __global const float* residual, uint rows, uint cols,       \
                   uint batch, uint parts, __global float* partial) {          \
    __local float ws[GEMM_K][GEMM_ROWS];                                       \
    __local float xs[GEMM_K][GEMM_TOKENS];                                     \
    uint lid = get_local_id(0);                                                \
    uint tile = get_group_id(0) / parts;                                       \
    uint part = get_group_id(0) % parts;                                       \
    uint row_groups = (rows + GEMM_ROWS - 1) / GEMM_ROWS;                      \
    uint row_base = (tile % row_groups) * GEMM_ROWS;                           \
    uint token_base = (tile / row_groups) * GEMM_TOKENS;                       \
    uint row = row_base + lid / 2;                                             \
    uint token = token_base + lid / 2;                                         \
    uint half_block = lid & 1;                                                 \
    /* Stagger the two K halves across local memory banks. */                  \
    uint col = (lid / 2) ^ (16 * half_block);                                  \
    uint blocks = cols / 32;                                                   \
    uint row_bytes = (STRIDE) == 34 ? blocks * 34 : blocks / 8 * (STRIDE);                                    \
    uint m = (lid % 8) * 4;                                                    \
    uint n = (lid / 8) * 8;                                                    \
    float4 acc[8] = {0};                                                       \
    uint blocks_per_part = (blocks + parts - 1) / parts;                       \
    uint first = part * blocks_per_part;                                       \
    uint last = min(first + blocks_per_part, blocks);                          \
    for (uint k = first; k < last; ++k) {                                      \
        float16 a = 0, b = 0, c = 0;                                           \
        if (row < rows) {                                                      \
            float d, minval;                                                   \
            uint sub = (STRIDE) == 34 ? half_block : 2 * (k % 8) + half_block; \
            uint offset = ((STRIDE) == 34 ? k : k / 8) * (STRIDE);             \
            __global const uchar* wb = w + (ulong)row * row_bytes + offset;      \
            char16 q = UNPACK(wb, sub, &d, &minval);                           \
            a = convert_float16(q) * d - minval;                              \
        }                                                                      \
        if (token < batch) {                                                   \
            __global const Q8_1* xb = x + (ulong)token * blocks + k;           \
            b = convert_float16(vload16(half_block, xb->qs)) * xb->d;          \
        }                                                                      \
        if (token + 32 < batch) {                                              \
            __global const Q8_1* xb = x + (ulong)(token + 32) * blocks + k;    \
            c = convert_float16(vload16(half_block, xb->qs)) * xb->d;          \
        }                                                                      \
        _Pragma("unroll")                                                      \
        for (uint i = 0; i < 16; ++i) {                                        \
            ws[16 * half_block + i][col] = a[i];                               \
            xs[16 * half_block + i][col + 32] = c[i];                          \
            xs[16 * half_block + i][col] = b[i];                               \
        }                                                                      \
        barrier(CLK_LOCAL_MEM_FENCE);                                          \
        _Pragma("unroll 4")                                                    \
        for (uint i = 0; i < GEMM_K; ++i) {                                    \
            uint flip = i & 16;                                                \
            float4 wa = vload4(0, &ws[i][m ^ flip]);                           \
            float4 xa = vload4(0, &xs[i][n ^ flip]);                           \
            acc[0] = fma(wa, (float4)xa.s0, acc[0]);                           \
            acc[1] = fma(wa, (float4)xa.s1, acc[1]);                           \
            acc[2] = fma(wa, (float4)xa.s2, acc[2]);                           \
            acc[3] = fma(wa, (float4)xa.s3, acc[3]);                           \
            xa = vload4(0, &xs[i][(n ^ flip) + 4]);                            \
            acc[4] = fma(wa, (float4)xa.s0, acc[4]);                           \
            acc[5] = fma(wa, (float4)xa.s1, acc[5]);                           \
            acc[6] = fma(wa, (float4)xa.s2, acc[6]);                           \
            acc[7] = fma(wa, (float4)xa.s3, acc[7]);                           \
        }                                                                      \
        barrier(CLK_LOCAL_MEM_FENCE);                                          \
    }                                                                          \
    _Pragma("unroll")                                                          \
    for (uint t = 0; t < 8; ++t) {                                             \
        if (token_base + n + t < batch) {                                      \
            _Pragma("unroll")                                                  \
            for (uint r = 0; r < 4; ++r) {                                     \
                uint rr = row_base + m + r;                                    \
                if (rr < rows) {                                               \
                    ulong i = (ulong)(token_base + n + t) * rows + rr;         \
                    if (parts > 1) partial[(ulong)part * rows * batch + i] = acc[t][r];\
                    else out[i] = acc[t][r] + (bias ? bias[rr] : 0.0f)         \
                                            + (residual ? residual[i] : 0.0f); \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

PROJECT_GEMM(gemm_q4k_tiled, unpack_q4k, 144)
PROJECT_GEMM(gemm_q5k_tiled, unpack_q5k, 176)
PROJECT_GEMM(gemm_q6k_tiled, unpack_q6k, 210)
PROJECT_GEMM(gemm_q8_tiled, unpack_q8_0, 34)

#endif

__kernel void gemm_merge(__global float* out, __global const float* partial,
                         __global const float* bias, __global const float* residual,
                         uint rows, uint elems, uint parts) {
    uint i = get_global_id(0);
    if (i >= elems) return;
    float sum = 0.0f;
    for (uint p = 0; p < parts; ++p) sum += partial[(ulong)p * elems + i];
    out[i] = sum + (bias ? bias[i % rows] : 0.0f) + (residual ? residual[i] : 0.0f);
}

// Pack adjacent values into the low and high halves in opposite orders.
// The middle 16 bits of the product hold the two signed products added
// together. Rounding removes the carry from the low-half cross product.
inline int dot_i8x16(char16 w, char16 x) {
    uint8 a = as_uint8(convert_int8(w.even)) + (as_uint8(convert_int8(w.odd)) << 16);
    uint8 b = as_uint8(convert_int8(x.odd)) + (as_uint8(convert_int8(x.even)) << 16);
    int8 dot = as_int8(a * b + (uint8)32768) >> 16;
    return sum_i4(dot.lo + dot.hi);
}

inline int dot_u4_i8x16(ushort8 w, char16 x) {
    uint8 a = convert_uint8(w);
    a = (a & 15) | ((a & 3840) << 8);
    int8 pairs = convert_int8(as_short8(x));
    uint8 even = as_uint8(as_int8(as_uint8(pairs) << 24) >> 8);
    uint8 b = even + as_uint8(pairs >> 8);
    int8 dot = as_int8(a * b + (uint8)32768) >> 16;
    return sum_i4(dot.lo + dot.hi);
}

// The two quantization paths stay in separate functions so the chunk loop
// can keep several payloads in flight without inflating register pressure.
inline float gemv_k_row_q4(__global const uchar* w, __local const Q8_1* x,
                           uint blocks, uint lane) {
    float accum = 0.0f;
    _Pragma("unroll 4")
    for (uint chunk = lane; chunk < blocks; chunk += MAT_LANES) {
        uint sub = chunk % 8;
        __global const uchar* wb = w + chunk / 8 * 144;
        uint j = sub & ~1u;
        ushort8 q = as_ushort8(vload4(0, (__global const uint*)(wb + 16 + 16 * sub)));
        uint sc0, mn0, sc1, mn1;
        q4k_scale_min(wb + 4, j, &sc0, &mn0);
        q4k_scale_min(wb + 4, j + 1, &sc1, &mn1);
        float2 d = vload_half2(0, (__global const half*)wb);
        __local const Q8_1* x0 = x + (chunk & ~1u);
        __local const Q8_1* x1 = x0 + 1;
        if ((sub & 1) == 0) accum -= d.s1 * (mn0 * x0->sum + mn1 * x1->sum);
        accum = fma(d.s0 * (float)sc0 * x0->d,
                    (float)dot_u4_i8x16(q, vload16(sub % 2, x0->qs)), accum);
        accum = fma(d.s0 * (float)sc1 * x1->d,
                    (float)dot_u4_i8x16(q >> 4, vload16(sub % 2, x1->qs)), accum);
    }
    return accum;
}

inline float gemv_k_row_q6(__global const uchar* w, __local const Q8_1* x,
                           uint blocks, uint lane) {
    float accum = 0.0f;
    _Pragma("unroll 4")
    for (uint chunk = lane; chunk < blocks; chunk += MAT_LANES) {
        uint sub = chunk % 8;
        __global const uchar* wb = w + chunk / 8 * 210;
        uint h = sub / 4;
        uint part = (sub / 2) % 2;
        uint offset = 16 * (sub % 2);
        uchar16 lo = as_uchar16(vload8(0, (__global const ushort*)(wb + 64 * h + 32 * part + offset)));
        uchar16 hi = as_uchar16(vload8(0, (__global const ushort*)(wb + 128 + 32 * h + offset))) >> (2 * part);
        char16 a = as_char16((lo & (uchar16)15) | ((hi & (uchar16)3) << 4)) - (char16)32;
        char16 b = as_char16((lo >> 4) | ((hi & (uchar16)48))) - (char16)32;
        float d = vload_half(104, (__global const half*)wb);
        __global const char* scales = (__global const char*)wb + 192 + 8 * h + 2 * part + sub % 2;
        __local const Q8_1* x0 = x + (chunk / 4) * 4 + part;
        __local const Q8_1* x1 = x0 + 2;
        accum = fma(d * (float)scales[0] * x0->d, (float)dot_i8x16(a, vload16(sub % 2, x0->qs)), accum);
        accum = fma(d * (float)scales[4] * x1->d, (float)dot_i8x16(b, vload16(sub % 2, x1->qs)), accum);
    }
    return accum;
}

inline float gemv_k_row(__global const uchar* w, __local const Q8_1* x,
                        uint blocks, uint lane, uint q6) {
    return q6 ? gemv_k_row_q6(w, x, blocks, lane)
              : gemv_k_row_q4(w, x, blocks, lane);
}

#define GEMV_ROWS (MAT_WG / MAT_LANES)

inline void gemv_k_group(__global float* out, __global const uchar* w,
                         __global const Q8_1* x, __global const float* bias,
                         __global const float* residual, uint rows, uint cols,
                         uint group, uint q6, __local Q8_1* sx, __local float* sums) {
    uint lid = get_local_id(0);
    uint lane = lid % MAT_LANES;
    uint row = group * GEMV_ROWS + lid / MAT_LANES;
    uint blocks = cols / 32;
    // Use scalar words so adjacent lanes cooperate on loading the same blocks.
    __local uint* dst = (__local uint*)sx;
    __global const uint* src = (__global const uint*)x;
    for (uint i = lid; i < 10 * blocks / 4; i += MAT_WG) vstore4(vload4(i, src), i, dst);
    barrier(CLK_LOCAL_MEM_FENCE);
    uint row_bytes = (q6 ? 210 : 144) * (blocks / 8);
    sums[lid] = row < rows ? gemv_k_row(w + (ulong)row * row_bytes, sx, blocks, lane, q6) : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && row < rows) {
        float total = 0.0f;
        for (uint i = 0; i < MAT_LANES; ++i) total += sums[lid + i];
        out[row] = total + (bias ? bias[row] : 0.0f) + (residual ? residual[row] : 0.0f);
    }
}

#define GEMV_K(NAME, Q6)                                                         \
__kernel void NAME(__global float* out, __global const uchar* w,                  \
                   __global const Q8_1* x, __global const float* bias,            \
                   __global const float* residual, uint rows, uint cols,        \
                   __local Q8_1* sx) {                                           \
    __local float sums[MAT_WG];                                                   \
    gemv_k_group(out, w, x, bias, residual, rows, cols, get_group_id(0), Q6, sx, sums); \
}

GEMV_K(gemv_q4k_resident, 0)
GEMV_K(gemv_q6k_resident, 1)

GEMV_HINT __kernel void gemv_qkv_k(__global const Q8_1* x, uint cols,
                        __global float* q, __global const uchar* wq, __global const float* bq,
                        __global float* k, __global const uchar* wk, __global const float* bk,
                        __global float* v, __global const uchar* wv, __global const float* bv,
                        uint q_rows, uint kv_rows, uint q6_mask, __local Q8_1* sx) {
    __local float sums[MAT_WG];
    uint q_groups = (q_rows + GEMV_ROWS - 1) / GEMV_ROWS;
    uint kv_groups = (kv_rows + GEMV_ROWS - 1) / GEMV_ROWS;
    uint group = get_group_id(0);
    if (group < q_groups) {
        gemv_k_group(q, wq, x, bq, 0, q_rows, cols, group, q6_mask & 1, sx, sums);
    } else if (group < q_groups + kv_groups) {
        gemv_k_group(k, wk, x, bk, 0, kv_rows, cols, group - q_groups, q6_mask & 2, sx, sums);
    } else {
        gemv_k_group(v, wv, x, bv, 0, kv_rows, cols, group - q_groups - kv_groups, q6_mask & 4, sx, sums);
    }
}

__kernel void project_float(__global float* out, __global const uchar* w,
                            __global const float* x, __global const float* bias,
                            __global const float* residual, uint rows, uint cols,
                            uint kind, uint x_stride) {
    __local float smem[WG_SIZE];
    uint output = get_group_id(0);
    uint token = output / rows;
    uint row = output % rows;
    uint lid = get_local_id(0);
    x += (ulong)token * x_stride;
    float total = 0.0f;
    for (uint i = lid; i < cols; i += WG_SIZE) {
        float value;
        if (kind == 0) {
            value = ((__global const float*)w)[(ulong)row * cols + i];
        } else if (kind == 1) {
            value = vload_half((ulong)row * cols + i, (__global const half*)w);
        } else {
            __global const uchar* block = w + ((ulong)row * (cols / 32) + i / 32) * 18;
            uint j = i & 31;
            uint q = (block[2 + (j & 15)] >> (4 * (j >> 4))) & 15;
            value = vload_half(0, (__global const half*)block) * ((float)q - 8.0f);
        }
        total = fma(value, x[i], total);
    }
    total = wg_reduce(total, smem, lid);
    if (lid == 0) out[output] = total + (bias ? bias[row] : 0) + (residual ? residual[output] : 0);
}


// Exact scalar decoders for the additional GGUF quantization formats.  The
// nonresident GEMVs consume FP32 activations; resident projection kernels
// consume the same Q8_1 activation blocks as the other quantized projections.
inline ushort extra_u16le(__global const uchar* p) {
    return (ushort)((uint)p[0] | ((uint)p[1] << 8));
}

inline uint extra_u32le(__global const uchar* p) {
    return (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
}

inline float extra_f16le(__global const uchar* p) {
    return f16_bits_to_f32(extra_u16le(p));
}

inline int extra_sign8(uint v) {
    return (int)(v ^ 0x80u) - 128;
}

inline int extra_lut(ulong lo, ulong hi, uint idx) {
    ulong word = (idx & 8u) ? hi : lo;
    return extra_sign8((uint)((word >> ((idx & 7u) * 8u)) & 0xffu));
}

inline int extra_iq4nl(uint idx) {
    return extra_lut(0xf6eaddcfbfad9881UL, 0x7159453526190d01UL, idx);
}

inline int extra_mxfp4(uint idx) {
    return extra_lut(0x0c08060403020100UL, 0xf4f8fafcfdfeff00UL, idx);
}

inline float dequant_extra_q4_1(__global const uchar* b, uint i) {
    float d = extra_f16le(b);
    float m = extra_f16le(b + 2);
    uint packed = b[4u + (i & 15u)];
    uint q = (packed >> ((i >> 4) * 4u)) & 15u;
    return d * (float)q + m;
}

inline float dequant_extra_q5_0(__global const uchar* b, uint i) {
    float d = extra_f16le(b);
    uint high = extra_u32le(b + 2);
    uint packed = b[6u + (i & 15u)];
    uint q = ((packed >> ((i >> 4) * 4u)) & 15u) + (((high >> i) & 1u) << 4);
    return d * (float)((int)q - 16);
}

inline float dequant_extra_q5_1(__global const uchar* b, uint i) {
    float d = extra_f16le(b);
    float m = extra_f16le(b + 2);
    uint high = extra_u32le(b + 4);
    uint packed = b[8u + (i & 15u)];
    uint q = ((packed >> ((i >> 4) * 4u)) & 15u) + (((high >> i) & 1u) << 4);
    return d * (float)q + m;
}

inline float dequant_extra_iq4_nl(__global const uchar* b, uint i) {
    float d = extra_f16le(b);
    uint packed = b[2u + (i & 15u)];
    uint q = (packed >> ((i >> 4) * 4u)) & 15u;
    return d * (float)extra_iq4nl(q);
}

inline float dequant_extra_mxfp4(__global const uchar* b, uint i) {
    uint e = b[0];
    uint bits = e < 2u ? (e + 1u) << 21 : (e - 1u) << 23;
    float scale = as_float(bits);
    uint packed = b[1u + (i & 15u)];
    uint q = (packed >> ((i >> 4) * 4u)) & 15u;
    return scale * (float)extra_mxfp4(q);
}

inline float dequant_extra_q2_k(__global const uchar* b, uint idx) {
    uint group = idx >> 4;
    uint pos = idx & 15u;
    uint lane = ((group & 1u) << 4) + pos;
    uint packed = b[16u + (group >> 3) * 32u + lane];
    uint code = (packed >> (group & 6u)) & 3u;
    int scale = b[group] & 15u;
    int minv = b[group] >> 4;
    float d = extra_f16le(b + 80);
    float dmin = extra_f16le(b + 82);
    return d * (float)scale * (float)code - dmin * (float)minv;
}

inline int extra_q3k_scale(__global const uchar* b, uint group) {
    uint low = (b[96u + (group & 7u)] >> (4u * (group >> 3))) & 15u;
    uint high = (b[104u + (group & 3u)] >> (2u * (group >> 2))) & 3u;
    return (int)(low | (high << 4)) - 32;
}

inline float dequant_extra_q3_k(__global const uchar* b, uint idx) {
    uint group = idx >> 4;
    uint pos = idx & 15u;
    uint lane = ((group & 1u) << 4) + pos;
    uint packed = b[32u + (group >> 3) * 32u + lane];
    int code = (int)((packed >> (group & 6u)) & 3u);
    if ((b[lane] & (1u << (group >> 1))) == 0) code -= 4;
    float d = extra_f16le(b + 108);
    return d * (float)extra_q3k_scale(b, group) * (float)code;
}

inline float dequant_extra_iq4_xs(__global const uchar* b, uint idx) {
    uint group = idx >> 5;
    uint pos = idx & 31u;
    uint low = (b[4u + (group >> 1)] >> (4u * (group & 1u))) & 15u;
    uint high = ((uint)extra_u16le(b + 2) >> (2u * group)) & 3u;
    int scale = (int)(low | (high << 4)) - 32;
    uint packed = b[8u + group * 16u + (pos & 15u)];
    uint q = (packed >> ((pos >> 4) * 4u)) & 15u;
    float d = extra_f16le(b);
    return d * (float)scale * (float)extra_iq4nl(q);
}

inline float dequant_extra_tq1_0(__global const uchar* b, uint idx) {
    uint power_index;
    uint byte_index;
    if (idx < 160u) {
        power_index = idx >> 5;
        byte_index = idx & 31u;
    } else if (idx < 240u) {
        uint rem = idx - 160u;
        power_index = rem >> 4;
        byte_index = 32u + (rem & 15u);
    } else {
        uint rem = idx - 240u;
        power_index = rem >> 2;
        byte_index = 48u + (rem & 3u);
    }
    uint power = 1u;
    power = power_index == 1u ? 3u : power;
    power = power_index == 2u ? 9u : power;
    power = power_index == 3u ? 27u : power;
    power = power_index == 4u ? 81u : power;
    uchar wrapped = (uchar)(b[byte_index] * power);
    int trit = (int)(((uint)wrapped * 3u) >> 8) - 1;
    return extra_f16le(b + 52) * (float)trit;
}

inline float dequant_extra_tq2_0(__global const uchar* b, uint idx) {
    uint chunk = idx >> 7;
    uint rem = idx & 127u;
    uint shift = 2u * (rem >> 5);
    uint packed = b[chunk * 32u + (rem & 31u)];
    int code = (int)((packed >> shift) & 3u) - 1;
    return extra_f16le(b + 64) * (float)code;
}

#define EXTRA_GEMV(NAME, DEQUANT, BLOCK_SIZE, BLOCK_BYTES)                    \
GEMV_HINT __kernel void NAME(__global float* out, __global const uchar* w,    \
                             __global const float* x, uint rows, uint cols) { \
    __local float sums[WG_SIZE];                                              \
    uint row = get_group_id(0);                                               \
    uint lid = get_local_id(0);                                               \
    if (row >= rows) return;                                                  \
    uint blocks = cols / (BLOCK_SIZE);                                        \
    __global const uchar* rw = w + (ulong)row * blocks * (BLOCK_BYTES);       \
    float sum = 0.0f;                                                         \
    for (uint i = lid; i < cols; i += WG_SIZE) {                              \
        uint block = i / (BLOCK_SIZE);                                        \
        uint lane = i - block * (BLOCK_SIZE);                                 \
        float weight = DEQUANT(rw + (ulong)block * (BLOCK_BYTES), lane);      \
        sum = fma(weight, x[i], sum);                                         \
    }                                                                         \
    float total = wg_reduce(sum, sums, lid);                                  \
    if (lid == 0) out[row] = total;                                           \
}

EXTRA_GEMV(gemv_q4_1, dequant_extra_q4_1, 32, 20)
EXTRA_GEMV(gemv_q5_0, dequant_extra_q5_0, 32, 22)
EXTRA_GEMV(gemv_q5_1, dequant_extra_q5_1, 32, 24)
EXTRA_GEMV(gemv_iq4_nl, dequant_extra_iq4_nl, 32, 18)
EXTRA_GEMV(gemv_mxfp4, dequant_extra_mxfp4, 32, 17)
EXTRA_GEMV(gemv_q2_k, dequant_extra_q2_k, 256, 84)
EXTRA_GEMV(gemv_q3_k, dequant_extra_q3_k, 256, 110)
EXTRA_GEMV(gemv_iq4_xs, dequant_extra_iq4_xs, 256, 136)
EXTRA_GEMV(gemv_tq1_0, dequant_extra_tq1_0, 256, 54)
EXTRA_GEMV(gemv_tq2_0, dequant_extra_tq2_0, 256, 66)

#define EXTRA_PROJECT(NAME, DEQUANT, BLOCK_SIZE, BLOCK_BYTES)                 \
GEMV_HINT __kernel void NAME(__global float* out, __global const uchar* w,    \
                             __global const Q8_1* x,                          \
                             __global const float* bias,                      \
                             __global const float* residual,                  \
                             uint rows, uint cols, uint batch) {              \
    __local float sums[WG_SIZE];                                              \
    uint output = get_group_id(0);                                            \
    uint lid = get_local_id(0);                                               \
    if (output >= rows * batch) return;                                       \
    uint token = output / rows;                                               \
    uint row = output - token * rows;                                         \
    uint blocks = cols / (BLOCK_SIZE);                                        \
    uint qblocks = cols / 32;                                                 \
    __global const uchar* rw = w + (ulong)row * blocks * (BLOCK_BYTES);       \
    __global const Q8_1* xq = x + (ulong)token * qblocks;                     \
    float sum = 0.0f;                                                         \
    for (uint i = lid; i < cols; i += WG_SIZE) {                              \
        uint block = i / (BLOCK_SIZE);                                        \
        uint lane = i - block * (BLOCK_SIZE);                                 \
        float weight = DEQUANT(rw + (ulong)block * (BLOCK_BYTES), lane);      \
        __global const Q8_1* xb = xq + i / 32;                                \
        float activation = xb->d * (float)xb->qs[i & 31u];                    \
        sum = fma(weight, activation, sum);                                   \
    }                                                                         \
    float total = wg_reduce(sum, sums, lid);                                  \
    if (lid == 0) out[output] = total + (bias ? bias[row] : 0.0f)             \
                                + (residual ? residual[output] : 0.0f);       \
}

EXTRA_PROJECT(project_q4_1, dequant_extra_q4_1, 32, 20)
EXTRA_PROJECT(project_q5_0, dequant_extra_q5_0, 32, 22)
EXTRA_PROJECT(project_q5_1, dequant_extra_q5_1, 32, 24)
EXTRA_PROJECT(project_iq4_nl, dequant_extra_iq4_nl, 32, 18)
EXTRA_PROJECT(project_mxfp4, dequant_extra_mxfp4, 32, 17)
EXTRA_PROJECT(project_q2_k, dequant_extra_q2_k, 256, 84)
EXTRA_PROJECT(project_q3_k, dequant_extra_q3_k, 256, 110)
EXTRA_PROJECT(project_iq4_xs, dequant_extra_iq4_xs, 256, 136)
EXTRA_PROJECT(project_tq1_0, dequant_extra_tq1_0, 256, 54)
EXTRA_PROJECT(project_tq2_0, dequant_extra_tq2_0, 256, 66)

#define EXTRA_EMBED(NAME, DEQUANT, BLOCK_SIZE, BLOCK_BYTES)                    __kernel void NAME(__global float* out, __global const uchar* w,                                  uint16 tokens, uint16 tail, uint cols, uint batch,                             uint first) {                                                   uint gid = get_global_id(0);                                                   uint t = gid / cols;                                                           if (t >= batch) return;                                                        uint token = t < 16 ? tokens[t] : tail[t - 16];                                out += (ulong)first * cols;                                                    uint c = gid - t * cols;                                                       uint blocks = cols / (BLOCK_SIZE);                                             __global const uchar* rw = w + (ulong)token * blocks * (BLOCK_BYTES);          uint block = c / (BLOCK_SIZE);                                                 uint lane = c - block * (BLOCK_SIZE);                                          out[gid] = DEQUANT(rw + (ulong)block * (BLOCK_BYTES), lane);               }

EXTRA_EMBED(embed_q4_1, dequant_extra_q4_1, 32, 20)
EXTRA_EMBED(embed_q5_0, dequant_extra_q5_0, 32, 22)
EXTRA_EMBED(embed_q5_1, dequant_extra_q5_1, 32, 24)
EXTRA_EMBED(embed_iq4_nl, dequant_extra_iq4_nl, 32, 18)
EXTRA_EMBED(embed_mxfp4, dequant_extra_mxfp4, 32, 17)
EXTRA_EMBED(embed_q2_k, dequant_extra_q2_k, 256, 84)
EXTRA_EMBED(embed_q3_k, dequant_extra_q3_k, 256, 110)
EXTRA_EMBED(embed_iq4_xs, dequant_extra_iq4_xs, 256, 136)
EXTRA_EMBED(embed_tq1_0, dequant_extra_tq1_0, 256, 54)
EXTRA_EMBED(embed_tq2_0, dequant_extra_tq2_0, 256, 66)

__kernel void rope_kv_write_batch(__global float* q, __global const float* k,
                                  __global const float* v, __global half* kc, __global half* vc,
                                  __global const float* cs, __global const float* sn,
                                  uint layer, uint pos, uint nh, uint nhkv, uint hd,
                                  uint rope_half, uint neox, uint max_seq, uint batch) {
    uint gid = get_global_id(0);
    uint units = hd - rope_half;
    uint group = gid / units;
    uint token = group / (nh + nhkv);
    if (token >= batch) return;
    uint head = group % (nh + nhkv);
    uint p = gid % units;
    uint i0, i1;
    if (p < rope_half) {
        i0 = neox ? p : 2 * p;
        i1 = neox ? p + rope_half : i0 + 1;
    } else {
        i0 = p + rope_half;
        i1 = i0;
    }
    uint key = head >= nh;
    uint local_head = key ? head - nh : head;
    ulong src = ((ulong)token * (key ? nhkv : nh) + local_head) * hd;
    __global const float* in = (key ? k : q) + src;
    float a = in[i0], b = 0.0f;
    if (p < rope_half) {
        float c = cs[(ulong)(pos + token) * rope_half + p];
        float s = sn[(ulong)(pos + token) * rope_half + p];
        b = fma(a, s, in[i1] * c);
        a = fma(a, c, -in[i1] * s);
    }
    if (key) {
        ulong dst = (((ulong)layer * nhkv + local_head) * max_seq + pos + token) * hd;
        vstore_half_rte(a, dst + i0, kc);
        vstore_half_rte(v[src + i0], dst + i0, vc);
        if (p < rope_half) {
            vstore_half_rte(b, dst + i1, kc);
            vstore_half_rte(v[src + i1], dst + i1, vc);
        }
    } else if (p < rope_half) {
        q[src + i0] = a;
        q[src + i1] = b;
    }
}

#define SCORE_LANES (WG_SIZE < 4 ? WG_SIZE : 4)
#define SCORE_TILE (WG_SIZE * 2)

// Score lanes work on adjacent key features. The value pass then uses groups
// of lanes over adjacent features and disjoint ranges of context positions.
__kernel void flash_prefill_f16(__global float* out, __global Q8_1* quant,
                               __global const float* q,
                               __global const half* kc, __global const half* vc,
                               uint layer, uint pos, uint window, uint nh, uint nhkv,
                               uint ms, uint hd, float scale_log2e,
                               uint parts, __global float* partial) {
    __local float qp[128];
    __local float scores[SCORE_TILE];
    __local float scratch[WG_SIZE];
    __local float4 values[WG_SIZE];
    uint group = get_group_id(0) / parts;
    uint head = group % nh;
    uint seq = pos + group / nh + 1;
    uint start = window && seq > window ? seq - window : 0;
    if (parts > 1) {
        start += (get_group_id(0) % parts) * CONTEXT_PART;
        seq = min(seq, start + CONTEXT_PART);
    }
    uint lid = get_local_id(0);
    uint score_lane = lid % SCORE_LANES;
    uint score_group = lid / SCORE_LANES;
    uint score_groups = WG_SIZE / SCORE_LANES;
    uint dimensions = (hd + 3) / 4;
    uint value_lanes = min((uint)WG_SIZE, dimensions);
    uint value_groups = WG_SIZE / value_lanes;
    uint value_lane = lid % value_lanes;
    uint value_group = lid / value_lanes;
    ulong kvbase = ((ulong)layer * nhkv + head / (nh / nhkv)) * ms;
    for (uint d = lid; d < hd; d += WG_SIZE) qp[d] = q[(ulong)group * hd + d] * scale_log2e;
    barrier(CLK_LOCAL_MEM_FENCE);
    float m = REDUCE_MIN, denom = 0.0f;
    float4 acc[(32 + WG_SIZE - 1) / WG_SIZE] = {0};
    for (uint base = start; base < seq; base += SCORE_TILE) {
        uint count = min((uint)SCORE_TILE, seq - base);
        for (uint chunk = 0; chunk < count; chunk += score_groups) {
            uint i = chunk + score_group;
            float4 part = (float4)0;
            if (i < count) {
                ulong off = (kvbase + base + i) * hd;
                uint d;
                for (d = 4 * score_lane; d + 4 <= hd; d += 4 * SCORE_LANES) {
                    part = fma(vload4(0, qp + d), vload_half4(0, kc + off + d), part);
                }
                for (; d < hd; ++d) part.s0 = fma(qp[d], vload_half(off + d, kc), part.s0);
            }
            scratch[lid] = part.s0 + part.s1 + part.s2 + part.s3;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (score_lane == 0 && i < count) {
                float score = scratch[lid];
                for (uint j = 1; j < SCORE_LANES; ++j) score += scratch[lid + j];
                scores[i] = score;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        float max_score = m;
        for (uint i = lid; i < count; i += WG_SIZE) max_score = fmax(max_score, scores[i]);
        scratch[lid] = max_score;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint off = WG_SIZE / 2; off > 0; off >>= 1) {
            if (lid < off) scratch[lid] = fmax(scratch[lid], scratch[lid + off]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float next_m = scratch[0];
        barrier(CLK_LOCAL_MEM_FENCE);
        float alpha = denom == 0.0f ? 0.0f : native_exp2(m - next_m);
        float sum = 0;
        for (uint i = lid; i < count; i += WG_SIZE) {
            float weight = native_exp2(scores[i] - next_m);
            scores[i] = weight;
            sum += weight;
        }
        denom = fma(denom, alpha, wg_reduce(sum, scratch, lid));
        m = next_m;

        // Each lane adds one float4 of V. Small work-groups iterate over
        // feature chunks. Larger groups add context ranges independently.
        uint chunks = (dimensions + value_lanes - 1) / value_lanes;
        for (uint chunk = 0; chunk < chunks; ++chunk) {
            uint d = 4 * (value_lane + chunk * value_lanes);
            float4 part = (float4)0;
            if (value_group < value_groups && d < hd) {
                for (uint i = value_group; i < count; i += value_groups) {
                    ulong off = (kvbase + base + i) * hd + d;
                    float4 v;
                    if (d + 4 <= hd) {
                        v = vload_half4(0, vc + off);
                    } else {
                        v = (float4)0;
                        for (uint j = 0; d + j < hd; ++j) v[j] = vload_half(off + j, vc);
                    }
                    part = fma((float4)scores[i], v, part);
                }
            }
            values[lid] = part;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (value_group == 0) {
                for (uint i = 1; i < value_groups; ++i) part += values[i * value_lanes + value_lane];
                acc[chunk] = fma(acc[chunk], (float4)alpha, part);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    if (parts > 1) {
        partial += get_group_id(0) * (hd + 2);
        if (lid == 0) {
            partial[hd] = m;
            partial[hd + 1] = denom;
        }
    }
    if (value_group == 0) {
        __global float* dst = parts > 1 ? partial : out + (ulong)group * hd;
        uint chunk = 0;
        for (uint d = 4 * value_lane; d < hd; d += 4 * value_lanes, ++chunk) {
            float4 result = parts > 1 ? acc[chunk] : acc[chunk] / denom;
            if (d + 4 <= hd) vstore4(result, 0, dst + d);
            else for (uint j = 0; d + j < hd; ++j) dst[d + j] = result[j];
            if (parts == 1 && quant) vstore4(result, 0, qp + d);
        }
    }
    if (parts == 1 && quant) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint block = lid; block < hd / 32; block += WG_SIZE) {
            store_q8_1(quant + (ulong)group * (hd / 32) + block,
                       vload16(2 * block, qp), vload16(2 * block + 1, qp));
        }
    }
}

#if ENABLE_FLASH_DECODE
// Decode only needs one score tile per context partition. Score lanes share
// the K loads, then value lanes read contiguous groups of four FP16 features.
__kernel void flash_decode_f16(__global float* out, __global Q8_1* quant,
                               __global const float* q, __global const half* kc,
                               __global const half* vc, uint layer, uint pos,
                               uint window, uint nh, uint nhkv, uint ms, uint hd,
                               float scale, uint parts, uint value_parts, __global float* partial) {
    __local float qp[128];
    __local float scores[DECODE_CONTEXT * 4];
    __local float weights[DECODE_CONTEXT];
    __local float lane_max[WG_SIZE], maxima[8], totals[8];
    __local float4 values[WG_SIZE];
    __local float result[128];
    uint group = get_group_id(0) / value_parts;
    uint head = group / parts;
    uint value_part = get_group_id(0) % value_parts;
    uint seq = pos + 1;
    uint start = window && seq > window ? seq - window : 0;
    start += (group % parts) * DECODE_CONTEXT;
    uint count = min((uint)DECODE_CONTEXT, seq - start);
    uint lid = get_local_id(0);
    uint score_lane = lid % 4;
    ulong base = (((ulong)layer * nhkv + head / (nh / nhkv)) * ms + start) * hd;
    for (uint d = lid; d < hd; d += WG_SIZE) qp[d] = q[(ulong)head * hd + d] * scale;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint i = lid / 4; i < count; i += WG_SIZE / 4) {
        ulong off = base + (ulong)i * hd;
        float4 dot = 0;
        for (uint d = score_lane * 4; d < hd; d += 16) {
            dot = fma(vload_half4(0, kc + off + d), vload4(0, qp + d), dot);
        }
        scores[4 * i + score_lane] = dot.s0 + dot.s1 + dot.s2 + dot.s3;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float lane_m = REDUCE_MIN;
    for (uint i = lid; i < count; i += WG_SIZE) {
        float4 v = vload4(i, scores);
        float score = (v.s0 + v.s1) + (v.s2 + v.s3);
        weights[i] = score;
        lane_m = fmax(lane_m, score);
    }
    lane_max[lid] = lane_m;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 8) {
        float m = REDUCE_MIN;
        for (uint i = lid; i < WG_SIZE; i += 8) m = fmax(m, lane_max[i]);
        maxima[lid] = m;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float m = REDUCE_MIN;
    for (uint i = 0; i < 8; ++i) m = fmax(m, maxima[i]);
    for (uint i = lid; i < count; i += WG_SIZE) weights[i] = native_exp2(weights[i] - m);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 8) {
        float sum = 0.0f;
        for (uint i = lid; i < count; i += 8) sum += weights[i];
        totals[lid] = sum;
    }

    uint width = hd / value_parts;
    uint dimensions = width / 4;
    uint value_group = lid / dimensions;
    uint value_groups = WG_SIZE / dimensions;
    uint d = 4 * (lid % dimensions);
    uint first_d = value_part * width;
    float4 acc = 0;
    if (value_group < value_groups) {
        for (uint i = value_group; i < count; i += value_groups) {
            float4 v = vload_half4(0, vc + base + (ulong)i * hd + first_d + d);
            acc = fma((float4)weights[i], v, acc);
        }
    }
    values[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (value_group == 0) {
        for (uint i = 1; i < value_groups; ++i) acc += values[i * dimensions + lid];
        float denom = 0.0f;
        for (uint i = 0; i < 8; ++i) denom += totals[i];
        if (parts > 1) {
            __global float* dst = partial + group * (hd + 2);
            vstore4(acc, 0, dst + d);
            if (lid == 0) {
                dst[hd] = m;
                dst[hd + 1] = denom;
            }
        } else {
            acc /= denom;
            vstore4(acc, 0, out + head * hd + first_d + d);
            if (quant) vstore4(acc, 0, result + d);
        }
    }
    if (parts == 1 && quant) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < width / 32) {
            store_q8_1(quant + (head * hd + first_d) / 32 + lid,
                       vload16(2 * lid, result), vload16(2 * lid + 1, result));
        }
    }
}

#endif

__kernel void flash_merge_f16(__global float* out, __global Q8_1* quant,
                              __global const float* partial, uint parts, uint queries, uint hd) {
    uint gid = get_global_id(0);
    uint blocks_per_head = (hd + 31) / 32;
    uint query = gid / blocks_per_head;
    if (query >= queries) return;
    uint offset = (gid % blocks_per_head) * 32;
    partial += (ulong)query * parts * (hd + 2);
    float m = REDUCE_MIN;
    for (uint p = 0; p < parts; ++p) m = fmax(m, partial[p * (hd + 2) + hd]);
    float denom = 0.0f;
    uint count = min(32u, hd - offset);
    float16 acc_a = (float16)0, acc_b = (float16)0;
    for (uint p = 0; p < parts; ++p) {
        __global const float* src = partial + p * (hd + 2);
        float scale = src[hd + 1] > 0.0f ? native_exp2(src[hd] - m) : 0.0f;
        denom = fma(scale, src[hd + 1], denom);
        if (count == 32) {
            acc_a = fma((float16)scale, vload16(0, src + offset), acc_a);
            acc_b = fma((float16)scale, vload16(1, src + offset), acc_b);
        } else {
            for (uint i = 0; i < count; ++i) {
                if (i < 16) acc_a[i] = fma(scale, src[offset + i], acc_a[i]);
                else acc_b[i - 16] = fma(scale, src[offset + i], acc_b[i - 16]);
            }
        }
    }
    acc_a /= denom;
    acc_b /= denom;
    out += (ulong)query * hd + offset;
    if (count == 32) {
        vstore16(acc_a, 0, out);
        vstore16(acc_b, 1, out);
        if (quant) store_q8_1(quant + gid, acc_a, acc_b);
    } else {
        for (uint i = 0; i < count; ++i) out[i] = i < 16 ? acc_a[i] : acc_b[i - 16];
    }
}

inline uint argmax_choice(float a, uint ai, float b, uint bi) {
    return b > a || (b == a && bi < ai);
}

__kernel void argmax_partial_f32(__global uint* out_idx, __global float* out_vals,
                                 __global const float* x, uint n) {
    __local float vals[WG_SIZE];
    __local uint inds[WG_SIZE];
    uint lid = get_local_id(0);
    uint group = get_group_id(0);
    float best = REDUCE_MIN;
    uint idx = 0;
    for (uint i = get_global_id(0); i < n; i += get_global_size(0)) {
        float v = x[i];
        if (v > best) { best = v; idx = i; }
    }
    vals[lid] = best;
    inds[lid] = idx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint off = WG_SIZE / 2; off > 0; off >>= 1) {
        if (lid < off && argmax_choice(vals[lid], inds[lid], vals[lid + off], inds[lid + off])) {
            vals[lid] = vals[lid + off];
            inds[lid] = inds[lid + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        out_idx[group] = inds[0];
        out_vals[group] = vals[0];
    }
}

__kernel void argmax_finish_f32(__global uint* out, __global const uint* ids,
                                __global const float* vals, uint n) {
    __local float best_val[WG_SIZE];
    __local uint best_id[WG_SIZE];
    uint lid = get_local_id(0);
    float best = REDUCE_MIN;
    uint idx = 0;
    for (uint i = lid; i < n; i += WG_SIZE) {
        if (argmax_choice(best, idx, vals[i], ids[i])) {
            best = vals[i];
            idx = ids[i];
        }
    }
    best_val[lid] = best;
    best_id[lid] = idx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint off = WG_SIZE / 2; off > 0; off >>= 1) {
        if (lid < off && argmax_choice(best_val[lid], best_id[lid],
                                     best_val[lid + off], best_id[lid + off])) {
            best_val[lid] = best_val[lid + off];
            best_id[lid] = best_id[lid + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) out[0] = best_id[0];
}

// Each lane moves one interleaved head coordinate towards the evicted slot.
__kernel void kv_cache_evict_f16(
    __global ushort *k, __global ushort *v, uint lanes, uint head_dim,
    uint stride, uint victim, uint end)
{
    size_t lane = get_global_id(0);
    if (lane >= lanes) return;
    size_t offset = (lane / head_dim * stride + victim) * head_dim + lane % head_dim;
    for (uint pos = victim; pos < end; ++pos, offset += head_dim) {
        k[offset] = k[offset + head_dim];
        v[offset] = v[offset + head_dim];
    }
}
