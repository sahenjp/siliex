// HIP runtime-compiled kernels for Siliex.  HIPRTC predefines the device
// builtins and vector types; keeping this file self-contained avoids a ROCm
// SDK dependency on machines that only have the runtime installed.

#ifndef WAVE_SIZE
#define WAVE_SIZE 64
#endif
#ifndef SILIEX_USE_SDOT4
#define SILIEX_USE_SDOT4 0
#endif

using uchar = unsigned char;
using ushort = unsigned short;
using uint = unsigned int;
using ulong = unsigned long long;
using halfbits = unsigned short;

#define FINF 3.40282346638528859812e+38F

struct Q8_1 {
    float d;
    float sum;
    signed char qs[32];
};

__device__ inline float f16_to_f32(ushort h) {
    uint sign = ((uint)(h & 0x8000u)) << 16;
    uint exp = (h >> 10) & 31u;
    uint mant = h & 1023u;
    uint bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 113;
            while ((mant & 1024u) == 0) { mant <<= 1; --exp; }
            mant &= 1023u;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    union { uint u; float f; } cvt;
    cvt.u = bits;
    return cvt.f;
}

__device__ inline ushort f32_to_f16(float x) {
    union { float f; uint u; } v;
    v.f = x;
    uint sign = (v.u >> 16) & 0x8000u;
    int exp = (int)((v.u >> 23) & 255u) - 127 + 15;
    uint mant = v.u & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) return (ushort)sign;
        mant |= 0x00800000u;
        uint out = mant >> (uint)(14 - exp);
        return (ushort)(sign | ((out + 1) >> 1));
    }
    if (exp >= 31) return (ushort)(sign | 0x7c00u);
    return (ushort)(sign | ((uint)exp << 10) | ((mant + 0x1000u) >> 13));
}

__device__ inline int pack4s(int a0, int a1, int a2, int a3) {
    return (a0 & 255) | ((a1 & 255) << 8) | ((a2 & 255) << 16) | ((a3 & 255) << 24);
}

__device__ inline int amd_dot4(int a, int b, int acc) {
#if SILIEX_USE_SDOT4
    return __builtin_amdgcn_sdot4(a, b, acc, false);
#else
    int out = acc;
    for (int i = 0; i < 4; ++i) {
        int av = (a << (24 - 8 * i)) >> 24;
        int bv = (b << (24 - 8 * i)) >> 24;
        out += av * bv;
    }
    return out;
#endif
}

// Warp reduction first, then one padded LDS word per wave.  The +1 wave slot
// avoids the power-of-two stride aliasing that causes LDS bank conflicts.
template<int BLOCK>
__device__ inline float block_reduce(float v, float* red) {
    const uint lane = threadIdx.x % WAVE_SIZE;
    const uint wave = threadIdx.x / WAVE_SIZE;
    const uint waves = (BLOCK + WAVE_SIZE - 1) / WAVE_SIZE;
    for (uint off = WAVE_SIZE / 2; off; off >>= 1) v += __shfl_down(v, off);
    if (lane == 0) red[wave * 2] = v;
    __syncthreads();
    float out = 0.0f;
    if (wave == 0) {
        v = lane < waves ? red[lane * 2] : 0.0f;
        for (uint off = WAVE_SIZE / 2; off; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    out = red[0];
    __syncthreads();
    return out;
}

template<int BLOCK>
__device__ inline float block_max(float v, float* red) {
    const uint lane = threadIdx.x % WAVE_SIZE;
    const uint wave = threadIdx.x / WAVE_SIZE;
    const uint waves = (BLOCK + WAVE_SIZE - 1) / WAVE_SIZE;
    for (uint off = WAVE_SIZE / 2; off; off >>= 1) {
        float other = __shfl_down(v, off);
        v = other > v ? other : v;
    }
    if (lane == 0) red[wave * 2] = v;
    __syncthreads();
    if (wave == 0) {
        v = lane < waves ? red[lane * 2] : -FINF;
        for (uint off = WAVE_SIZE / 2; off; off >>= 1) {
            float other = __shfl_down(v, off);
            v = other > v ? other : v;
        }
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    float out = red[0];
    __syncthreads();
    return out;
}

__device__ inline void epilogue(float* out, const float* bias, float* residual, uint row, float v) {
    if (bias) v += bias[row];
    if (residual) v += residual[row];
    out[row] = v;
}

__device__ inline const Q8_1* q8_block(const uchar* xq, uint col) {
    return ((const Q8_1*)xq) + (col >> 5);
}

__device__ inline float q8_value(const uchar* xq, uint col) {
    const Q8_1* q = q8_block(xq, col);
    return (float)q->qs[col & 31u] * q->d;
}

__device__ inline float q8_sum32(const uchar* xq, uint col) {
    return q8_block(xq, col)->sum;
}

// One output row per workgroup.  Wave32 and Wave64 share this shape; the
// launcher picks a wave-aligned block width.
template<int BLOCK>
__device__ inline void gemv_f32_impl(float* out, const uchar* wbytes, const uchar* xbytes,
                                     uint rows, uint cols, const float* bias, float* residual) {
    __shared__ float red[(BLOCK / WAVE_SIZE + 1) * 2];
    uint row = blockIdx.x;
    if (row >= rows) return;
    const float* w = ((const float*)wbytes) + (ulong)row * cols;
    const float* x = (const float*)xbytes;
    float sum = 0.0f;
    for (uint c = threadIdx.x; c < cols; c += BLOCK) sum = fmaf(w[c], x[c], sum);
    sum = block_reduce<BLOCK>(sum, red);
    if (threadIdx.x == 0) epilogue(out, bias, residual, row, sum);
}

extern "C" __global__ void gemv_f32(float* out, const uchar* w, const uchar* x,
                                    uint rows, uint cols, const float* bias, float* residual) {
    gemv_f32_impl<256>(out, w, x, rows, cols, bias, residual);
}

extern "C" __global__ void gemv_f16(float* out, const uchar* wbytes, const uchar* xbytes,
                                    uint rows, uint cols, const float* bias, float* residual) {
    constexpr int BLOCK = 256;
    __shared__ float red[(BLOCK / WAVE_SIZE + 1) * 2];
    uint row = blockIdx.x;
    if (row >= rows) return;
    const ushort* w = ((const ushort*)wbytes) + (ulong)row * cols;
    const float* x = (const float*)xbytes;
    float sum = 0.0f;
    for (uint c = threadIdx.x; c < cols; c += BLOCK) sum = fmaf(f16_to_f32(w[c]), x[c], sum);
    sum = block_reduce<BLOCK>(sum, red);
    if (threadIdx.x == 0) epilogue(out, bias, residual, row, sum);
}

extern "C" __global__ void gemv_q8_0(float* out, const uchar* wbytes, const uchar* xq,
                                     uint rows, uint cols, const float* bias, float* residual) {
    constexpr int BLOCK = 256;
    __shared__ float red[(BLOCK / WAVE_SIZE + 1) * 2];
    uint row = blockIdx.x;
    if (row >= rows) return;
    uint nb = cols / 32;
    const uchar* w = wbytes + (ulong)row * nb * 34;
    float sum = 0.0f;
    for (uint part = threadIdx.x; part < nb * 8; part += BLOCK) {
        uint b = part >> 3;
        uint group = part & 7u;
        const uchar* blk = w + (ulong)b * 34;
        float d = f16_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
        const Q8_1* xb = (const Q8_1*)xq + b;
        const signed char* qw = (const signed char*)(blk + 2);
        int acc = 0;
        int aw = pack4s(qw[4*group], qw[4*group+1], qw[4*group+2], qw[4*group+3]);
        int ax = pack4s(xb->qs[4*group], xb->qs[4*group+1], xb->qs[4*group+2], xb->qs[4*group+3]);
        acc = amd_dot4(aw, ax, acc);
        sum = fmaf(d * xb->d, (float)acc, sum);
    }
    sum = block_reduce<BLOCK>(sum, red);
    if (threadIdx.x == 0) epilogue(out, bias, residual, row, sum);
}

extern "C" __global__ void gemv_q4_0(float* out, const uchar* wbytes, const uchar* xq,
                                     uint rows, uint cols, const float* bias, float* residual) {
    constexpr int BLOCK = 256;
    __shared__ float red[(BLOCK / WAVE_SIZE + 1) * 2];
    uint row = blockIdx.x;
    if (row >= rows) return;
    uint nb = cols / 32;
    const uchar* w = wbytes + (ulong)row * nb * 18;
    float sum = 0.0f;
    for (uint part = threadIdx.x; part < nb * 8; part += BLOCK) {
        uint b = part >> 3;
        uint group = part & 7u;
        const uchar* blk = w + (ulong)b * 18;
        float d = f16_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
        const Q8_1* xb = (const Q8_1*)xq + b;
        int acc = 0;
        int qw[4], qx[4];
        for (int i = 0; i < 4; ++i) {
            uint idx = 4 * group + (uint)i;
            uint byte = blk[2 + (idx & 15u)];
            int nib = idx < 16 ? (int)(byte & 15u) : (int)(byte >> 4);
            qw[i] = nib - 8;
            qx[i] = xb->qs[idx];
        }
        acc = amd_dot4(pack4s(qw[0], qw[1], qw[2], qw[3]), pack4s(qx[0], qx[1], qx[2], qx[3]), acc);
        sum = fmaf(d * xb->d, (float)acc, sum);
    }
    sum = block_reduce<BLOCK>(sum, red);
    if (threadIdx.x == 0) epilogue(out, bias, residual, row, sum);
}

__device__ inline void q4k_scale_min(const uchar* sc, uint j, uint& scale, uint& minv) {
    if (j < 4) {
        scale = sc[j] & 63u;
        minv = sc[j + 4] & 63u;
    } else {
        scale = (sc[j + 4] & 15u) | ((sc[j - 4] >> 6) << 4);
        minv = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
}

extern "C" __global__ void gemv_q4_k(float* out, const uchar* wbytes, const uchar* xq,
                                     uint rows, uint cols, const float* bias, float* residual) {
    constexpr int BLOCK = 256;
    __shared__ float red[(BLOCK / WAVE_SIZE + 1) * 2];
    uint row = blockIdx.x;
    if (row >= rows) return;
    uint nb = cols >> 8;
    const uchar* rw = wbytes + (ulong)row * nb * 144;
    float sum = 0.0f;
    uint pieces = nb * 8;
    for (uint piece = threadIdx.x; piece < pieces; piece += BLOCK) {
        uint b = piece >> 3, sub = piece & 7u;
        const uchar* blk = rw + (ulong)b * 144;
        float d = f16_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
        float dm = f16_to_f32((ushort)blk[2] | ((ushort)blk[3] << 8));
        uint sc, mn;
        q4k_scale_min(blk + 4, sub, sc, mn);
        uint c = sub >> 1;
        uint high = sub & 1u;
        const uchar* qs = blk + 16 + 32 * c;
        uint base_col = (b << 8) + 64 * c + 32 * high;
        const Q8_1* xb = (const Q8_1*)xq + (base_col >> 5);
        int acc = 0;
        for (uint l4 = 0; l4 < 8; ++l4) {
            int qw[4], qx[4];
            for (int i = 0; i < 4; ++i) {
                uint l = 4 * l4 + (uint)i;
                uint byte = qs[l];
                qw[i] = (int)(high ? (byte >> 4) : (byte & 15u));
                qx[i] = xb->qs[l];
            }
            acc = amd_dot4(pack4s(qw[0], qw[1], qw[2], qw[3]), pack4s(qx[0], qx[1], qx[2], qx[3]), acc);
        }
        sum += d * xb->d * (float)((int)sc * acc) - dm * (float)mn * xb->sum;
    }
    sum = block_reduce<BLOCK>(sum, red);
    if (threadIdx.x == 0) epilogue(out, bias, residual, row, sum);
}

extern "C" __global__ void gemv_q5_k(float* out, const uchar* wbytes, const uchar* xq,
                                     uint rows, uint cols, const float* bias, float* residual) {
    constexpr int BLOCK = 256;
    __shared__ float red[(BLOCK / WAVE_SIZE + 1) * 2];
    uint row = blockIdx.x;
    if (row >= rows) return;
    uint nb = cols >> 8;
    const uchar* rw = wbytes + (ulong)row * nb * 176;
    float sum = 0.0f;
    uint pieces = nb * 8;
    for (uint piece = threadIdx.x; piece < pieces; piece += BLOCK) {
        uint b = piece >> 3, sub = piece & 7u;
        const uchar* blk = rw + (ulong)b * 176;
        float d = f16_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
        float dm = f16_to_f32((ushort)blk[2] | ((ushort)blk[3] << 8));
        uint sc, mn;
        q4k_scale_min(blk + 4, sub, sc, mn);
        uint c = sub >> 1;
        uint high = sub & 1u;
        const uchar* qh = blk + 16;
        const uchar* qs = blk + 48 + 32 * c;
        uint base_col = (b << 8) + 64 * c + 32 * high;
        const Q8_1* xb = (const Q8_1*)xq + (base_col >> 5);
        int acc = 0;
        uint bit = 1u << (2 * c + high);
        for (uint l4 = 0; l4 < 8; ++l4) {
            int qw[4], qx[4];
            for (int i = 0; i < 4; ++i) {
                uint l = 4 * l4 + (uint)i;
                uint byte = qs[l];
                qw[i] = (int)((high ? (byte >> 4) : (byte & 15u)) + ((qh[l] & bit) ? 16u : 0u));
                qx[i] = xb->qs[l];
            }
            acc = amd_dot4(pack4s(qw[0], qw[1], qw[2], qw[3]), pack4s(qx[0], qx[1], qx[2], qx[3]), acc);
        }
        sum += d * xb->d * (float)((int)sc * acc) - dm * (float)mn * xb->sum;
    }
    sum = block_reduce<BLOCK>(sum, red);
    if (threadIdx.x == 0) epilogue(out, bias, residual, row, sum);
}

extern "C" __global__ void gemv_q6_k(float* out, const uchar* wbytes, const uchar* xq,
                                     uint rows, uint cols, const float* bias, float* residual) {
    constexpr int BLOCK = 256;
    __shared__ float red[(BLOCK / WAVE_SIZE + 1) * 2];
    uint row = blockIdx.x;
    if (row >= rows) return;
    uint nb = cols >> 8;
    const uchar* rw = wbytes + (ulong)row * nb * 210;
    float sum = 0.0f;
    uint pieces = nb * 8;
    for (uint piece = threadIdx.x; piece < pieces; piece += BLOCK) {
        uint b = piece >> 3, half = piece & 7u;
        const uchar* blk = rw + (ulong)b * 210;
        float d = f16_to_f32((ushort)blk[208] | ((ushort)blk[209] << 8));
        uint h = half >> 2;
        uint part = half & 3u;
        uint base_col = (b << 8) + 128 * h + 32 * part;
        const Q8_1* xb = (const Q8_1*)xq + (base_col >> 5);
        const uchar* ql = blk + 64 * h;
        const uchar* qh = blk + 128 + 32 * h;
        const signed char* sc = (const signed char*)(blk + 192 + 8 * h);
        int acc = 0;
        for (uint l16 = 0; l16 < 2; ++l16) {
            int sacc = 0;
            for (uint l4 = 0; l4 < 4; ++l4) {
                int qw[4], qx[4];
                for (int i = 0; i < 4; ++i) {
                    uint l = 16 * l16 + 4 * l4 + (uint)i;
                    int q;
                    if (part == 0) q = (ql[l] & 15) | ((qh[l] & 3) << 4);
                    else if (part == 1) q = (ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4);
                    else if (part == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
                    else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
                    qw[i] = q - 32;
                    qx[i] = xb->qs[l];
                }
                sacc = amd_dot4(pack4s(qw[0], qw[1], qw[2], qw[3]), pack4s(qx[0], qx[1], qx[2], qx[3]), sacc);
            }
            acc += (int)sc[2 * part + l16] * sacc;
        }
        sum += d * xb->d * (float)acc;
    }
    sum = block_reduce<BLOCK>(sum, red);
    if (threadIdx.x == 0) epilogue(out, bias, residual, row, sum);
}

extern "C" __global__ void quantize_q8_1_f32(uchar* outbytes, const float* x, uint blocks, uint stride, uint batch) {
    uint gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= blocks * batch) return;
    uint token = gid / blocks;
    uint block = gid % blocks;
    Q8_1* out = (Q8_1*)outbytes + (ulong)token * blocks + block;
    const float* src = x + (ulong)token * stride + block * 32;
    float amax = 0.0f;
    for (uint i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(src[i]));
    float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    float d = amax / 127.0f;
    int s = 0;
    out->d = d;
    for (uint i = 0; i < 32; ++i) {
        int q = (int)rintf(src[i] * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        out->qs[i] = (signed char)q;
        s += q;
    }
    out->sum = d * (float)s;
}

// Shared-memory tiled prefill.  One workgroup covers up to 64 rows for one
// token; activation tiles are staged in padded LDS before the inner product.
template<int KIND, int TILE>
__device__ inline void gemm_quant_batch(float* out, const uchar* w, const uchar* xq,
                                        uint rows, uint cols, uint batch,
                                        const float* bias, float* residual) {
    __shared__ float xt[TILE + 1];
    uint row = blockIdx.x * blockDim.x + threadIdx.x;
    uint token = blockIdx.y;
    if (token >= batch) return;
    const bool has_row = row < rows;
    uint blocks = cols / 32;
    uint weight_bytes = KIND == 0 ? 34u : (KIND == 1 ? 144u : 210u);
    uint weights_per_block = KIND == 0 ? 32u : 256u;
    const uchar* rw = w + (ulong)(has_row ? row : 0) * (cols / weights_per_block) * weight_bytes;
    const Q8_1* xa = (const Q8_1*)xq + (ulong)token * blocks;
    float acc = 0.0f;
    for (uint k0 = 0; k0 < cols; k0 += TILE) {
        uint width = cols - k0 < (uint)TILE ? cols - k0 : (uint)TILE;
        for (uint i = threadIdx.x; i < width; i += blockDim.x) {
            const Q8_1* q = xa + ((k0 + i) >> 5);
            xt[i] = q->d * (float)q->qs[(k0 + i) & 31u];
        }
        __syncthreads();
        for (uint ii = 0; has_row && ii < width; ++ii) {
            uint col = k0 + ii;
            float xv = xt[ii];
            if (KIND == 0) {
                const uchar* blk = rw + (col >> 5) * 34;
                float d = f16_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
                acc = fmaf(d * (float)((const signed char*)(blk + 2))[col & 31u], xv, acc);
            } else if (KIND == 1) {
                const uchar* blk = rw + (col >> 8) * 144;
                uint within = col & 255u;
                uint j = within >> 5, l = within & 31u;
                float d = f16_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
                float dm = f16_to_f32((ushort)blk[2] | ((ushort)blk[3] << 8));
                uint sc, mn;
                q4k_scale_min(blk + 4, j, sc, mn);
                uchar byte = blk[16 + 32 * (j >> 1) + l];
                uint q = (j & 1) ? byte >> 4 : byte & 15;
                acc += (d * (float)sc * (float)q - dm * (float)mn) * xv;
            } else {
                const uchar* blk = rw + (col >> 8) * 210;
                uint within = col & 255u;
                uint h = within >> 7, rem = within & 127u;
                uint part = rem >> 5, l = rem & 31u;
                const uchar* ql = blk + 64 * h;
                const uchar* qh = blk + 128 + 32 * h;
                int q;
                if (part == 0) q = (ql[l] & 15) | ((qh[l] & 3) << 4);
                else if (part == 1) q = (ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4);
                else if (part == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
                else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
                float d = f16_to_f32((ushort)blk[208] | ((ushort)blk[209] << 8));
                float sc = (float)((const signed char*)(blk + 192 + 8 * h))[2 * part + (l >> 4)];
                acc += d * sc * (float)(q - 32) * xv;
            }
        }
        __syncthreads();
    }
    if (!has_row) return;
    if (bias) acc += bias[row];
    if (residual) acc += residual[(ulong)token * rows + row];
    out[(ulong)token * rows + row] = acc;
}

extern "C" __global__ void gemm_q8_0_batch(float* out, const uchar* w, const uchar* xq, uint rows, uint cols, uint batch, const float* bias, float* residual) {
    gemm_quant_batch<0, 256>(out, w, xq, rows, cols, batch, bias, residual);
}
extern "C" __global__ void gemm_q4_k_batch(float* out, const uchar* w, const uchar* xq, uint rows, uint cols, uint batch, const float* bias, float* residual) {
    gemm_quant_batch<1, 256>(out, w, xq, rows, cols, batch, bias, residual);
}
extern "C" __global__ void gemm_q6_k_batch(float* out, const uchar* w, const uchar* xq, uint rows, uint cols, uint batch, const float* bias, float* residual) {
    gemm_quant_batch<2, 256>(out, w, xq, rows, cols, batch, bias, residual);
}

__device__ inline void embed_row(float* out, const uchar* w, uint dtype, uint token, uint cols, float scale) {
    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float v = 0.0f;
    if (dtype == 0) {
        v = ((const float*)w)[(ulong)token * cols + c];
    } else if (dtype == 1) {
        v = f16_to_f32(((const ushort*)w)[(ulong)token * cols + c]);
    } else if (dtype == 8) {
        uint nb = cols / 32;
        const uchar* blk = w + (ulong)token * nb * 34 + (c >> 5) * 34;
        v = f16_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8)) * (float)((const signed char*)(blk + 2))[c & 31u];
    } else if (dtype == 2) {
        uint nb = cols / 32;
        const uchar* blk = w + (ulong)token * nb * 18 + (c >> 5) * 18;
        uint i = c & 31u;
        uchar byte = blk[2 + (i & 15u)];
        int q = i < 16 ? byte & 15 : byte >> 4;
        v = f16_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8)) * (float)(q - 8);
    } else if (dtype == 12 || dtype == 13) {
        bool q5 = dtype == 13;
        uint bytes = q5 ? 176u : 144u;
        uint nb = cols >> 8;
        const uchar* blk = w + (ulong)token * nb * bytes + (ulong)(c >> 8) * bytes;
        uint within = c & 255u;
        uint j = within >> 5, l = within & 31u;
        float d = f16_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
        float dm = f16_to_f32((ushort)blk[2] | ((ushort)blk[3] << 8));
        uint sc, mn;
        q4k_scale_min(blk + 4, j, sc, mn);
        uchar byte = blk[(q5 ? 48u : 16u) + 32u * (j >> 1) + l];
        uint q = (j & 1) ? byte >> 4 : byte & 15;
        if (q5) q |= ((blk[16 + l] >> j) & 1u) << 4;
        v = d * (float)sc * (float)q - dm * (float)mn;
    } else if (dtype == 14) {
        uint nb = cols >> 8;
        const uchar* blk = w + (ulong)token * nb * 210 + (ulong)(c >> 8) * 210;
        uint within = c & 255u;
        uint h = within >> 7, rem = within & 127u;
        uint part = rem >> 5, l = rem & 31u;
        const uchar* ql = blk + 64 * h;
        const uchar* qh = blk + 128 + 32 * h;
        int q;
        if (part == 0) q = (ql[l] & 15) | ((qh[l] & 3) << 4);
        else if (part == 1) q = (ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4);
        else if (part == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
        else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
        float d = f16_to_f32((ushort)blk[208] | ((ushort)blk[209] << 8));
        float sc = (float)((const signed char*)(blk + 192 + 8 * h))[2 * part + (l >> 4)];
        v = d * sc * (float)(q - 32);
    }
    out[c] = v * scale;
}

extern "C" __global__ void embed_f32(float* out, const uchar* w, uint token, uint cols, float scale) { embed_row(out, w, 0, token, cols, scale); }
extern "C" __global__ void embed_f16(float* out, const uchar* w, uint token, uint cols, float scale) { embed_row(out, w, 1, token, cols, scale); }
extern "C" __global__ void embed_q8_0(float* out, const uchar* w, uint token, uint cols, float scale) { embed_row(out, w, 8, token, cols, scale); }
extern "C" __global__ void embed_q4_0(float* out, const uchar* w, uint token, uint cols, float scale) { embed_row(out, w, 2, token, cols, scale); }
extern "C" __global__ void embed_q4_k(float* out, const uchar* w, uint token, uint cols, float scale) { embed_row(out, w, 12, token, cols, scale); }
extern "C" __global__ void embed_q5_k(float* out, const uchar* w, uint token, uint cols, float scale) { embed_row(out, w, 13, token, cols, scale); }
extern "C" __global__ void embed_q6_k(float* out, const uchar* w, uint token, uint cols, float scale) { embed_row(out, w, 14, token, cols, scale); }

extern "C" __global__ void rmsnorm_f32(float* out, const float* x, const float* w, uint n, float eps) {
    constexpr int BLOCK = 256;
    __shared__ float red[(BLOCK / WAVE_SIZE + 1) * 2];
    float sum = 0.0f;
    for (uint i = threadIdx.x; i < n; i += BLOCK) sum = fmaf(x[i], x[i], sum);
    sum = block_reduce<BLOCK>(sum, red);
    float scale = rsqrtf(sum / (float)n + eps);
    for (uint i = threadIdx.x; i < n; i += BLOCK) out[i] = x[i] * scale * w[i];
}

extern "C" __global__ void rmsnorm_per_head_f32(float* x, const float* w, uint head_dim, float eps) {
    constexpr int BLOCK = 256;
    __shared__ float red[(BLOCK / WAVE_SIZE + 1) * 2];
    x += (ulong)blockIdx.x * head_dim;
    float sum = 0.0f;
    for (uint i = threadIdx.x; i < head_dim; i += BLOCK) sum = fmaf(x[i], x[i], sum);
    sum = block_reduce<BLOCK>(sum, red);
    float scale = rsqrtf(sum / (float)head_dim + eps);
    for (uint i = threadIdx.x; i < head_dim; i += BLOCK) x[i] *= scale * w[i];
}

extern "C" __global__ void silu_mul_f32(float* gate, const float* up, uint n) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = gate[i];
    gate[i] = x / (1.0f + expf(-x)) * up[i];
}

extern "C" __global__ void add_residual_f32(float* x, const float* y, uint n) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

extern "C" __global__ void rope_kv_write_f16(float* q, const float* k, const float* v,
                                             ushort* kc, ushort* vc,
                                             const float* cosv, const float* sinv,
                                             uint pos, uint layer, uint nh, uint nkv, uint hd,
                                             uint max_seq, uint half_rot, uint neox) {
    uint head = blockIdx.x;
    uint i = threadIdx.x;
    if (i >= half_rot) return;
    bool is_q = head < nh;
    uint h = is_q ? head : head - nh;
    float* dst = q + (ulong)head * hd;
    const float* src = is_q ? dst : k + (ulong)h * hd;
    uint r0 = i;
    uint r1 = neox ? i + half_rot : i + hd / 2;
    if (r1 >= hd) return;
    float a = src[r0], b = src[r1];
    float co = cosv[(ulong)pos * half_rot + i];
    float si = sinv[(ulong)pos * half_rot + i];
    float o0 = a * co - b * si;
    float o1 = b * co + a * si;
    if (is_q) {
        dst[r0] = o0;
        dst[r1] = o1;
    } else {
        ulong base = (((ulong)layer * nkv + h) * max_seq + pos) * hd;
        kc[base + r0] = f32_to_f16(o0);
        kc[base + r1] = f32_to_f16(o1);
    }
    if (!is_q && i == 0) {
        ulong base = (((ulong)layer * nkv + h) * max_seq + pos) * hd;
        for (uint d = 0; d < hd; ++d) vc[base + d] = f32_to_f16(v[(ulong)h * hd + d]);
    }
}

// Streaming single-part flash decode. Each block owns one query head. HD is
// capped at the wave-aligned block width, so every lane owns at most one output
// dimension and can keep its softmax accumulator in a register.
extern "C" __global__ void flash_decode_f16(float* out, const float* q, const ushort* kc, const ushort* vc,
                                            uint layer, uint start, uint seq, uint nh, uint nkv,
                                            uint ms, uint hd, float scale) {
    constexpr int BLOCK = 256;
    __shared__ float red[(BLOCK / WAVE_SIZE + 1) * 2];
    __shared__ float qreg[BLOCK + 1];
    uint head = blockIdx.x;
    if (head >= nh || hd > BLOCK) return;
    uint kvhead = head / (nh / nkv);
    for (uint d = threadIdx.x; d < hd; d += BLOCK) qreg[d] = q[(ulong)head * hd + d] * scale;
    __syncthreads();
    float m = -FINF;
    float denom = 0.0f;
    float acc = 0.0f;
    uint dim = threadIdx.x;
    for (uint pos = start; pos < seq; ++pos) {
        ulong base = (((ulong)layer * nkv + kvhead) * ms + pos) * hd;
        float part = 0.0f;
        for (uint d = threadIdx.x; d < hd; d += BLOCK) part = fmaf(f16_to_f32(kc[base + d]), qreg[d], part);
        float score = block_reduce<BLOCK>(part, red);
        float new_m = m > score ? m : score;
        float rescale = m == -FINF ? 0.0f : expf(m - new_m);
        float weight = expf(score - new_m);
        float value = dim < hd ? f16_to_f32(vc[base + dim]) : 0.0f;
        acc = acc * rescale + weight * value;
        denom = denom * rescale + weight;
        m = new_m;
    }
    if (dim < hd && denom > 0.0f) out[(ulong)head * hd + dim] = acc / denom;
}

extern "C" __global__ void argmax_f32(uint* out, const float* x, uint n, uint final_pass) {
    constexpr int BLOCK = 256;
    __shared__ float vals[(BLOCK / WAVE_SIZE + 1) * 2];
    __shared__ uint idxs[BLOCK + 1];
    float best = -FINF;
    uint besti = 0;
    for (uint i = threadIdx.x; i < n; i += BLOCK) {
        float v = x[i];
        if (v > best || (v == best && i < besti)) { best = v; besti = i; }
    }
    for (uint off = WAVE_SIZE / 2; off; off >>= 1) {
        float ov = __shfl_down(best, off);
        uint oi = __shfl_down(besti, off);
        if (ov > best || (ov == best && oi < besti)) { best = ov; besti = oi; }
    }
    uint lane = threadIdx.x % WAVE_SIZE, wave = threadIdx.x / WAVE_SIZE;
    if (lane == 0) { vals[wave * 2] = best; idxs[wave] = besti; }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint waves = (BLOCK + WAVE_SIZE - 1) / WAVE_SIZE;
        best = vals[0];
        besti = idxs[0];
        for (uint i = 1; i < waves; ++i) {
            float v = vals[i * 2];
            uint idx = idxs[i];
            if (v > best || (v == best && idx < besti)) { best = v; besti = idx; }
        }
        out[0] = final_pass ? besti : besti;
    }
}
