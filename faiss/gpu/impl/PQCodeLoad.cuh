/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/gpu/utils/PtxUtils.cuh>

namespace faiss {
namespace gpu {

#if __CUDA_ARCH__ >= 350
// Use the CC 3.5+ read-only texture cache (nc)
#define LD_NC_V1 "ld.global.cs.nc.u32"
#define LD_NC_V2 "ld.global.cs.nc.v2.u32"
#define LD_NC_V4 "ld.global.cs.nc.v4.u32"
#else
// Read normally
#define LD_NC_V1 "ld.global.cs.u32"
#define LD_NC_V2 "ld.global.cs.v2.u32"
#define LD_NC_V4 "ld.global.cs.v4.u32"
#endif // __CUDA_ARCH__

///
/// This file contains loader functions for PQ codes of various byte
/// length.
///

// Type-specific wrappers around the PTX bfe.* instruction, for
// quantization code extraction
inline __device__ unsigned int getByte(unsigned char v, int pos, int width) {
    return v;
}

inline __device__ unsigned int getByte(unsigned short v, int pos, int width) {
    return getBitfield((unsigned int)v, pos, width);
}

inline __device__ unsigned int getByte(unsigned int v, int pos, int width) {
    return getBitfield(v, pos, width);
}

inline __device__ unsigned int getByte(uint64_t v, int pos, int width) {
    return getBitfield(v, pos, width);
}

#ifdef USE_AMD_ROCM

template <int NumSubQuantizers>
struct LoadCode32 {};

template <>
struct LoadCode32<1> {
    static inline __device__ void load(
            unsigned int code32[1],
            uint8_t* p,
            int offset) {
        p += offset * 1;
        // using T = uint8_t __attribute__((ext_vector_type(1)));
        // T* t = reinterpret_cast<T*>(p);
        uint8_t* u = reinterpret_cast<uint8_t*>(code32);
        u[0] = __builtin_nontemporal_load(p);
    }
};

template <>
struct LoadCode32<2> {
    static inline __device__ void load(
            unsigned int code32[1],
            uint8_t* p,
            int offset) {
        p += offset * 2;
        using T = uint8_t __attribute__((ext_vector_type(2)));
        T* t = reinterpret_cast<T*>(p);
        T* u = reinterpret_cast<T*>(code32);
        u[0] = __builtin_nontemporal_load(t);
    }
};

template <>
struct LoadCode32<3> {
    static inline __device__ void load(
            unsigned int code32[1],
            uint8_t* p,
            int offset) {
        p += offset * 3;
        using T = uint8_t __attribute__((ext_vector_type(3)));
        T* t = reinterpret_cast<T*>(p);
        T* u = reinterpret_cast<T*>(code32);
        u[1] = __builtin_nontemporal_load(t);
    }
};

template <>
struct LoadCode32<4> {
    static inline __device__ void load(
            unsigned int code32[1],
            uint8_t* p,
            int offset) {
        p += offset * 4;
        using T = uint32_t __attribute__((ext_vector_type(1)));
        T* t = reinterpret_cast<T*>(p);
        T* u = reinterpret_cast<T*>(code32);
        u[0] = __builtin_nontemporal_load(t);
    }
};

template <>
struct LoadCode32<8> {
    static inline __device__ void load(
            unsigned int code32[2],
            uint8_t* p,
            int offset) {
        p += offset * 8;
        using T = uint32_t __attribute__((ext_vector_type(2)));
        T* t = reinterpret_cast<T*>(p);
        T* u = reinterpret_cast<T*>(code32);
        u[0] = __builtin_nontemporal_load(t);
    }
};

template <>
struct LoadCode32<12> {
    static inline __device__ void load(
            unsigned int code32[3],
            uint8_t* p,
            int offset) {
        p += offset * 12;
        using T = uint32_t __attribute__((ext_vector_type(3)));
        T* t = reinterpret_cast<T*>(p);
        T* u = reinterpret_cast<T*>(code32);
        u[0] = __builtin_nontemporal_load(t);
    }
};

template <>
struct LoadCode32<16> {
    static inline __device__ void load(
            unsigned int code32[4],
            uint8_t* p,
            int offset) {
        p += offset * 16;
        using T = uint32_t __attribute__((ext_vector_type(4)));
        T* t = reinterpret_cast<T*>(p);
        T* u = reinterpret_cast<T*>(code32);
        u[0] = __builtin_nontemporal_load(t);
    }
};

template <>
struct LoadCode32<20> {
    static inline __device__ void load(
            unsigned int code32[5],
            uint8_t* p,
            int offset) {
        p += offset * 20;
        using T = uint32_t __attribute__((ext_vector_type(5)));
        T* t = reinterpret_cast<T*>(p);
        T* u = reinterpret_cast<T*>(code32);
        u[0] = __builtin_nontemporal_load(t);
    }
};

template <>
struct LoadCode32<24> {
    static inline __device__ void load(
            unsigned int code32[6],
            uint8_t* p,
            int offset) {
        p += offset * 24;
        using T = uint32_t __attribute__((ext_vector_type(6)));
        T* t = reinterpret_cast<T*>(p);
        T* u = reinterpret_cast<T*>(code32);
        u[0] = __builtin_nontemporal_load(t);
    }
};

template <>
struct LoadCode32<28> {
    static inline __device__ void load(
            unsigned int code32[7],
            uint8_t* p,
            int offset) {
        p += offset * 28;
        using T = uint32_t __attribute__((ext_vector_type(7)));
        T* t = reinterpret_cast<T*>(p);
        T* u = reinterpret_cast<T*>(code32);
        u[0] = __builtin_nontemporal_load(t);
    }
};

template <>
struct LoadCode32<32> {
    static inline __device__ void load(
            unsigned int code32[8],
            uint8_t* p,
            int offset) {
        p += offset * 32;
        using T = uint32_t __attribute__((ext_vector_type(8)));
        T* t = reinterpret_cast<T*>(p);
        T* u = reinterpret_cast<T*>(code32);
        u[0] = __builtin_nontemporal_load(t);
    }
};

template <>
struct LoadCode32<40> {
    static inline __device__ void load(
            unsigned int code32[10],
            uint8_t* p,
            int offset) {
        p += offset * 40;
        using T = uint32_t __attribute__((ext_vector_type(10)));
        T* t = reinterpret_cast<T*>(p);
        T* u = reinterpret_cast<T*>(code32);
        u[0] = __builtin_nontemporal_load(t);
    }
};

template <>
struct LoadCode32<48> {
    static inline __device__ void load(
            unsigned int code32[12],
            uint8_t* p,
            int offset) {
        p += offset * 48;
        using T = uint32_t __attribute__((ext_vector_type(12)));
        T* t = reinterpret_cast<T*>(p);
        T* u = reinterpret_cast<T*>(code32);
        u[0] = __builtin_nontemporal_load(t);
    }
};

template <>
struct LoadCode32<50> {
    static inline __device__ void load(
            unsigned int code32[14],
            uint8_t* p,
            int offset) {
        p += offset * 50;
        using T = uint32_t __attribute__((ext_vector_type(14)));
        T* t = reinterpret_cast<T*>(p);
        T* u = reinterpret_cast<T*>(code32);
        u[0] = __builtin_nontemporal_load(t);
    }
};

template <>
struct LoadCode32<56> {
    static inline __device__ void load(
            unsigned int code32[14],
            uint8_t* p,
            int offset) {
        p += offset * 56;
        using T = uint32_t __attribute__((ext_vector_type(14)));
        T* t = reinterpret_cast<T*>(p);
        T* u = reinterpret_cast<T*>(code32);
        u[0] = __builtin_nontemporal_load(t);
    }
};

template <>
struct LoadCode32<64> {
    static inline __device__ void load(
            unsigned int code32[16],
            uint8_t* p,
            int offset) {
        p += offset * 64;
        using T = uint32_t __attribute__((ext_vector_type(16)));
        T* t = reinterpret_cast<T*>(p);
        T* u = reinterpret_cast<T*>(code32);
        u[0] = __builtin_nontemporal_load(t);
    }
};

template <>
struct LoadCode32<96> {
    static inline __device__ void load(
            unsigned int code32[24],
            uint8_t* p,
            int offset) {
        p += offset * 96;
        using T = uint32_t __attribute__((ext_vector_type(24)));
        T* t = reinterpret_cast<T*>(p);
        T* u = reinterpret_cast<T*>(code32);
        u[0] = __builtin_nontemporal_load(t);
    }
};

template <>
struct LoadCode32<192> {
    static inline __device__ void load(
            unsigned int code32[48],
            uint8_t* p,
            int offset) {
        p += offset * 192;
        using T = uint32_t __attribute__((ext_vector_type(48)));
        T* t = reinterpret_cast<T*>(p);
        T* u = reinterpret_cast<T*>(code32);
        u[0] = __builtin_nontemporal_load(t);
    }
};

#else // USE_AMD_ROCM

template <int NumSubQuantizers>
struct LoadCode32 {};

template <>
struct LoadCode32<1> {
    static inline __device__ void load(
            unsigned int code32[1],
            uint8_t* p,
            int offset) {
        p += offset * 1;
        asm("ld.global.cs.u8 {%0}, [%1];" : "=r"(code32[0]) : "l"(p));
    }
};

template <>
struct LoadCode32<2> {
    static inline __device__ void load(
            unsigned int code32[1],
            uint8_t* p,
            int offset) {
        p += offset * 2;
        asm("ld.global.cs.u16 {%0}, [%1];" : "=r"(code32[0]) : "l"(p));
    }
};

template <>
struct LoadCode32<3> {
    static inline __device__ void load(
            unsigned int code32[1],
            uint8_t* p,
            int offset) {
        p += offset * 3;
        unsigned int a;
        unsigned int b;
        unsigned int c;

        // FIXME: this is a non-coalesced, unaligned, non-vectorized load
        // unfortunately need to reorganize memory layout by warp
        asm("ld.global.cs.u8 {%0}, [%1 + 0];" : "=r"(a) : "l"(p));
        asm("ld.global.cs.u8 {%0}, [%1 + 1];" : "=r"(b) : "l"(p));
        asm("ld.global.cs.u8 {%0}, [%1 + 2];" : "=r"(c) : "l"(p));

        // FIXME: this is also slow, since we have to recover the
        // individual bytes loaded
        code32[0] = (c << 16) | (b << 8) | a;
    }
};

template <>
struct LoadCode32<4> {
    static inline __device__ void load(
            unsigned int code32[1],
            uint8_t* p,
            int offset) {
        p += offset * 4;
        asm("ld.global.cs.u32 {%0}, [%1];" : "=r"(code32[0]) : "l"(p));
    }
};

template <>
struct LoadCode32<8> {
    static inline __device__ void load(
            unsigned int code32[2],
            uint8_t* p,
            int offset) {
        p += offset * 8;
        asm("ld.global.cs.v2.u32 {%0, %1}, [%2];"
            : "=r"(code32[0]), "=r"(code32[1])
            : "l"(p));
    }
};

template <>
struct LoadCode32<12> {
    static inline __device__ void load(
            unsigned int code32[3],
            uint8_t* p,
            int offset) {
        p += offset * 12;
        // FIXME: this is a non-coalesced, unaligned, non-vectorized load
        // unfortunately need to reorganize memory layout by warp
        asm(LD_NC_V1 " {%0}, [%1 + 0];" : "=r"(code32[0]) : "l"(p));
        asm(LD_NC_V1 " {%0}, [%1 + 4];" : "=r"(code32[1]) : "l"(p));
        asm(LD_NC_V1 " {%0}, [%1 + 8];" : "=r"(code32[2]) : "l"(p));
    }
};

template <>
struct LoadCode32<16> {
    static inline __device__ void load(
            unsigned int code32[4],
            uint8_t* p,
            int offset) {
        p += offset * 16;
        asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
            : "=r"(code32[0]), "=r"(code32[1]), "=r"(code32[2]), "=r"(code32[3])
            : "l"(p));
    }
};

template <>
struct LoadCode32<20> {
    static inline __device__ void load(
            unsigned int code32[5],
            uint8_t* p,
            int offset) {
        p += offset * 20;
        // FIXME: this is a non-coalesced, unaligned, non-vectorized load
        // unfortunately need to reorganize memory layout by warp
        asm(LD_NC_V1 " {%0}, [%1 + 0];" : "=r"(code32[0]) : "l"(p));
        asm(LD_NC_V1 " {%0}, [%1 + 4];" : "=r"(code32[1]) : "l"(p));
        asm(LD_NC_V1 " {%0}, [%1 + 8];" : "=r"(code32[2]) : "l"(p));
        asm(LD_NC_V1 " {%0}, [%1 + 12];" : "=r"(code32[3]) : "l"(p));
        asm(LD_NC_V1 " {%0}, [%1 + 16];" : "=r"(code32[4]) : "l"(p));
    }
};

template <>
struct LoadCode32<24> {
    static inline __device__ void load(
            unsigned int code32[6],
            uint8_t* p,
            int offset) {
        p += offset * 24;
        // FIXME: this is a non-coalesced, unaligned, 2-vectorized load
        // unfortunately need to reorganize memory layout by warp
        asm(LD_NC_V2 " {%0, %1}, [%2 + 0];"
            : "=r"(code32[0]), "=r"(code32[1])
            : "l"(p));
        asm(LD_NC_V2 " {%0, %1}, [%2 + 8];"
            : "=r"(code32[2]), "=r"(code32[3])
            : "l"(p));
        asm(LD_NC_V2 " {%0, %1}, [%2 + 16];"
            : "=r"(code32[4]), "=r"(code32[5])
            : "l"(p));
    }
};

template <>
struct LoadCode32<28> {
    static inline __device__ void load(
            unsigned int code32[7],
            uint8_t* p,
            int offset) {
        p += offset * 28;
        // FIXME: this is a non-coalesced, unaligned, non-vectorized load
        // unfortunately need to reorganize memory layout by warp
        asm(LD_NC_V1 " {%0}, [%1 + 0];" : "=r"(code32[0]) : "l"(p));
        asm(LD_NC_V1 " {%0}, [%1 + 4];" : "=r"(code32[1]) : "l"(p));
        asm(LD_NC_V1 " {%0}, [%1 + 8];" : "=r"(code32[2]) : "l"(p));
        asm(LD_NC_V1 " {%0}, [%1 + 12];" : "=r"(code32[3]) : "l"(p));
        asm(LD_NC_V1 " {%0}, [%1 + 16];" : "=r"(code32[4]) : "l"(p));
        asm(LD_NC_V1 " {%0}, [%1 + 20];" : "=r"(code32[5]) : "l"(p));
        asm(LD_NC_V1 " {%0}, [%1 + 24];" : "=r"(code32[6]) : "l"(p));
    }
};

template <>
struct LoadCode32<32> {
    static inline __device__ void load(
            unsigned int code32[8],
            uint8_t* p,
            int offset) {
        p += offset * 32;
        // FIXME: this is a non-coalesced load
        // unfortunately need to reorganize memory layout by warp
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4];"
            : "=r"(code32[0]), "=r"(code32[1]), "=r"(code32[2]), "=r"(code32[3])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 16];"
            : "=r"(code32[4]), "=r"(code32[5]), "=r"(code32[6]), "=r"(code32[7])
            : "l"(p));
    }
};

template <>
struct LoadCode32<40> {
    static inline __device__ void load(
            unsigned int code32[10],
            uint8_t* p,
            int offset) {
        p += offset * 40;
        // FIXME: this is a non-coalesced, unaligned, 2-vectorized load
        // unfortunately need to reorganize memory layout by warp
        asm(LD_NC_V2 " {%0, %1}, [%2 + 0];"
            : "=r"(code32[0]), "=r"(code32[1])
            : "l"(p));
        asm(LD_NC_V2 " {%0, %1}, [%2 + 8];"
            : "=r"(code32[2]), "=r"(code32[3])
            : "l"(p));
        asm(LD_NC_V2 " {%0, %1}, [%2 + 16];"
            : "=r"(code32[4]), "=r"(code32[5])
            : "l"(p));
        asm(LD_NC_V2 " {%0, %1}, [%2 + 24];"
            : "=r"(code32[6]), "=r"(code32[7])
            : "l"(p));
        asm(LD_NC_V2 " {%0, %1}, [%2 + 32];"
            : "=r"(code32[8]), "=r"(code32[9])
            : "l"(p));
    }
};

template <>
struct LoadCode32<48> {
    static inline __device__ void load(
            unsigned int code32[12],
            uint8_t* p,
            int offset) {
        p += offset * 48;
        // FIXME: this is a non-coalesced load
        // unfortunately need to reorganize memory layout by warp
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4];"
            : "=r"(code32[0]), "=r"(code32[1]), "=r"(code32[2]), "=r"(code32[3])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 16];"
            : "=r"(code32[4]), "=r"(code32[5]), "=r"(code32[6]), "=r"(code32[7])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 32];"
            : "=r"(code32[8]),
              "=r"(code32[9]),
              "=r"(code32[10]),
              "=r"(code32[11])
            : "l"(p));
    }
};

template <>
struct LoadCode32<56> {
    static inline __device__ void load(
            unsigned int code32[14],
            uint8_t* p,
            int offset) {
        p += offset * 56;
        // FIXME: this is a non-coalesced, unaligned, 2-vectorized load
        // unfortunately need to reorganize memory layout by warp
        asm(LD_NC_V2 " {%0, %1}, [%2 + 0];"
            : "=r"(code32[0]), "=r"(code32[1])
            : "l"(p));
        asm(LD_NC_V2 " {%0, %1}, [%2 + 8];"
            : "=r"(code32[2]), "=r"(code32[3])
            : "l"(p));
        asm(LD_NC_V2 " {%0, %1}, [%2 + 16];"
            : "=r"(code32[4]), "=r"(code32[5])
            : "l"(p));
        asm(LD_NC_V2 " {%0, %1}, [%2 + 24];"
            : "=r"(code32[6]), "=r"(code32[7])
            : "l"(p));
        asm(LD_NC_V2 " {%0, %1}, [%2 + 32];"
            : "=r"(code32[8]), "=r"(code32[9])
            : "l"(p));
        asm(LD_NC_V2 " {%0, %1}, [%2 + 40];"
            : "=r"(code32[10]), "=r"(code32[11])
            : "l"(p));
        asm(LD_NC_V2 " {%0, %1}, [%2 + 48];"
            : "=r"(code32[12]), "=r"(code32[13])
            : "l"(p));
    }
};

template <>
struct LoadCode32<64> {
    static inline __device__ void load(
            unsigned int code32[16],
            uint8_t* p,
            int offset) {
        p += offset * 64;
        // FIXME: this is a non-coalesced load
        // unfortunately need to reorganize memory layout by warp
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4];"
            : "=r"(code32[0]), "=r"(code32[1]), "=r"(code32[2]), "=r"(code32[3])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 16];"
            : "=r"(code32[4]), "=r"(code32[5]), "=r"(code32[6]), "=r"(code32[7])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 32];"
            : "=r"(code32[8]),
              "=r"(code32[9]),
              "=r"(code32[10]),
              "=r"(code32[11])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 48];"
            : "=r"(code32[12]),
              "=r"(code32[13]),
              "=r"(code32[14]),
              "=r"(code32[15])
            : "l"(p));
    }
};

template <>
struct LoadCode32<96> {
    static inline __device__ void load(
            unsigned int code32[24],
            uint8_t* p,
            int offset) {
        p += offset * 96;
        // FIXME: this is a non-coalesced load
        // unfortunately need to reorganize memory layout by warp
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4];"
            : "=r"(code32[0]), "=r"(code32[1]), "=r"(code32[2]), "=r"(code32[3])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 16];"
            : "=r"(code32[4]), "=r"(code32[5]), "=r"(code32[6]), "=r"(code32[7])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 32];"
            : "=r"(code32[8]),
              "=r"(code32[9]),
              "=r"(code32[10]),
              "=r"(code32[11])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 48];"
            : "=r"(code32[12]),
              "=r"(code32[13]),
              "=r"(code32[14]),
              "=r"(code32[15])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 64];"
            : "=r"(code32[16]),
              "=r"(code32[17]),
              "=r"(code32[18]),
              "=r"(code32[19])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 80];"
            : "=r"(code32[20]),
              "=r"(code32[21]),
              "=r"(code32[22]),
              "=r"(code32[23])
            : "l"(p));
    }
};

template <>
struct LoadCode32<192> {
    static inline __device__ void load(
            unsigned int code32[48],
            uint8_t* p,
            int offset) {
        p += offset * 192;
        // FIXME: this is a non-coalesced load
        // unfortunately need to reorganize memory layout by warp
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4];"
            : "=r"(code32[0]), "=r"(code32[1]), "=r"(code32[2]), "=r"(code32[3])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 16];"
            : "=r"(code32[4]), "=r"(code32[5]), "=r"(code32[6]), "=r"(code32[7])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 32];"
            : "=r"(code32[8]),
              "=r"(code32[9]),
              "=r"(code32[10]),
              "=r"(code32[11])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 48];"
            : "=r"(code32[12]),
              "=r"(code32[13]),
              "=r"(code32[14]),
              "=r"(code32[15])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 64];"
            : "=r"(code32[16]),
              "=r"(code32[17]),
              "=r"(code32[18]),
              "=r"(code32[19])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 80];"
            : "=r"(code32[20]),
              "=r"(code32[21]),
              "=r"(code32[22]),
              "=r"(code32[23])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 96];"
            : "=r"(code32[24]),
              "=r"(code32[25]),
              "=r"(code32[26]),
              "=r"(code32[27])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 112];"
            : "=r"(code32[28]),
              "=r"(code32[29]),
              "=r"(code32[30]),
              "=r"(code32[31])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 128];"
            : "=r"(code32[32]),
              "=r"(code32[33]),
              "=r"(code32[34]),
              "=r"(code32[35])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 144];"
            : "=r"(code32[36]),
              "=r"(code32[37]),
              "=r"(code32[38]),
              "=r"(code32[39])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 160];"
            : "=r"(code32[40]),
              "=r"(code32[41]),
              "=r"(code32[42]),
              "=r"(code32[43])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 176];"
            : "=r"(code32[44]),
              "=r"(code32[45]),
              "=r"(code32[46]),
              "=r"(code32[47])
            : "l"(p));
    }
};

template <>
struct LoadCode32<256> {
    static inline __device__ void load(
            unsigned int code32[64],
            uint8_t* p,
            int offset) {
        p += offset * 256;
        // FIXME: this is a non-coalesced load
        // unfortunately need to reorganize memory layout by warp
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4];"
            : "=r"(code32[0]), "=r"(code32[1]), "=r"(code32[2]), "=r"(code32[3])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 16];"
            : "=r"(code32[4]), "=r"(code32[5]), "=r"(code32[6]), "=r"(code32[7])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 32];"
            : "=r"(code32[8]),
              "=r"(code32[9]),
              "=r"(code32[10]),
              "=r"(code32[11])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 48];"
            : "=r"(code32[12]),
              "=r"(code32[13]),
              "=r"(code32[14]),
              "=r"(code32[15])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 64];"
            : "=r"(code32[16]),
              "=r"(code32[17]),
              "=r"(code32[18]),
              "=r"(code32[19])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 80];"
            : "=r"(code32[20]),
              "=r"(code32[21]),
              "=r"(code32[22]),
              "=r"(code32[23])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 96];"
            : "=r"(code32[24]),
              "=r"(code32[25]),
              "=r"(code32[26]),
              "=r"(code32[27])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 112];"
            : "=r"(code32[28]),
              "=r"(code32[29]),
              "=r"(code32[30]),
              "=r"(code32[31])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 128];"
            : "=r"(code32[32]),
              "=r"(code32[33]),
              "=r"(code32[34]),
              "=r"(code32[35])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 144];"
            : "=r"(code32[36]),
              "=r"(code32[37]),
              "=r"(code32[38]),
              "=r"(code32[39])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 160];"
            : "=r"(code32[40]),
              "=r"(code32[41]),
              "=r"(code32[42]),
              "=r"(code32[43])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 176];"
            : "=r"(code32[44]),
              "=r"(code32[45]),
              "=r"(code32[46]),
              "=r"(code32[47])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 192];"
            : "=r"(code32[48]),
              "=r"(code32[49]),
              "=r"(code32[50]),
              "=r"(code32[51])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 208];"
            : "=r"(code32[52]),
              "=r"(code32[53]),
              "=r"(code32[54]),
              "=r"(code32[55])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 224];"
            : "=r"(code32[56]),
              "=r"(code32[57]),
              "=r"(code32[58]),
              "=r"(code32[59])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 240];"
            : "=r"(code32[60]),
              "=r"(code32[61]),
              "=r"(code32[62]),
              "=r"(code32[63])
            : "l"(p));
    }
};

template <>
struct LoadCode32<384> {
    static inline __device__ void load(
            unsigned int code32[96],
            uint8_t* p,
            int offset) {
        p += offset * 384;
        // FIXME: this is a non-coalesced load
        // unfortunately need to reorganize memory layout by warp
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4];"
            : "=r"(code32[0]), "=r"(code32[1]), "=r"(code32[2]), "=r"(code32[3])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 16];"
            : "=r"(code32[4]), "=r"(code32[5]), "=r"(code32[6]), "=r"(code32[7])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 32];"
            : "=r"(code32[8]),
              "=r"(code32[9]),
              "=r"(code32[10]),
              "=r"(code32[11])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 48];"
            : "=r"(code32[12]),
              "=r"(code32[13]),
              "=r"(code32[14]),
              "=r"(code32[15])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 64];"
            : "=r"(code32[16]),
              "=r"(code32[17]),
              "=r"(code32[18]),
              "=r"(code32[19])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 80];"
            : "=r"(code32[20]),
              "=r"(code32[21]),
              "=r"(code32[22]),
              "=r"(code32[23])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 96];"
            : "=r"(code32[24]),
              "=r"(code32[25]),
              "=r"(code32[26]),
              "=r"(code32[27])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 112];"
            : "=r"(code32[28]),
              "=r"(code32[29]),
              "=r"(code32[30]),
              "=r"(code32[31])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 128];"
            : "=r"(code32[32]),
              "=r"(code32[33]),
              "=r"(code32[34]),
              "=r"(code32[35])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 144];"
            : "=r"(code32[36]),
              "=r"(code32[37]),
              "=r"(code32[38]),
              "=r"(code32[39])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 160];"
            : "=r"(code32[40]),
              "=r"(code32[41]),
              "=r"(code32[42]),
              "=r"(code32[43])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 176];"
            : "=r"(code32[44]),
              "=r"(code32[45]),
              "=r"(code32[46]),
              "=r"(code32[47])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 192];"
            : "=r"(code32[48]),
              "=r"(code32[49]),
              "=r"(code32[50]),
              "=r"(code32[51])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 208];"
            : "=r"(code32[52]),
              "=r"(code32[53]),
              "=r"(code32[54]),
              "=r"(code32[55])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 224];"
            : "=r"(code32[56]),
              "=r"(code32[57]),
              "=r"(code32[58]),
              "=r"(code32[59])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 240];"
            : "=r"(code32[60]),
              "=r"(code32[61]),
              "=r"(code32[62]),
              "=r"(code32[63])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 256];"
            : "=r"(code32[64]),
              "=r"(code32[65]),
              "=r"(code32[66]),
              "=r"(code32[67])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 272];"
            : "=r"(code32[68]),
              "=r"(code32[69]),
              "=r"(code32[70]),
              "=r"(code32[71])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 288];"
            : "=r"(code32[72]),
              "=r"(code32[73]),
              "=r"(code32[74]),
              "=r"(code32[75])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 304];"
            : "=r"(code32[76]),
              "=r"(code32[77]),
              "=r"(code32[78]),
              "=r"(code32[79])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 320];"
            : "=r"(code32[80]),
              "=r"(code32[81]),
              "=r"(code32[82]),
              "=r"(code32[83])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 336];"   
            : "=r"(code32[84]),
              "=r"(code32[85]),
              "=r"(code32[86]),
              "=r"(code32[87])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 352];"
            : "=r"(code32[88]),
              "=r"(code32[89]),
              "=r"(code32[90]),
              "=r"(code32[91])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 368];"
            : "=r"(code32[92]),
              "=r"(code32[93]),
              "=r"(code32[94]),
              "=r"(code32[95])
            : "l"(p));
    }
};

template <>
struct LoadCode32<512> {
    static inline __device__ void load(
            unsigned int code32[128],
            uint8_t* p,
            int offset) {
        p += offset * 512;
        // FIXME: this is a non-coalesced load
        // unfortunately need to reorganize memory layout by warp
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4];"
            : "=r"(code32[0]), "=r"(code32[1]), "=r"(code32[2]), "=r"(code32[3])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 16];"
            : "=r"(code32[4]), "=r"(code32[5]), "=r"(code32[6]), "=r"(code32[7])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 32];"
            : "=r"(code32[8]),
              "=r"(code32[9]),
              "=r"(code32[10]),
              "=r"(code32[11])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 48];"
            : "=r"(code32[12]),
              "=r"(code32[13]),
              "=r"(code32[14]),
              "=r"(code32[15])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 64];"
            : "=r"(code32[16]),
              "=r"(code32[17]),
              "=r"(code32[18]),
              "=r"(code32[19])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 80];"
            : "=r"(code32[20]),
              "=r"(code32[21]),
              "=r"(code32[22]),
              "=r"(code32[23])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 96];"
            : "=r"(code32[24]),
              "=r"(code32[25]),
              "=r"(code32[26]),
              "=r"(code32[27])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 112];"
            : "=r"(code32[28]),
              "=r"(code32[29]),
              "=r"(code32[30]),
              "=r"(code32[31])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 128];"
            : "=r"(code32[32]),
              "=r"(code32[33]),
              "=r"(code32[34]),
              "=r"(code32[35])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 144];"
            : "=r"(code32[36]),
              "=r"(code32[37]),
              "=r"(code32[38]),
              "=r"(code32[39])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 160];"
            : "=r"(code32[40]),
              "=r"(code32[41]),
              "=r"(code32[42]),
              "=r"(code32[43])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 176];"
            : "=r"(code32[44]),
              "=r"(code32[45]),
              "=r"(code32[46]),
              "=r"(code32[47])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 192];"
            : "=r"(code32[48]),
              "=r"(code32[49]),
              "=r"(code32[50]),
              "=r"(code32[51])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 208];"
            : "=r"(code32[52]),
              "=r"(code32[53]),
              "=r"(code32[54]),
              "=r"(code32[55])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 224];"
            : "=r"(code32[56]),
              "=r"(code32[57]),
              "=r"(code32[58]),
              "=r"(code32[59])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 240];"
            : "=r"(code32[60]),
              "=r"(code32[61]),
              "=r"(code32[62]),
              "=r"(code32[63])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 256];"
            : "=r"(code32[64]),
              "=r"(code32[65]),
              "=r"(code32[66]),
              "=r"(code32[67])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 272];"
            : "=r"(code32[68]),
              "=r"(code32[69]),
              "=r"(code32[70]),
              "=r"(code32[71])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 288];"
            : "=r"(code32[72]),
              "=r"(code32[73]),
              "=r"(code32[74]),
              "=r"(code32[75])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 304];"
            : "=r"(code32[76]),
              "=r"(code32[77]),
              "=r"(code32[78]),
              "=r"(code32[79])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 320];"
            : "=r"(code32[80]),
              "=r"(code32[81]),
              "=r"(code32[82]),
              "=r"(code32[83])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 336];"   
            : "=r"(code32[84]),
              "=r"(code32[85]),
              "=r"(code32[86]),
              "=r"(code32[87])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 352];"
            : "=r"(code32[88]),
              "=r"(code32[89]),
              "=r"(code32[90]),
              "=r"(code32[91])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 368];"
            : "=r"(code32[92]),
              "=r"(code32[93]),
              "=r"(code32[94]),
              "=r"(code32[95])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 384];"
            : "=r"(code32[96]),
              "=r"(code32[97]),
              "=r"(code32[98]),
              "=r"(code32[99])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 400];"
            : "=r"(code32[100]),
              "=r"(code32[101]),
              "=r"(code32[102]),
              "=r"(code32[103])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 416];"
            : "=r"(code32[104]),
              "=r"(code32[105]),
              "=r"(code32[106]),
              "=r"(code32[107])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 432];"
            : "=r"(code32[108]),
              "=r"(code32[109]),
              "=r"(code32[110]),
              "=r"(code32[111])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 448];"
            : "=r"(code32[112]),
              "=r"(code32[113]),
              "=r"(code32[114]),
              "=r"(code32[115])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 464];"
            : "=r"(code32[116]),
              "=r"(code32[117]),
              "=r"(code32[118]),
              "=r"(code32[119])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 480];"
            : "=r"(code32[120]),
              "=r"(code32[121]),
              "=r"(code32[122]),
              "=r"(code32[123])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 496];"
            : "=r"(code32[124]),
              "=r"(code32[125]),
              "=r"(code32[126]),
              "=r"(code32[127])
            : "l"(p));
    }
};

template <>
struct LoadCode32<1024> {
    static inline __device__ void load(
            unsigned int code32[256],
            uint8_t* p,
            int offset) {
        p += offset * 1024;
        // FIXME: this is a non-coalesced load
        // unfortunately need to reorganize memory layout by warp
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4];"
            : "=r"(code32[0]), "=r"(code32[1]), "=r"(code32[2]), "=r"(code32[3])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 16];"
            : "=r"(code32[4]), "=r"(code32[5]), "=r"(code32[6]), "=r"(code32[7])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 32];"
            : "=r"(code32[8]),
              "=r"(code32[9]),
              "=r"(code32[10]),
              "=r"(code32[11])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 48];"
            : "=r"(code32[12]),
              "=r"(code32[13]),
              "=r"(code32[14]),
              "=r"(code32[15])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 64];"
            : "=r"(code32[16]),
              "=r"(code32[17]),
              "=r"(code32[18]),
              "=r"(code32[19])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 80];"
            : "=r"(code32[20]),
              "=r"(code32[21]),
              "=r"(code32[22]),
              "=r"(code32[23])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 96];"
            : "=r"(code32[24]),
              "=r"(code32[25]),
              "=r"(code32[26]),
              "=r"(code32[27])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 112];"
            : "=r"(code32[28]),
              "=r"(code32[29]),
              "=r"(code32[30]),
              "=r"(code32[31])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 128];"
            : "=r"(code32[32]),
              "=r"(code32[33]),
              "=r"(code32[34]),
              "=r"(code32[35])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 144];"
            : "=r"(code32[36]),
              "=r"(code32[37]),
              "=r"(code32[38]),
              "=r"(code32[39])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 160];"
            : "=r"(code32[40]),
              "=r"(code32[41]),
              "=r"(code32[42]),
              "=r"(code32[43])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 176];"
            : "=r"(code32[44]),
              "=r"(code32[45]),
              "=r"(code32[46]),
              "=r"(code32[47])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 192];"
            : "=r"(code32[48]),
              "=r"(code32[49]),
              "=r"(code32[50]),
              "=r"(code32[51])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 208];"
            : "=r"(code32[52]),
              "=r"(code32[53]),
              "=r"(code32[54]),
              "=r"(code32[55])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 224];"
            : "=r"(code32[56]),
              "=r"(code32[57]),
              "=r"(code32[58]),
              "=r"(code32[59])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 240];"
            : "=r"(code32[60]),
              "=r"(code32[61]),
              "=r"(code32[62]),
              "=r"(code32[63])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 256];"
            : "=r"(code32[64]),
              "=r"(code32[65]),
              "=r"(code32[66]),
              "=r"(code32[67])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 272];"
            : "=r"(code32[68]),
              "=r"(code32[69]),
              "=r"(code32[70]),
              "=r"(code32[71])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 288];"
            : "=r"(code32[72]),
              "=r"(code32[73]),
              "=r"(code32[74]),
              "=r"(code32[75])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 304];"
            : "=r"(code32[76]),
              "=r"(code32[77]),
              "=r"(code32[78]),
              "=r"(code32[79])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 320];"
            : "=r"(code32[80]),
              "=r"(code32[81]),
              "=r"(code32[82]),
              "=r"(code32[83])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 336];"   
            : "=r"(code32[84]),
              "=r"(code32[85]),
              "=r"(code32[86]),
              "=r"(code32[87])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 352];"
            : "=r"(code32[88]),
              "=r"(code32[89]),
              "=r"(code32[90]),
              "=r"(code32[91])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 368];"
            : "=r"(code32[92]),
              "=r"(code32[93]),
              "=r"(code32[94]),
              "=r"(code32[95])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 384];"
            : "=r"(code32[96]),
              "=r"(code32[97]),
              "=r"(code32[98]),
              "=r"(code32[99])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 400];"
            : "=r"(code32[100]),
              "=r"(code32[101]),
              "=r"(code32[102]),
              "=r"(code32[103])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 416];"
            : "=r"(code32[104]),
              "=r"(code32[105]),
              "=r"(code32[106]),
              "=r"(code32[107])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 432];"
            : "=r"(code32[108]),
              "=r"(code32[109]),
              "=r"(code32[110]),
              "=r"(code32[111])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 448];"
            : "=r"(code32[112]),
              "=r"(code32[113]),
              "=r"(code32[114]),
              "=r"(code32[115])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 464];"
            : "=r"(code32[116]),
              "=r"(code32[117]),
              "=r"(code32[118]),
              "=r"(code32[119])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 480];"
            : "=r"(code32[120]),
              "=r"(code32[121]),
              "=r"(code32[122]),
              "=r"(code32[123])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 496];"
            : "=r"(code32[124]),
              "=r"(code32[125]),
              "=r"(code32[126]),
              "=r"(code32[127])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 512];"
            : "=r"(code32[128]),
              "=r"(code32[129]),
              "=r"(code32[130]),
              "=r"(code32[131])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 528];"
            : "=r"(code32[132]),
              "=r"(code32[133]),
              "=r"(code32[134]),
              "=r"(code32[135])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 544];"
            : "=r"(code32[136]),
              "=r"(code32[137]),
              "=r"(code32[138]),
              "=r"(code32[139])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 560];"
            : "=r"(code32[140]),
              "=r"(code32[141]),
              "=r"(code32[142]),
              "=r"(code32[143])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 576];"
            : "=r"(code32[144]),
              "=r"(code32[145]),
              "=r"(code32[146]),
              "=r"(code32[147])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 592];"
            : "=r"(code32[148]),
              "=r"(code32[149]),
              "=r"(code32[150]),
              "=r"(code32[151])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 608];"
            : "=r"(code32[152]),
              "=r"(code32[153]),
              "=r"(code32[154]),
              "=r"(code32[155])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 624];"
            : "=r"(code32[156]),
              "=r"(code32[157]),
              "=r"(code32[158]),
              "=r"(code32[159])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 640];"
            : "=r"(code32[160]),
              "=r"(code32[161]),
              "=r"(code32[162]),
              "=r"(code32[163])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 656];"
            : "=r"(code32[164]),
              "=r"(code32[165]),
              "=r"(code32[166]),
              "=r"(code32[167])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 672];"
            : "=r"(code32[168]),
              "=r"(code32[169]),
              "=r"(code32[170]),
              "=r"(code32[171])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 688];"
            : "=r"(code32[172]),
              "=r"(code32[173]),
              "=r"(code32[174]),
              "=r"(code32[175])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 704];"
            : "=r"(code32[176]),
              "=r"(code32[177]),
              "=r"(code32[178]),
              "=r"(code32[179])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 720];"
            : "=r"(code32[180]),
              "=r"(code32[181]),
              "=r"(code32[182]),
              "=r"(code32[183])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 736];"
            : "=r"(code32[184]),
              "=r"(code32[185]),
              "=r"(code32[186]),
              "=r"(code32[187])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 752];"
            : "=r"(code32[188]),
              "=r"(code32[189]),
              "=r"(code32[190]),
              "=r"(code32[191])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 768];"
            : "=r"(code32[192]),
              "=r"(code32[193]),
              "=r"(code32[194]),
              "=r"(code32[195])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 784];"
            : "=r"(code32[196]),
              "=r"(code32[197]),
              "=r"(code32[198]),
              "=r"(code32[199])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 800];"
            : "=r"(code32[200]),
              "=r"(code32[201]),
              "=r"(code32[202]),
              "=r"(code32[203])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 816];"
            : "=r"(code32[204]),
              "=r"(code32[205]),
              "=r"(code32[206]),
              "=r"(code32[207])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 832];"
            : "=r"(code32[208]),
              "=r"(code32[209]),
              "=r"(code32[210]),
              "=r"(code32[211])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 848];"
            : "=r"(code32[212]),
              "=r"(code32[213]),
              "=r"(code32[214]),
              "=r"(code32[215])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 864];"
            : "=r"(code32[216]),
              "=r"(code32[217]),
              "=r"(code32[218]),
              "=r"(code32[219])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 880];"
            : "=r"(code32[220]),
              "=r"(code32[221]),
              "=r"(code32[222]),
              "=r"(code32[223])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 896];"
            : "=r"(code32[224]),
              "=r"(code32[225]),
              "=r"(code32[226]),
              "=r"(code32[227])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 912];"
            : "=r"(code32[228]),
              "=r"(code32[229]),
              "=r"(code32[230]),
              "=r"(code32[231])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 928];"
            : "=r"(code32[232]),
              "=r"(code32[233]),
              "=r"(code32[234]),
              "=r"(code32[235])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 944];"
            : "=r"(code32[236]),
              "=r"(code32[237]),
              "=r"(code32[238]),
              "=r"(code32[239])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 960];"
            : "=r"(code32[240]),
              "=r"(code32[241]),
              "=r"(code32[242]),
              "=r"(code32[243])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 976];"
            : "=r"(code32[244]),
              "=r"(code32[245]),
              "=r"(code32[246]),
              "=r"(code32[247])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 992];"
            : "=r"(code32[248]),
              "=r"(code32[249]),
              "=r"(code32[250]),
              "=r"(code32[251])
            : "l"(p));
        asm(LD_NC_V4 " {%0, %1, %2, %3}, [%4 + 1008];"
            : "=r"(code32[252]),
              "=r"(code32[253]),
              "=r"(code32[254]),
              "=r"(code32[255])
            : "l"(p));
    }
};

#endif // USE_AMD_ROCM

} // namespace gpu
} // namespace faiss
