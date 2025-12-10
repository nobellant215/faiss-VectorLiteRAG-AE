/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/IndexIVFFastScan.h>

#include <cassert>
#include <cinttypes>
#include <cstdio>
#include <set>

#include <thread>
#include <memory>

#include <faiss/IndexIVFPQ.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/LookupTableScaler.h>
#include <faiss/impl/pq4_fast_scan.h>
#include <faiss/impl/simd_result_handlers.h>
#include <faiss/invlists/BlockInvertedLists.h>
#include <faiss/utils/hamming.h>
#include <faiss/utils/quantize_lut.h>
#include <faiss/utils/utils.h>

#include <iostream>
#include <chrono>
#include <limits>

namespace faiss {

using namespace std;
using namespace simd_result_handlers;

/* junkyum */
static HotListCache OnGpuLists;
static vector<gpu::GpuResourcesProvider*> res;
static vector<vector<pair<string, double>>> stats;
static idx_t batch_no = 0;
static idx_t req_total = 0;
static double init_time = 0;
static int max_threads = omp_get_max_threads();

void gather_stats(int tId, const std::string& func_name, double time_taken) {
    stats[tId].emplace_back(make_pair(func_name, time_taken));
}

bool poll_gpu_search(atomic<bool>& gpu_done) {
        while (!gpu_done.load()) {
            // sleep for a while to avoid busy waiting
            auto wait_for_gpu = []() {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            };
            std::thread wait_thread(wait_for_gpu);
            wait_thread.join();
        }
        return true;
}

inline size_t roundup(size_t a, size_t b) {
    return (a + b - 1) / b * b;
}

IndexIVFFastScan::IndexIVFFastScan(
        Index* quantizer,
        size_t d,
        size_t nlist,
        size_t code_size,
        MetricType metric)
        : IndexIVF(quantizer, d, nlist, code_size, metric) {
    // unlike other indexes, we prefer no residuals for performance reasons.
    by_residual = false;
    FAISS_THROW_IF_NOT(metric == METRIC_L2 || metric == METRIC_INNER_PRODUCT);
}

IndexIVFFastScan::IndexIVFFastScan() {
    bbs = 0;
    M2 = 0;
    is_trained = false;
    by_residual = false;
}

void IndexIVFFastScan::init_fastscan(
        size_t M,
        size_t nbits_2,
        size_t nlist,
        MetricType /* metric */,
        int bbs_2) {
    FAISS_THROW_IF_NOT(bbs_2 % 32 == 0);
    FAISS_THROW_IF_NOT(nbits_2 == 4);

    this->M = M;
    this->nbits = nbits_2;
    this->bbs = bbs_2;
    ksub = (1 << nbits_2);
    M2 = roundup(M, 2);
    code_size = M2 / 2;

    is_trained = false;
    replace_invlists(new BlockInvertedLists(nlist, get_CodePacker()), true);
    max_threads = omp_get_max_threads();
    printf("[VLITE-FAISS] Max Threads: %d\n", max_threads);
}

void IndexIVFFastScan::init_code_packer() {
    auto bil = dynamic_cast<BlockInvertedLists*>(invlists);
    FAISS_THROW_IF_NOT(bil);
    delete bil->packer; // in case there was one before
    bil->packer = get_CodePacker();
}

void IndexIVFFastScan::set_gpu_index(string gpu_index_path, string cache_dir, bool collect_breakdown) {
    printf("[VLITE-FAISS] Max Threads: %d\n", max_threads);
    this->collect_breakdown = collect_breakdown;
    // Initialize cache
    gpu_index_set = true;
    int cache_size = OnGpuLists.n;

    printf("[VLITE-FAISS] Partitioned Index File: %s\n", (cache_dir).c_str());
    double t0 = omp_get_wtime();
    OnGpuLists.initialize_cache(cache_dir);
    double t1 = omp_get_wtime();
    printf("[VLITE-FAISS] Partitioned Index initialized with %d entries in %.2f seconds\n", OnGpuLists.n, t1 - t0);

    if (cache_size != OnGpuLists.n) {
        if (gpu_index) {
            delete gpu_index;
            gpu_index = nullptr;
        }

        // Initialize GPU Index
        // todo : make this configurable without rebuilding every time
        int dev_count;
        cudaGetDeviceCount(&dev_count);
        dev_count = OnGpuLists.n > 0 ? dev_count : 0;

        if (OnGpuLists.n > 0 && dev_count > 0) {
            printf("[VLITE-FAISS] Loading GPU Index from %s\n", gpu_index_path.c_str());

            res.resize(dev_count);
            std::vector<int> devs(dev_count);

            for (int i = 0; i < dev_count; i++) {
                // Different stream
                cudaSetDevice(i);
                // cudaStream_t faissStream;
                // cudaStreamCreate(&faissStream);
                // cudaStreamCreateWithPriority(&faissStream, cudaStreamNonBlocking, 10);
                gpu::StandardGpuResources* gpu_rsrc = new gpu::StandardGpuResources();
                gpu_rsrc->setTempMemory(512 * 1024 * 1024);
                // gpu_rsrc->setDefaultStream(i, faissStream);
                res[i] = gpu_rsrc;
                devs[i] = i;
            }

            gpu::GpuMultipleClonerOptions options = {
                .shard = true,
                .shard_type = 5,
                .common_ivf_quantizer = true,
            };
            dynamic_cast<gpu::GpuClonerOptions&>(options).indicesOptions = gpu::INDICES_32_BIT;
            dynamic_cast<gpu::GpuClonerOptions&>(options).useFloat16 = true;
            dynamic_cast<gpu::GpuClonerOptions&>(options).usePrecomputed = false;
            dynamic_cast<gpu::GpuClonerOptions&>(options).verbose = true;
            dynamic_cast<gpu::GpuClonerOptions&>(options).allowCpuCoarseQuantizer = true;

            const Index* ipq_index = read_index(gpu_index_path.c_str());
            gpu_index = 
                index_cpu_to_gpu_multiple(res, devs, ipq_index, &options, &OnGpuLists);
            printf("[VLITE-FAISS] GPU Index initialized\n");
        }
    }
}

void IndexIVFFastScan::disable_gpu_index() {
    if (gpu_index) {
        if (res.size() > 0) {
            for (auto r : res) {
                dynamic_cast<gpu::StandardGpuResources*>(r)->noTempMemory();
                delete r;
            }
            res.clear();
        }
        printf("[VLITE-FAISS] Freeing GPU Resource\n");
        gpu_index->reset();
        delete gpu_index;
        gpu_index = nullptr;
    }
    OnGpuLists.clear_cache();
    gpu_index_set = false;
}

IndexIVFFastScan::~IndexIVFFastScan() = default;

/*********************************************************
 * Code management functions
 *********************************************************/

void IndexIVFFastScan::add_with_ids(
        idx_t n,
        const float* x,
        const idx_t* xids) {
    FAISS_THROW_IF_NOT(is_trained);

    // do some blocking to avoid excessive allocs
    constexpr idx_t bs = 65536;
    if (n > bs) {
        double t0 = getmillisecs();
        for (idx_t i0 = 0; i0 < n; i0 += bs) {
            idx_t i1 = std::min(n, i0 + bs);
            if (verbose) {
                double t1 = getmillisecs();
                double elapsed_time = (t1 - t0) / 1000;
                double total_time = 0;
                if (i0 != 0) {
                    total_time = elapsed_time / i0 * n;
                }
                size_t mem = get_mem_usage_kb() / (1 << 10);

                printf("IndexIVFFastScan::add_with_ids %zd/%zd, time %.2f/%.2f, RSS %zdMB\n",
                       size_t(i1),
                       size_t(n),
                       elapsed_time,
                       total_time,
                       mem);
            }
            add_with_ids(i1 - i0, x + i0 * d, xids ? xids + i0 : nullptr);
        }
        return;
    }
    InterruptCallback::check();

    direct_map.check_can_add(xids);
    unique_ptr<idx_t[]> idx(new idx_t[n]);
    quantizer->assign(n, x, idx.get());

    AlignedTable<uint8_t> flat_codes(n * code_size);
    encode_vectors(n, x, idx.get(), flat_codes.get());

    DirectMapAdd dm_adder(direct_map, n, xids);
    BlockInvertedLists* bil = dynamic_cast<BlockInvertedLists*>(invlists);
    FAISS_THROW_IF_NOT_MSG(bil, "only block inverted lists supported");

    // prepare batches
    vector<idx_t> order(n);
    for (idx_t i = 0; i < n; i++) {
        order[i] = i;
    }

    // TODO should not need stable
    stable_sort(order.begin(), order.end(), [&idx](idx_t a, idx_t b) {
        return idx[a] < idx[b];
    });

    // TODO parallelize
    idx_t i0 = 0;
    while (i0 < n) {
        idx_t list_no = idx[order[i0]];
        idx_t i1 = i0 + 1;
        while (i1 < n && idx[order[i1]] == list_no) {
            i1++;
        }

        if (list_no == -1) {
            i0 = i1;
            continue;
        }

        // make linear array
        AlignedTable<uint8_t> list_codes((i1 - i0) * code_size);
        size_t list_size = bil->list_size(list_no);

        bil->resize(list_no, list_size + i1 - i0);

        for (idx_t i = i0; i < i1; i++) {
            size_t ofs = list_size + i - i0;
            idx_t id = xids ? xids[order[i]] : ntotal + order[i];
            dm_adder.add(order[i], list_no, ofs);
            bil->ids[list_no][ofs] = id;
            memcpy(list_codes.data() + (i - i0) * code_size,
                   flat_codes.data() + order[i] * code_size,
                   code_size);
        }
        pq4_pack_codes_range(
                list_codes.data(),
                M,
                list_size,
                list_size + i1 - i0,
                bbs,
                M2,
                bil->codes[list_no].data());
        i0 = i1;
    }
    ntotal += n;
}

CodePacker* IndexIVFFastScan::get_CodePacker() const {
    return new CodePackerPQ4(M, bbs);
}

/*********************************************************
 * search
 *********************************************************/

namespace {

template <class C, typename dis_t>
void estimators_from_tables_generic(
        const IndexIVFFastScan& index,
        const uint8_t* codes,
        size_t ncodes,
        const dis_t* dis_table,
        const int64_t* ids,
        float bias,
        size_t k,
        typename C::T* heap_dis,
        int64_t* heap_ids,
        const NormTableScaler* scaler) {
    using accu_t = typename C::T;
    size_t nscale = scaler ? scaler->nscale : 0;
    for (size_t j = 0; j < ncodes; ++j) {
        BitstringReader bsr(codes + j * index.code_size, index.code_size);
        accu_t dis = bias;
        const dis_t* __restrict dt = dis_table;

        for (size_t m = 0; m < index.M - nscale; m++) {
            uint64_t c = bsr.read(index.nbits);
            dis += dt[c];
            dt += index.ksub;
        }

        if (scaler) {
            for (size_t m = 0; m < nscale; m++) {
                uint64_t c = bsr.read(index.nbits);
                dis += scaler->scale_one(dt[c]);
                dt += index.ksub;
            }
        }

        if (C::cmp(heap_dis[0], dis)) {
            heap_pop<C>(k, heap_dis, heap_ids);
            heap_push<C>(k, heap_dis, heap_ids, dis, ids[j]);
        }
    }
}

using namespace quantize_lut;

} // anonymous namespace

/*********************************************************
 * Look-Up Table functions
 *********************************************************/

void IndexIVFFastScan::compute_LUT_uint8(
        size_t n,
        const float* x,
        const CoarseQuantized& cq,
        AlignedTable<uint8_t>& dis_tables,
        AlignedTable<uint16_t>& biases,
        float* normalizers) const {
    AlignedTable<float> dis_tables_float;
    AlignedTable<float> biases_float;

    size_t tId = omp_get_thread_num();
    vector<vector<pair<string, double>>> inner_stats;
    inner_stats.resize(omp_get_max_threads());

    // size_t pre_mem = get_mem_usage_kb();
    double t0 = omp_get_wtime(); 
    compute_LUT(n, x, cq, dis_tables_float, biases_float, &inner_stats);
    double t1 = omp_get_wtime();
    // size_t post_mem = get_mem_usage_kb();
    // printf("tId[%d] Compute LUT Memory Usage: %zdMB\n", tId, (post_mem - pre_mem) >> 10);
    gather_stats(tId, string(__func__) + ".compute_LUT", t1 - t0);

    size_t nprobe = cq.nprobe;
    bool lut_is_3d = lookup_table_is_3d();
    size_t dim123 = ksub * M;
    size_t dim123_2 = ksub * M2;

    /* original code
    if (lut_is_3d) {
        dim123 *= nprobe;
        dim123_2 *= nprobe;
    }
    dis_tables.resize(n * dim123_2);
    if (biases_float.get()) {
        biases.resize(n * nprobe);
    }
    */

    // Junkyum
    if (lut_is_3d) {
        dis_tables.resize((cq.prefix_sum_nprobe[n] - cq.prefix_sum_nprobe[0]) * dim123_2);
        if (biases_float.get()) {
            biases.resize((cq.prefix_sum_nprobe[n] - cq.prefix_sum_nprobe[0]) * nprobe);
        }
    } else {
        dis_tables.resize(n * dim123_2);
        if (biases_float.get()) {
            biases.resize(n * nprobe);
        }
    }

    vector<double> quant_lut(omp_get_max_threads(), 0);
    // OMP for MSVC requires i to have signed integral type
#pragma omp parallel for if (n > 100)
    for (int64_t i = 0; i < n; i++) {
        t0 = omp_get_wtime();
        const float* t_in = dis_tables_float.get() + dim123 * (cq.prefix_sum_nprobe[i] - cq.prefix_sum_nprobe[0]); // i * dim123;
        const float* b_in = nullptr;
        uint8_t* t_out = dis_tables.get() + dim123_2 * (cq.prefix_sum_nprobe[i] - cq.prefix_sum_nprobe[0]); // i * dim123_2;
        uint16_t* b_out = nullptr;
        if (biases_float.get()) {
            b_in = biases_float.get() + (cq.prefix_sum_nprobe[i] - cq.prefix_sum_nprobe[0]); // i * nprobe;
            b_out = biases.get() + (cq.prefix_sum_nprobe[i] - cq.prefix_sum_nprobe[0]); // i * nprobe;
        }

        quantize_LUT_and_bias(
                cq.eff_nprobe[i],
                M,
                ksub,
                lut_is_3d,
                t_in,
                b_in,
                t_out,
                M2,
                b_out,
                normalizers + 2 * i,
                normalizers + 2 * i + 1);
        t1 = omp_get_wtime();
        quant_lut[tId] += t1 - t0;
    }
    gather_stats(tId, string(__func__) + ".quantize_LUT_and_bias", quant_lut[tId]);
}

/*********************************************************
 * Search functions
 *********************************************************/

void IndexIVFFastScan::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params_in) const {
    const IVFSearchParameters* params = nullptr;
    if (params_in) {
        params = dynamic_cast<const IVFSearchParameters*>(params_in);
        FAISS_THROW_IF_NOT_MSG(
                params, "IndexIVFFastScan params have incorrect type");
    }

    search_preassigned(
            n, x, k, nullptr, nullptr, distances, labels, false, params);
}

void IndexIVFFastScan::search_preassigned(
        idx_t n,
        const float* x,
        idx_t k,
        const idx_t* assign,
        const float* centroid_dis,
        float* distances,
        idx_t* labels,
        bool store_pairs,
        const IVFSearchParameters* params,
        IndexIVFStats* ivf_stats) const {
    size_t nprobe = this->nprobe;
    if (params) {
        FAISS_THROW_IF_NOT(params->max_codes == 0);
        nprobe = params->nprobe;
    }

    // Since we may only run search_preassigned stats are initialized here
    stats.clear();
    stats.resize(omp_get_max_threads());
    init_time = omp_get_wtime();
    
    int tId = omp_get_thread_num();

    FAISS_THROW_IF_NOT_MSG(
            !store_pairs, "store_pairs not supported for this index");
    FAISS_THROW_IF_NOT_MSG(!ivf_stats, "stats not supported for this index");
    FAISS_THROW_IF_NOT(k > 0);

    double t0 = omp_get_wtime();
    const CoarseQuantized cq = {nprobe, centroid_dis, assign};
    search_dispatch_implem(n, x, k, distances, labels, cq, nullptr, params);
    double t1 = omp_get_wtime();
    gather_stats(tId, string(__func__) + ".search_dispatch_implem", t1 - t0);

    // Collect stats
    if (collect_breakdown) {
        std::unordered_map<string, double> max;
        std::unordered_map<string, double> sum;

        int num_recorded_func = stats[0].size();
        for (int funcId = 0; funcId < num_recorded_func; funcId++) {
            for (int threadId = 0; threadId < omp_get_max_threads(); threadId++) {
                if (stats[threadId].size() > funcId) {
                    string func_name = stats[threadId][funcId].first;
                    double time_stat = stats[threadId][funcId].second;
                    if (max.find(func_name) == max.end()) {
                        max[func_name] = 0;
                        sum[func_name] = 0;
                    }
                    max[func_name] = std::max(max[func_name], time_stat);
                    sum[func_name] += time_stat;
                }
            }
        }

        for (auto it = max.begin(); it != max.end(); it++) {
            string func_name = it->first;
            if (func_name == "search_dispatch_implem.quantize") {
                distances[0] = float(it->second);
            } else if (func_name == "compute_LUT_uint8.compute_LUT") {
                distances[1] = float(it->second);
            } else if (func_name == "compute_LUT_uint8.quantize_LUT_and_bias") {
                distances[2] = float(it->second);
            } else if (func_name == "search_implem_12.pq4_pack_lut" || func_name == "search_implem_12g.pq4_pack_lut") {
                distances[3] = float(it->second);
            } else if (func_name == "search_implem_12.sort_qc_lists" || func_name == "search_implem_12g.sort_qc_lists") {
                distances[4] = float(it->second);
            } else if (func_name == "search_implem_12.pq4_accumulate_loop_qbs" || func_name == "search_implem_12g.pq4_accumulate_loop_qbs" ) {
                distances[5] = float(it->second);
            }

            if (verbose_dispatch)
                printf("[VLITE-FAISS] %-42s | avg: %.4f | max: %.4f\n", it->first.c_str(), sum[func_name] / omp_get_max_threads(), it->second);
        }
    }
    batch_no++;
    req_total += n;
}

void IndexIVFFastScan::range_search(
        idx_t n,
        const float* x,
        float radius,
        RangeSearchResult* result,
        const SearchParameters* params_in) const {
    size_t nprobe = this->nprobe;
    const IVFSearchParameters* params = nullptr;
    if (params_in) {
        params = dynamic_cast<const IVFSearchParameters*>(params_in);
        FAISS_THROW_IF_NOT_MSG(
                params, "IndexIVFFastScan params have incorrect type");
        nprobe = params->nprobe;
    }

    const CoarseQuantized cq = {nprobe, nullptr, nullptr};
    range_search_dispatch_implem(n, x, radius, *result, cq, nullptr, params);
}

namespace {

template <class C>
ResultHandlerCompare<C, true>* make_knn_handler_fixC(
        int impl,
        idx_t n,
        idx_t k,
        float* distances,
        idx_t* labels,
        const IDSelector* sel) {
    using HeapHC = HeapHandler<C, true>;
    using ReservoirHC = ReservoirHandler<C, true>;
    using SingleResultHC = SingleResultHandler<C, true>;

    if (k == 1) {
        return new SingleResultHC(n, 0, distances, labels, sel);
    } else if (impl % 2 == 0) {
        return new HeapHC(n, 0, k, distances, labels, sel);
    } else /* if (impl % 2 == 1) */ {
        return new ReservoirHC(n, 0, k, 2 * k, distances, labels, sel);
    }
}

SIMDResultHandlerToFloat* make_knn_handler(
        bool is_max,
        int impl,
        idx_t n,
        idx_t k,
        float* distances,
        idx_t* labels,
        const IDSelector* sel) {
    if (is_max) {
        return make_knn_handler_fixC<CMax<uint16_t, int64_t>>(
                impl, n, k, distances, labels, sel);
    } else {
        return make_knn_handler_fixC<CMin<uint16_t, int64_t>>(
                impl, n, k, distances, labels, sel);
    }
}

using CoarseQuantized = IndexIVFFastScan::CoarseQuantized;

struct CoarseQuantizedWithBuffer : CoarseQuantized {
    explicit CoarseQuantizedWithBuffer(const CoarseQuantized& cq)
            : CoarseQuantized(cq) { }

    explicit CoarseQuantizedWithBuffer(const CoarseQuantized& cq, size_t n)
            : CoarseQuantized(cq) {
                ids_buffer.resize(n * nprobe);
                dis_buffer.resize(n * nprobe);
                gpu_ids_buffer.resize(n * nprobe);
                gpu_dis_buffer.resize(n * nprobe);
                eff_nprobe_buffer.resize(n, 0);
                prefix_sum_nprobe_buffer.resize(n + 1, 0);

                if (ids != nullptr) {
                    ids_buffer.assign(ids, ids + n * nprobe);
                    dis_buffer.assign(dis, dis + n * nprobe);
                    eff_nprobe_buffer.assign(n, nprobe);
                    prefix_sum_nprobe_buffer[0] = 0;
                    for (size_t i = 0; i < n; i++) {
                        prefix_sum_nprobe_buffer[i + 1] = prefix_sum_nprobe_buffer[i] + eff_nprobe_buffer[i];
                    }
                    if (prefix_sum_nprobe == nullptr) {
                        prefix_sum_nprobe = prefix_sum_nprobe_buffer.data();
                        eff_nprobe = eff_nprobe_buffer.data();
                    }
                }
            }

    bool done() const {
        return ids != nullptr;
    }

    vector<idx_t> ids_buffer;
    vector<float> dis_buffer;
    vector<idx_t> gpu_ids_buffer;
    vector<float> gpu_dis_buffer;
    vector<idx_t> eff_nprobe_buffer;
    vector<idx_t> prefix_sum_nprobe_buffer;

    idx_t quantize(
            const Index* quantizer,
            idx_t n,
            const float* x,
            const SearchParameters* quantizer_params) {
        dis_buffer.resize(nprobe * n);
        ids_buffer.resize(nprobe * n);
        // eff_nprobe_buffer.resize(n, 0);  // Debugging : Run this when you want to run search only on cached lists
        eff_nprobe_buffer.resize(n, nprobe);
        prefix_sum_nprobe_buffer.resize(n + 1, 0);
        quantizer->search(
                n,
                x,
                nprobe,
                dis_buffer.data(),
                ids_buffer.data(),
                quantizer_params);

        double t0 = omp_get_wtime();
/* junkyum */
// If the list is cached, remove it from the buffer
// Resulting dis and ids now have non-uniform length
        vector<float> new_dis_buffer;
        vector<idx_t> new_ids_buffer;
        new_dis_buffer.reserve(dis_buffer.size());
        new_ids_buffer.reserve(ids_buffer.size());
        gpu_dis_buffer.reserve(n * nprobe);
        gpu_ids_buffer.reserve(n * nprobe);

        vector<vector<float>> dis_buffer_per_query(n);
        vector<vector<idx_t>> ids_buffer_per_query(n);
        vector<vector<float>> gpu_dis_buffer_per_query(n);
        vector<vector<idx_t>> gpu_ids_buffer_per_query(n);
        for (int i = 0; i < n; i++) {
            dis_buffer_per_query[i].reserve(nprobe);
            ids_buffer_per_query[i].reserve(nprobe);
            gpu_dis_buffer_per_query[i].reserve(nprobe);
            gpu_ids_buffer_per_query[i].reserve(nprobe);
        }

        // skip routing if no GPU index or no cached lists
        if (!gpu_index || OnGpuLists.n == 0) {
            for (int i = 0; i < n; i++) {
                prefix_sum_nprobe_buffer[i + 1] = prefix_sum_nprobe_buffer[i] + eff_nprobe_buffer[i];
            }

            dis = dis_buffer.data();
            ids = ids_buffer.data();
            gpu_dis = gpu_dis_buffer.data();
            gpu_ids = gpu_ids_buffer.data();
            eff_nprobe = eff_nprobe_buffer.data();
            prefix_sum_nprobe = prefix_sum_nprobe_buffer.data();
            return nprobe;
        }

#pragma omp parallel
{
        #pragma omp for
        for (int qid = 0; qid < n; qid++) {
            for (int ij = 0; ij < nprobe; ij++) {
                int idx = qid * nprobe + ij;
                if (!OnGpuLists.probe_cache(ids_buffer[idx])) {
                    dis_buffer_per_query[qid].push_back(dis_buffer[idx]);
                    ids_buffer_per_query[qid].push_back(ids_buffer[idx]);
                    if (ids_buffer[idx] == -1) {
                        printf("Unassinged list found\n");
                        #pragma omp atomic
                        eff_nprobe_buffer[qid]--;
                    }
                } else {
                    gpu_dis_buffer_per_query[qid].push_back(dis_buffer[idx]);
                    gpu_ids_buffer_per_query[qid].push_back(
                        OnGpuLists.mapping_table[static_cast<int32_t>(ids_buffer[idx])]);
                    #pragma omp atomic
                    eff_nprobe_buffer[qid] -= 1;
                }
            }
            while (gpu_dis_buffer_per_query[qid].size() < 3072) {
                gpu_dis_buffer_per_query[qid].push_back(0);
                gpu_ids_buffer_per_query[qid].push_back(-1);
            }
        }
        // Debugging : Run this when you want to run search only on cached lists
        // for (int qid = 0; qid < n; qid++) { 
        //     for (int ij = 0; ij < nprobe; ij++) {
        //         int idx = qid * nprobe + ij;
        //         if (OnGpuLists.probe_cache(ids_buffer[idx])) {
        //             dis_buffer_per_query[qid].push_back(dis_buffer[idx]);
        //             ids_buffer_per_query[qid].push_back(ids_buffer[idx]);
        //             #pragma omp atomic
        //             eff_nprobe_buffer[qid]++;
        //             #pragma omp atomic
        //         }
        //     }
        // }

}
        for (int i = 0; i < n; i++) {
            new_dis_buffer.insert(new_dis_buffer.end(),
                                dis_buffer_per_query[i].begin(),
                                dis_buffer_per_query[i].end());
            new_ids_buffer.insert(new_ids_buffer.end(),
                                ids_buffer_per_query[i].begin(),
                                ids_buffer_per_query[i].end());
            gpu_dis_buffer.insert(gpu_dis_buffer.end(),
                                gpu_dis_buffer_per_query[i].begin(),
                                gpu_dis_buffer_per_query[i].end());
            gpu_ids_buffer.insert(gpu_ids_buffer.end(),
                                gpu_ids_buffer_per_query[i].begin(),
                                gpu_ids_buffer_per_query[i].end());
        }
        // Replace old buffers with compacted ones
        dis_buffer.swap(new_dis_buffer);
        ids_buffer.swap(new_ids_buffer);

        idx_t min_eff_nprobe = nprobe;
        for (int i = 0; i < n; i++) {
            prefix_sum_nprobe_buffer[i + 1] = prefix_sum_nprobe_buffer[i] + eff_nprobe_buffer[i];
            min_eff_nprobe = std::min(min_eff_nprobe, eff_nprobe_buffer[i]);
        }

        dis = dis_buffer.data();
        ids = ids_buffer.data();
        gpu_dis = gpu_dis_buffer.data();
        gpu_ids = gpu_ids_buffer.data();
        eff_nprobe = eff_nprobe_buffer.data();
        prefix_sum_nprobe = prefix_sum_nprobe_buffer.data();
        double t1 = omp_get_wtime();
        return min_eff_nprobe;
    }
};

struct CoarseQuantizedSlice : CoarseQuantizedWithBuffer {
    size_t i0, i1;
    CoarseQuantizedSlice(const CoarseQuantized& cq, size_t i0, size_t i1)
            : CoarseQuantizedWithBuffer(cq), i0(i0), i1(i1) {
        if (done()) {
            eff_nprobe += i0;
            prefix_sum_nprobe += i0;
            dis += prefix_sum_nprobe[0];
            ids += prefix_sum_nprobe[0];
        }
    }

    void quantize_slice(
            const Index* quantizer,
            const float* x,
            const SearchParameters* quantizer_params) {
        quantize(quantizer, i1 - i0, x + quantizer->d * i0, quantizer_params);
    }
};

int compute_search_nslice(
        const IndexIVFFastScan* index,
        size_t n,
        size_t nprobe) {
    int nslice;
    if (n <= omp_get_max_threads()) {
        nslice = n;
    } else if (index->lookup_table_is_3d()) {
        // make sure we don't make too big LUT tables
        size_t lut_size_per_query = index->M * index->ksub * nprobe *
                (sizeof(float) + sizeof(uint8_t));
        size_t max_lut_size = precomputed_table_max_bytes;
        // how many queries we can handle within mem budget
        size_t nq_ok = std::max(max_lut_size / lut_size_per_query, size_t(1));
        nslice = roundup(
                std::max(size_t(n / nq_ok), size_t(1)), omp_get_max_threads());
    } else {
        // LUTs unlikely to be a limiting factor
        nslice = omp_get_max_threads();
    }
    return nslice;
}

} // namespace

void IndexIVFFastScan::search_dispatch_implem(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const CoarseQuantized& cq_in,
        const NormTableScaler* scaler,
        const IVFSearchParameters* params) const {

    int tId = omp_get_thread_num();
    double t0 = omp_get_wtime();

    const idx_t nprobe = params ? params->nprobe : this->nprobe;
    const IDSelector* sel = (params) ? params->sel : nullptr;
    const SearchParameters* quantizer_params =
            params ? params->quantizer_params : nullptr;

    bool is_max = !is_similarity_metric(metric_type);
    using RH = SIMDResultHandlerToFloat;

    if (n == 0) {
        return;
    }

    // actual implementation used
    int impl = implem;

    if (impl == 0) {
        if (bbs == 32) {
            impl = 12;
        } else {
            impl = 10;
        }
        if (k > 20) { // use reservoir rather than heap
            impl++;
        }
    }

    bool multiple_threads =
            ((n > 1 && impl >= 10 && impl <= 13) || impl == 22) && omp_get_max_threads() > 1;
    if (impl >= 100) {
        multiple_threads = false;
        impl -= 100;
    }

    CoarseQuantizedWithBuffer cq(cq_in);
    if (cq_in.dis) {
        cq = CoarseQuantizedWithBuffer(cq_in, n);
    }
    cq.nprobe = nprobe;
    idx_t min_eff_nprobe = 0;
    double t1 = omp_get_wtime();

    if (!cq.done()) { //&& !multiple_threads) {
        // we do the coarse quantization here execpt when search is
        // sliced over threads (then it is more efficient to have each thread do
        // its own coarse quantization)
        min_eff_nprobe = cq.quantize(quantizer, n, x, quantizer_params);
        invlists->prefetch_lists(cq.ids, n * cq.nprobe);
        double t2 = omp_get_wtime();
        gather_stats(tId, string(__func__) + ".quantize", t2 - t1);
    }

    // GPU Search Invoked Here.
    atomic<bool> gpu_done(false);
    vector<float> gpu_distance(n * k);
    vector<idx_t> gpu_labels(n * k);
    auto conditional_gpu_search = [&](int n, int min_eff_nprobe) {
        if (OnGpuLists.n > 0 && gpu_index_set) {
            idx_t gpu_nprobe = nprobe - min_eff_nprobe > 4096 ? 4096 : nprobe - min_eff_nprobe;
            if (gpu_nprobe == 0) gpu_nprobe = 1;
            if (dynamic_cast<gpu::GpuIndexIVFPQ*>(gpu_index) != nullptr) {
                dynamic_cast<gpu::GpuIndexIVFPQ*>(gpu_index)->nprobe = gpu_nprobe;
            } else if (dynamic_cast<IndexShardsIVF*>(gpu_index) != nullptr) {
                IndexShardsIVF* shards_index = dynamic_cast<IndexShardsIVF*>(gpu_index);
                for (int s = 0; s < shards_index->count(); s++)
                    dynamic_cast<IndexIVFInterface*>(shards_index->at(s))->nprobe = gpu_nprobe;
            }
            auto t0 = omp_get_wtime();
            dynamic_cast<IndexShardsIVF*>(gpu_index)->search_preassigned_(n, x, k, cq.gpu_dis, cq.gpu_ids, gpu_distance.data(), gpu_labels.data());
            auto t1 = omp_get_wtime();
            if (verbose_dispatch)
                printf("[VLITE-FAISS] GPU search.search_preassigned(np=%d): %.4f. (from init: %.4f)\n", gpu_nprobe, t1 - t0, t1 - init_time);
            gpu_done = true;
        }
    };
    std::thread gpu_search_thread(conditional_gpu_search, n, min_eff_nprobe);

    if (impl == 1) {
        if (is_max) {
            search_implem_1<CMax<float, int64_t>>(
                    n, x, k, distances, labels, cq, scaler, params);
        } else {
            search_implem_1<CMin<float, int64_t>>(
                    n, x, k, distances, labels, cq, scaler, params);
        }
    } else if (impl == 2) {
        if (is_max) {
            search_implem_2<CMax<uint16_t, int64_t>>(
                    n, x, k, distances, labels, cq, scaler, params);
        } else {
            search_implem_2<CMin<uint16_t, int64_t>>(
                    n, x, k, distances, labels, cq, scaler, params);
        }
    } else if (impl >= 10 && impl <= 15) {
        size_t ndis = 0, nlist_visited = 0;

        if (!multiple_threads) {
            // clang-format off
            if (impl == 12 || impl == 13) {
                unique_ptr<RH> handler(
                    make_knn_handler(
                        is_max, 
                        impl, 
                        n, 
                        k, 
                        distances, 
                        labels, sel
                    )
                );
                if (OnGpuLists.n > 0 && gpu_index_set)
                    search_implem_12g(
                        n, n, 0, k, x, *handler.get(),
                        cq, &ndis, &nlist_visited, scaler, 
                        gpu_done, gpu_distance.data(), gpu_labels.data(),
                        params);
                else
                    search_implem_12(
                        n, x, k, 0, n, *handler.get(),
                        cq, &ndis, &nlist_visited, scaler, params);
            } else if (impl == 14 || impl == 15) {
                t0 = omp_get_wtime();
                search_implem_14(
                        n, x, k, distances, labels,
                        cq, impl, scaler, params);
                t1 = omp_get_wtime();
                gather_stats(tId, string(__func__) + ".search_implem_14", t1 - t0);
            } else {
                unique_ptr<RH> handler(
                    make_knn_handler(
                        is_max, 
                        impl, 
                        n, 
                        k, 
                        distances, 
                        labels,
                        sel
                    )
                );
                search_implem_10(
                        n, x, *handler.get(), cq,
                        &ndis, &nlist_visited, scaler, params);
            }
            // clang-format on
        } else {
            // explicitly slice over threads
            int nslice = compute_search_nslice(this, n, cq.nprobe);
            if (impl == 14 || impl == 15) {
                // this might require slicing if there are too
                // many queries (for now we keep this simple)
                search_implem_14(
                        n, x, k, distances, labels, cq, impl, scaler, params);
            } else {
                int omp_num = omp_get_max_threads();
                vector<double> tot_qc(omp_num, 0);
                vector<double> tot_search(omp_num, 0);
                bool sliced_qc = false;
                double ts = omp_get_wtime();
#pragma omp parallel for reduction(+ : ndis, nlist_visited)
                for (int slice = 0; slice < nslice; slice++) {
                    int tid = omp_get_thread_num();
                    double t0 = omp_get_wtime();
                    idx_t i0 = n * slice / nslice;
                    idx_t i1 = n * (slice + 1) / nslice;
                    float* dis_i = distances + i0 * k;
                    idx_t* lab_i = labels + i0 * k;
                    CoarseQuantizedSlice cq_i(cq, i0, i1);
                    if (!cq_i.done()) {
                        cq_i.quantize_slice(quantizer, x, quantizer_params);
                        sliced_qc = true;
                    }
                    double t1 = omp_get_wtime();

                    unique_ptr<RH> handler(make_knn_handler(
                            is_max, impl, i1 - i0, k, dis_i, lab_i, sel));

                    // clang-format off
                    if (impl == 12 || impl == 13) {
                        if (OnGpuLists.n > 0 && gpu_index_set)
                            search_implem_12g(
                                i1 - i0, n, i0, k, x + i0 * d, *handler.get(),
                                cq_i, &ndis, &nlist_visited, scaler, 
                                gpu_done, gpu_distance.data() + i0 * k, gpu_labels.data() + i0 * k,
                                params);
                        else
                            search_implem_12(
                                    i1 - i0, x + i0 * d, k, i0, n, *handler.get(),
                                    cq_i, &ndis, &nlist_visited, scaler, params);
                    } else {
                        search_implem_10(
                                i1 - i0, x + i0 * d, *handler.get(),
                                cq_i, &ndis, &nlist_visited, scaler, params);
                    }
                    // clang-format on
                    double t2 = omp_get_wtime();

                    tot_qc[tid] += t1 - t0;
                    tot_search[tid] += t2 - t1;
                }
            double te = omp_get_wtime();

            for (int i = 0; i < omp_num; i++) {
                gather_stats(i, string(__func__) + ".sliced_qc", tot_qc[i]);
                gather_stats(i, string(__func__) + ".search_implem_12", tot_search[i]);
            }
            gather_stats(tId, string(__func__) + ".inner_loop", te - ts);
            }
        }
        indexIVF_stats.nq += n;
        indexIVF_stats.ndis += ndis;
        indexIVF_stats.nlist += nlist_visited;
    } else {
        FAISS_THROW_FMT("implem %d does not exist", implem);
    }
    gpu_search_thread.join();

    // deliver cq hit rates
    if (collect_breakdown) {
        for (int qid = 0; qid < n; qid++) {
            distances[qid * k + 9] = float(cq.eff_nprobe[qid]);
        }
    }
}

void IndexIVFFastScan::range_search_dispatch_implem(
        idx_t n,
        const float* x,
        float radius,
        RangeSearchResult& rres,
        const CoarseQuantized& cq_in,
        const NormTableScaler* scaler,
        const IVFSearchParameters* params) const {
    // const idx_t nprobe = params ? params->nprobe : this->nprobe;
    const IDSelector* sel = (params) ? params->sel : nullptr;
    const SearchParameters* quantizer_params =
            params ? params->quantizer_params : nullptr;

    bool is_max = !is_similarity_metric(metric_type);

    if (n == 0) {
        return;
    }

    // actual implementation used
    int impl = implem;

    if (impl == 0) {
        if (bbs == 32) {
            impl = 12;
        } else {
            impl = 10;
        }
    }

    CoarseQuantizedWithBuffer cq(cq_in);

    bool multiple_threads =
            n > 1 && impl >= 10 && impl <= 13 && omp_get_max_threads() > 1;
    if (impl >= 100) {
        multiple_threads = false;
        impl -= 100;
    }

    if (!multiple_threads && !cq.done()) {
        cq.quantize(quantizer, n, x, quantizer_params);
        invlists->prefetch_lists(cq.ids, n * cq.nprobe);
    }

    size_t ndis = 0, nlist_visited = 0;

    if (!multiple_threads) { // single thread
        unique_ptr<SIMDResultHandlerToFloat> handler;
        if (is_max) {
            handler.reset(new RangeHandler<CMax<uint16_t, int64_t>, true>(
                    rres, radius, 0, sel));
        } else {
            handler.reset(new RangeHandler<CMin<uint16_t, int64_t>, true>(
                    rres, radius, 0, sel));
        }
        if (impl == 12) {
            search_implem_12(
                    n, x, 1, 1, n, *handler.get(), cq, &ndis, &nlist_visited, scaler);
        } else if (impl == 10) {
            search_implem_10(
                    n, x, *handler.get(), cq, &ndis, &nlist_visited, scaler);
        } else {
            FAISS_THROW_FMT("Range search implem %d not implemented", impl);
        }
    } else {
        // explicitly slice over threads
        int nslice = compute_search_nslice(this, n, cq.nprobe);
#pragma omp parallel
        {
            RangeSearchPartialResult pres(&rres);

#pragma omp for reduction(+ : ndis, nlist_visited)
            for (int slice = 0; slice < nslice; slice++) {
                idx_t i0 = n * slice / nslice;
                idx_t i1 = n * (slice + 1) / nslice;
                CoarseQuantizedSlice cq_i(cq, i0, i1);
                if (!cq_i.done()) {
                    cq_i.quantize_slice(quantizer, x, quantizer_params);
                }
                unique_ptr<SIMDResultHandlerToFloat> handler;
                if (is_max) {
                    handler.reset(new PartialRangeHandler<
                                  CMax<uint16_t, int64_t>,
                                  true>(pres, radius, 0, i0, i1, sel));
                } else {
                    handler.reset(new PartialRangeHandler<
                                  CMin<uint16_t, int64_t>,
                                  true>(pres, radius, 0, i0, i1, sel));
                }

                if (impl == 12 || impl == 13) {
                    search_implem_12(
                            i1 - i0,
                            x + i0 * d,
                            1,
                            i0,
                            n,
                            *handler.get(),
                            cq_i,
                            &ndis,
                            &nlist_visited,
                            scaler,
                            params);
                } else {
                    search_implem_10(
                            i1 - i0,
                            x + i0 * d,
                            *handler.get(),
                            cq_i,
                            &ndis,
                            &nlist_visited,
                            scaler,
                            params);
                }
            }
            pres.finalize();
        }
    }

    indexIVF_stats.nq += n;
    indexIVF_stats.ndis += ndis;
    indexIVF_stats.nlist += nlist_visited;
}

template <class C>
void IndexIVFFastScan::search_implem_1(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const CoarseQuantized& cq,
        const NormTableScaler* scaler,
        const IVFSearchParameters* params) const {
    FAISS_THROW_IF_NOT(orig_invlists);

    size_t dim12 = ksub * M;
    AlignedTable<float> dis_tables;
    AlignedTable<float> biases;

    compute_LUT(n, x, cq, dis_tables, biases);

    bool single_LUT = !lookup_table_is_3d();

    size_t ndis = 0, nlist_visited = 0;
    size_t nprobe = cq.nprobe;
#pragma omp parallel for reduction(+ : ndis, nlist_visited)
    for (idx_t i = 0; i < n; i++) {
        int64_t* heap_ids = labels + i * k;
        float* heap_dis = distances + i * k;
        heap_heapify<C>(k, heap_dis, heap_ids);
        float* LUT = nullptr;

        if (single_LUT) {
            LUT = dis_tables.get() + i * dim12;
        }
        for (idx_t j = 0; j < nprobe; j++) {
            if (!single_LUT) {
                LUT = dis_tables.get() + (i * nprobe + j) * dim12;
            }
            idx_t list_no = cq.ids[i * nprobe + j];
            if (list_no < 0)
                continue;
            size_t ls = orig_invlists->list_size(list_no);
            if (ls == 0)
                continue;
            InvertedLists::ScopedCodes codes(orig_invlists, list_no);
            InvertedLists::ScopedIds ids(orig_invlists, list_no);

            float bias = biases.get() ? biases[i * nprobe + j] : 0;

            estimators_from_tables_generic<C>(
                    *this,
                    codes.get(),
                    ls,
                    LUT,
                    ids.get(),
                    bias,
                    k,
                    heap_dis,
                    heap_ids,
                    scaler);
            nlist_visited++;
            ndis++;
        }
        heap_reorder<C>(k, heap_dis, heap_ids);
    }
    indexIVF_stats.nq += n;
    indexIVF_stats.ndis += ndis;
    indexIVF_stats.nlist += nlist_visited;
}

template <class C>
void IndexIVFFastScan::search_implem_2(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const CoarseQuantized& cq,
        const NormTableScaler* scaler,
        const IVFSearchParameters* params) const {
    FAISS_THROW_IF_NOT(orig_invlists);

    size_t dim12 = ksub * M2;
    AlignedTable<uint8_t> dis_tables;
    AlignedTable<uint16_t> biases;
    unique_ptr<float[]> normalizers(new float[2 * n]);

    compute_LUT_uint8(n, x, cq, dis_tables, biases, normalizers.get());

    bool single_LUT = !lookup_table_is_3d();

    size_t ndis = 0, nlist_visited = 0;
    size_t nprobe = cq.nprobe;

#pragma omp parallel for reduction(+ : ndis, nlist_visited)
    for (idx_t i = 0; i < n; i++) {
        vector<uint16_t> tmp_dis(k);
        int64_t* heap_ids = labels + i * k;
        uint16_t* heap_dis = tmp_dis.data();
        heap_heapify<C>(k, heap_dis, heap_ids);
        const uint8_t* LUT = nullptr;

        if (single_LUT) {
            LUT = dis_tables.get() + i * dim12;
        }
        for (idx_t j = 0; j < nprobe; j++) {
            if (!single_LUT) {
                LUT = dis_tables.get() + (i * nprobe + j) * dim12;
            }
            idx_t list_no = cq.ids[i * nprobe + j];
            if (list_no < 0)
                continue;
            size_t ls = orig_invlists->list_size(list_no);
            if (ls == 0)
                continue;
            InvertedLists::ScopedCodes codes(orig_invlists, list_no);
            InvertedLists::ScopedIds ids(orig_invlists, list_no);

            uint16_t bias = biases.get() ? biases[i * nprobe + j] : 0;

            estimators_from_tables_generic<C>(
                    *this,
                    codes.get(),
                    ls,
                    LUT,
                    ids.get(),
                    bias,
                    k,
                    heap_dis,
                    heap_ids,
                    scaler);

            nlist_visited++;
            ndis += ls;
        }
        heap_reorder<C>(k, heap_dis, heap_ids);
        // convert distances to float
        {
            float one_a = 1 / normalizers[2 * i], b = normalizers[2 * i + 1];
            if (skip & 16) {
                one_a = 1;
                b = 0;
            }
            float* heap_dis_float = distances + i * k;
            for (int j = 0; j < k; j++) {
                heap_dis_float[j] = b + heap_dis[j] * one_a;
            }
        }
    }
    indexIVF_stats.nq += n;
    indexIVF_stats.ndis += ndis;
    indexIVF_stats.nlist += nlist_visited;
}

void IndexIVFFastScan::search_implem_10(
        idx_t n,
        const float* x,
        SIMDResultHandlerToFloat& handler,
        const CoarseQuantized& cq,
        size_t* ndis_out,
        size_t* nlist_out,
        const NormTableScaler* scaler,
        const IVFSearchParameters* params) const {
    size_t dim12 = ksub * M2;
    AlignedTable<uint8_t> dis_tables;
    AlignedTable<uint16_t> biases;
    unique_ptr<float[]> normalizers(new float[2 * n]);

    compute_LUT_uint8(n, x, cq, dis_tables, biases, normalizers.get());

    bool single_LUT = !lookup_table_is_3d();

    size_t ndis = 0;
    int qmap1[1];

    handler.q_map = qmap1;
    handler.begin(skip & 16 ? nullptr : normalizers.get());
    size_t nprobe = cq.nprobe;

    for (idx_t i = 0; i < n; i++) {
        const uint8_t* LUT = nullptr;
        qmap1[0] = i;

        if (single_LUT) {
            LUT = dis_tables.get() + i * dim12;
        }
        for (idx_t j = 0; j < nprobe; j++) {
            size_t ij = i * nprobe + j;
            if (!single_LUT) {
                LUT = dis_tables.get() + ij * dim12;
            }
            if (biases.get()) {
                handler.dbias = biases.get() + ij;
            }

            idx_t list_no = cq.ids[ij];
            if (list_no < 0) {
                continue;
            }
            size_t ls = invlists->list_size(list_no);
            if (ls == 0) {
                continue;
            }

            InvertedLists::ScopedCodes codes(invlists, list_no);
            InvertedLists::ScopedIds ids(invlists, list_no);

            handler.ntotal = ls;
            handler.id_map = ids.get();

            pq4_accumulate_loop(
                    1,
                    roundup(ls, bbs),
                    bbs,
                    M2,
                    codes.get(),
                    LUT,
                    handler,
                    scaler);

            ndis++;
        }
    }

    handler.end();
    *ndis_out = ndis;
    *nlist_out = nlist;
}

void IndexIVFFastScan::search_implem_12(
        idx_t n,
        const float* x,
        idx_t k,
        idx_t offset,
        idx_t nb,
        SIMDResultHandlerToFloat& handler,
        const CoarseQuantized& cq,
        size_t* ndis_out,
        size_t* nlist_out,
        const NormTableScaler* scaler,
        const IVFSearchParameters* params) const {
    
    size_t tId = omp_get_thread_num();

    if (n == 0) { // does not work well with reservoir
        return;
    }
    FAISS_THROW_IF_NOT(bbs == 32);

    size_t dim12 = ksub * M2;
    AlignedTable<uint8_t> dis_tables;
    AlignedTable<uint16_t> biases;
    unique_ptr<float[]> normalizers(new float[2 * n]);

    // size_t pre_mem = get_mem_usage_kb();
    double t0 = omp_get_wtime();
    compute_LUT_uint8(n, x, cq, dis_tables, biases, normalizers.get());
    double t1 = omp_get_wtime();
    // size_t post_mem = get_mem_usage_kb();
    gather_stats(tId, string(__func__) + ".compute_LUT_uint8", t1 - t0);
    // printf("tId[%d] @ %f Int8 LUT Mem Usage: (pre)%ldMB, (post)%ldMB\n", tId, omp_get_wtime(), pre_mem >> 10, post_mem >> 10);

    handler.begin(skip & 16 ? nullptr : normalizers.get());

    struct QC {
        int qno;     // sequence number of the query
        int list_no; // list to visit
        int rank;    // this is the rank'th result of the coarse quantizer
        int lsize;   // size of the list
    };
    bool single_LUT = !lookup_table_is_3d();
    size_t nprobe = cq.nprobe;

    t0 = omp_get_wtime();
    vector<QC> qcs;
    vector<int> eff_nprobe(n);
    vector<idx_t> dummy_invokes;
    {
        int ij = 0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < cq.eff_nprobe[i]; j++) { // nprobe -> cq.eff_nprobe[i]
                if (cq.ids[ij] >= 0) {
                    qcs.push_back(QC{i, int(cq.ids[ij]), int(j), int(invlists->list_size(int(cq.ids[ij])))});
                    if (invlists->list_size(int(cq.ids[ij])) > 0)
                        eff_nprobe[i]++;
                }
                ij++;
            }
            if (qcs.size() > 0 && eff_nprobe[i] == 0) {
                // if there are no lists to visit, we still need to invoke the callback
                dummy_invokes.push_back(i);
            }
        }
        sort(qcs.begin(), qcs.end(), [](const QC& a, const QC& b) {
            return (a.lsize == b.lsize) ? a.list_no < b.list_no : a.lsize < b.lsize;
            // return a.list_no < b.list_no;
        });
    }

    t1 = omp_get_wtime();
    gather_stats(tId, string(__func__) + ".sort_qc_lists", t1 - t0);

    // prepare the result handlers
    int qbs2_2 = this->qbs2 ? this->qbs2 : 11;

    vector<uint16_t> tmp_bias;
    if (biases.get()) {
        tmp_bias.resize(qbs2_2);
        handler.dbias = tmp_bias.data();
    }

    double tot_pack = 0;
    double tot_accum = 0;

    size_t ndis = 0;

    vector<idx_t> query_check(n, 0);

    size_t i0 = 0;
    uint64_t t_copy_pack = 0, t_scan = 0;
    while (i0 < qcs.size()) {
        int list_no = qcs[i0].list_no;
        size_t i1 = i0 + 1;
        t0 = omp_get_wtime();
        while (i1 < qcs.size() && i1 < i0 + qbs2) {
            if (qcs[i1].list_no != list_no) {
                break;
            }
            i1++;
        }

        size_t list_size = invlists->list_size(list_no);

        if (list_size == 0) {
            i0 = i1;
            continue;
        }

        // re-organize LUTs and biases into the right order
        int nc = i1 - i0;

        vector<int> q_map(nc), lut_entries(nc);
        AlignedTable<uint8_t> LUT(nc * dim12);
        memset(LUT.get(), -1, nc * dim12);  // LUT size = nc * dim12 = coalesced (query, rank) pairs * size of single LUT
        int qbs = pq4_preferred_qbs(nc);

        for (size_t i = i0; i < i1; i++) {
            const QC& qc = qcs[i];
            q_map[i - i0] = qc.qno;
            query_check[qc.qno] += 1;    
            int ij = cq.prefix_sum_nprobe[qc.qno] - cq.prefix_sum_nprobe[0] + qc.rank; // qc.qno * nprobe -> cq.prefix_sum_nprobe[qc.qno]
            lut_entries[i - i0] = single_LUT ? qc.qno : ij;
            if (biases.get()) {
                tmp_bias[i - i0] = biases[ij];
            }
        }
        pq4_pack_LUT_qbs_q_map(
                qbs, M2, dis_tables.get(), lut_entries.data(), LUT.get());
        t1 = omp_get_wtime();
        
        // access the inverted list
        ndis += (i1 - i0) * list_size;

        InvertedLists::ScopedCodes codes(invlists, list_no);
        InvertedLists::ScopedIds ids(invlists, list_no);

        // prepare the handler

        handler.ntotal = list_size;
        handler.q_map = q_map.data();
        handler.id_map = ids.get();

        pq4_accumulate_loop_qbs(
                qbs, list_size, M2, codes.get(), LUT.get(), handler, scaler);

        if (callback) {
            vector<idx_t> ret_ids(k);
            vector<float> ret_dis(k);
            for (idx_t qid = 0; qid < n; qid++) {
                if (query_check[qid] == eff_nprobe[qid]) {
                    handler.endone(qid, ret_ids.data(), ret_dis.data());
                    invoke_callback(req_total + offset + qid, offset + qid, int(k), ret_ids, ret_dis);
                    query_check[qid] = -1;
                }
            }
        }

        // prepare for next loop
        i0 = i1;
        double t2 = omp_get_wtime();

        tot_pack += t1 - t0;
        tot_accum += t2 - t1;
    }

    handler.end();

    if (dummy_invokes.size() > 0) {
        for (size_t i = 0; i < dummy_invokes.size(); i++) {
            idx_t qid = dummy_invokes[i];
            if (callback) {
                vector<idx_t> ret_ids(k, -1);
                vector<float> ret_dis(k, std::numeric_limits<float>::max());
                handler.endone(qid, ret_ids.data(), ret_dis.data());
                invoke_callback(req_total + offset + qid, offset + qid, int(k), ret_ids, ret_dis);
            }
        }
    }

    gather_stats(tId, string(__func__) + ".pq4_pack_lut", tot_pack);
    gather_stats(tId, string(__func__) + ".pq4_accumulate_loop_qbs", tot_accum);

    // these stats are not thread-safe

    IVFFastScan_stats.t_copy_pack += t_copy_pack;
    IVFFastScan_stats.t_scan += t_scan;

    *ndis_out = ndis;
    *nlist_out = nlist;
}

// GPU search version for implem_12
void IndexIVFFastScan::search_implem_12g(
        idx_t n,
        idx_t n0,
        idx_t offset,
        idx_t k,
        const float* x,
        SIMDResultHandlerToFloat& handler,
        const CoarseQuantized& cq,
        size_t* ndis_out,
        size_t* nlist_out,
        const NormTableScaler* scaler,
        atomic<bool>& gpu_done,
        float* gpu_dist,
        idx_t* gpu_labels,
        const IVFSearchParameters* params) const {

    size_t tId = omp_get_thread_num();

    if (n == 0) { // does not work well with reservoir
        return;
    }

    bool local_gpu_done = false;
    size_t ndis = 0;
    uint64_t t_copy_pack = 0, t_scan = 0;

    vector<uint64_t> searched_nprobe_per_query(n, 0);
    vector<bool> query_dispatched(n, false);
    vector<bool> merge_done(n, false);
    vector<idx_t> completed_queries;
    int tot_completed_queries = 0;
    int num_dispatched_queries = 0;

    bool skip = false;
    for (int i = 0; i < n; i++) {
        if (cq.eff_nprobe[i] == 0) {
            skip = true;
            gather_stats(tId, string(__func__) + ".compute_LUT_uint8", 0);
            gather_stats(tId, string("compute_LUT_uint8.compute_LUT"), 0);
            gather_stats(tId, string("compute_LUT_uint8.quantize_LUT_and_bias"), 0);
            gather_stats(tId, string(__func__) + ".sort_qc_lists", 0);
            gather_stats(tId, string(__func__) + ".pq4_pack_lut", 0);
            gather_stats(tId, string(__func__) + ".pq4_accumulate_loop_qbs", 0);
            break;
        }
    }

    if (cq.prefix_sum_nprobe[n] - cq.prefix_sum_nprobe[0] > 0 && !skip) {
        FAISS_THROW_IF_NOT(bbs == 32);

        size_t dim12 = ksub * M2;
        AlignedTable<uint8_t> dis_tables;
        AlignedTable<uint16_t> biases;
        unique_ptr<float[]> normalizers(new float[2 * n]);

        // size_t pre_mem = get_mem_usage_kb();
        double t0 = omp_get_wtime();
        compute_LUT_uint8(n, x, cq, dis_tables, biases, normalizers.get());
        double t1 = omp_get_wtime();
        // size_t post_mem = get_mem_usage_kb();
        gather_stats(tId, string(__func__) + ".compute_LUT_uint8", t1 - t0);
        // printf("tId[%d] @ %f Int8 LUT Mem Usage: (pre)%ldMB, (post)%ldMB\n", tId, omp_get_wtime(), pre_mem >> 10, post_mem >> 10);

        handler.begin(skip & 16 ? nullptr : normalizers.get());

        struct QC {
            int qno;     // sequence number of the query
            int list_no; // list to visit
            int rank;    // this is the rank'th result of the coarse quantizer
            int lsize;   // size of the list
        };
        bool single_LUT = !lookup_table_is_3d();
        size_t nprobe = cq.nprobe;

        t0 = omp_get_wtime();
        vector<QC> qcs;
        {
            int ij = 0;
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < cq.eff_nprobe[i]; j++) { // nprobe -> cq.eff_nprobe[i]
                    if (cq.ids[ij] >= 0) {
                        qcs.push_back(QC{i, int(cq.ids[ij]), int(j), int(invlists->list_size(int(cq.ids[ij])))});
                    }
                    ij++;
                }
            }
            sort(qcs.begin(), qcs.end(), [](const QC& a, const QC& b) {
                // return (a.lsize == b.lsize) ? a.list_no < b.list_no : a.lsize < b.lsize;
                return a.list_no < b.list_no;
            });
        }
        t1 = omp_get_wtime();
        gather_stats(tId, string(__func__) + ".sort_qc_lists", t1 - t0);

        // prepare the result handlers

        int qbs2_2 = this->qbs2 ? this->qbs2 : 11;

        vector<uint16_t> tmp_bias;
        if (biases.get()) {
            tmp_bias.resize(qbs2_2);
            handler.dbias = tmp_bias.data();
        }

        double tot_pack = 0;
        double tot_prep = 0;
        double tot_accum = 0;

        size_t i0 = 0;

        while (i0 < qcs.size()) {
            // find all queries that access this inverted list
            int list_no = qcs[i0].list_no;
            size_t i1 = i0 + 1;
            t0 = omp_get_wtime();
            while (i1 < qcs.size() && i1 < i0 + qbs2) {
                if (qcs[i1].list_no != list_no) {
                    break;
                }
                i1++;
            }

            size_t list_size = invlists->list_size(list_no);

            if (list_size == 0) {
                for (int i = i0; i < i1; i++) {
                    searched_nprobe_per_query[qcs[i].qno] += 1;
                }
                i0 = i1;
                continue;
            }

            // re-organize LUTs and biases into the right order
            int nc = i1 - i0;

            vector<int> q_map(nc), lut_entries(nc);
            AlignedTable<uint8_t> LUT(nc * dim12);
            memset(LUT.get(), -1, nc * dim12);  // LUT size = nc * dim12 = coalesced (query, rank) pairs * size of single LUT
            int qbs = pq4_preferred_qbs(nc);

            for (size_t i = i0; i < i1; i++) {
                const QC& qc = qcs[i];
                q_map[i - i0] = qc.qno;
                searched_nprobe_per_query[qc.qno] += 1;    
                int ij = cq.prefix_sum_nprobe[qc.qno] - cq.prefix_sum_nprobe[0] + qc.rank; // qc.qno * nprobe -> cq.prefix_sum_nprobe[qc.qno]
                lut_entries[i - i0] = single_LUT ? qc.qno : ij;
                if (biases.get()) {
                    tmp_bias[i - i0] = biases[ij];
                }
            }
            pq4_pack_LUT_qbs_q_map(
                    qbs, M2, dis_tables.get(), lut_entries.data(), LUT.get());
            t1 = omp_get_wtime();
            
            // access the inverted list

            ndis += (i1 - i0) * list_size;

            InvertedLists::ScopedCodes codes(invlists, list_no);
            InvertedLists::ScopedIds ids(invlists, list_no);

            // prepare the handler

            handler.ntotal = list_size;
            handler.q_map = q_map.data();
            handler.id_map = ids.get();

            pq4_accumulate_loop_qbs(
                    qbs, list_size, M2, codes.get(), LUT.get(), handler, scaler);
            // prepare for next loop
            i0 = i1;
            double t2 = omp_get_wtime();

            tot_pack += t1 - t0;
            tot_accum += t2 - t1;

            // If GPU search is done, check if enough queries are done for dispatchment
            if (!local_gpu_done) local_gpu_done = gpu_done.load();
            if (local_gpu_done) {
                for (int i = 0; i < n; i++) {
                    std::vector<idx_t> ret_lab(k);
                    if (searched_nprobe_per_query[i] == cq.eff_nprobe[i] && !merge_done[i]) {
                        handler.merge_and_end(i, gpu_dist, gpu_labels, ret_lab.data());
                        completed_queries.push_back(i);
                        tot_completed_queries++;
                        merge_done[i] = true;
                        // dispatch right away
                        if (!disable_dispatcher) {
                            int qid = req_total + i + offset;
                            if (verbose_dispatch) printf("[VLITE-FAISS] (A) Dispatching Query %d @ %.4f\n", qid, omp_get_wtime() - init_time);
                            if (callback) {
                                invoke_callback(req_total, k, 1, qid, ret_lab);
                            }
                        }
                    }
                }
            }
        }

        gather_stats(tId, string(__func__) + ".pq4_pack_lut", tot_pack);
        gather_stats(tId, string(__func__) + ".pq4_accumulate_loop_qbs", tot_accum);
    } else {
        handler.begin(skip & 16 ? nullptr : nullptr);
    }

    // If GPU search did not complete, wait and merge the results
    if (!local_gpu_done) {
        local_gpu_done = poll_gpu_search(gpu_done);
        for (int i = 0; i < n; i++) {
            std::vector<idx_t> ret_lab(k);
             handler.merge_and_end(i, gpu_dist, gpu_labels, ret_lab.data());
             completed_queries.push_back(i);
             tot_completed_queries++;
             merge_done[i] = true;
            // int qid = n0 * batch_no + i + offset;
            if (!disable_dispatcher) {
                int qid = req_total + i + offset;
                if (verbose_dispatch) printf("[VLITE-FAISS] (B) Dispatching Query %d @ %.4f\n", qid, omp_get_wtime() - init_time);
                if (callback) {
                    // req_total++;
                    invoke_callback(req_total, k, 1, qid, ret_lab);
                }
            }
        }
    }

    // these stats are not thread-safe
    IVFFastScan_stats.t_copy_pack += t_copy_pack;
    IVFFastScan_stats.t_scan += t_scan;

    *ndis_out = ndis;
    *nlist_out = nlist;
}

void IndexIVFFastScan::search_implem_14(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const CoarseQuantized& cq,
        int impl,
        const NormTableScaler* scaler,
        const IVFSearchParameters* params) const {
    if (n == 0) { // does not work well with reservoir
        return;
    }
    FAISS_THROW_IF_NOT(bbs == 32);

    const IDSelector* sel = params ? params->sel : nullptr;

    size_t dim12 = ksub * M2;
    AlignedTable<uint8_t> dis_tables;
    AlignedTable<uint16_t> biases;
    unique_ptr<float[]> normalizers(new float[2 * n]);

    double t0 = omp_get_wtime();
    compute_LUT_uint8(n, x, cq, dis_tables, biases, normalizers.get());
    double t1 = omp_get_wtime();
    gather_stats(omp_get_max_threads(), string(__func__) + ".compute_LUT_uint8", t1 - t0);

    struct QC {
        int qno;     // sequence number of the query
        int list_no; // list to visit
        int rank;    // this is the rank'th result of the coarse quantizer
    };
    bool single_LUT = !lookup_table_is_3d();
    size_t nprobe = cq.nprobe;

    vector<QC> qcs;
    {
        int ij = 0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < cq.eff_nprobe[i]; j++) {  // junkyum
                if (cq.ids[ij] >= 0) {
                    qcs.push_back(QC{i, int(cq.ids[ij]), int(j)});
                }
                ij++;
            }
        }
        sort(qcs.begin(), qcs.end(), [](const QC& a, const QC& b) {
            return a.list_no < b.list_no;
        });
    }

    int qbs2 = this->qbs2 ? this->qbs2 : 11;

    t0 = omp_get_wtime();
    gather_stats(omp_get_max_threads(), string(__func__) + ".sort_qc_lists", t0 - t1);
    struct SE {
        size_t start; // start in the QC vector
        size_t end;   // end in the QC vector
        size_t list_size;
    };
    vector<SE> ses;
    size_t i0_l = 0;
    while (i0_l < qcs.size()) {
        // find all queries that access this inverted list
        int list_no = qcs[i0_l].list_no;
        size_t i1 = i0_l + 1;

        while (i1 < qcs.size() && i1 < i0_l + qbs2) {
            if (qcs[i1].list_no != list_no) {
                break;
            }
            i1++;
        }

        size_t list_size = invlists->list_size(list_no);

        if (list_size == 0) {
            i0_l = i1;
            continue;
        }
        ses.push_back(SE{i0_l, i1, list_size});
        i0_l = i1;
    }

    // function to handle the global heap
    bool is_max = !is_similarity_metric(metric_type);
    using HeapForIP = CMin<float, idx_t>;
    using HeapForL2 = CMax<float, idx_t>;
    auto init_result = [&](float* simi, idx_t* idxi) {
        if (!is_max) {
            heap_heapify<HeapForIP>(k, simi, idxi);
        } else {
            heap_heapify<HeapForL2>(k, simi, idxi);
        }
    };

    auto add_local_results = [&](const float* local_dis,
                                 const idx_t* local_idx,
                                 float* simi,
                                 idx_t* idxi) {
        if (!is_max) {
            heap_addn<HeapForIP>(k, simi, idxi, local_dis, local_idx, k);
        } else {
            heap_addn<HeapForL2>(k, simi, idxi, local_dis, local_idx, k);
        }
    };

    auto reorder_result = [&](float* simi, idx_t* idxi) {
        if (!is_max) {
            heap_reorder<HeapForIP>(k, simi, idxi);
        } else {
            heap_reorder<HeapForL2>(k, simi, idxi);
        }
    };
    t1 = omp_get_wtime();
    gather_stats(omp_get_max_threads(), string(__func__) + ".prep_scan", t1 - t0);

    size_t ndis = 0;
    size_t nlist_visited = 0;

    double tot_accum[omp_get_max_threads()] = {0};
    double tot_pack[omp_get_max_threads()] = {0};
    double tot_merge = 0;
    
    double tx = omp_get_wtime();
#pragma omp parallel reduction(+ : ndis, nlist_visited)
    {
        size_t tId = omp_get_thread_num();

        // storage for each thread
        vector<idx_t> local_idx(k * n);
        vector<float> local_dis(k * n);

        // prepare the result handlers
        unique_ptr<SIMDResultHandlerToFloat> handler(make_knn_handler(
                is_max, impl, n, k, local_dis.data(), local_idx.data(), sel));
        handler->begin(normalizers.get());

        int qbs2_2 = this->qbs2 ? this->qbs2 : 11;

        vector<uint16_t> tmp_bias;
        if (biases.get()) {
            tmp_bias.resize(qbs2_2);
            handler->dbias = tmp_bias.data();
        }

        set<int> q_set;
        uint64_t t_copy_pack = 0, t_scan = 0;
#pragma omp for schedule(dynamic)
        for (idx_t cluster = 0; cluster < ses.size(); cluster++) {
            t0 = omp_get_wtime();
            size_t i0 = ses[cluster].start;
            size_t i1 = ses[cluster].end;
            size_t list_size = ses[cluster].list_size;
            nlist_visited++;
            int list_no = qcs[i0].list_no;

            // re-organize LUTs and biases into the right order
            int nc = i1 - i0;

            vector<int> q_map(nc), lut_entries(nc);
            AlignedTable<uint8_t> LUT(nc * dim12);
            memset(LUT.get(), -1, nc * dim12);
            int qbs_2 = pq4_preferred_qbs(nc);

            for (size_t i = i0; i < i1; i++) {
                const QC& qc = qcs[i];
                q_map[i - i0] = qc.qno;
                q_set.insert(qc.qno);
                int ij = cq.prefix_sum_nprobe[qc.qno] - cq.prefix_sum_nprobe[0] + qc.rank; // qc.qno * nprobe -> cq.prefix_sum_nprobe[qc.qno]
                lut_entries[i - i0] = single_LUT ? qc.qno : ij;
                if (biases.get()) {
                    tmp_bias[i - i0] = biases[ij];
                }
            }
            pq4_pack_LUT_qbs_q_map(
                    qbs_2, M2, dis_tables.get(), lut_entries.data(), LUT.get());
            t1 = omp_get_wtime();
            tot_pack[tId] += t1 - t0;
            // printf("tId[%d] @ %.4f: list_no[%d] list_size[%d] time[%.4f] nc[%d]\n", tId, omp_get_wtime(), list_no, list_size, (t1 - t0) * 1000, nc);
            
            // access the inverted list
            t0 = omp_get_wtime();
            ndis += (i1 - i0) * list_size;

            InvertedLists::ScopedCodes codes(invlists, list_no);
            InvertedLists::ScopedIds ids(invlists, list_no);

            // prepare the handler

            handler->ntotal = list_size;
            handler->q_map = q_map.data();
            handler->id_map = ids.get();

            pq4_accumulate_loop_qbs(
                    qbs_2,
                    list_size,
                    M2,
                    codes.get(),
                    LUT.get(),
                    *handler.get(),
                    scaler);
            t1 = omp_get_wtime();
            tot_accum[tId] += t1 - t0;
        }

        // labels is in-place for HeapHC
        handler->end();
        
        t0 = omp_get_wtime();
        // merge per-thread results
#pragma omp single
        {
            // we init the results as a heap
            for (idx_t i = 0; i < n; i++) {
                init_result(distances + i * k, labels + i * k);
            }
        }
#pragma omp barrier
#pragma omp critical
        {
            // write to global heap  #go over only the queries
            for (set<int>::iterator it = q_set.begin(); it != q_set.end();
                 ++it) {
                add_local_results(
                        local_dis.data() + *it * k,
                        local_idx.data() + *it * k,
                        distances + *it * k,
                        labels + *it * k);
            }

            IVFFastScan_stats.t_copy_pack += t_copy_pack;
            IVFFastScan_stats.t_scan += t_scan;
        }
#pragma omp barrier
#pragma omp single
        {
            for (idx_t i = 0; i < n; i++) {
                reorder_result(distances + i * k, labels + i * k);
            }
        }
        t1 = omp_get_wtime();
    }
    double ty = omp_get_wtime();

    for (int tId = 0; tId < omp_get_max_threads(); tId++) {
        gather_stats(tId, string(__func__) + ".pq4_pack_lut", tot_pack[tId]);
        gather_stats(tId, string(__func__) + ".pq4_accumulate_loop_qbs", tot_accum[tId]);
    }
    gather_stats(omp_get_max_threads(), string(__func__) + ".merge_results", t1 - t0);
    gather_stats(omp_get_max_threads(), string(__func__) + ".pqscan_total", ty - tx);

    indexIVF_stats.nq += n;
    indexIVF_stats.ndis += ndis;
    indexIVF_stats.nlist += nlist_visited;
}

void IndexIVFFastScan::reconstruct_from_offset(
        int64_t list_no,
        int64_t offset,
        float* recons) const {
    // unpack codes
    InvertedLists::ScopedCodes list_codes(invlists, list_no);
    vector<uint8_t> code(code_size, 0);
    BitstringWriter bsw(code.data(), code_size);
    for (size_t m = 0; m < M; m++) {
        uint8_t c =
                pq4_get_packed_element(list_codes.get(), bbs, M2, offset, m);
        bsw.write(c, nbits);
    }
    sa_decode(1, code.data(), recons);

    // add centroid to it
    if (by_residual) {
        vector<float> centroid(d);
        quantizer->reconstruct(list_no, centroid.data());
        for (int i = 0; i < d; ++i) {
            recons[i] += centroid[i];
        }
    }
}

void IndexIVFFastScan::reconstruct_orig_invlists() {
    FAISS_THROW_IF_NOT(orig_invlists != nullptr);
    FAISS_THROW_IF_NOT(orig_invlists->list_size(0) == 0);

    for (size_t list_no = 0; list_no < nlist; list_no++) {
        InvertedLists::ScopedCodes codes(invlists, list_no);
        InvertedLists::ScopedIds ids(invlists, list_no);
        size_t list_size = orig_invlists->list_size(list_no);
        vector<uint8_t> code(code_size, 0);

        for (size_t offset = 0; offset < list_size; offset++) {
            // unpack codes
            BitstringWriter bsw(code.data(), code_size);
            for (size_t m = 0; m < M; m++) {
                uint8_t c =
                        pq4_get_packed_element(codes.get(), bbs, M2, offset, m);
                bsw.write(c, nbits);
            }

            // get id
            idx_t id = ids.get()[offset];

            orig_invlists->add_entry(list_no, id, code.data());
        }
    }
}

void IndexIVFFastScan::register_callback(PyObject* cb, bool disable_dispatcher) {
    if (callback) {
        Py_XDECREF(callback);
    }
    callback = cb;
    Py_XINCREF(callback);
    this->disable_dispatcher = disable_dispatcher;
    printf("[VLITE-FAISS] Callback registered and Stats initialized\n");
}

void IndexIVFFastScan::reset_counters() {
    req_total = 0;
    batch_no = 0;
}

void IndexIVFFastScan::activate_n_lists(size_t n) {
    if (OnGpuLists.n > 0) {
        OnGpuLists.activate_n_lists(n);
    }
}

void IndexIVFFastScan::deactivate_n_lists(size_t n) {
    if (OnGpuLists.n > 0) {
        OnGpuLists.deactivate_n_lists(n);
    }
}

size_t IndexIVFFastScan::get_activated_count() {
    return OnGpuLists.activated_count;
}

size_t IndexIVFFastScan::get_deactivated_count() {
    return OnGpuLists.n - OnGpuLists.activated_count;
}

Index* gpu_index;
IVFFastScanStats IVFFastScan_stats;

} // namespace faiss
