/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <memory>

#include <faiss/IndexIVF.h>
#include <faiss/utils/AlignedTable.h>

#include <faiss/gpu/GpuIndexIVFPQ.h>
#include <faiss/IndexShardsIVF.h>
#include <queue>
#include <faiss/gpu/GpuCloner.h>
#include <faiss/gpu/GpuClonerOptions.h>
#include <faiss/gpu/GpuResources.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/impl/HybridIVFManager.h>
#include <sstream>

#include <cstdlib>
#include <string>
#include <unordered_map>
#include <fstream>

// junkyum
#include <omp.h>
#include <functional>
#include <Python.h>
#include <future>
#include <atomic>
#include <thread>
#include <mutex>
#include <vector>
#include <condition_variable>

namespace faiss {

class ThreadPool {
    private:
        std::vector<std::thread> workers;
        std::queue<std::function<void()>> tasks;
        std::mutex queue_mutex;
        std::condition_variable condition;
        bool stop;
        bool is_initialized = false;
    public:
        ThreadPool(size_t nthreads) : stop(false), is_initialized(true) {
            for (size_t i = 0; i < nthreads; i++) {
                workers.emplace_back([this] {
                    while (true) {
                        std::function<void()> task;
                        {
                            std::unique_lock<std::mutex> lock(this->queue_mutex);
                            this->condition.wait(lock, [this] { return this->stop || !this->tasks.empty(); });
                            if (this->stop && this->tasks.empty()) {
                                return;
                            }
                            task = std::move(this->tasks.front());
                            this->tasks.pop();
                        }
                        task();
                    }
                });
            }
        }

        void init(size_t nthreads) {
            if (is_initialized) return;
            for (size_t i = 0; i < nthreads; i++) {
                workers.emplace_back([this] {
                    while (true) {
                        std::function<void()> task;
                        {
                            std::unique_lock<std::mutex> lock(this->queue_mutex);
                            this->condition.wait(lock, [this] { return this->stop || !this->tasks.empty(); });
                            if (this->stop && this->tasks.empty()) {
                                return;
                            }
                            task = std::move(this->tasks.front());
                            this->tasks.pop();
                        }
                        task();
                    }
                });
            }
            is_initialized = true;
        }

        int get_queue_size() {
            return tasks.size();
        }

        template <class T>
        void enqueue(T task) {
            {
                std::unique_lock<std::mutex> lock(queue_mutex);
                tasks.emplace(std::forward<T>(task));
            }
            condition.notify_one();
        }

        void join() {
            {
                std::unique_lock<std::mutex> lock(queue_mutex);
                stop = true;  // Signal workers to stop
                condition.notify_all();
            }
                for (std::thread& worker : workers) {
                    if (worker.joinable()) worker.join();
            }
            is_initialized = false;
        }

        ~ThreadPool() {
            {
                std::unique_lock<std::mutex> lock(queue_mutex);
                stop = true;
            }
            condition.notify_all();
            for (std::thread& worker : workers) {
                if (worker.joinable()) worker.join();
            }
        }
};

struct NormTableScaler;
struct SIMDResultHandlerToFloat;

/** Fast scan version of IVFPQ and IVFAQ. Works for 4-bit PQ/AQ for now.
 *
 * The codes in the inverted lists are not stored sequentially but
 * grouped in blocks of size bbs. This makes it possible to very quickly
 * compute distances with SIMD instructions.
 *
 * Implementations (implem):
 * 0: auto-select implementation (default)
 * 1: orig's search, re-implemented
 * 2: orig's search, re-ordered by invlist
 * 10: optimizer int16 search, collect results in heap, no qbs
 * 11: idem, collect results in reservoir
 * 12: optimizer int16 search, collect results in heap, uses qbs
 * 13: idem, collect results in reservoir
 * 14: internally multithreaded implem over nq * nprobe
 * 15: same with reservoir
 *
 * For range search, only 10 and 12 are supported.
 * add 100 to the implem to force single-thread scanning (the coarse quantizer
 * may still use multiple threads).
 */

struct IndexIVFFastScan : IndexIVF {
    // size of the kernel
    int bbs; // set at build time

    size_t M;
    size_t nbits;
    size_t ksub;

    // M rounded up to a multiple of 2
    size_t M2;

    // search-time implementation
    int implem = 0;
    // skip some parts of the computation (for timing)
    int skip = 0;

    // batching factors at search time (0 = default)
    int qbs = 0;
    size_t qbs2 = 0;

    //Junkuyum added for gpu_dir vllm callback
    PyObject* callback = nullptr;

    bool gpu_index_set = false;
    bool verbose_dispatch = false;
    bool collect_breakdown = false;
    bool disable_dispatcher = false;

    IndexIVFFastScan(
            Index* quantizer,
            size_t d,
            size_t nlist,
            size_t code_size,
            MetricType metric = METRIC_L2);

    IndexIVFFastScan();

    void init_fastscan(
            size_t M,
            size_t nbits,
            size_t nlist,
            MetricType metric,
            int bbs);

    // initialize the CodePacker in the InvertedLists
    void init_code_packer();

    void set_gpu_index(
        std::string gpu_index_path, 
        std::string cache_dir, 
        bool collect_breakdown = false);
    
    void disable_gpu_index();

    ~IndexIVFFastScan() override;

    /// orig's inverted lists (for debugging)
    InvertedLists* orig_invlists = nullptr;

    void add_with_ids(idx_t n, const float* x, const idx_t* xids) override;
 
    // prepare look-up tables

    virtual bool lookup_table_is_3d() const = 0;

    // compact way of conveying coarse quantization results
    struct CoarseQuantized {
        size_t nprobe;
        const float* dis = nullptr;
        const idx_t* ids = nullptr;
        const float* gpu_dis = nullptr;
        const idx_t* gpu_ids = nullptr;
        const idx_t* eff_nprobe = nullptr;
        const idx_t* prefix_sum_nprobe = nullptr;
    };

    virtual void compute_LUT(
            size_t n,
            const float* x,
            const CoarseQuantized& cq,
            AlignedTable<float>& dis_tables,
            AlignedTable<float>& biases,
            std::vector<std::vector<std::pair<std::string, double>>>* stats = nullptr) const = 0;

    void compute_LUT_uint8(
            size_t n,
            const float* x,
            const CoarseQuantized& cq,
            AlignedTable<uint8_t>& dis_tables,
            AlignedTable<uint16_t>& biases,
            float* normalizers) const;

    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    void search_preassigned(
            idx_t n,
            const float* x,
            idx_t k,
            const idx_t* assign,
            const float* centroid_dis,
            float* distances,
            idx_t* labels,
            bool store_pairs,
            const IVFSearchParameters* params = nullptr,
            IndexIVFStats* stats = nullptr) const override;

    void range_search(
            idx_t n,
            const float* x,
            float radius,
            RangeSearchResult* result,
            const SearchParameters* params = nullptr) const override;

    // internal search funcs

    // dispatch to implementations and parallelize
    void search_dispatch_implem(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const CoarseQuantized& cq,
            const NormTableScaler* scaler,
            const IVFSearchParameters* params = nullptr) const;

    void range_search_dispatch_implem(
            idx_t n,
            const float* x,
            float radius,
            RangeSearchResult& rres,
            const CoarseQuantized& cq_in,
            const NormTableScaler* scaler,
            const IVFSearchParameters* params = nullptr) const;

    // impl 1 and 2 are just for verification
    template <class C>
    void search_implem_1(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const CoarseQuantized& cq,
            const NormTableScaler* scaler,
            const IVFSearchParameters* params = nullptr) const;

    template <class C>
    void search_implem_2(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const CoarseQuantized& cq,
            const NormTableScaler* scaler,
            const IVFSearchParameters* params = nullptr) const;

    // implem 10 and 12 are not multithreaded internally, so
    // export search stats
    void search_implem_10(
            idx_t n,
            const float* x,
            SIMDResultHandlerToFloat& handler,
            const CoarseQuantized& cq,
            size_t* ndis_out,
            size_t* nlist_out,
            const NormTableScaler* scaler,
            const IVFSearchParameters* params = nullptr) const;

    void search_implem_12(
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
            const IVFSearchParameters* params = nullptr) const;

     // gpu search
     void search_implem_12g(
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
            std::atomic<bool>& gpu_done,
            float* gpu_dist,
            idx_t* gpu_labels,
            const IVFSearchParameters* params = nullptr) const;

    // implem 14 is multithreaded internally across nprobes and queries
    void search_implem_14(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const CoarseQuantized& cq,
            int impl,
            const NormTableScaler* scaler,
            const IVFSearchParameters* params = nullptr) const;

    // reconstruct vectors from packed invlists
    void reconstruct_from_offset(int64_t list_no, int64_t offset, float* recons)
            const override;

    CodePacker* get_CodePacker() const override;

    // reconstruct orig invlists (for debugging)
    void reconstruct_orig_invlists();

    /** Register callback funciton to interface with vLLM */    
    void register_callback(PyObject* cb, bool disable_dispatcher = false);

    // vllm callback implem
    void invoke_callback(int req_id, int k, int nb, int qid, std::vector<idx_t> nns) const {
        if (callback && PyCallable_Check(callback)) {
            PyGILState_STATE gstate = PyGILState_Ensure();
            PyObject* py_nns = PyList_New(nns.size());
            for (size_t i = 0; i < nns.size(); i++) {
                PyList_SetItem(py_nns, i, PyLong_FromLong(nns[i]));
            }
            PyObject* args = Py_BuildValue("(iiiiO)", req_id, k, nb, qid, py_nns);
            PyObject* result = PyObject_CallObject(callback, args);

            Py_XDECREF(args);
            Py_XDECREF(py_nns);
            if (!result) {
                PyErr_Print();
            } else {
                Py_XDECREF(result);
            }
            PyGILState_Release(gstate);
        }
    }

    void invoke_callback(
        int request_id,
        int local_id,
        int k,
        std::vector<idx_t> nns,
        std::vector<float> dist) const {
        if (callback && PyCallable_Check(callback)) {
            PyGILState_STATE gstate = PyGILState_Ensure();
            PyObject* py_nns = PyList_New(nns.size());
            for (size_t i = 0; i < nns.size(); i++) {
                PyList_SetItem(py_nns, i, PyLong_FromLong(nns[i]));
            }
            PyObject* py_dist = PyList_New(dist.size());
            for (size_t i = 0; i < dist.size(); i++) {
                PyList_SetItem(py_dist, i, PyFloat_FromDouble(dist[i]));
            }
            PyObject* args = Py_BuildValue("(iiiOO)", request_id, local_id, k, py_nns, py_dist);
            PyObject* result = PyObject_CallObject(callback, args);
            Py_XDECREF(args);
            Py_XDECREF(py_nns);
            Py_XDECREF(py_dist);
            if (!result) {
                PyErr_Print();
            } else {
                Py_XDECREF(result);
            }
            PyGILState_Release(gstate);
        }
    }

    // reset the request counter for vLite
    void reset_counters();

    void activate_n_lists(size_t n);
    void deactivate_n_lists(size_t n);
    size_t get_activated_count();
    size_t get_deactivated_count();
};

struct IVFFastScanStats {
    uint64_t times[10];
    uint64_t t_compute_distance_tables, t_round;
    uint64_t t_copy_pack, t_scan, t_to_flat;
    uint64_t reservoir_times[4];
    double t_aq_encode;
    double t_aq_norm_encode;

    double Mcy_at(int i) {
        return times[i] / (1000 * 1000.0);
    }

    double Mcy_reservoir_at(int i) {
        return reservoir_times[i] / (1000 * 1000.0);
    }
    IVFFastScanStats() {
        reset();
    }
    void reset() {
        memset(this, 0, sizeof(*this));
    }
};

FAISS_API extern Index* gpu_index;
FAISS_API extern IVFFastScanStats IVFFastScan_stats;

} // namespace faiss
