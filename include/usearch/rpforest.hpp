#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <iostream>
#include <mutex>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace unum { namespace usearch { namespace rpforest_backend {
using Vector = std::vector<float>;
using VectorSet = std::vector<Vector>;
constexpr int NUM_THREADS = 16;
using std::abs; using std::cerr; using std::flush; using std::adjacent_find; using std::atomic; using std::current_exception;
using std::exception_ptr; using std::invalid_argument; using std::runtime_error; using std::greater; using std::iota; using std::lock_guard;
using std::make_unique; using std::max; using std::min; using std::minmax_element;
using std::move; using std::mt19937; using std::mutex; using std::normal_distribution;
using std::not_equal_to; using std::nth_element; using std::priority_queue; using std::sort;
using std::sqrt; using std::thread; using std::uniform_real_distribution; using std::unique_ptr;
using std::unordered_set; using std::vector;
enum class Metric { Euclidean, Angular };

static float squared_l2(const float* a, const float* b, size_t dims) {
    float sum = 0.0f;
    for (size_t i = 0; i < dims; ++i) { float d = a[i] - b[i]; sum += d * d; }
    return sum;
}

static float angular_distance(const float* a, const float* b, size_t dims) {
    double dot_product = 0.0, norm_a = 0.0, norm_b = 0.0;
    for (size_t i = 0; i < dims; ++i) {
        dot_product += static_cast<double>(a[i]) * b[i];
        norm_a += static_cast<double>(a[i]) * a[i];
        norm_b += static_cast<double>(b[i]) * b[i];
    }
    if (norm_a == 0.0 || norm_b == 0.0) return (norm_a == 0.0 && norm_b == 0.0) ? 0.0f : 1.0f;
    double cosine = dot_product / (sqrt(norm_a) * sqrt(norm_b));
    cosine = max(-1.0, min(1.0, cosine));
    return static_cast<float>(1.0 - cosine);
}

static const char* metric_name(Metric metric) {
    return metric == Metric::Angular ? "Angular (1 - coseno)" : "Euclidean (L2 al cuadrado para ordenar)";
}

static float calculate_distance(const float* a, const float* b, size_t dims, Metric metric) {
    return metric == Metric::Angular ? angular_distance(a, b, dims) : squared_l2(a, b, dims);
}

class RPForest {
public:
    struct Result { uint32_t id; float distance; };

    RPForest(size_t tree_count = 20, size_t leaf_size = 50, size_t projection_trials = 3,
        uint32_t seed = 42, Metric metric = Metric::Euclidean)
        : tree_count_(tree_count), leaf_size_(leaf_size), projection_trials_(projection_trials),
        seed_(seed), metric_(metric) {
        if (!tree_count_ || !leaf_size_ || !projection_trials_)
            throw invalid_argument("Arboles, leaf_size y trials deben ser mayores que cero");
    }

    // El dataset debe permanecer vivo y sin cambios mientras se use el bosque.
    void build(const VectorSet& data) {
        if (data.empty() || data.front().empty()) throw invalid_argument("El dataset esta vacio");
        data_ = &data;
        dims_ = data.front().size();
        for (const auto& v : data) if (v.size() != dims_) throw invalid_argument("Hay vectores con dimensiones distintas");
        // Cada hilo construye arboles completos independientes.
        trees_.clear();
        trees_.resize(tree_count_);
        vector<uint32_t> ids(data.size());
        iota(ids.begin(), ids.end(), uint32_t{ 0 });

        // Solo 2 hilos al inicio para limitar el pico de RAM.
        const size_t worker_count = min<size_t>(NUM_THREADS, tree_count_);
        atomic<size_t> next_tree{ 0 };
        atomic<size_t> completed{ 0 };
        mutex progress_mutex;
        mutex exception_mutex;
        exception_ptr build_error = nullptr;

        auto worker = [&]() {
            try {
                while (true) {
                    const size_t t = next_tree.fetch_add(1);
                    if (t >= tree_count_) break;
                    mt19937 local_rng(seed_ + static_cast<uint32_t>(t));
                    trees_[t] = build_node(vector<uint32_t>(ids), local_rng);
                    const size_t done = completed.fetch_add(1) + 1;
                    lock_guard<mutex> lock(progress_mutex);
                    cerr << "\rConstruyendo RP-Forest (" << NUM_THREADS << " hilos): "
                        << done << "/" << tree_count_ << flush;
                }
            }
            catch (...) {
                lock_guard<mutex> lock(exception_mutex);
                if (!build_error) build_error = current_exception();
            }
            };

        vector<thread> workers;
        workers.reserve(worker_count);
        for (size_t i = 0; i < worker_count; ++i) workers.emplace_back(worker);
        for (auto& th : workers) th.join();
        if (build_error) rethrow_exception(build_error);
        cerr << "\n";
    }


    vector<Result> search(const Vector& query, size_t k, size_t* candidates_evaluated = nullptr) const {
        if (!data_ || trees_.empty())
            throw runtime_error("Primero debes construir el RP-Forest");

        if (query.size() != dims_)
            throw invalid_argument("La consulta tiene una dimension incorrecta");

        if (k == 0) return {};

        constexpr size_t MAX_LEAVES_PER_TREE = 8;

        unordered_set<uint32_t> unique_ids;
        unique_ids.reserve(tree_count_ * leaf_size_ * MAX_LEAVES_PER_TREE);

        struct Entry {
            float bound;
            const Node* node;

            bool operator>(const Entry& other) const {
                return bound > other.bound;
            }
        };

        for (const auto& root : trees_) {
            if (!root) continue;

            priority_queue<Entry, vector<Entry>, greater<Entry>> pending;
            pending.push({ 0.0f, root.get() });

            size_t leaves_visited = 0;

            while (!pending.empty() && leaves_visited < MAX_LEAVES_PER_TREE) {
                Entry current = pending.top();
                pending.pop();

                const Node* node = current.node;
                if (!node) continue;

                if (node->is_leaf()) {
                    for (uint32_t id : node->ids)
                        unique_ids.insert(id);

                    ++leaves_visited;
                    continue;
                }

                float projection = dot(query.data(), node->direction.data(), dims_);

                const Node* near_child = projection < node->split ? node->left.get() : node->right.get();
                const Node* far_child = projection < node->split ? node->right.get() : node->left.get();

                float margin = abs(projection - node->split);
                float far_bound = max(current.bound, margin);

                if (near_child) pending.push({ current.bound, near_child });
                if (far_child) pending.push({ far_bound, far_child });
            }
        }

        if (candidates_evaluated) *candidates_evaluated = unique_ids.size();

        vector<Result> results;
        results.reserve(unique_ids.size());

        for (uint32_t id : unique_ids) {
            results.push_back({
                id,
                calculate_distance(query.data(), (*data_)[id].data(), dims_, metric_)
                });
        }

        if (results.size() > k) {
            nth_element(
                results.begin(),
                results.begin() + k,
                results.end(),
                [](const Result& a, const Result& b) {
                    return a.distance < b.distance;
                }
            );

            results.resize(k);
        }

        sort(
            results.begin(),
            results.end(),
            [](const Result& a, const Result& b) {
                return a.distance < b.distance;
            }
        );

        return results;
    }


private:
    struct Node {
        vector<float> direction;
        float split = 0.0f;
        vector<uint32_t> ids;
        unique_ptr<Node> left, right;
        bool is_leaf() const { return !left && !right; }
    };
    size_t tree_count_, leaf_size_, projection_trials_;
    uint32_t seed_;
    Metric metric_;
    const VectorSet* data_ = nullptr;
    size_t dims_ = 0;
    vector<unique_ptr<Node>> trees_;

    static float dot(const float* a, const float* b, size_t dims) {
        float value = 0.0f;
        for (size_t i = 0; i < dims; ++i) value += a[i] * b[i];
        return value;
    }

    vector<float> random_direction(mt19937& rng) {
        normal_distribution<float> normal(0.0f, 1.0f);
        vector<float> direction(dims_);
        float norm2 = 0.0f;
        for (float& x : direction) { x = normal(rng); norm2 += x * x; }
        float norm = sqrt(norm2);
        if (norm > 0.0f) for (float& x : direction) x /= norm;
        return direction;
    }

    unique_ptr<Node> build_node(vector<uint32_t>&& ids, mt19937& rng) {
        auto node = make_unique<Node>();
        if (ids.size() <= leaf_size_) { node->ids = move(ids); return node; }

        vector<float> best_direction, best_projections;
        double best_variance = -1.0;
        // Paper Algorithm 2: select the tested random direction with greatest projected std. deviation.
        for (size_t trial = 0; trial < projection_trials_; ++trial) {
            vector<float> direction = random_direction(rng);
            vector<float> projections(ids.size());
            double mean = 0.0;
            for (size_t i = 0; i < ids.size(); ++i) {
                projections[i] = dot((*data_)[ids[i]].data(), direction.data(), dims_);
                mean += projections[i];
            }
            mean /= static_cast<double>(projections.size());
            double variance = 0.0;
            for (float p : projections) { double d = static_cast<double>(p) - mean; variance += d * d; }
            variance /= static_cast<double>(projections.size());
            if (variance > best_variance) {
                best_variance = variance;
                best_direction = move(direction);
                best_projections = move(projections);
            }
        }

        auto bounds = minmax_element(best_projections.begin(), best_projections.end());
        float min_projection = *bounds.first, max_projection = *bounds.second;
        if (!(max_projection > min_projection)) { node->ids = move(ids); return node; }

        // Paper Algorithm 1: random cut in [min projection, max projection].
        uniform_real_distribution<float> cut_distribution(min_projection, max_projection);
        float cut = cut_distribution(rng);
        vector<uint32_t> left_ids, right_ids;
        left_ids.reserve(ids.size() / 2); right_ids.reserve(ids.size() / 2);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (best_projections[i] < cut) left_ids.push_back(ids[i]);
            else right_ids.push_back(ids[i]);
        }

        // Safe fallback for ties/float precision: choose a cut between distinct projections.
        if (left_ids.empty() || right_ids.empty()) {
            vector<float> sorted = best_projections;
            sort(sorted.begin(), sorted.end());
            auto distinct = adjacent_find(sorted.begin(), sorted.end(), not_equal_to<float>());
            if (distinct == sorted.end()) { node->ids = move(ids); return node; }
            float low = *distinct, high = *(distinct + 1);
            vector<float>().swap(sorted);
            cut = low + (high - low) * 0.5f;
            left_ids.clear(); right_ids.clear();
            for (size_t i = 0; i < ids.size(); ++i) {
                if (best_projections[i] < cut) left_ids.push_back(ids[i]);
                else right_ids.push_back(ids[i]);
            }
            if (left_ids.empty() || right_ids.empty()) { node->ids = move(ids); return node; }
        }       

        node->direction = move(best_direction);
        node->split = cut;

        // Estas estructuras ya no se necesitan al construir los hijos.
        vector<float>().swap(best_projections);
        vector<uint32_t>().swap(ids);

        node->left = build_node(move(left_ids), rng);
        node->right = build_node(move(right_ids), rng);
        return node;
    }
};

}}} 
