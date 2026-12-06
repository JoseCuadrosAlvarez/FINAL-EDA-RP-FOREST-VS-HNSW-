#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <unordered_set>
#include <algorithm>

#include <usearch/index.hpp>
#include <usearch/index_dense.hpp>

using namespace std;
using namespace unum::usearch;


// ============================================================
// Leer vectores .fvecs
// ============================================================

vector<vector<float>> load_fvecs(
    const string& filename,
    size_t max_vectors
) {
    ifstream file(filename, ios::binary);

    if (!file) {
        cerr << "No se pudo abrir: " << filename << endl;
        return {};
    }

    vector<vector<float>> vectors;

    while (vectors.size() < max_vectors) {

        int dimension;

        file.read(
            reinterpret_cast<char*>(&dimension),
            sizeof(int)
        );

        if (!file)
            break;

        vector<float> vector_data(dimension);

        file.read(
            reinterpret_cast<char*>(vector_data.data()),
            dimension * sizeof(float)
        );

        if (!file)
            break;

        vectors.push_back(move(vector_data));
    }

    return vectors;
}


// ============================================================
// Leer ground truth .ivecs
// ============================================================

vector<vector<int>> load_ivecs(
    const string& filename,
    size_t max_vectors
) {
    ifstream file(filename, ios::binary);

    if (!file) {
        cerr << "No se pudo abrir: " << filename << endl;
        return {};
    }

    vector<vector<int>> vectors;

    while (vectors.size() < max_vectors) {

        int dimension;

        file.read(
            reinterpret_cast<char*>(&dimension),
            sizeof(int)
        );

        if (!file)
            break;

        vector<int> vector_data(dimension);

        file.read(
            reinterpret_cast<char*>(vector_data.data()),
            dimension * sizeof(int)
        );

        if (!file)
            break;

        vectors.push_back(move(vector_data));
    }

    return vectors;
}


// ============================================================
// Programa principal
// ============================================================

int main() {

    cout << "========================================" << endl;
    cout << "       USearch + SIFT Experiment" << endl;
    cout << "========================================" << endl;
    cout << endl;


    // ========================================================
    // Configuración del experimento
    // ========================================================

    const size_t BASE_COUNT = 1000000;
    const size_t QUERY_COUNT = 100;
    const size_t K = 10;


    // ========================================================
    // Archivos
    // ========================================================

    string base_file =
        R"(C:\Users\josef\sift\sift_base.fvecs)";

    string query_file =
        R"(C:\Users\josef\sift\sift_query.fvecs)";

    string groundtruth_file =
        R"(C:\Users\josef\sift\sift_groundtruth.ivecs)";


    // ========================================================
    // 1. Cargar vectores base
    // ========================================================

    cout << "Cargando vectores base..." << endl;

    auto base_vectors =
        load_fvecs(base_file, BASE_COUNT);

    if (base_vectors.empty()) {

        cerr << "No se cargaron vectores base." << endl;

        return 1;
    }

    cout << "Vectores base cargados: "
         << base_vectors.size()
         << endl;

    cout << "Dimension: "
         << base_vectors[0].size()
         << endl;

    cout << endl;


    // ========================================================
    // 2. Cargar consultas
    // ========================================================

    cout << "Cargando consultas..." << endl;

    auto queries =
        load_fvecs(query_file, QUERY_COUNT);

    if (queries.empty()) {

        cerr << "No se cargaron consultas." << endl;

        return 1;
    }

    cout << "Consultas cargadas: "
         << queries.size()
         << endl;

    cout << endl;


    // ========================================================
    // 3. Cargar ground truth
    // ========================================================

    cout << "Cargando ground truth..." << endl;

    auto groundtruth =
        load_ivecs(groundtruth_file, QUERY_COUNT);

    if (groundtruth.empty()) {

        cerr << "No se cargo el ground truth." << endl;

        return 1;
    }

    cout << "Ground truth cargado: "
         << groundtruth.size()
         << " consultas"
         << endl;

    cout << endl;


    // ========================================================
    // 4. Configuración HNSW
    // ========================================================

    index_dense_config_t config;

    config.connectivity = 16;
    config.expansion_add = 128;
    config.expansion_search = 64;


    // ========================================================
    // 5. Métrica
    // ========================================================

    metric_punned_t metric(
        128,
        metric_kind_t::l2sq_k,
        scalar_kind_t::f32_k
    );


    // ========================================================
    // 6. Crear índice
    // ========================================================

    cout << "Creando indice HNSW..." << endl;

    auto index_result =
        index_dense_t::make(metric, config);

    if (!index_result) {

        cerr << "Error creando el indice." << endl;

        return 1;
    }

    auto& index =
        index_result.index;

    cout << "Indice creado correctamente." << endl;

    cout << endl;


    // ========================================================
    // 7. Reservar memoria
    // ========================================================

    cout << "Reservando memoria..." << endl;

    index.reserve(base_vectors.size());

    cout << "Memoria reservada." << endl;

    cout << endl;


    // ========================================================
    // 8. Construir índice
    // ========================================================

    cout << "Construyendo indice..." << endl;

    auto build_start =
        chrono::high_resolution_clock::now();


    for (size_t i = 0; i < base_vectors.size(); i++) {

        index.add(
            i,
            base_vectors[i].data()
        );
    }


    auto build_end =
        chrono::high_resolution_clock::now();


    double build_time =
        chrono::duration<double>(
            build_end - build_start
        ).count();


    cout << "Vectores en el indice: "
         << index.size()
         << endl;

    cout << "Tiempo de construccion: "
         << build_time
         << " segundos"
         << endl;

    cout << endl;


    // ========================================================
    // 9. Ejecutar consultas
    // ========================================================

    cout << "Ejecutando "
         << queries.size()
         << " consultas..."
         << endl;


    auto search_start =
        chrono::high_resolution_clock::now();


    size_t total_correct = 0;
    size_t total_possible = 0;


    for (size_t q = 0; q < queries.size(); q++) {

        auto results =
            index.search(
                queries[q].data(),
                K
            );


        // ----------------------------------------------------
        // Crear conjunto con los vecinos correctos
        // ----------------------------------------------------

        unordered_set<int> groundtruth_set;

        for (size_t j = 0;
             j < K && j < groundtruth[q].size();
             j++) {

            groundtruth_set.insert(
                groundtruth[q][j]
            );
        }


        // ----------------------------------------------------
        // Contar coincidencias
        // ----------------------------------------------------

        size_t correct = 0;

        for (size_t i = 0;
             i < results.size();
             i++) {

            auto key =
                get_key(results[i].member);

            if (
                groundtruth_set.find(
                    static_cast<int>(key)
                ) != groundtruth_set.end()
            ) {
                correct++;
            }
        }


        total_correct += correct;
        total_possible += K;


        // ----------------------------------------------------
        // Mostrar información de la primera consulta
        // ----------------------------------------------------

        if (q == 0) {

            cout << endl;
            cout << "Primera consulta:" << endl;

            for (size_t i = 0;
                 i < results.size();
                 i++) {

                cout << i + 1
                     << ". ID = "
                     << get_key(results[i].member)
                     << ", distancia = "
                     << results[i].distance
                     << endl;
            }

            cout << endl;


            // ------------------------------------------------
            // Mostrar Ground Truth
            // ------------------------------------------------

            cout << "Ground truth de la primera consulta:"
                 << endl;

            for (size_t i = 0;
                 i < K && i < groundtruth[0].size();
                 i++) {

                cout << i + 1
                     << ". ID = "
                     << groundtruth[0][i]
                     << endl;
            }

            cout << endl;

            cout << "Coincidencias con ground truth: "
                 << correct
                 << "/"
                 << K
                 << endl;

            cout << endl;
        }
    }


    auto search_end =
        chrono::high_resolution_clock::now();


    double search_time =
        chrono::duration<double>(
            search_end - search_start
        ).count();


    // ========================================================
    // 10. Calcular Recall@10
    // ========================================================

    double recall =
        static_cast<double>(total_correct)
        / static_cast<double>(total_possible);


    // ========================================================
    // 11. Calcular QPS
    // ========================================================

    double qps =
        static_cast<double>(queries.size())
        / search_time;


    // ========================================================
    // 12. Resultados finales
    // ========================================================

    cout << "========================================" << endl;
    cout << "          RESULTADOS FINALES" << endl;
    cout << "========================================" << endl;

    cout << "Vectores base: "
         << base_vectors.size()
         << endl;

    cout << "Dimension: "
         << base_vectors[0].size()
         << endl;

    cout << "Consultas: "
         << queries.size()
         << endl;

    cout << "K: "
         << K
         << endl;

    cout << endl;

    cout << "Tiempo construccion: "
         << build_time
         << " s"
         << endl;

    cout << "Tiempo total busqueda: "
         << search_time
         << " s"
         << endl;

    cout << "Tiempo promedio por consulta: "
         << search_time / queries.size()
         << " s"
         << endl;

    cout << "QPS: "
         << qps
         << endl;

    cout << "Recall@10: "
         << recall * 100.0
         << "%"
         << endl;

    cout << endl;

    cout << "Experimento completado correctamente."
         << endl;


    return 0;
}