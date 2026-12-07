/**
 * @file main.c
 * @brief Ponto de entrada: executa todos os experimentos do Perceptron.
 *
 * Para cada uma das quatro bases, treina e avalia um Perceptron em cada um dos
 * 10 folds e para cada taxa de aprendizado η ∈ {0.001, 0.01, 0.1}.
 * Deve ser executado a partir da raiz do projeto, pois usa os caminhos
 * relativos data/processed/<base>/ e results/<base>/.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "perceptron.h"

/**
 * @brief Busca no metadata.txt as dimensões de um arquivo de fold.
 *
 * O metadata.txt (gerado pelo ETL) tem uma linha por arquivo no formato
 * "nome_arquivo,linhas,colunas", onde colunas é o número de atributos.
 *
 * @param meta_path       Caminho do metadata.txt da base.
 * @param target_filename Nome do arquivo procurado (ex.: "fold_0_train.csv").
 * @param n_samples       [saída] Recebe o número de amostras do arquivo.
 * @param n_features      [saída] Recebe o número de atributos por amostra.
 * @return 1 se o arquivo foi encontrado; 0 se o metadata não abriu ou o
 *         arquivo não consta nele (mensagem de erro em stderr).
 */
int get_metadata_info(const char *meta_path, const char *target_filename, int *n_samples, int *n_features) {
    FILE *fp = fopen(meta_path, "r");
    if (!fp) {
        fprintf(stderr, "Erro ao abrir metadata: %s\n", meta_path);
        return 0;
    }

    char filename[128];
    int rows, cols;

    // Lê cada linha no formato: nome_arquivo,linhas,colunas
    while (fscanf(fp, "%127[^,],%d,%d\n", filename, &rows, &cols) == 3) {
        if (strcmp(filename, target_filename) == 0) {
            *n_samples = rows;
            *n_features = cols;
            fclose(fp);
            return 1;
        }
    }

    fclose(fp);
    fprintf(stderr, "Arquivo %s nao encontrado em %s\n", target_filename, meta_path);
    return 0;
}

/**
 * @brief Executa a validação cruzada completa de uma base de dados.
 *
 * Para cada taxa de aprendizado e cada fold: carrega treino e teste,
 * cria um Perceptron com w(0) = 0, treina, avalia no teste e libera a
 * memória. Arquivos gerados em results/<dataset_name>/:
 * - errors_lr<η>_fold<k>.csv : erros de treino por época;
 * - preds_lr<η>_fold<k>.csv  : y real, y previsto e potencial u no teste;
 * - summary_models.csv       : épocas executadas, viés e pesos finais.
 *
 * @param dataset_name   Nome da base (subpasta em data/processed/ e results/).
 * @param n_folds        Número de folds da validação cruzada.
 * @param learning_rates Vetor com as taxas de aprendizado a testar.
 * @param n_lrs          Quantidade de elementos em @p learning_rates.
 * @param max_epochs     Limite de épocas de treinamento por modelo.
 * @return Nada. Em caso de erro de leitura ou escrita, imprime a mensagem
 *         em stderr e interrompe a base atual.
 */
void run_experiment_suite(const char *dataset_name, int n_folds, const double *learning_rates, int n_lrs, int max_epochs) {
    char meta_path[256];
    snprintf(meta_path, sizeof(meta_path), "data/processed/%s/metadata.txt", dataset_name);

    char summary_path[256];
    snprintf(summary_path, sizeof(summary_path), "results/%s/summary_models.csv", dataset_name);
    FILE *sum_fp = fopen(summary_path, "w");
    if (!sum_fp) {
        fprintf(stderr, "Erro ao criar arquivo de resumo: %s (verifique se a pasta results/%s existe)\n", summary_path, dataset_name);
        return;
    }

    // Cabeçalho do arquivo de resumo de modelos treinados
    fprintf(sum_fp, "learning_rate,fold,epochs_run,bias,weights\n");

    printf("\n====================================================\n");
    printf("INICIANDO EXPERIMENTOS: %s\n", dataset_name);
    printf("====================================================\n");

    for (int lr_idx = 0; lr_idx < n_lrs; lr_idx++) {
        double lr = learning_rates[lr_idx];
        printf("\n--- Taxa de Aprendizado (eta) = %.4f ---\n", lr);

        for (int fold = 0; fold < n_folds; fold++) {
            char train_file[64], test_file[64];
            snprintf(train_file, sizeof(train_file), "fold_%d_train.csv", fold);
            snprintf(test_file, sizeof(test_file), "fold_%d_test.csv", fold);

            // Dimensões de cada arquivo vêm do metadata.txt (leitura segura em C)
            int train_samples, test_samples, n_features;
            if (!get_metadata_info(meta_path, train_file, &train_samples, &n_features) ||
                !get_metadata_info(meta_path, test_file, &test_samples, &n_features)) {
                fclose(sum_fp);
                return;
            }

            char train_path[256], test_path[256];
            snprintf(train_path, sizeof(train_path), "data/processed/%s/%s", dataset_name, train_file);
            snprintf(test_path, sizeof(test_path), "data/processed/%s/%s", dataset_name, test_file);

            // 1. Carrega os dados do fold
            Dataset *train_data = load_csv_dataset(train_path, train_samples, n_features);
            Dataset *test_data = load_csv_dataset(test_path, test_samples, n_features);
            if (!train_data || !test_data) {
                free_dataset(train_data);
                free_dataset(test_data);
                fclose(sum_fp);
                return;
            }

            // 2. Cria e treina o Perceptron (w(0) = 0, b(0) = 0)
            Perceptron *model = create_perceptron(n_features, lr, max_epochs);

            char error_log_path[256];
            snprintf(error_log_path, sizeof(error_log_path), "results/%s/errors_lr%.4f_fold%d.csv", dataset_name, lr, fold);
            train_perceptron(model, train_data, error_log_path);

            // 3. Avalia no conjunto de teste e salva as predições
            char pred_out_path[256];
            snprintf(pred_out_path, sizeof(pred_out_path), "results/%s/preds_lr%.4f_fold%d.csv", dataset_name, lr, fold);
            evaluate_and_save(model, test_data, pred_out_path);

            // 4. Registra resumo (épocas rodadas, bias e pesos separados por ';')
            fprintf(sum_fp, "%.4f,%d,%d,%.6f,", lr, fold, model->epochs_run, model->bias);
            for (int j = 0; j < n_features; j++) {
                fprintf(sum_fp, "%.6f%s", model->weights[j], (j < n_features - 1) ? ";" : "\n");
            }

            printf("Fold %d | Epocas: %4d | Bias: %7.4f\n", fold, model->epochs_run, model->bias);

            // 5. Libera memória da iteração
            free_perceptron(model);
            free_dataset(train_data);
            free_dataset(test_data);
        }
    }

    fclose(sum_fp);
}

/**
 * @brief Executa os experimentos nas quatro bases de dados.
 *
 * Configuração: 10 folds, até 1000 épocas e η ∈ {0.001, 0.01, 0.1}.
 * Total: 4 bases × 3 taxas × 10 folds = 120 modelos treinados.
 *
 * @return 0 ao terminar (erros de leitura e escrita são reportados em
 *         stderr por run_experiment_suite()).
 */
int main() {
    int n_folds = 10;
    int max_epochs = 1000;
    double learning_rates[] = {0.001, 0.01, 0.1};
    int n_lrs = 3;

    // Experimento 1: Base Sintética 2D Linearmente Separável
    run_experiment_suite("sintetica_2d_linear", n_folds, learning_rates, n_lrs, max_epochs);

    // Experimento 2: Base Real UCI Pima Indians Diabetes (8D, Não-Linearmente Separável)
    run_experiment_suite("uci_pima_diabetes_8d", n_folds, learning_rates, n_lrs, max_epochs);

    // Experimento 3: Base Sintética 2D Sobreposta e Balanceada (200/200)
    run_experiment_suite("sintetica_2d_sobreposta", n_folds, learning_rates, n_lrs, max_epochs);

    // Experimento 4: Base Sintética 2D Sobreposta e Desbalanceada (360/40)
    // Mesmos centros e desvio do Experimento 3: só a proporção das classes muda
    run_experiment_suite("sintetica_2d_desbalanceada", n_folds, learning_rates, n_lrs, max_epochs);

    printf("\nTodos os experimentos concluidos com sucesso!\n");
    return 0;
}
