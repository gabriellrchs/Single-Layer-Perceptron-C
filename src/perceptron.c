/**
 * @file perceptron.c
 * @brief Implementação do Perceptron de camada única (leitura de dados,
 *        treinamento, aplicação da rede e liberação de memória).
 *
 * A documentação completa de cada função também está em perceptron.h.
 */
#include <stdio.h>
#include <stdlib.h>
#include "perceptron.h"

/**
 * @brief Lê um arquivo CSV (sem cabeçalho) e o carrega em um Dataset.
 *
 * Cada linha deve ter @p n_features valores reais seguidos da classe
 * inteira (-1 ou +1), separados por vírgula.
 *
 * @param filepath   Caminho do arquivo CSV a ser lido.
 * @param n_samples  Número de linhas (amostras) esperadas no arquivo.
 * @param n_features Número de atributos por amostra (sem contar a classe).
 * @return Ponteiro para o Dataset alocado, ou NULL em caso de erro de
 *         abertura, memória ou leitura. Liberar com free_dataset().
 */
Dataset* load_csv_dataset(const char *filepath, int n_samples, int n_features) {
    FILE *fp = fopen(filepath, "r");
    if (!fp) {
        fprintf(stderr, "Erro ao abrir o arquivo: %s\n", filepath);
        return NULL;
    }

    Dataset *data = (Dataset*) malloc(sizeof(Dataset));
    if (!data) {
        fclose(fp);
        return NULL;
    }

    data->n_samples = n_samples;
    data->n_features = n_features;
    // calloc zera os ponteiros das linhas: se a alocação falhar no meio,
    // free_dataset() pode liberar com segurança (free(NULL) não faz nada)
    data->X = (double**) calloc(n_samples, sizeof(double*));
    data->y = (int*) malloc(n_samples * sizeof(int));

    if (!data->X || !data->y) {
        free_dataset(data);
        fclose(fp);
        return NULL;
    }

    for (int i = 0; i < n_samples; i++) {
        data->X[i] = (double*) malloc(n_features * sizeof(double));
        if (!data->X[i]) {
            free_dataset(data);
            fclose(fp);
            return NULL;
        }

        // Lê os atributos da linha i ("%lf," consome o valor e a vírgula seguinte)
        for (int j = 0; j < n_features; j++) {
            if (fscanf(fp, "%lf,", &data->X[i][j]) != 1) {
                fprintf(stderr, "Erro de leitura na linha %d, coluna %d de %s\n", i, j, filepath);
                free_dataset(data);
                fclose(fp);
                return NULL;
            }
        }

        // Último campo da linha: classe desejada d(n) em {-1, +1}
        if (fscanf(fp, "%d", &data->y[i]) != 1) {
            fprintf(stderr, "Erro ao ler target na linha %d de %s\n", i, filepath);
            free_dataset(data);
            fclose(fp);
            return NULL;
        }
    }

    fclose(fp);
    return data;
}

/**
 * @brief Libera toda a memória de um Dataset (matriz X, vetor y e a struct).
 *
 * @param data Dataset a ser liberado. Se for NULL, nada é feito.
 * @return Nada.
 */
void free_dataset(Dataset *data) {
    if (!data) return;
    for (int i = 0; i < data->n_samples; i++) {
        free(data->X[i]);
    }
    free(data->X);
    free(data->y);
    free(data);
}

/**
 * @brief Cria um Perceptron com pesos e viés inicializados em zero.
 *
 * @param n_features    Dimensão da entrada (quantidade de pesos).
 * @param learning_rate Taxa de aprendizado η usada nas atualizações.
 * @param max_epochs    Número máximo de épocas permitidas no treino.
 * @return Ponteiro para o Perceptron alocado (w(0) = 0, b(0) = 0).
 *         Liberar com free_perceptron().
 */
Perceptron* create_perceptron(int n_features, double learning_rate, int max_epochs) {
    Perceptron *model = (Perceptron*) malloc(sizeof(Perceptron));
    model->n_features = n_features;
    model->learning_rate = learning_rate;
    model->max_epochs = max_epochs;
    model->epochs_run = 0;
    model->weights = (double*) malloc(n_features * sizeof(double));

    // Inicialização nula: w(0) = 0 e b(0) = 0
    for (int j = 0; j < n_features; j++) {
        model->weights[j] = 0.0;
    }
    model->bias = 0.0;

    return model;
}

/**
 * @brief Aplica a rede a uma única amostra.
 *
 * Calcula o potencial de ativação u = Σ w[j]·x[j] + b e aplica a função
 * sinal.
 *
 * @param model Perceptron (treinado ou em treinamento).
 * @param x     Vetor de entrada com model->n_features atributos.
 * @return +1 se u >= 0; -1 se u < 0.
 */
int predict_single(const Perceptron *model, const double *x) {
    double u = model->bias;

    for (int j = 0; j < model->n_features; j++) {
        u += model->weights[j] * x[j];
    }

    // Função sinal: sgn(u) = -1 se u < 0, +1 se u >= 0
    if (u < 0.0) {
        return -1;
    }

    return 1;
}

/**
 * @brief Treina o Perceptron pela regra de aprendizado de Rosenblatt.
 *
 * Atualização online: para cada amostra classificada errada,
 * w[j] += η·(d − y)·x[j] e b += η·(d − y). Para ao completar uma época
 * sem erros ou ao atingir model->max_epochs.
 *
 * @param model          Perceptron a ser treinado (modificado no lugar).
 * @param train_data     Conjunto de treino.
 * @param error_log_path Caminho do CSV de log ("epoch,errors"). Se não puder
 *                       ser criado, o treino ocorre sem log.
 * @return Nada (resultado em model->weights, model->bias e model->epochs_run).
 */
void train_perceptron(Perceptron *model, const Dataset *train_data, const char *error_log_path) {
    FILE *log_fp = fopen(error_log_path, "w");
    if (log_fp) {
        fprintf(log_fp, "epoch,errors\n");
    }

    for (int epoch = 1; epoch <= model->max_epochs; epoch++) {
        int epoch_errors = 0;

        for (int i = 0; i < train_data->n_samples; i++) {
            int y_pred = predict_single(model, train_data->X[i]);
            // Erro e = d(n) − y(n): como d, y ∈ {-1, +1}, vale 0 (acerto) ou ±2 (erro)
            int error = train_data->y[i] - y_pred;

            if (error != 0) {
                epoch_errors++;
                // Atualiza pesos e viés apenas quando há erro de classificação
                for (int j = 0; j < model->n_features; j++) {
                    model->weights[j] += model->learning_rate * error * train_data->X[i][j];
                }
                model->bias += model->learning_rate * error;
            }
        }

        model->epochs_run = epoch;

        if (log_fp) {
            fprintf(log_fp, "%d,%d\n", epoch, epoch_errors);
        }

        // Critério de parada antecipada: convergiu (zero erros na época)
        if (epoch_errors == 0) {
            break;
        }
    }

    if (log_fp) {
        fclose(log_fp);
    }
}

/**
 * @brief Aplica a rede treinada ao conjunto de teste e salva as predições.
 *
 * Grava um CSV "y_true,y_pred,score_u": classe real, classe prevista e o
 * potencial contínuo u (usado na curva ROC/AUC).
 *
 * @param model         Perceptron já treinado.
 * @param test_data     Conjunto de teste.
 * @param pred_out_path Caminho do CSV de saída com as predições.
 * @return Nada. Se o arquivo não puder ser criado, imprime um erro em stderr.
 */
void evaluate_and_save(const Perceptron *model, const Dataset *test_data, const char *pred_out_path) {
    FILE *out_fp = fopen(pred_out_path, "w");
    if (!out_fp) {
        fprintf(stderr, "Erro ao criar arquivo de predições: %s\n", pred_out_path);
        return;
    }

    fprintf(out_fp, "y_true,y_pred,score_u\n");
    for (int i = 0; i < test_data->n_samples; i++) {
        // Calcula o potencial de ativação contínuo u (o mesmo de predict_single,
        // mas mantido aqui para também salvar o valor de u)
        double u = model->bias;
        for (int j = 0; j < model->n_features; j++) {
            u += model->weights[j] * test_data->X[i][j];
        }
        int y_pred = (u >= 0.0) ? 1 : -1;

        fprintf(out_fp, "%d,%d,%.6f\n", test_data->y[i], y_pred, u);
    }

    fclose(out_fp);
}

/**
 * @brief Libera a memória de um Perceptron (vetor de pesos e a struct).
 *
 * @param model Perceptron a ser liberado. Se for NULL, nada é feito.
 * @return Nada.
 */
void free_perceptron(Perceptron *model) {
    if (!model) return;
    free(model->weights);
    free(model);
}
