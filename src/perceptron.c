#include <stdio.h>
#include <stdlib.h>
#include "perceptron.h"

// Lê os datasets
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

        for (int j = 0; j < n_features; j++) {
            if (fscanf(fp, "%lf,", &data->X[i][j]) != 1) {
                fprintf(stderr, "Erro de leitura na linha %d, coluna %d de %s\n", i, j, filepath);
                free_dataset(data);
                fclose(fp);
                return NULL;
            }
        }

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

// Desaloca memória da struct Data
void free_dataset(Dataset *data) {
    if (!data) return;
    for (int i = 0; i < data->n_samples; i++) {
        free(data->X[i]);
    }
    free(data->X);
    free(data->y);
    free(data);
}

Perceptron* create_perceptron(int n_features, double learning_rate, int max_epochs) {
    Perceptron *model = (Perceptron*) malloc(sizeof(Perceptron));
    model->n_features = n_features;
    model->learning_rate = learning_rate;
    model->max_epochs = max_epochs;
    model->epochs_run = 0;
    model->weights = (double*) malloc(n_features * sizeof(double));

    // Inicializa pesos e viés em 0
    for (int j = 0; j < n_features; j++) {
        model->weights[j] = 0.0;
    }
    model->bias = 0.0;

    return model;
}

// Função de aplicação da rede: calcula u = sum(w_i * x_i) + bias e aplica degrau
int predict_single(const Perceptron *model, const double *x) {
    double u = model->bias;
    
    for (int j = 0; j < model->n_features; j++) {
        u += model->weights[j] * x[j];
    }
    
    if (u < 0.0) {
        return -1;
    }

    return 1;
}

// Algoritmo de treinamento pela Regra Delta do Perceptron
void train_perceptron(Perceptron *model, const Dataset *train_data, const char *error_log_path) {
    FILE *log_fp = fopen(error_log_path, "w");
    if (log_fp) {
        fprintf(log_fp, "epoch,errors\n");
    }

    for (int epoch = 1; epoch <= model->max_epochs; epoch++) {
        int epoch_errors = 0;

        for (int i = 0; i < train_data->n_samples; i++) {
            int y_pred = predict_single(model, train_data->X[i]);
            int error = train_data->y[i] - y_pred; // Pode ser 0, +1 ou -1

            if (error != 0) {
                epoch_errors++;
                // Atualiza pesos e bias apenas quando há erro de classificação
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

        // Critério de parada antecipada: convergiu perfeitamente (zero erros na época)
        if (epoch_errors == 0) {
            break;
        }
    }

    if (log_fp) {
        fclose(log_fp);
    }
}

// Aplica a rede já treinada no conjunto de teste e salva y_real, y_previsto e o potencial u (para ROC/AUC)
void evaluate_and_save(const Perceptron *model, const Dataset *test_data, const char *pred_out_path) {
    FILE *out_fp = fopen(pred_out_path, "w");
    if (!out_fp) {
        fprintf(stderr, "Erro ao criar arquivo de predições: %s\n", pred_out_path);
        return;
    }

    fprintf(out_fp, "y_true,y_pred,score_u\n");
    for (int i = 0; i < test_data->n_samples; i++) {
        // Calcula o potencial de ativação contínuo u
        double u = model->bias;
        for (int j = 0; j < model->n_features; j++) {
            u += model->weights[j] * test_data->X[i][j];
        }
        int y_pred = (u >= 0.0) ? 1 : -1;

        fprintf(out_fp, "%d,%d,%.6f\n", test_data->y[i], y_pred, u);
    }

    fclose(out_fp);
}

void free_perceptron(Perceptron *model) {
    if (!model) return;
    free(model->weights);
    free(model);
}