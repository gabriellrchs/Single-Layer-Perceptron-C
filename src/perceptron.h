#ifndef PERCEPTRON_H
#define PERCEPTRON_H

// Estrutura para armazenar um conjunto de dados (treino ou teste)
typedef struct {
    int n_samples;      // Quantidade de linhas (amostras)
    int n_features;     // Quantidade de colunas de entrada (2 ou 4)
    double **X;         // Matriz [n_samples][n_features] com os atributos
    int *y;             // Vetor [n_samples] com as classes reais (0 ou 1)
} Dataset;

// Estrutura que representa o modelo Perceptron de camada única
typedef struct {
    int n_features;         // Dimensão da entrada
    double *weights;        // Vetor de pesos w[0 ... n_features-1]
    double bias;            // Viés (b)
    double learning_rate;   // Taxa de aprendizado (eta)
    int max_epochs;         // Limite máximo de épocas
    int epochs_run;         // Quantas épocas realmente rodou até parar
} Perceptron;

// Funções de manipulação de dados
Dataset* load_csv_dataset(const char *filepath, int n_samples, int n_features);
void free_dataset(Dataset *data);

// Funções do modelo Perceptron
Perceptron* create_perceptron(int n_features, double learning_rate, int max_epochs);
int predict_single(const Perceptron *model, const double *x);
void train_perceptron(Perceptron *model, const Dataset *train_data, const char *error_log_path);
void evaluate_and_save(const Perceptron *model, const Dataset *test_data, const char *pred_out_path);
void free_perceptron(Perceptron *model);

#endif