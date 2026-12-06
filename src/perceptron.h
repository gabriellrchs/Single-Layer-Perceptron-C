/**
 * @file perceptron.h
 * @brief Interface do Perceptron de camada única para classificação binária.
 *
 * Define as estruturas de dados (Dataset e Perceptron) e as funções de
 * leitura de dados, treinamento, aplicação da rede treinada e liberação
 * de memória.
 *
 * Convenções adotadas:
 * - Classes bipolares: d(n), y(n) ∈ {-1, +1}.
 * - Saída do neurônio: y = sgn(u), com u = wᵀx + b e sgn(0) = +1.
 * - Regra de aprendizado de Rosenblatt (online, amostra a amostra):
 *   w(n+1) = w(n) + η · (d(n) − y(n)) · x(n).
 */
#ifndef PERCEPTRON_H
#define PERCEPTRON_H

/**
 * @brief Conjunto de dados (treino ou teste) carregado em memória.
 *
 * As amostras são guardadas como uma matriz alocada dinamicamente,
 * uma linha por amostra. Deve ser liberado com free_dataset().
 */
typedef struct {
    int n_samples;      /**< Quantidade de amostras (linhas do CSV). */
    int n_features;     /**< Quantidade de atributos de entrada (2 na base sintética, 8 na Pima). */
    double **X;         /**< Matriz [n_samples][n_features] com os atributos já padronizados (Z-score). */
    int *y;             /**< Vetor [n_samples] com as classes reais, em {-1, +1}. */
} Dataset;

/**
 * @brief Modelo Perceptron de camada única (um neurônio com função sinal).
 *
 * Criado com create_perceptron() e liberado com free_perceptron().
 */
typedef struct {
    int n_features;         /**< Dimensão da entrada (tamanho do vetor de pesos). */
    double *weights;        /**< Vetor de pesos sinápticos w[0 .. n_features-1]. */
    double bias;            /**< Viés (b), somado ao potencial de ativação. */
    double learning_rate;   /**< Taxa de aprendizado (η). */
    int max_epochs;         /**< Limite máximo de épocas de treinamento. */
    int epochs_run;         /**< Número de épocas efetivamente executadas até a parada. */
} Perceptron;

/* ------------------------------------------------------------------ */
/* Manipulação de dados                                                */
/* ------------------------------------------------------------------ */

/**
 * @brief Lê um arquivo CSV (sem cabeçalho) e o carrega em um Dataset.
 *
 * Cada linha deve ter @p n_features valores reais seguidos da classe
 * inteira (-1 ou +1), separados por vírgula. As dimensões vêm do
 * metadata.txt gerado pelo ETL.
 *
 * @param filepath   Caminho do arquivo CSV a ser lido.
 * @param n_samples  Número de linhas (amostras) esperadas no arquivo.
 * @param n_features Número de atributos por amostra (sem contar a classe).
 * @return Ponteiro para o Dataset alocado, ou NULL se o arquivo não abrir,
 *         faltar memória ou houver erro de leitura. O chamador deve
 *         liberá-lo com free_dataset().
 */
Dataset* load_csv_dataset(const char *filepath, int n_samples, int n_features);

/**
 * @brief Libera toda a memória de um Dataset (matriz X, vetor y e a struct).
 *
 * @param data Dataset a ser liberado. Se for NULL, nada é feito.
 * @return Nada.
 */
void free_dataset(Dataset *data);

/* ------------------------------------------------------------------ */
/* Modelo Perceptron                                                   */
/* ------------------------------------------------------------------ */

/**
 * @brief Cria um Perceptron com pesos e viés inicializados em zero.
 *
 * @param n_features    Dimensão da entrada (quantidade de pesos).
 * @param learning_rate Taxa de aprendizado η usada nas atualizações.
 * @param max_epochs    Número máximo de épocas permitidas no treino.
 * @return Ponteiro para o Perceptron alocado (w(0) = 0, b(0) = 0,
 *         epochs_run = 0). Deve ser liberado com free_perceptron().
 */
Perceptron* create_perceptron(int n_features, double learning_rate, int max_epochs);

/**
 * @brief Aplica a rede a uma única amostra (passo de propagação).
 *
 * Calcula o potencial de ativação u = Σ w[j]·x[j] + b e aplica a função
 * sinal.
 *
 * @param model Perceptron (treinado ou em treinamento).
 * @param x     Vetor de entrada com model->n_features atributos.
 * @return +1 se u >= 0; -1 se u < 0.
 */
int predict_single(const Perceptron *model, const double *x);

/**
 * @brief Treina o Perceptron pela regra de aprendizado de Rosenblatt.
 *
 * Percorre as amostras em ordem, época a época. Quando a saída y difere
 * da classe desejada d, o erro e = d − y vale +2 ou −2 e os parâmetros
 * são atualizados: w[j] += η·e·x[j] e b += η·e.
 * O treino para ao completar uma época sem erros (convergência) ou ao
 * atingir model->max_epochs. Ao final, model->epochs_run guarda o número
 * de épocas executadas.
 *
 * @param model          Perceptron a ser treinado (modificado no lugar).
 * @param train_data     Conjunto de treino.
 * @param error_log_path Caminho do CSV de log ("epoch,errors") com o número
 *                       de erros de classificação em cada época. Se não for
 *                       possível criar o arquivo, o treino ocorre sem log.
 * @return Nada (o resultado fica em model->weights, model->bias e
 *         model->epochs_run).
 */
void train_perceptron(Perceptron *model, const Dataset *train_data, const char *error_log_path);

/**
 * @brief Aplica a rede treinada ao conjunto de teste e salva as predições.
 *
 * Grava um CSV com cabeçalho "y_true,y_pred,score_u", uma linha por
 * amostra: classe real, classe prevista (sgn(u)) e o potencial contínuo u,
 * usado depois no cálculo da curva ROC/AUC.
 *
 * @param model         Perceptron já treinado.
 * @param test_data     Conjunto de teste.
 * @param pred_out_path Caminho do CSV de saída com as predições.
 * @return Nada. Se o arquivo não puder ser criado, imprime um erro em
 *         stderr e retorna sem gravar.
 */
void evaluate_and_save(const Perceptron *model, const Dataset *test_data, const char *pred_out_path);

/**
 * @brief Libera a memória de um Perceptron (vetor de pesos e a struct).
 *
 * @param model Perceptron a ser liberado. Se for NULL, nada é feito.
 * @return Nada.
 */
void free_perceptron(Perceptron *model);

#endif /* PERCEPTRON_H */
