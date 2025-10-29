"""
Módulo: SimpleLinearRegression
Implementação manual de Regressão Linear Simples (OLS) sem uso
de bibliotecas externas.
"""


class SimpleLinearRegression:
    """
    Classe para ajustar um modelo de regressão linear simples da forma:
        y = b0 + b1 * x
    Onde:
        b0 → intercepto
        b1 → coeficiente angular (inclinação)
    """

    def __init__(self):
        """
        Inicializa os coeficientes do modelo como None (ainda não ajustados).
        """
        self.b0 = None  # Intercepto (b0)
        self.b1 = None  # Inclinação (b1)

    def fit(self, X, y):
        """
        Treina o modelo utilizando o método dos Mínimos Quadrados
        Ordinários (OLS).

        Args:
            X (list[float]): variável independente (entradas)
            y (list[float]): variável dependente (saídas)

        Fórmulas matemáticas utilizadas:
            b1 (inclinação) = Σ[(xi - média_x)(yi - média_y)]
            / Σ[(xi - média_x)²]
            b0 (intercepto) = média_y - b1 * média_x

        Ou seja, o modelo ajustado segue a equação:
            y = b0 + b1 * x
        """
        n = len(X)
        media_x = sum(X) / n
        media_y = sum(y) / n

        # Soma dos produtos cruzados e soma dos quadrados
        numerador = 0
        denominador = 0
        for i in range(n):
            numerador += (X[i] - media_x) * (y[i] - media_y)
            denominador += (X[i] - media_x) ** 2

        # Cálculo dos coeficientes
        self.b1 = numerador / denominador
        self.b0 = media_y - self.b1 * media_x

    def predict(self, X):
        """
        Gera previsões para uma lista de valores de entrada.

        Args:
            X (list[float]): valores de entrada

        Returns:
            list[float]: valores previstos de y

        Fórmula usada para previsão:
            ŷ = b0 + b1 * x
        """
        return [self.b0 + self.b1 * x for x in X]

    def r2_score(self, y_true, y_pred):
        """
        Calcula o coeficiente de determinação R² do modelo.

        Args:
            y_true (list[float]): valores reais
            y_pred (list[float]): valores previstos

        Returns:
            float: valor de R² (0 a 1)

        Fórmula:
            R² = 1 - (SS_res / SS_total)
            onde:
                SS_res = Σ(yi - ŷi)²  → soma dos erros quadráticos
                SS_total = Σ(yi - média_y)²  → variabilidade total dos dados
        """
        media_y = sum(y_true) / len(y_true)
        ss_total = sum((yi - media_y) ** 2 for yi in y_true)
        ss_res = sum((y_true[i] - y_pred[i]) ** 2 for i in range(len(y_true)))
        return 1 - ss_res / ss_total
