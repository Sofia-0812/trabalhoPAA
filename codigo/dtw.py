import numpy as np

def dtw(A, B, r=None, apenas_dist=True):
    """
    Implementação do algoritmo Dynamic Time Warping (DTW) baseada na 
    formulação com Programação Dinâmica de Sakoe e Chiba (1978).
    
    Características desta implementação:
    - Forma Simétrica sem Restrição de Inclinação (P=0).
    - Janela de restrição de ajuste (Adjustment Window) r.
    - Distância Euclidiana ao quadrado como medida de distância local d(i,j).
    """

    # 1. Verificação de Dimensionalidade
    # Para bases de dados como o UCR Archive, as séries temporais são univariadas (1D).
    A = np.asarray(A)
    B = np.asarray(B)
    if A.ndim != 1 or B.ndim != 1:
        raise ValueError("Erro: As séries temporais devem ser univariadas (1D).")

    I = len(A)
    J = len(B)

    # Se r não for fornecido, assume o tamanho da maior série (sem restrição de janela)
    if r is None:
        r = max(I, J)

    # Trava de segurança:
    # O caminho de alinhamento deve terminar na coordenada (I, J). Se a diferença absoluta de 
    # tamanho entre as séries for maior que a janela r, o ponto de chegada ficará fora da área 
    # permitida (|I - J| > r), tornando o alinhamento impossível. 
    if abs(I - J) > r:
        return np.inf if apenas_dist else (np.inf, None, None)
    
    # 2. Inicialização da Matriz de Custo Acumulado (Programação Dinâmica):
    # Na técnica de Programação Dinâmica, soluções de subproblemas são armazenadas 
    # em tabelas para evitar recálculo. Cada célula g[i, j] armazenará o menor custo 
    # de alinhamento desde o início das séries até os pontos A[i] e B[j]. Criamos a 
    # matriz com dimensões (I + 1) x (J + 1) e a preenchemos com infinito. A linha 0 e 
    # a coluna 0 atuam como sentinelas (barreiras de infinito) que eliminam a necessidade 
    # de verificações condicionais durante o laço principal para identificar bordas.
    g = np.full((I + 1, J + 1), np.inf)

    # Matriz de Ponteiros para o Backtracking:
    # O Backtracking, nesta implementação, só é necessário se o objetivo for recuperar a 
    # Warping Function (o caminho de alinhamento). Ele não será feito caso o objetivo seja 
    # apenas encontrar o custo mínimo global (distância final), como para achar, dentre várias 
    # séries, aquela que é mais semelhante à que está sendo testada em um problema de classificação.
    # Inicializa-se com o sentinela -1 para garantir que células não visitadas acusem erro 
    # se acessadas indevidamente na volta.
    if not apenas_dist:
        direcoes = np.full((I + 1, J + 1), -1, dtype=int)

    # 3. Condição Inicial e Origem Virtual
    # O artigo de Sakoe e Chiba assume implicitamente uma origem c(0) = (0,0).
    # Ao definir g[0, 0] = 0, quando o algoritmo calcular g[1, 1], ele somará o custo da 
    # transição diagonal (2 * d) ao valor de g[0, 0] (0). Os caminhos horizontais e verticais 
    # usarão g[0, 1] e g[1, 0], que são infinito. Logo, o custo mínimo deste primeiro passo será 
    # o da diagonal e g[1, 1] receberá 2 * d(1, 1), satisfazendo a equação de condição inicial do 
    # artigo sem uso de condicionais.
    g[0, 0] = 0

    # 4. Preenchimento da Matriz de Custos Acumulados
    for j in range(1, J + 1): # vai de j = 1 a j = J
        
        # Restrição da Janela de Ajuste (Adjustment Window)
        # A "deformação" no eixo do tempo em casos normais não deve causar uma diferença de sincronia 
        # (timing difference) muito excessiva. A janela impõe a restrição |i - j| <= r para impedir 
        # mapeamentos que associem dois elementos das séries temporais que tenham ocorrido em momentos muito 
        # distintos, impedindo alinhamentos irreais. 

        # Ajustamos os limites do laço interno para visitar apenas as células permitidas, garantindo
        # que estejam dentro da janela de ajuste e que existam na matriz.
        i_inicio = max(1, j - r)
        i_fim = min(I, j + r)

        for i in range(i_inicio, i_fim + 1):

            # Distância local: Diferença Quadrática (Euclidiana ao Quadrado).
            # Como a matriz g possui tamanho I+1, j+1 e desconsidera a linha e a coluna 0
            # (simulando índices baseados em 1 como no artigo), subtraímos 1 dos iteradores para 
            # acessar os índices originais 0-based do Python nas séries temporais. 
            d = (A[i-1] - B[j-1])**2

            # Custos das transições com os pesos de Sakoe-Chiba (Forma Simétrica, P=0):
            # w_diagonal = 2, w_vertical = 1, w_horizontal = 1.
            # Essa ponderação resolve o viés geométrico que favorece as diagonais, além de garantir 
            # que o coeficiente de normalização seja sempre a constante N = I + J, independentemente 
            # de qual for o caminho de alinhamento final, o que dispensa a necessidade de fazer Backtracking 
            # para achar o tamanho exato de um caminho para o cálculo do custo mínimo normalizado.
            custo_diagonal   = g[i-1, j-1] + 2 * d
            custo_vertical   = g[i, j-1]   + d
            custo_horizontal = g[i-1, j]   + d

            # Subestrutura Ótima (Equação de Recorrência - DP Equation):
            # A solução ótima para o ponto (i, j) é obtida pelo mínimo entre as soluções ótimas dos três 
            # subproblemas adjacentes anteriores.
            custo_minimo = min(custo_diagonal, custo_vertical, custo_horizontal)
            g[i, j] = custo_minimo

            # Anota a decisão localmente ótima tomada para não ter que recalcular durante a etapa de reconstrução 
            # do caminho (Backtracking).
            # Legenda: 0 (Diagonal), 1 (Vertical), 2 (Horizontal).
            if not apenas_dist:
                if custo_minimo == custo_diagonal:
                    direcoes[i, j] = 0
                elif custo_minimo == custo_vertical:
                    direcoes[i, j] = 1
                else:
                    direcoes[i, j] = 2

    # 5. Cálculo da Distância Final Normalizada (Time-normalized distance):
    # Como a forma simétrica garante a constante N = I + J, dividimos o custo global acumulado na última célula 
    # g[I, J] por essa constante. A raiz quadrada é extraída para reverter a elevação ao quadrado feita no cálculo
    # da distância local d(i,j).
    D = np.sqrt(g[I, J]) / (I + J)

    # Em tarefas de classificação, apenas a distância final é necessária. Então, omitir a reconstrução do caminho 
    # reduz o tempo e o uso de memória.
    if apenas_dist:
        return D

    # 6. Backtracking (Reconstrução da Função de Correspondência F): 
    # F mapeia o pareamento entre as séries. Começamos no ponto final (I, J) e percorremos o caminho inverso utilizando 
    # a matriz de direções preenchida na etapa de ida.
    F = [(I-1, J-1)] 
    i, j = I, J
    
    while i > 1 or j > 1:
        passo = direcoes[i, j]
        if passo == -1: 
            raise ValueError(f"Erro de Backtracking: Tentativa de acessar célula não calculada em i={i}, j={j}.")
        elif passo == 0:     # Veio da diagonal (g[i-1, j-1])
            i, j = i-1, j-1
        elif passo == 1:   # Veio da vertical (g[i, j-1])
            j = j - 1
        else:              # Veio da horizontal (g[i-1, j])
            i = i - 1
        F.append((i - 1, j - 1)) # Para retornar os índices no padrão 0-based do Python

    # No retorno:
    # - A matriz de custo retorna g[1:, 1:] descartando as barreiras sentinelas de infinito.
    # - A lista F é invertida ([::-1]) para refletir a ordem cronológica do caminho: c(1) até c(K).
    return D, g[1:, 1:], F[::-1] 