import numpy as np

def dtw(A, B, r=0, apenas_dist=True):
    """
    Implementação do DTW com Programação Dinâmica ( base principalmente no artigo de Sakoe-Chiba 1978.).
    Versão simétrica, com P=0, janela de restrição r e distância euclidiana ao 
    quadrado como medida de distância local.
    """

    # 1. Verificação de Dimensionalidade (Garante que são univariadas). Pois as bases UTR são todas univariadas.
    A = np.asarray(A)
    B = np.asarray(B)
    if A.ndim != 1 or B.ndim != 1:
        raise ValueError("Erro: As séries temporais devem ser univariadas (1D).")

    I = len(A)
    J = len(B)
    
    # 2. Inicialização da Matriz de Custo Acumulado. Explicar o que cada celula da matriz representa.
    # Preenche com infinito e cria Coluna e linha de preenchimento sentinela lá para 
    # blindar as bordas e evitar ter que ficar fazendo um monte de teste e poder criar a origem virtual e a matriz com os dados importantes
    # em si é a partir da linha 1 e coluna 1, como se fosse 1-based. 
    g = np.full((I + 1, J + 1), np.inf)

    # Matriz para otimizar o backtracking (0: diagonal, 1: vertical, 2: horizontal)
    # O backtracking é necessário apenas quando quer recuperar o alinhamento, a função de correspondência.
    # Para achar o custo mínimo global, ou seja, a distância final, não é necessário na abordagem que fizemos.
    # Falar brevemente de pq inicializar com -1.
    if not apenas_dist:
        direcoes = np.full((I + 1, J + 1), -1, dtype=int)

    # Origem Virtual: 
    g[0, 0] = 0
    
    # Condição inicial: Logo, g[1,1] = 2 * (A[0] - B[0])**2 , que é a condição inicial segundo o artigo. 
    # Pois quando for testar i = 1 e j = 1, g[1,0] = g[0,1] = inf, e g[1,1] = 0, ou seja, 
    # custo_diagonal = g[i-1, j-1] + 2 * d será o menor custo.

    # Preenchimento da Matriz de Custo 
    for j in range(1, J + 1): # vai de j=1 a j=J
        
        # Restrição da janela de Sakoe-Chiba. Explicar um poco melhor. 
        i_inicio = max(1, j - r)
        i_fim = min(I, j + r)

        for i in range(i_inicio, i_fim + 1):

            # Distância local: Diferença Quadrática (Euclidiana ao Quadrado). Explicar brevemente as vantagens 
            # Citar que nas séries tem que colocar esse -1 pq elas são 0 based.
            d = (A[i-1] - B[j-1])**2

            # Custos das transições com os pesos de Sakoe-Chiba P=0. Explicar brevemente a vantagem dos pesos
            # de impedir o viés geométrico a favor de diagonais e que permitem que N = I + J sempre e aí não tem 
            # que fazer backtracking para achar o tamanho exato do caminho quando se quer apenas achar o custo mínimo, a distância final.
            custo_diagonal   = g[i-1, j-1] + 2 * d
            custo_vertical   = g[i, j-1]   + d
            custo_horizontal = g[i-1, j]   + d

           # Encontra o menor custo. Falar de Programacao Dinamica.
            custo_minimo = min(custo_diagonal, custo_vertical, custo_horizontal)
            g[i, j] = custo_minimo

            # Anota de onde veio para não ter que recalcular na volta. 
            if not apenas_dist:
                if custo_minimo == custo_diagonal:
                    direcoes[i, j] = 0
                elif custo_minimo == custo_vertical:
                    direcoes[i, j] = 1
                else:
                    direcoes[i, j] = 2

    # Cálculo da Distância Final, do custo global mínimo (Raiz quadrada pois as dists locais foram calculadas
    # como o quadrado, normalizado por I+J). Falar de programação Dinâmica.
    D = np.sqrt(g[I, J]) / (I + J)

    # Se estiver rodando apenas para achar o menor custo, a menor distância, como para classificar, pode parar por aqui.
    if apenas_dist:
        return D

    # Backtracking Otimizado (Para achar a função de correspondência)
    F = [(I, J)] # Função que mapeia cada elemento de uma série A a cada elemento de uma série B.

    # Explicar um pouco melhor essa parte
    i, j = I, J

    while i > 1 or j > 1:
        passo = direcoes[i, j]
        if passo == 0:     # Veio da diagonal
            i, j = i-1, j-1
        elif passo == 1:   # Veio da vertical
            j = j - 1
        else:             # Veio da horizontal
            i = i - 1
        F.append((i, j))

    return D, g[1:, 1:], F[::-1] # para pegar a matriz de custos sem o padding e para pegar a lista de mapeamentos na ordem "crescente"

if __name__ == "__main__":
    # Teste 
    # Duas séries temporais idênticas
    serie_A = [1.5, 3.0, 4.2, 8.1, 7.0, 2.5]
    serie_B = [1.5, 3.0, 4.2, 8.1, 7.0, 2.5]
    
    # Definimos uma janela r suficientemente grande para cobrir a série toda
    janela_r = 5
    
    distancia, matriz_custo, caminho = dtw(
        A=serie_A, 
        B=serie_B, 
        r=janela_r, 
        apenas_dist=False
    )
    
    print("=== TESTE DTW: SÉRIES IDÊNTICAS ===")
    print(f"Série A: {serie_A}")
    print(f"Série B: {serie_B}")
    print(f"\nDistância Final: {distancia} (Esperado: 0.0)")
    
    print("\nCaminho de Deformação F (Mapeamento):")
    print(caminho)
    # Esperado: [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]
    
    print("\nMatriz de Custo Acumulado (g):")
    # Imprimindo a matriz formatada para melhor visualização
    for linha in matriz_custo:
        linha_formatada = ["inf" if np.isinf(v) else f"{v:4.1f}" for v in linha]
        print("[" + ", ".join(linha_formatada) + "]")