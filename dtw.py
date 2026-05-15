import numpy as np

def dtw(A, B, r=0, computar_funcao_deformacao=False):
    """
    Implementação do DTW de Sakoe-Chiba (Simétrico, P=0)
    com distância Euclidiana ao Quadrado e janela de restrição r.
    """
    # 1. Verificação de Dimensionalidade (Garante que são univariadas)
    A = np.asarray(A)
    B = np.asarray(B)
    if A.ndim != 1 or B.ndim != 1:
        raise ValueError("Erro: As séries temporais devem ser estritamente univariadas (1D).")

    I = len(A)
    J = len(B)
    
    # 2. Inicialização da Matriz de Custo Acumulado
    g = np.full((I, J), np.inf) 

    # Matriz para otimizar o backtracking (0: diagonal, 1: vertical, 2: horizontal)
    if computar_funcao_deformacao:
        direcoes = np.full((I, J), -1, dtype=int)

    # Condição Inicial: 
    g[0, 0] = 2 * (A[0] - B[0])**2 # peso inicial = 2 segundo o artigo

    # 3. Preenchimento da Matriz (Ida)
    for i in range(I):
        for j in range(J):

            # Restrição da janela de Sakoe-Chiba (|i - j| <= r)
            if abs(i - j) > r:
                continue
            
            # Pula a origem, pois já foi calculada
            if i == 0 and j == 0:
                continue

            # Distância local: Diferença Quadrática (Euclidiana ao Quadrado)
            dist = (A[i] - B[j])**2

            # Custos das transições com os pesos de Sakoe-Chiba P=0
            custo_diagonal = g[i-1, j-1] + 2 * dist if (i > 0 and j > 0) else np.inf
            custo_vertical = g[i, j-1]   + dist  if j > 0 else np.inf   
            custo_horizontal  = g[i-1, j]   + dist  if i > 0 else np.inf  

            # Encontra o menor custo
            custo_minimo = min(custo_diagonal, custo_vertical, custo_horizontal)
            g[i, j] = custo_minimo

            # Anota de onde veio para não ter que recalcular na volta
            if computar_funcao_deformacao:
                if custo_minimo == custo_diagonal:
                    direcoes[i, j] = 0
                elif custo_minimo == custo_vertical:
                    direcoes[i, j] = 1
                else:
                    direcoes[i, j] = 2

    # 4. Cálculo da Distância Final (Raiz quadrada do custo normalizado por I+J)
    distancia_final = np.sqrt(g[I-1, J-1]) / (I + J)

    # Se estiver rodando no classificador 1-NN, para por aqui (MUITO mais rápido)
    if not computar_funcao_deformacao:
        return distancia_final

    # 5. Backtracking Otimizado (Para achar a função de deformação)
    F = [(I-1, J-1)]

    i, j = I-1, J-1

    while i > 0 or j > 0:
        if i == 0:
            j = j - 1
        elif j == 0:
            i = i - 1
        else:
            passo = direcoes[i, j]
            if passo == 0:     # Veio da diagonal
                i, j = i-1, j-1
            elif passo == 1:   # Veio da vertical
                j = j - 1
            else:             # Veio da horizontal
                i = i - 1

        F.append((i, j))

    return distancia_final, g, F[::-1] # para pegar a lista ao contrário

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
        computar_funcao_deformacao=True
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