import numpy as np

from dtw import dtw 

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