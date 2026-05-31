import numpy as np

from dtw import dtw 
from dtw import ddtw 
from dataset_controller import readAndProcessDataset

def testeMock():
    serie_A = [1.5, 3.0, 4.2, 8.1, 7.0, 2.5]
    serie_B = [1.5, 3.0, 4.2, 8.1, 7.0, 2.5]
    
    janela_r = 2
    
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
    
    print("\nFunção de Correspondência F (Mapeamento):")
    print(caminho)
    # Esperado: [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]
    
    print("\nMatriz de Custo Acumulado (g):")
    for linha in matriz_custo:
        linha_formatada = ["inf" if np.isinf(v) else f"{v:4.1f}" for v in linha]
        print("[" + ", ".join(linha_formatada) + "]")

    print("\n=== TESTE COMPARATIVO: DTW vs DDTW (Singularidade) ===")
    
    # Série C: Pico central no valor 4.0 (índice 2)
    serie_C = [8.0, 2.0, 4.0, 2.0, 6.0]
    
    # Série D: Pico central no valor 1.0 (índice 2), mas possui um pico final de 4.0 (índice 4)
    serie_D = [6.0, 0.0, 1.0, 0.0, 4.0]
    
    print(f"Série C (Pico central 4.0 no índice 2): {serie_C}")
    print(f"Série D (Pico central 1.0 no índice 2): {serie_D}")

    dist_dtw, _, caminho_dtw = dtw(
        A=serie_C, 
        B=serie_D, 
        apenas_dist=False
    )
    
    print("\nMapeamento DTW Clássico:")
    print(caminho_dtw)
    print("Análise DTW: Ocorreu singularidade. O algoritmo mapeou o pico central da Série C (índice 2) " 
          "para o pico final da Série D (índice 4) apenas por compartilharem o mesmo valor bruto (4.0) no eixo Y.")
   
    dist_ddtw, _, caminho_ddtw = ddtw(
        A=serie_C, 
        B=serie_D, 
        apenas_dist=False
    )
    
    print("\nMapeamento DDTW:")
    print(caminho_ddtw)
    print("Análise DDTW: Alinhamento feição a feição, pela forma geral, correto. Os picos centrais foram " 
          "pareados em (2, 2) por meio de suas derivadas.")

def testeBase():
    train_labels, train_series, test_labels, test_series = readAndProcessDataset("Plane")

    serie_A = train_series[0]
    serie_B = train_series[1]
    
    janela_r = 2
    
    distancia, matriz_custo, caminho = dtw(
        A=serie_A, 
        B=serie_B, 
        r=janela_r, 
        apenas_dist=False
    )
    
    print("=== TESTE DTW: SÉRIES DA BASE ===")
    print(f"Série A: {serie_A}")
    print(f"Série B: {serie_B}")
    print(f"\nDistância Final: {distancia}")
    
    print("\nFunção de Correspondência F (Mapeamento):")
    print(caminho)
    # Esperado: [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]
    
    print("\nMatriz de Custo Acumulado (g):")
    for linha in matriz_custo:
        linha_formatada = ["inf" if np.isinf(v) else f"{v:4.1f}" for v in linha]
        print("[" + ", ".join(linha_formatada) + "]")

if __name__ == "__main__":
    # testeMock()
    testeBase()