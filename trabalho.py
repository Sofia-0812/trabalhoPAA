"""
PUC Minas - Pontifícia Universidade Católica de Minas Gerais
ICEI - Curso de Ciência da Computação
Disciplina: Projeto e Análise de Algoritmos
Professor: Alexei Machado

Trabalho de Implementação: Dynamic Time Warping (DTW) e Derivative DTW (DDTW)

Configuração para os Experimentos:
- Processador: 
- Memória RAM: 
- Sistema Operacional: 
- Software/Ambiente: 
"""

import time
import numpy as np
import pandas as pd
from pathlib import Path

# =====================================================================
# PARTE 1: ALGORITMOS DTW E DDTW
# =====================================================================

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
    # OBS: Arrays do NumPy têm a vantagem de garantirem alocação contígua em memória, diferente de vetores 
    # tradicionais do Python. Além disso, permite fatiamentos (slicing) do vetor e inicialização mais fácil e
    # armazena apenas o número puro ao invés de um PyObject completo, que é maior.
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float) 
    if A.ndim != 1 or B.ndim != 1:
        raise ValueError("Erro: As séries temporais devem ser univariadas (1D).")

    I = len(A)
    J = len(B)

    # Se r não for fornecido, assume o tamanho da maior série (sem restrição de janela)
    if r is None:
        r = max(I, J)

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

    # Matriz de Ponteiros para o Traceback:
    # O Traceback, nesta implementação, só é necessário se o objetivo for recuperar a 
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
    for j in range(1, J + 1): 
        
        # Restrição da Janela de Ajuste (Adjustment Window)
        # A "deformação" no eixo do tempo em casos normais não deve causar uma diferença de sincronia 
        # (timing difference) muito excessiva. A janela impõe a restrição |i - j| <= r para impedir 
        # mapeamentos que associem dois elementos das séries temporais que tenham ocorrido em momentos 
        # muito distintos, impedindo alinhamentos irreais. 
        # Ajustamos os limites do laço interno para visitar apenas as células permitidas, garantindo
        # que estejam dentro da janela de ajuste e que existam na matriz.
        i_inicio = max(1, j - r)
        i_fim = min(I, j + r)

        for i in range(i_inicio, i_fim + 1):

            # Distância local: Quadrado da diferença.
            # Como a matriz g possui tamanho I+1, j+1 e desconsidera a linha e a coluna 0
            # (simulando índices baseados em 1 como no artigo), subtraímos 1 dos iteradores para 
            # acessar os índices originais 0-based do Python nas séries temporais. 
            d = (A[i-1] - B[j-1])**2

            # Custos das transições com os pesos de Sakoe-Chiba (Forma Simétrica, P=0):
            # w_diagonal = 2, w_vertical = 1, w_horizontal = 1.
            # Essa ponderação resolve a o viés geométrico onde a diagonal seria favorecida por avançar em ambas 
            # as séries cobrando apenas um passo de custo. Ao dobrar o peso da diagonal, a escolha do menor custo 
            # passa a ser baseada puramente na similaridade dos dados. Além disso, garante que o coeficiente de 
            # normalização seja sempre a constante N = I + J, independentemente de qual for o caminho de alinhamento 
            # final, o que dispensa a necessidade de fazer Traceback para achar o tamanho exato de um caminho para 
            # o cálculo do custo mínimo normalizado.
            custo_diagonal   = g[i-1, j-1] + 2 * d
            custo_vertical   = g[i, j-1]   + d
            custo_horizontal = g[i-1, j]   + d

            # Subestrutura Ótima (Equação de Recorrência - DP Equation):
            # A solução ótima para o ponto (i, j) é obtida pelo mínimo entre as soluções ótimas dos três 
            # subproblemas adjacentes anteriores.
            custo_minimo = min(custo_diagonal, custo_vertical, custo_horizontal)
            g[i, j] = custo_minimo

            # Anota a decisão localmente ótima tomada para não ter que recalcular durante a etapa de reconstrução 
            # do caminho (Traceback).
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

    # 6. Traceback (Reconstrução da Função de Correspondência F): 
    # F mapeia o pareamento entre as séries. Começamos no ponto final (I, J) e percorremos o caminho inverso utilizando 
    # a matriz de direções preenchida na etapa de ida.
    F = [(I-1, J-1)] 
    i, j = I, J
    
    while i > 1 or j > 1:
        passo = direcoes[i, j]
        if passo == -1: 
            raise ValueError(f"Erro de Traceback: Tentativa de acessar célula não calculada em i={i}, j={j}.")
        elif passo == 0:     # Veio da diagonal (g[i-1, j-1])
            i, j = i-1, j-1
        elif passo == 1:   # Veio da vertical (g[i, j-1])
            j = j - 1
        else:              # Veio da horizontal (g[i-1, j])
            i = i - 1
        F.append((i - 1, j - 1)) # Para retornar os índices no padrão 0-based do Python

    # No retorno:
    # - A matriz de custo retorna g[1:, 1:] descartando as barreiras sentinelas de infinito.
    # - A lista F é invertida ([::-1]) para refletir a ordem cronológica do caminho.
    return D, g[1:, 1:], F[::-1] 

def estimar_derivada(ST):
    """
    Calcula a estimativa da primeira derivada de cada elemento de uma série temporal conforme a proposta por 
    Keogh e Pazzani (2001). Retorna um novo vetor com as derivadas de cada elemento da série temporal ao invés 
    de seus valores brutos.
    """
    ST = np.asarray(ST, dtype=float)
    n = len(ST)
    
    # A fórmula da derivada exige um ponto central, um anterior e um sucessor.
    # Se a série tiver menos de 3 pontos, a janela de cálculo não existe.
    if n < 3:
        raise ValueError("Erro: A série temporal deve ter pelo menos 3 elementos para a estimativa da derivada.")
        
    ST_derivadas = np.zeros(n)
    
    # Vetorização com NumPy (Slicing):
    # Faz a estimativa da derivada para todos os elementos i de 1 até n-2.
    # Em vez de um laço 'for' explícito em Python, utiliza-se a fatiação para que a iteração ocorra no baixo nível em C.
    # - ST[1:-1] : O equivalente a ST[i], ou seja, o central (do índice 1 até o penúltimo)
    # - ST[:-2]  : O equivalente a ST[i-1], ou seja, o anterior (do início até o antepenúltimo)
    # - ST[2:]   : O equivalente a ST[i+1], ou seja, o sucessor (do índice 2 até o final)
    # Utilizam-se registradores SIMD (Single Instruction, Multiple Data) do processador, que processam vários dados em um 
    # único ciclo de clock. A ordem de complexidade assintótica de tempo não muda, continua sendo O(N), pois todos os N 
    # elementos da série são visitados, mas a constante assintótica é reduzida, melhorando a performance. 
    ST_derivadas[1:-1] = ((ST[1:-1] - ST[:-2]) + ((ST[2:] - ST[:-2]) / 2.0)) / 2.0
    
    # Como a estimativa não é definida para o primeiro e último elementos, pois não têm anterior ou sucessor, usamos as 
    # estimativas do segundo e do penúltimo elementos, respectivamente.
    ST_derivadas[0] = ST_derivadas[1]
    ST_derivadas[-1] = ST_derivadas[-2]
    
    return ST_derivadas

def ddtw(A, B, r=None, apenas_dist=True):
    """
    Implementação do Derivative Dynamic Time Warping (DDTW) baseada no artigo de Keogh e Pazzani (2001).
    Transforma as séries originais em estimativas de suas derivadas e, em seguida, aplica o DTW clássico para 
    encontrar o melhor alinhamento.

    O DTW tradicional compara apenas os valores absolutos dos dados brutos (eixo Y). Isso pode causar "singularidades" 
    (alinhamentos irreais), onde o algoritmo tenta explicar variações locais no eixo Y através de deformações no eixo 
    X (tempo). Por exemplo, pode parear um ponto de subida de uma série com um ponto de descida da outra apenas porque 
    eles possuem o mesmo valor bruto no eixo Y no momento. O DDTW resolve isso comparando as derivadas (formato/tendência).
    """
    # 1. Pré-calculo das derivadas em tempo O(N).
    A_derivada = estimar_derivada(A)
    B_derivada = estimar_derivada(B)
    
    # 2. Aplicação do DTW para obter o alinhamento de menor custo.
    return dtw(A_derivada, B_derivada, r=r, apenas_dist=apenas_dist)

# =====================================================================
# PARTE 2: LEITURA E PROCESSAMENTO DAS BASES DE DADOS (UCR ARCHIVE)
# =====================================================================

def ler_e_processar_dataset(nome_dataset, caminho_base="datasets"):
    """
    Lê os arquivos TSV (Tab-Separated Values) padronizados do UCR Archive.
    No formato UCR, os arquivos não possuem cabeçalho. A primeira coluna [0] 
    contém o rótulo da classe e as colunas subsequentes contêm a série temporal.
    """
    dataset_dir = Path(caminho_base) / nome_dataset
    
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Erro: O diretório '{dataset_dir}' não foi encontrado.")
    
    # Carrega o conjunto de TREINO
    train_df = pd.read_csv(dataset_dir / f"{nome_dataset}_TRAIN.tsv", sep='\t', header=None)
    y_treino = train_df.iloc[:, 0].values
    X_treino = train_df.iloc[:, 1:].values
    
    # Carrega o conjunto de TESTE
    test_df = pd.read_csv(dataset_dir / f"{nome_dataset}_TEST.tsv", sep='\t', header=None)
    y_teste = test_df.iloc[:, 0].values
    X_teste = test_df.iloc[:, 1:].values

    return y_treino, X_treino, y_teste, X_teste

# =====================================================================
# PARTE 3: CLASSIFICADOR E AVALIAÇÃO
# =====================================================================

def classificador_1nn(X_treino, y_treino, X_teste, y_teste, func_distancia, r_porcentagem=None):
    """
    Implementação do classificador 1-Nearest Neighbor (Vizinho Mais Próximo).
    Para cada série do conjunto de teste, calcula a distância contra todas as 
    séries do conjunto de treino e atribui a classe daquela que obteve a menor distância. 
    Retorna a Acurácia (taxa de acertos entre 0.0 e 1.0).
    """
    acertos = 0
    
    # Loop por cada série do arquivo de teste
    for i, serie_teste in enumerate(X_teste):
        menor_dist = float('inf')
        classe_predita = -1
        
        # Varre comparando com todas as séries de treino
        for j, serie_treino in enumerate(X_treino):

            # Calcula o r dinâmico se a porcentagem foi fornecida
            if r_porcentagem is not None:
                r = int(max(len(serie_teste), len(serie_treino)) * r_porcentagem)
            else:
                r = None

            # Retorna apenas a distância para otimizar o tempo e a memória 
            dist = func_distancia(serie_teste, serie_treino, r=r, apenas_dist=True)
            
            # Atualiza se encontrou um vizinho mais próximo 
            if dist < menor_dist:
                menor_dist = dist
                classe_predita = y_treino[j]
                
        # Validação do acerto do classificador        
        if classe_predita == y_teste[i]:
            acertos += 1
            
    acuracia = acertos / len(X_teste)
    return acuracia

def medir_tempo_e_acuracia(X_treino, y_treino, X_teste, y_teste, func_distancia, r_porcentagem=None, num_execucoes=3):
    """
    Executa o classificador Múltiplas vezes para extrair a média e o desvio padrão 
    do tempo médio de execução de uma série em determinada base de dados.
    Como o algoritmo 1-NN com DTW é determinístico, a acurácia se mantém.
    """
    tempos_por_serie = []
    acuracia = 0
    qtd_series_teste = len(X_teste)
    
    for execucao in range(num_execucoes):
        inicio = time.perf_counter()
        acuracia = classificador_1nn(X_treino, y_treino, X_teste, y_teste, func_distancia, r_porcentagem)
        fim = time.perf_counter()
        
        # Calcula o tempo total da execução
        tempo_total_execucao = fim - inicio
        
        # Divide pelo número de séries de teste para achar o tempo médio de uma classificação
        tempo_uma_serie = tempo_total_execucao / qtd_series_teste
        
        tempos_por_serie.append(tempo_uma_serie)
        
    tempo_medio = np.mean(tempos_por_serie)
    tempo_std = np.std(tempos_por_serie)
    
    return acuracia, tempo_medio, tempo_std

def rodar_experimentos(lista_datasets):
    """
    Função principal que orquestra a execução da bateria de testes.
    Consolida os resultados (Acurácia, Média de Tempo e Desvio Padrão) para o 
    DTW e DDTW, com e sem restrição de janela, de cada base, exportando os resultados 
    finais para um arquivo CSV.
    """
    resultados = []
    
    print("="*60)
    print("INICIANDO EXPERIMENTOS COM 1-NN: DTW vs DDTW")
    print("="*60)
    
    for dataset_nome in lista_datasets:
        print(f"\n[{dataset_nome}] Carregando base de dados...")
        try:
            y_treino, X_treino, y_teste, X_teste = ler_e_processar_dataset(dataset_nome, caminho_base="datasets")
            
            print(f"[{dataset_nome}] Séries de Treino: {len(X_treino)} | Teste: {len(X_teste)}")

            print(f"[{dataset_nome}] 1. Avaliando DTW (Livre)...")
            acc_dtw, tempo_dtw, std_dtw = medir_tempo_e_acuracia(
                X_treino, y_treino, X_teste, y_teste, dtw, r_porcentagem=None, num_execucoes=3
            )
            
            print(f"[{dataset_nome}] 2. Avaliando DTW com Janela (10%)...")
            acc_dtw_janela, tempo_dtw_janela, std_dtw_janela = medir_tempo_e_acuracia(
                X_treino, y_treino, X_teste, y_teste, dtw, r_porcentagem=0.10, num_execucoes=3
            )
            
            print(f"[{dataset_nome}] 3. Avaliando DDTW (Livre)...")
            acc_ddtw, tempo_ddtw, std_ddtw = medir_tempo_e_acuracia(
                X_treino, y_treino, X_teste, y_teste, ddtw, r_porcentagem=None, num_execucoes=3
            )

            print(f"[{dataset_nome}] 4. Avaliando DDTW com Janela (10%)...")
            acc_ddtw_janela, tempo_ddtw_janela, std_ddtw_janela = medir_tempo_e_acuracia(
                X_treino, y_treino, X_teste, y_teste, ddtw, r_porcentagem=0.10, num_execucoes=3
            )
            
            # Anota no log
            resultados.append({
                'Dataset': dataset_nome,
                'Acc_DTW_Livre': round(acc_dtw, 4),
                'Tempo/Serie_DTW_Livre(s)': round(tempo_dtw, 4),
                'Std_DTW_Livre': round(std_dtw, 4),
                
                'Acc_DTW_Janela10%': round(acc_dtw_janela, 4),
                'Tempo/Serie_DTW_Janela10%(s)': round(tempo_dtw_janela, 4),
                'Std_DTW_Janela10%': round(std_dtw_janela, 4),
                
                'Acc_DDTW_Livre': round(acc_ddtw, 4),
                'Tempo/Serie_DDTW_Livre(s)': round(tempo_ddtw, 4),
                'Std_DDTW_Livre': round(std_ddtw, 4),
                
                'Acc_DDTW_Janela10%': round(acc_ddtw_janela, 4),
                'Tempo/Serie_DDTW_Janela10%(s)': round(tempo_ddtw_janela, 4),
                'Std_DDTW_Janela10%': round(std_ddtw_janela, 4)
            })
            
            print(f"[{dataset_nome}] 5. RESULTADOS:")
            print(f"    DTW  (Livre)  | Acc: {acc_dtw:.4%} (Erro: {1-acc_dtw:.4f}) | Tempo/Serie: {tempo_dtw:.4f}s (±{std_dtw:.4f}s)")
            print(f"    DTW  (Janela) | Acc: {acc_dtw_janela:.4%} (Erro: {1-acc_dtw_janela:.4f}) | Tempo/Serie: {tempo_dtw_janela:.4f}s (±{std_dtw_janela:.4f}s)")
            print(f"    DDTW (Livre)  | Acc: {acc_ddtw:.4%} (Erro: {1-acc_ddtw:.4f}) | Tempo/Serie: {tempo_ddtw:.4f}s (±{std_ddtw:.4f}s)")
            print(f"    DDTW (Janela) | Acc: {acc_ddtw_janela:.4%} (Erro: {1-acc_ddtw_janela:.4f}) | Tempo/Serie: {tempo_ddtw_janela:.4f}s (±{std_ddtw_janela:.4f}s)")
            
        except Exception as e:
            print(f"[{dataset_nome}] ERRO AO PROCESSAR: {e}")
            continue
            
    # Salva o relatório final 
    if resultados:
        df = pd.DataFrame(resultados)
        nome_arquivo_saida = "relatorio_experimentos.csv"
        df.to_csv(nome_arquivo_saida, index=False)
        print("\n" + "="*60)
        print(f"Experimentos concluídos. Log completo salvo em '{nome_arquivo_saida}'.")
        print("="*60)

# =====================================================================
# EXECUÇÃO 
# =====================================================================
if __name__ == "__main__":
    
    bases_de_dados = [
    # "HandOutlines",
    # "Haptics",
    # "Herring",
    # "InlineSkate",
    # "InsectWingbeatSound",
    # "ItalyPowerDemand",
    # "LargeKitchenAppliances",
    # "Lightning2",
    # "Lightning7",
    # "Mallat",
    # "Meat",
    # "MedicalImages",
    # "MiddlePhalanxOutlineAgeGroup",
    # "MiddlePhalanxOutlineCorrect",
    # "MiddlePhalanxTW",
    # "MoteStrain",
    # "NonInvasiveFetalECGThorax1",
    # "NonInvasiveFetalECGThorax2",
    # "OliveOil",
    # "OSULeaf",
    # "PhalangesOutlinesCorrect",
    # "Phoneme",
    # "Plane",
    # "ProximalPhalanxOutlineAgeGroup",
    # "ProximalPhalanxOutlineCorrect",
    # "ProximalPhalanxTW",
    # "RefrigerationDevices",
    # "ScreenType",
    # "ShapeletSim",
    # "ShapesAll",
    # "SmallKitchenAppliances",
    # "SonyAIBORobotSurface1",
]
    
    if len(bases_de_dados) > 0:
        rodar_experimentos(bases_de_dados)
    else:
        print("Aviso: A lista 'bases_de_dados' está vazia.")
