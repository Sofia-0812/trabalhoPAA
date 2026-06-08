"""
PUC Minas - Pontifícia Universidade Católica de Minas Gerais
ICEI - Curso de Ciência da Computação
Disciplina: Projeto e Análise de Algoritmos
Professor: Alexei Machado

Trabalho de Implementação: Interface Gráfica e Motores de Alinhamento DTW / DDTW + Classificador 

Integrantes: 
 - Lucas Fernandes Marinho
 - Matheus Felipe Rocha Viana
 - Sofia Grossi Vieira Santos
 - Talita Justo Fernandes
 
 Configuração para os Experimentos:
- Processador: 12th Gen Intel(R) Core(TM) i5-1235U
- Memória RAM: 8GB
- Sistema Operacional: PopOS 24.04
- Software/Ambiente:
"""

import time
import numpy as np
import pandas as pd
from pathlib import Path
from numba import njit
import os

# ALGORITMOS DTW E DDTW

def dtw_caminho(A, B, r = -1):
    """
    Implementação do algoritmo Dynamic Time Warping (DTW) baseada na 
    formulação com Programação Dinâmica de Sakoe e Chiba (1978). 
    
    Características desta implementação:
    - Forma Simétrica sem Restrição de Inclinação (P=0).
    - Janela de restrição de ajuste (Adjustment Window) r.
    - Distância Euclidiana ao quadrado como medida de distância local d(i,j).
    """

    I = len(A)
    J = len(B)

    # Se r não for fornecido (o sentinela -1 indica que é inválido), assume o tamanho da maior
    # série como a janela, que é o mesmo que fazer sem restrição de janela.
    if r == -1:
        r = max(I, J)

    # O caminho de alinhamento deve terminar na coordenada (I, J). Se a diferença absoluta de 
    # tamanho entre as séries for maior que a janela r, o ponto de chegada ficará fora da área 
    # permitida (|I - J| > r), tornando o alinhamento impossível. 
    if abs(I - J) > r:
        return (np.inf, None, None)
    
    # Inicialização da Matriz de Custo Acumulado (Programação Dinâmica):
    # Na técnica de Programação Dinâmica, soluções de subproblemas são armazenadas 
    # em tabelas para evitar recálculo. Cada célula g[i, j] armazenará o menor custo 
    # de alinhamento desde o início das séries até os pontos A[i] e B[j]. Criamos a 
    # matriz com dimensões (I + 1) x (J + 1) e a preenchemos com infinito. A linha 0 e 
    # a coluna 0 atuam como sentinelas (barreiras de infinito) que eliminam a necessidade 
    # de verificações condicionais durante o laço principal para identificar bordas.
    g = np.full((I + 1, J + 1), np.inf)

    # Matriz de Ponteiros para o Traceback:
    # O Traceback, nesta implementação, só é necessário se o objetivo for recuperar a 
    # Warping Function (caminho de alinhamento). Ele não será feito caso o objetivo seja apenas 
    # encontrar o custo mínimo global (distância final), como para achar, dentre várias séries, 
    # aquela que é mais semelhante à que está sendo testada em um problem de classificação.
    # Portanto, a matriz de direções e a etapa de traceback só são incluídas nessa função 
    # dtw_caminho, que será usada quando se quer recuperar o caminho, como na interface, e não
    # na função dtw_distancia, que será usada para a tarefa de classificação.

    # Inicializa-se a matriz de direções com o sentinela -1 para garantir que células não visitadas 
    # acusem erro se acessadas indevidamente na volta.
    direcoes = np.full((I + 1, J + 1), -1, dtype=int)

    # Condição Inicial e Origem Virtual:
    # O artigo de Sakoe e Chiba assume implicitamente uma origem c(0) = (0,0).
    # Ao definir g[0, 0] = 0, quando o algoritmo calcular g[1, 1], ele somará o custo da 
    # transição diagonal (2 * d) ao valor de g[0, 0] (0). Os caminhos horizontais e verticais 
    # usarão g[0, 1] e g[1, 0], que são infinito. Logo, o custo mínimo deste primeiro passo será 
    # o da diagonal e g[1, 1] receberá 2 * d(1, 1), satisfazendo a equação de condição inicial do 
    # artigo sem uso de condicionais.
    g[0, 0] = 0

    # Preenchimento da Matriz de Custos Acumulados
    for j in range(1, J + 1): 
        
        # Restrição da Janela de Ajuste (Adjustment Window):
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
            custo_diagonal   = g[i-1, j-1] + 2.0 * d
            custo_vertical   = g[i, j-1]   + d
            custo_horizontal = g[i-1, j]   + d

            # Subestrutura Ótima (Equação de Recorrência - DP Equation):
            # A solução ótima para o ponto (i, j) é obtida pelo mínimo entre as soluções ótimas dos três 
            # subproblemas adjacentes anteriores.
            custo_min = min(custo_diagonal, custo_vertical, custo_horizontal)
            g[i, j] = custo_min

            # Anota a decision localmente ótima tomada para não ter que recalcular durante a etapa de reconstrução 
            # do caminho (Traceback).
            # Legenda: 0 (Diagonal), 1 (Vertical), 2 (Horizontal).
            if custo_min == custo_diagonal:
                direcoes[i, j] = 0
            elif custo_min == custo_vertical:
                direcoes[i, j] = 1
            else:
                direcoes[i, j] = 2

    # Cálculo da Distância Final Normalizada (Time-normalized distance):
    # Como a forma simétrica garante a constante N = I + J, dividimos o custo global acumulado na última célula 
    # g[I, J] por essa constante. A raiz quadrada é extraída para reverter a elevação ao quadrado feita no cálculo
    # da distância local d(i,j).
    D = np.sqrt(g[I, J]) / (I + J)

    # Traceback (Reconstrução da Função de Correspondência F): 
    # F mapeia o pareamento entre as séries. Começamos no ponto final (I, J) e percorremos o caminho inverso utilizando 
    # a matriz de direções preenchida na etapa de ida.
    F = [(I-1, J-1)] 
    i, j = I, J
    
    while i > 1 or j > 1:
        passo = direcoes[i, j]
        if passo == -1: 
            raise ValueError(f"Erro de Traceback: Tentativa de acessar célula não calculada em i={i}, j={j}.")
        elif passo == 0:     # Veio da diagonal (g[i-1, j-1])
            i, j = i - 1, j - 1
        elif passo == 1:   # Veio da vertical (g[i, j-1])
            j = j - 1
        else:              # Veio da horizontal (g[i-1, j])
            i = i - 1
        F.append((i - 1, j - 1)) # Para retornar os índices no padrão 0-based do Python

    # No retorno:
    # - A matriz de custo retorna g[1:, 1:] descartando as barreiras sentinelas de infinito.
    # - A lista F é invertida ([::-1]) para refletir a ordem cronológica do caminho.
    return D, g[1:, 1:], F[::-1] 

@njit
def dtw_distancia(A, B, r = -1):
    """
    Implementação do algoritmo Dynamic Time Warping (DTW) baseada na 
    formulação com Programação Dinâmica de Sakoe e Chiba (1978).
    Versão sem o traceback, que retorna apenas a distância final normalizada 
    do melhor alinhamento. Compilada em C (Just-In-Time) com Numba para
    maior velocidade.
    
    Características desta implementação:
    - Forma Simétrica sem Restrição de Inclinação (P=0).
    - Janela de restrição de ajuste (Adjustment Window) r.
    - Distância Euclidiana ao quadrado como medida de distância local d(i,j).
    """

    # A lógica de Programação Dinâmica segue a mesma da função dtw_caminho, porém esta função
    # tem como objetivo retornar apenas o custo do melhor caminho. Como o uso dos pesos de Sakoe-Chiba 
    # garante que o coeficiente de normalização seja sempre a constante N = I + J, independentemente
    # de qual for o caminho de alinhamento final, não é necessário fazer Traceback para achar o tamanho 
    # exato de um caminho para o cálculo do custo mínimo normalizado. Logo, essa função não apresenta a 
    # matriz de direções e a etapa de traceback e, como em tarefas de classificação, apenas a distância
    # final é necessária, ela é usada para classificação. Omitir a reconstrução do caminho reduz o 
    # tempo e o uso de memória.

    # Foi preciso fazer duas funções separadas para dtw_caminho e dtw_distancia ao invés de uma com
    # um parâmetro booleano que controla se o traceback é feito ou não, como era o planejado para
    # não repetir código, pois o Numba, que permite a compilação em C (Just-In-Time), exige um único
    # tipo de retorno.

    I = len(A)
    J = len(B)

    if r == -1:
        r = max(I, J)

    if abs(I - J) > r:
        return np.inf
    
    g = np.full((I + 1, J + 1), np.inf)
    g[0, 0] = 0.0

    for j in range(1, J + 1): 

        i_inicio = max(1, j - r)
        i_fim = min(I, j + r)

        for i in range(i_inicio, i_fim + 1):

            d = (A[i-1] - B[j-1])**2

            custo_diagonal   = g[i-1, j-1] + 2.0 * d
            custo_vertical   = g[i, j-1]   + d
            custo_horizontal = g[i-1, j]   + d

            g[i, j] = min(custo_diagonal, custo_vertical, custo_horizontal)

    return np.sqrt(g[I, J]) / (I + J)

@njit
def estimar_derivada(ST):
    """
    Calcula a estimativa da primeira derivada de cada elemento de uma série temporal conforme a proposta por 
    Keogh e Pazzani (2001). Retorna um novo vetor com as derivadas de cada elemento da série temporal ao invés 
    de seus valores brutos.
    """
    n = len(ST)
    
    # A fórmula da derivada exige um ponto central, um anterior e um sucessor.
    # Se a série tiver menos de 3 pontos, a janela de cálculo não existe.
    if n < 3:
        raise ValueError("Erro: A série temporal deve ter pelo menos 3 elementos para a estimativa da derivada.")
        
    ST_derivadas = np.zeros(n)
    
    # Aplica a fórmula para estimar a derivada para todos os elementos menos o primeiro e o último
    for i in range(1, n - 1):
        ST_derivadas[i] = ((ST[i] - ST[i-1]) + ((ST[i+1] - ST[i-1]) / 2.0)) / 2.0
    
    # Como a estimativa não é definida para o primeiro e último elementos, pois não têm anterior ou sucessor, usamos as 
    # estimativas do segundo e do penúltimo elementos, respectivamente.
    ST_derivadas[0] = ST_derivadas[1]
    ST_derivadas[-1] = ST_derivadas[-2]
    
    return ST_derivadas

def ddtw_caminho(A, B, r = -1):
    """
    Implementação do Derivative Dynamic Time Warping (DDTW) baseada no artigo de Keogh e Pazzani (2001).
    Transforma as séries originais em estimativas de suas derivadas e, em seguida, aplica o DTW para 
    encontrar o melhor alinhamento.
    """
    # O DTW tradicional compara apenas os valores absolutos dos dados brutos (eixo Y). Isso pode causar "singularidades" 
    # (alinhamentos irreais), onde o algoritmo tenta explicar variações locais no eixo Y através de deformações no eixo 
    # X (tempo). Por exemplo, pode parear um ponto de subida de uma série com um ponto de descida da outra apenas porque 
    # eles possuem o mesmo valor bruto no eixo Y no momento. O DDTW resolve isso comparando as derivadas (formato/tendência).

    # Pré-calculo das derivadas em tempo O(N)
    A_derivada = estimar_derivada(A)
    B_derivada = estimar_derivada(B)
    
    # Aplicação do DTW para caminho obter o alinhamento de menor custo
    return dtw_caminho(A_derivada, B_derivada, r=r)

@njit
def ddtw_distancia(A, B, r = -1):
    """
    Implementação do Derivative Dynamic Time Warping (DDTW) baseada no artigo de Keogh e Pazzani (2001).
    Versão que retorna apenas a distância final normalizada do melhor alinhamento. Compilada em C (Just-In-Time) 
    com Numba para maior velocidade.

    Transforma as séries originais em estimativas de suas derivadas e, em seguida, aplica o DTW para 
    encontrar o custo do melhor alinhamento.
    """
    A_derivada = estimar_derivada(A)
    B_derivada = estimar_derivada(B)
    return dtw_distancia(A_derivada, B_derivada, r=r)

# LEITURA E PROCESSAMENTO DAS BASES DE DADOS (UCR ARCHIVE)

def processamento_dataset(nome_dataset, caminho_base="datasets"):
    """
    Lê os arquivos TSV padronizados do UCR Archive. Cada dataset tem duas partições, um
    arquivo de treino e um de teste. Os arquivos não possuem cabeçalho e apresentam uma série
    temporal por linha. A primeira coluna [0] de cada linha contém o rótulo da classe e as 
    colunas seguintes contêm os valores das amostras da série temporal.
    """
    diretorio_dataset = Path(caminho_base) / nome_dataset
    
    if not diretorio_dataset.exists():
        raise FileNotFoundError(f"Erro: O diretório '{diretorio_dataset}' não foi encontrado.")
    
    # Carrega o conjunto de treino
    treino = pd.read_csv(diretorio_dataset / f"{nome_dataset}_TRAIN.tsv", sep='\t', header=None)
    y_treino = treino.iloc[:, 0].to_numpy(dtype=np.float64) # classes
    X_treino = treino.iloc[:, 1:].to_numpy(dtype=np.float64) # séries
    
    # Carrega o conjunto de teste
    teste = pd.read_csv(diretorio_dataset / f"{nome_dataset}_TEST.tsv", sep='\t', header=None)
    y_teste = teste.iloc[:, 0].to_numpy(dtype=np.float64) # classes
    X_teste = teste.iloc[:, 1:].to_numpy(dtype=np.float64) # séries

    # OBS: Arrays do NumPy têm a vantagem de garantirem alocação contígua em memória, diferente 
    # de vetores tradicionais do Python. Além disso, armazena apenas o número puro ao invés de um 
    # PyObject completo, que é maior.

    return y_treino, X_treino, y_teste, X_teste

# CLASSIFICADOR 1-NN E AVALIAÇÃO

def menor_distancia(serie_teste, X_treino, y_treino, algoritmo_dist, janela_porcentagem = None):
    """
    Função genérica que encontra o vizinho mais próximo (1-NN), a menor distãncia, para UMA única série temporal.
    Varre a base de treino e retorna: (índice_no_treino, classe_predita, menor_distancia)
    """
    menor_distancia = float('inf')
    idx_melhor = 0
    classe_predita = None
    
    for j, serie_treino in enumerate(X_treino):
        # Calcula o r se a porcentagem foi fornecida
        if janela_porcentagem is not None: 
            r = int(max(len(serie_teste), len(serie_treino)) * janela_porcentagem)
        else:
            r = -1 # sentinela de inválido
            
        # Utiliza os algoritmos que retornam apenas a distância para otimizar o tempo e a memória 
        distancia = algoritmo_dist(serie_teste, serie_treino, r=r)
        
        # Atualiza se encontrou um vizinho mais próximo 
        if distancia < menor_distancia:
            menor_distancia = distancia
            idx_melhor = j
            classe_predita = y_treino[j]
            
    return idx_melhor, classe_predita, menor_distancia

def classificador_1NN(X_treino, y_treino, X_teste, y_teste, algoritmo_dist, janela_porcentagem = None, limite_tempo = None):
    """
    Implementação do classificador 1-Nearest Neighbor (Vizinho Mais Próximo).
    Para cada série do conjunto de teste, calcula a distância final normalizada do melhor
    alinhamento dela com cada séries do conjunto de treino e atribui a classe daquela que 
    obteve a menor distância, ou seja, que é a mais similar. 
    Retorna a Acurácia (taxa de acertos entre 0.0 e 1.0).
    """

    acertos = 0
    inicio_classificador = time.perf_counter()
    
    # Loop por cada série do arquivo de teste
    for i, serie_teste in enumerate(X_teste):

        # Checagem de timeout 
        if limite_tempo is not None:
            tempo_decorrido = time.perf_counter() - inicio_classificador
            if tempo_decorrido > limite_tempo:
                print(f"O tempo limite estourou. Parando na série {i}/{len(X_teste)}.")
                return "TIMEOUT" 
        
        # Reaproveita a função genérica para encontrar o vizinho mais próximo desta série
        _, classe_predita, _ = menor_distancia(
            serie_teste, X_treino, y_treino, algoritmo_dist, janela_porcentagem
        )
                
        # Validação do acerto do classificador 
        if classe_predita == y_teste[i]:
            acertos += 1
            
    acuracia = acertos / len(X_teste)
    return acuracia

def obter_metricas(X_treino, y_treino, X_teste, y_teste, algoritmo_dist, janela_porcentagem=None, num_execucoes=3, limite_tempo=None):
    """
    Executa o classificador Múltiplas vezes para extrair a média e o desvio padrão 
    do tempo de execução. Como o algoritmo 1-NN com DTW é determinístico, a acurácia se mantém.
    """
    tempos = []
    acuracia = 0

    # Rodada de aquecimento (descarte) 
    descarte = classificador_1NN(X_treino, y_treino, X_teste[:1], y_teste[:1], algoritmo_dist, janela_porcentagem)
    
    for execucao in range(num_execucoes):
        inicio = time.perf_counter()
        resultado = classificador_1NN(X_treino, y_treino, X_teste, y_teste, algoritmo_dist, janela_porcentagem, limite_tempo)

        # Se estourou o tempo para as execuções e retorna que deu timeout
        if resultado == "TIMEOUT":
            return "Timeout", "Timeout", "Timeout"
        
        acuracia = resultado
        fim = time.perf_counter()
        tempos.append(fim - inicio)
        
    tempo_medio = np.mean(tempos)
    tempo_std = np.std(tempos, ddof=1) # Desvio Padrão Amostral
    
    return acuracia, tempo_medio, tempo_std

def executar_experimentos(datasets, arquivo_saida, janela_porcentagem=None, num_execucoes=3, limite_tempo=None):
    """
    Controla a execução dos testes do DTW e do DDTW dada uma configuração de janela, datasets, 
    limite de tempo e número de execuções.
    """
    if janela_porcentagem is not None: 
        print(f"Iniciando Experimentos com janela '{janela_porcentagem*100}'%, '{num_execucoes}' execuções e limite de tempo de '{limite_tempo}'s. Resultados salvos em '{arquivo_saida}'")
    else:
        print(f"Iniciando Experimentos sem janela, '{num_execucoes}' execuções e limite de tempo de '{limite_tempo}'s. Resultados salvos em '{arquivo_saida}'")

    for base in datasets:

        print(f"\n[{base}] Carregando base de dados...")
        try:
            y_treino, X_treino, y_teste, X_teste = processamento_dataset(base, caminho_base="datasets")

            tam_teste = len(X_teste)
            tam_treino = len(X_treino)
            print(f"[{base}] Séries de Treino: {tam_treino} | Teste: {tam_teste}")

            print(f"[{base}] 1. Avaliando DTW...")
            acc_dtw, tempo_dtw, std_dtw = obter_metricas(X_treino, y_treino, X_teste, y_teste, dtw_distancia, janela_porcentagem, num_execucoes, limite_tempo)
            
            print(f"[{base}] 2. Avaliando DDTW...")
            acc_ddtw, tempo_ddtw, std_ddtw = obter_metricas(X_treino, y_treino, X_teste, y_teste, ddtw_distancia, janela_porcentagem, num_execucoes, limite_tempo)

            resultado_atual = pd.DataFrame([{
                'Dataset': base,
                'NumTeste': tam_teste, 'NumTreino': tam_treino,
                'Acc_DTW': acc_dtw, 'Tempo_DTW(s)': tempo_dtw, 'Std_DTW': std_dtw,
                'Acc_DDTW': acc_ddtw, 'Tempo_DDTW(s)': tempo_ddtw, 'Std_DDTW': std_ddtw,
            }])

            # Salvamento progressivo no CSV
            modo = 'a' if os.path.exists(arquivo_saida) else 'w'
            cabecalho = not os.path.exists(arquivo_saida)
            
            resultado_atual.to_csv(arquivo_saida, mode=modo, header=cabecalho, index=False)
            print(f"[{base}] Resultados gravados no CSV.")
            
        except Exception as e:
            print(f"[{base}] Erro ao processar: {e}")
            continue

# INTERFACE GRÁFICA

import tkinter as tk
from tkinter import ttk
from tkinter import messagebox

def iniciar_interface():
    """ Instancia e executa o loop principal (mainloop) da interface gráfica Tkinter. 
    O tkinter é a biblioteca padrão do Python para criar Interfaces Gráficas de Usuário (GUI). Criar uma janela "do zero" exigiria que você escrevesse códigos complexos para conversar com o sistema operacional (Windows, Linux ou macOS), pedindo para ele desenhar pixels, gerenciar o clique do mouse e o redimensionamento da tela.
    O Tkinter abstrai tudo isso. Ele já tem uma classe chamada Tk que representa uma janela completa e funcional. Quando você usa o Tkinter, você ganha a janela pronta e só precisa se preocupar em colocar os botões e gráficos dentro dela.
    """
    app = AplicacaoDTW()
    app.mainloop()

class AplicacaoDTW(tk.Tk):
    """
    Classe principal que gerencia a janela, o layout e os eventos da interface 
    gráfica para visualização interativa do alinhamento (DTW e DDTW).
    """
    
    def __init__(self): 
        """ Construtor padrão da classe. Inicializa o motor gráfico Tkinter e delega a configuração para a função inicio """
        super().__init__() # chama a classe mãe (superclasse) 
        self.inicio()   # Invoca a nossa rotina personalizada de inicialização do programa

    def inicio(self):
        """ Executa o setup inicial das dimensões da tela, títulos, variáveis reativas e componentes """
        self.title("PUC Minas - Alinhamento Temporal de Séries (DTW/DDTW)") # aqui colocamos o título da barra superior 
        self.geometry("1200x800") # geometry define o tamanho inicial com que o programa vai abrir na tela (1200 pixels de largura por 800 de altura)
        self.minsize(1000, 700) # minsize trava o tamanho mínimo. Isso impede que o usuário diminua tanto a tela a ponto de esmagar e bugar os gráficos
        
        # Variáveis reativas do Tkinter (StringVars e BooleanVars). 
        # Permitem que os valores inseridos na tela sejam atualizados automaticamente e recuperados com facilidade.
        self.dataset_selecionado = tk.StringVar() # aqui vai guardar a base de dados selecionada
        self.serieA_selecionada = tk.StringVar()  # aqui guarda o identificador textual da série A escolhida
        self.serieB_selecionada = tk.StringVar()  # aqui guarda (...)série B escolhida
        self.modo_algoritmo = tk.StringVar(value="DTW") # modo do algoritmo - dtw ou ddtw 
        self.usa_janela = tk.BooleanVar(value=False) # Define se a janela de restrição está ligada/desligada por padrão
        self.valor_janela = tk.StringVar(value="10") # guarda a porcentagem. OBS: já começa em 10%
        
        # Estruturas para armazenar as séries temporais carregadas na memória
        self.X_treino, self.y_treino = None, None
        self.X_teste, self.y_teste = None, None
        
        # Constrói os painéis e botões, e então procura as bases de dados locais
        self.componentes() # vamos construir os elements gráficos da tela
        self.bases_disponiveis() # vamos mapear as bases disponíveis aqui na pasta datasets


    def bases_disponiveis(self):
        """ Inspeciona o diretório raiz procurando pela pasta 'datasets'. Filtra apenas subpastas que contêm arquivos TSV válidos """
        
        caminho = Path("datasets") # Aponta para o diretório local onde devem estar os conjuntos de dados
        if not caminho.exists(): # Verifica fisicamente se a pasta existe no armazenamento do computador
            print("Caminho datasets não encontrado, verifique!!") 
            return

        pastas_validas = [] # Inicializa uma lista temporária para acumular os nomes das bases de dados válidas
        for pasta in caminho.iterdir(): # Itera por todos os elementos (arquivos e pastas) contidos dentro da pasta 'datasets'
            if pasta.is_dir(): # Garante que o item que estamos olhando no momento é realmente um diretório (uma subpasta)
                # Verifica se a pasta possui conjuntos de Treino ou Teste
                if list(pasta.glob("*_TRAIN.tsv")) or list(pasta.glob("*_TEST.tsv")): # Procure dentro dessa subpasta qualquer arquivo cujo nome termine em _TRAIN.tsv ou _TEST.tsv
                    pastas_validas.append(pasta.name) # Adiciona o nome limpo da pasta na lista de opções válidas
        
        pastas_validas.sort() # O comando sort() pega essa lista cheia de nomes que o programa acabou de coletar e organiza tudo em ordem alfabética
        if pastas_validas:
            self.datasets['values'] = pastas_validas 
            # Define "ItalyPowerDemand" como base padrão se existir, senão pega a primeira da lista. Fiz isso porque ela carrega mais fácil e é mais visual 
            if "ItalyPowerDemand" in pastas_validas:
                self.dataset_selecionado.set("ItalyPowerDemand") # Configura o valor padrão inicial da string reativa
            else:
                self.dataset_selecionado.set(pastas_validas[0]) # Força a primeira pasta da lista ordenada alfabeticamente como padrão
            self.carregar_dados_interface() 
        else:
            self.datasets['values'] = ["Nenhuma base encontrada, tente novamente"] 

    def componentes(self):
        """ Cria a estrutura visual da aplicação, incluindo caixas de configurações, botões e telas para os gráficos """
        # Criação do container principal da aba
        self.visualizacao = ttk.Frame(self) # Cria um container - folha em branco
        self.visualizacao.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        # O fill=tk.BOTH e expand=True fazem ele esticar para ocupar todo o espaço disponível. 
        # padx e pady dão uma margem de 5 pixels nas bordas.

        # Configurações
        painel_controle = ttk.LabelFrame(self.visualizacao, text=" Configurações de Entrada ") 
        painel_controle.pack(fill=tk.X, padx=10, pady=5)
        # Aqui vamos configurar a aba configuração de entrada 

        # Base de Dados
        ttk.Label(painel_controle, text="Base de Dados:").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.datasets = ttk.Combobox(painel_controle, textvariable=self.dataset_selecionado, width=22, state="readonly") # Nomeado para self.datasets para funcionar com bases_disponiveis
        self.datasets.grid(row=0, column=1, padx=5, pady=5, sticky=tk.W)
        self.datasets.bind("<<ComboboxSelected>>", lambda e: self.carregar_dados_interface()) # Vincula o evento de seleção do Combobox corrigido
        
        # Aqui estamos configurando a visualização dos tipos de algoritmo 
        ttk.Label(painel_controle, text="Algoritmo:").grid(row=0, column=2, padx=5, pady=5)
        cb_alg = ttk.Combobox(painel_controle, textvariable=self.modo_algoritmo, values=["DTW", "DDTW"], width=12, state="readonly")
        cb_alg.grid(row=0, column=3, padx=5, pady=5)
        
        # aqui estamos configurando a visualização da janela 
        ttk.Checkbutton(painel_controle, text="Janela Sakoe-Chiba", variable=self.usa_janela).grid(row=0, column=4, padx=10, pady=5)
        self.spin_janela = ttk.Spinbox(painel_controle, from_=1, to=100, width=5, textvariable=self.valor_janela)
        self.spin_janela.grid(row=0, column=5, padx=2, pady=5)
        ttk.Label(painel_controle, text="%").grid(row=0, column=6, padx=2, pady=5)
        
        # Séries A e B
        ttk.Label(painel_controle, text="Série A (Teste):").grid(row=1, column=0, padx=5, pady=5, sticky=tk.W)
        self.cb_serie1 = ttk.Combobox(painel_controle, textvariable=self.serieA_selecionada, width=22, state="readonly") # Vinculado à variável self.serieA_selecionada corrigida
        self.cb_serie1.grid(row=1, column=1, padx=5, pady=5, sticky=tk.W)
        
        # Série B
        ttk.Label(painel_controle, text="Série B (Treino):").grid(row=1, column=2, padx=5, pady=5, sticky=tk.W)
        self.cb_serie2 = ttk.Combobox(painel_controle, textvariable=self.serieB_selecionada, width=22, state="readonly") # Vinculado à variável self.serieB_selecionada corrigida
        self.cb_serie2.grid(row=1, column=3, padx=5, pady=5, sticky=tk.W)
        
        # Botão Processar
        btn_processar = ttk.Button(painel_controle, text="Calcular Alinhamento", command=self.processar_plotar_alinhamento) # Nome do comando corrigido para bater com a definição da função
        btn_processar.grid(row=1, column=4, columnspan=3, padx=20, pady=5, sticky=tk.EW)

        # 3. Containers dos Gráficos
        self.painel_graficos_container = ttk.Frame(self.visualizacao) # Vincula o frame ao container self.visualizacao corrigido
        self.painel_graficos_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        self.painel_graficos = ttk.Frame(self.painel_graficos_container)
        self.painel_graficos.pack(fill=tk.BOTH, expand=True)

        # Gráfico 1 
        lf_fig1 = ttk.LabelFrame(self.painel_graficos, text=" Correspondência de Elementos (Figura 1) ")
        lf_fig1.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.canvas_fig1 = tk.Canvas(lf_fig1, bg="white", highlightthickness=1, highlightbackground="#CCCCCC")
        self.canvas_fig1.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Gráfico 2 
        lf_fig2 = ttk.LabelFrame(self.painel_graficos, text=" Matriz de Custo Acumulado g[i,j] (Figura 2) ")
        lf_fig2.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.canvas_fig2 = tk.Canvas(lf_fig2, bg="#F0F0F0", highlightthickness=1, highlightbackground="#CCCCCC")
        self.canvas_fig2.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def atualizar_seletores_series(self):
        """ Atualiza os itens internos das listas suspensas de séries com base na base carregada """
        if self.X_teste is not None and self.X_treino is not None: # Verifica se existem dados carregados em memória antes de prosseguir
            lista_teste = [f"Série {i} (Classe {self.y_teste[i]})" for i in range(len(self.X_teste))] # Cria strings dinâmicas identificando os IDs e classes do arquivo de teste
            
            opcao_automatica = "[Melhor via 1-NN]" # Define o rótulo especial para acionar o classificador automático por padrão
            lista_treino = [opcao_automatica] + [f"Série {j} (Classe {self.y_treino[j]})" for j in range(len(self.X_treino))] # Concatena a opção automática com a lista de séries físicas do arquivo de treino
            
            self.cb_serie1['values'] = lista_teste # aí coloca os valores na série A
            self.cb_serie2['values'] = lista_treino #  e aqui na série b
            
            if len(lista_teste) > 0: 
                self.serieA_selecionada.set(lista_teste[0]) # aqui força a aparecer a primeira série 
                
            if len(lista_treino) > 0:
                self.serieB_selecionada.set(lista_treino[0]) # e aqui o 1-nn

    def carregar_dados_interface(self):
        """ Captura a string da base selecionada na interface gráfica e executa a carga de arquivos pelo Pandas """
        nome = self.dataset_selecionado.get().strip() # tira os espaços acidententais e obtém o nome 
        if not nome or nome in ["Nenhuma base encontrada", "Crie a pasta 'datasets'"]: 
            return 
        try:
            self.y_treino, self.X_treino, self.y_teste, self.X_teste = processamento_dataset(nome) 
            self.atualizar_seletores_series() # Atualiza as séries visualizadas 
        except Exception as e:
            messagebox.showerror("Erro de Arquivo", f"Não foi possível carregar o dataset, olhe novamente:\n{e}") 

    def processar_plotar_alinhamento(self):
        """ Captura as opções selecionadas pelo usuário... """
        if self.X_treino is None or self.X_teste is None: # Valida se as estruturas de dados já estão em memória antes do cálculo
            messagebox.showwarning("Aviso", "Por favor, carregue os dados do dataset primeiro.") 
            return
            
        try:
            indice_serieA = int(self.serieA_selecionada.get().split()[1]) # aqui extrais o indice bruto da serie a 
            escolha_serieB = self.serieB_selecionada.get()  # aqui extraimos o valor da serie b selecionado, porém, como tem o 1-NN não vamos deixar o índice bruto 
            
            r_porcent = float(self.valor_janela.get()) / 100.0 if self.usa_janela.get() else None # Se a caixinha de verificação estiver ativa, converte a porcentagem em decimal
            modo = self.modo_algoritmo.get() 
            
            if escolha_serieB == "[Melhor via 1-NN]": 
                A_temp = self.X_teste[indice_serieA] # Guarda temporariamente a série de teste que o usuário quer classificar
                algoritmo_busca = ddtw_distancia if modo == "DDTW" else dtw_distancia 
                
                # Mudado para indice_serieB para receber o retorno do 1-NN
                indice_serieB, _, _ = menor_distancia(
                    A_temp, self.X_treino, self.y_treino, algoritmo_busca, r_porcent
                ) # passamos os parametros e vamos esperar ele retornar o vizinho com menor distância 
            else:
                 # Mudado para usar escolha_serieB (que contém o texto do combo) em vez de texto_s2
                 indice_serieB = int(escolha_serieB.split()[1]) # caso não selecione o 1-nn vamos buscar o número da série b selecionado 
        except Exception:
            messagebox.showwarning("Aviso", "Selecione as séries temporais válidas antes de processar.") 
            return
            
        A = self.X_teste[indice_serieA] # Carrega o array de dados da série A escolhida
        B = self.X_treino[indice_serieB] # Carrega o array de dados da série B escolhida

        # Recupera as classes para exibição nos gráficos
        classe_a = self.y_teste[indice_serieA]
        classe_b = self.y_treino[indice_serieB]
        
        r = int(max(len(A), len(B)) * r_porcent) if r_porcent else -1 # Transforma a porcentagem decimal em um tamanho de janela inteiro (r) baseado no comprimento das séries

        self.painel_graficos.pack(fill=tk.BOTH, expand=True) # Exibe a moldura de contenção dos dois gráficos esticando nas direções horizontal e vertical

        if modo == "DTW": # aqui a gente chama as funções dtw e ddtw 
            D, g, F = dtw_caminho(A, B, r=r) 
        else:
            D, g, F = ddtw_caminho(A, B, r=r) 

        self.after(50, lambda: (
            self.desenhar_figura1(A, B, F, indice_serieA, indice_serieB, classe_a, classe_b), # vamos aqui chamar para desenhar as figuras 1 e 2
            self.desenhar_figura2(g, F, D), 
        )) # Agenda a renderização dos pixels nos Canvas em background com 50ms de delay para evitar travamentos da interface principal

    def desenhar_figura1(self, A, B, F, idx_a, idx_b, classe_a=None, classe_b=None):
        """ Limpa e desenha os sinais das duas séries temporais em formato de linha contínua, conectadas pelos feixes de pareamento """
        canvas = self.canvas_fig1 # Cria uma referência local simplificada para o Canvas da esquerda
        canvas.delete("all") # Apaga completamente qualquer desenho, linha ou texto residual feito na rodada anterior
        canvas.update_idletasks() # Força a interface a recalcular as dimensões geométricas reais na tela antes de desenhar

        W = canvas.winfo_width() # Lê a largura atualizada em pixels do componente Canvas na janela do usuário
        H = canvas.winfo_height() # Lê a altura atualizada em pixels do componente Canvas na janela do usuário
        if W < 10: W, H = 500, 300 # Caso a interface gráfica ainda esteja oculta ou inicializando, injeta dimensões estáticas seguras por segurança

        margem_x = 40 # Configura um recuo horizontal de 40 pixels nas bordas para as curvas não ficarem coladas nas margens da caixa
        margem_y = 30 # Configura um recuo vertical de 30 pixels para os textos informativos superiores e inferiores não sumirem

        min_a = np.min(A) # Obtém o menor valor numérico do eixo Y dentro do array da série A
        max_a = np.max(A) # Obtém o maior valor numérico do eixo Y dentro do array da série A
        intervalo_a = (max_a - min_a) if (max_a - min_a) != 0 else 1 # Define a amplitude da série A para realizar a normalização, protegendo contra divisão por zero

        min_b = np.min(B) # Obtém o menor valor numérico do eixo Y dentro do array da série B
        max_b = np.max(B) # Obtém o maior valor numérico do eixo Y dentro do array da série B
        intervalo_b = (max_b - min_b) if (max_b - min_b) != 0 else 1 # Define a amplitude total da série B para normalização em tela

        altura_subpainel = H / 2 # Divide a altura total do Canvas por dois, reservando a metade superior para a série A e a metade inferior para a série B

        def calc_coords_a(idx):
            """ Mapeia matematicamente a coordenada indexada de um ponto da série A para posições de pixel inteiras (X, Y) na tela """
            idx_ajustado = max(0, min(idx, len(A) - 1)) # Comprime o índice fornecido garantindo estabilidade e impedindo estouro de limites do vetor
            x = margem_x + (idx_ajustado / max(1, len(A) - 1)) * (W - 2 * margem_x) # Distribui uniformemente os pontos da série ao longo da largura útil do Canvas
            y = margem_y + (1.0 - (A[idx_ajustado] - min_a) / intervalo_a) * (altura_subpainel - 2 * margem_y) # Normaliza a escala e inverte o eixo Y do Tkinter
            return x, y # Retorna os pixels calculados em formato de tupla

        def calc_coords_b(idx):
            """ Mapeia matematicamente a coordenada indexada de um ponto da série B para posições de pixel inteiras (X, Y) na tela """
            idx_ajustado = max(0, min(idx, len(B) - 1)) # Garante que o índice esteja mapeado e contido no tamanho real do array B
            x = margem_x + (idx_ajustado / max(1, len(B) - 1)) * (W - 2 * margem_x) # Calcula a posição de pixel X na tela correspondente ao passo temporal do dado
            y = altura_subpainel + margem_y + (1.0 - (B[idx_ajustado] - min_b) / intervalo_b) * (altura_subpainel - 2 * margem_y) # Calcula a posição Y deslocando para o subpainel inferior da tela
            return x, y # Retorna a posição mapeada em pixels

        passo_render = max(1, len(F) // 100) # Se a série for excessivamente grande, define uma taxa de amostragem para pular linhas conectores e preservar performance gráfica
        for idx_f in range(0, len(F), passo_render): # Percorre os elementos pareados da matriz obtidos no algoritmo de alinhamento inverso
            i, j = F[idx_f] # Extrai o par coordenado (ponto i da série A se conecta ao ponto j da série B)
            if i >= 0 and j >= 0: # Valida que os dois índices extraídos no passo de traceback sejam positivos e válidos
                x_a, y_a = calc_coords_a(i) # Descobre as coordenadas em pixels do ponto de origem na série A (superior)
                x_b, y_b = calc_coords_b(j) # Descobre as coordenadas em pixels do ponto de destino na série B (inferior)
                canvas.create_line(x_a, y_a, x_b, y_b, fill="#DDDDDD", width=1) # Cria o feixe ou linha cinza suave de sincronia temporal entre os dois pontos de dados

        pts_a = [] # Inicializa uma lista aberta para acumular coordenadas consecutivas [X1, Y1, X2, Y2...] da curva A
        for i in range(len(A)): # Itera elemento por elemento da série de teste
            pts_a.extend(calc_coords_a(i)) # Acrescenta os pares ordenados de pixels de forma sequencial na lista aberta
        if len(pts_a) >= 4: # Verifica se existem pontos suficientes (mínimo de 2 pontos descritos por 4 coordenadas) para plotar uma linha
            canvas.create_line(pts_a, fill="#0033AA", width=2) # Traça a linha contínua que desenha o sinal da Série A na cor azul escura
        canvas.create_text(margem_x, 12, text=f"Série A - Teste [ID {idx_a}] | Classe {classe_a} ({self.modo_algoritmo.get()})", fill="#0033AA", anchor=tk.W, font=("Arial", 10, "bold")) # Renderiza o texto informativo do cabeçalho superior

        pts_b = [] # Inicializa a lista aberta para acumular as coordenadas de pixels consecutivas para o desenho da série B
        for j in range(len(B)): # Itera por todos os passos temporais contidos na série de treino
            pts_b.extend(calc_coords_b(j)) # Insere os pontos X e Y sequencialmente dentro da lista de desenho
        if len(pts_b) >= 4: # Valida os dados para certificar a integridade do desenho geométrico do sinal
            canvas.create_line(pts_b, fill="#CC1111", width=2) # Traça o desenho contínuo do sinal geométrico de referência da Série B em vermelho
        canvas.create_text(margem_x, H - 12, text=f"Série B - Treino [ID {idx_b}] | Classe {classe_b} (Referência)", fill="#CC1111", anchor=tk.W, font=("Arial", 10, "bold")) # Insere o rodapé descritivo da série de referência

    def desenhar_figura2(self, g, F, D):
        """ Desenha o mapa de calor em tons de cinza correspondente à matriz acumulada de programação dinâmica e plota a Warping Path por cima """
        canvas = self.canvas_fig2 # Armazena localmente uma referência para o segundo componente Canvas (Direita)
        canvas.delete("all") # Elimina todas as formas e textos da rodada de desenho anterior para reconstrução limpa
        canvas.update_idletasks() # Força o Tkinter a validar as propriedades de layout geométricas vigentes do frame
        
        W = canvas.winfo_width() # Lê a largura operacional do Canvas da direita em pixels
        H = canvas.winfo_height() # Lê a altura operacional do Canvas da direita em pixels
        if W < 10: W, H = 500, 300 # Define uma malha padrão estática caso o programa esteja processando em segundo plano sem a janela aberta
        
        I, J = g.shape # Extrai o número total de linhas (I) e colunas (J) a partir das dimensões internas da matriz de custo acumulado g
        margem = 45 # Define um recuo de segurança perimétrico de 45 pixels para comportar as legendas textuais dos eixos X e Y
        
        passo_i = max(1, I // 80) # Amostra as linhas da matriz para não sobrecarregar o renderizador do Tkinter com milhares de pequenos retângulos individuais
        passo_j = max(1, J // 80) # Amostra as colunas da matriz definindo um teto operacional máximo de blocos texturizados
        
        largura_util = W - 2 * margem # Descobre a largura líquida disponível para desenhar o corpo da matriz descontando os recuos
        altura_util = H - 2 * margem # Descobre a altura líquida útil disponível para a impressão matricial descontando os recuos

        for i in range(0, I, passo_i): # Varre o eixo das linhas da matriz utilizando o passo de otimização de renderização calculado
            for j in range(0, J, passo_j): # Varre o eixo das colunas utilizando o tamanho do passo definido
                
                fim_i = min(i + passo_i, I) # Determina até qual linha vai a fatia (submatriz) local a ser considerada
                fim_j = min(j + passo_j, J) # Determina até qual coluna vai a fatia local da matriz de custo
                bloco = g[i:fim_i, j:fim_j] # Recorta uma fatia (submatriz) menor representando o quadrante local
                valores_validos = bloco[np.isfinite(bloco)] # descarta os valores representados por infinito para obter uma métrica numérica escalável
                
                val = np.min(valores_validos) if len(valores_validos) > 0 else np.inf # Encontra o menor custo local do bloco, retornando infinito se o quadrante estiver totalmente fora da restrição
                
                x1 = margem + (j / J) * largura_util # Calcula a coordenada de pixel esquerda superior do pequeno bloco
                y1 = H - margem - (fim_i / I) * altura_util # Determina a coordenada y superior realizando a inversão cartesiana exigida na interface gráfica
                x2 = margem + (fim_j / J) * largura_util # Mapeia a coordenada de pixel direita inferior do bloco
                y2 = H - margem - (i / I) * altura_util # Mapeia o limite vertical inferior do bloco que será impresso
                
                cor = "#111111" if np.isinf(val) else "#A0A0A0" # Se for custo infinito (fora da janela Sakoe-Chiba), pinta de preto absoluto; caso contrário, aplica o tom de cinza regular
                canvas.create_rectangle(x1, y1, x2, y2, fill=cor, outline="#EAEAEA") # Desenha o quadrado ou retângulo texturizado da matriz na tela do computador
                
        pts_caminho = [] # Inicializa uma lista aberta de coordenadas em pixels para consolidar o traçado da Warping Path
        for (i, j) in F: # Itera sequencialmente pelos nós contidos no caminho ótimo do alinhamento recuperado
            if i >= 0 and j >= 0: # Garante a integridade dos índices para evitar leituras impróprias fora dos limites da matriz
                perc_x = (j / (J - 1)) if J > 1 else 0 # Calcula o percentual de deslocamento horizontal do nó ao longo da série
                perc_y = (i / (I - 1)) if I > 1 else 0 # Calcula o percentual de deslocamento vertical do nó
                
                cx = margem + perc_x * largura_util # Converte o percentual horizontal na posição real de pixels do Canvas
                cy = H - margem - perc_y * altura_util # Converte o percentual vertical em pixels reais aplicando a inversão de coordenadas cartesianas
                pts_caminho.append((cx, cy)) # Agrega as coordenadas calculadas em pixels na lista ordenada do caminho ótimo
            
        for k in range(len(pts_caminho) - 1): # Varre a cadeia de pontos de pixels sequenciais do alinhamento ótimo
            canvas.create_line(pts_caminho[k][0], pts_caminho[k][1], pts_caminho[k+1][0], pts_caminho[k+1][1], fill="#FF3333", width=3) # Une os pontos adjacentes gerando a clássica linha contínua vermelha por cima do mapa de calor
            
        canvas.create_text(margem, H - 20, text="Origem (0,0)", fill="black", anchor=tk.W) # Adiciona o texto descritivo marcando a coordenada inicial
        canvas.create_text(W - margem, H - 20, text="Eixo Y (Série B)", fill="black", anchor=tk.E) # Desenha a etiqueta textual identificando que o eixo vertical pertence à série temporal B
        canvas.create_text(margem, 15, text="Eixo X (Série A)", fill="black", anchor=tk.W) # Desenha a etiqueta indicando que o eixo horizontal representa a evolução da série A

# MENU PRINCIPAL 

BASES_DE_DADOS = [
        "ItalyPowerDemand",
        "SonyAIBORobotSurface1",
        "MoteStrain",
        "Plane",
        "OliveOil",
        "MiddlePhalanxTW",
        "MiddlePhalanxOutlineAgeGroup",
        "Lightning7",
        "ProximalPhalanxOutlineAgeGroup",
        "ProximalPhalanxTW",
        "Meat",
        "ShapeletSim",
        "Herring",
        "MiddlePhalanxOutlineCorrect",
        "ProximalPhalanxOutlineCorrect",
        "Lightning2",
        "MedicalImages",
        "OSULeaf",
        "PhalangesOutlinesCorrect",
        "InsectWingbeatSound",
        "Haptics",
        "LargeKitchenAppliances",
        "RefrigerationDevices",
        "ScreenType",
        "SmallKitchenAppliances",
        "ShapesAll",
        "Mallat",
        "InlineSkate",
        "Phoneme",
        "NonInvasiveFetalECGThorax1",
        "NonInvasiveFetalECGThorax2",
        "HandOutlines",
    ]

def menu():
    print("=" * 55)
    print("  PUC Minas — PAA: DTW / DDTW")
    print("=" * 55)
    print("  [1] Abrir Interface Gráfica")
    print("  [2] Rodar Experimentos de Classificação")
    print("  [0] Sair")
    print("=" * 55)

    while True:
        opcao = input("Escolha uma opção: ").strip()

        if opcao == "0":
            print("Encerrando.")
            break

        elif opcao == "1":
            print("Abrindo interface gráfica...")
            iniciar_interface()
            break

        elif opcao == "2":
            print("\nConfigurações dos experimentos:")

            janela_str = input("  Usar janela Sakoe-Chiba? (s/n): ").strip().lower()
            janela_pct = None
            if janela_str == "s":
                pct = input("  Porcentagem da janela (ex: 10 para 10%): ").strip()
                janela_pct = float(pct) / 100.0

            exec_str = input("  Número de execuções por dataset (padrão 3): ").strip()
            num_exec = int(exec_str) if exec_str.isdigit() else 3

            tempo_str = input("  Limite de tempo em segundos por dataset (Enter = sem limite): ").strip()
            limite = float(tempo_str) if tempo_str else None

            sufixo = "com_janela" if janela_pct else "sem_janela"
            saida  = f"relatorio_{sufixo}.csv"

            executar_experimentos(
                datasets=BASES_DE_DADOS,
                arquivo_saida=saida,
                janela_porcentagem=janela_pct,
                num_execucoes=num_exec,
                limite_tempo=limite,
            )
            break

        else:
            print("Opção inválida. Digite 1, 2 ou 0.")


if __name__ == "__main__":
    menu()
