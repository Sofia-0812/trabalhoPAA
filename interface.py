"""
PUC Minas - Pontifícia Universidade Católica de Minas Gerais
ICEI - Curso de Ciência da Computação
Disciplina: Projeto e Análise de Algoritmos
Professor: Alexei Machado

Trabalho de Implementação: Interface Gráfica e Motores de Alinhamento DTW / DDTW

Configuração para os Experimentos:
- Processador: 12th Gen Intel(R) Core(TM) i5-1235U
- Memória RAM: 8GB
- Sistema Operacional: PopOS 24.04
- Software/Ambiente:
"""

import time
import math
import numpy as np
import pandas as pd
from pathlib import Path

# Interface Gráfica Padrão (Nativa dos laboratórios ICEI)
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

# =====================================================================
# PARTE 1: ALGORITMOS DTW E DDTW (MANTENDO AS DIRETRIZES DE RETORNO)
# =====================================================================

def dtw(A, B, r=None, apenas_dist=True):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float) 
    if A.ndim != 1 or B.ndim != 1:
        raise ValueError("Erro: As séries temporais devem ser univariadas (1D).")

    I = len(A)
    J = len(B)

    if r is None:
        r = max(I, J)

    if abs(I - J) > r:
        return np.inf if apenas_dist else (np.inf, None, None)
    
    g = np.full((I + 1, J + 1), np.inf)

    if not apenas_dist:
        direcoes = np.full((I + 1, J + 1), -1, dtype=int)

    g[0, 0] = 0.0

    for j in range(1, J + 1): 
        i_inicio = max(1, j - r)
        i_fim = min(I, j + r)

        for i in range(i_inicio, i_fim + 1):
            d = (A[i-1] - B[j-1])**2

            custo_diagonal   = g[i-1, j-1] + 2 * d
            custo_vertical   = g[i, j-1]   + d
            custo_horizontal = g[i-1, j]   + d

            custo_minimo = min(custo_diagonal, custo_vertical, custo_horizontal)
            g[i, j] = custo_minimo

            if not apenas_dist:
                if custo_minimo == custo_diagonal:
                    direcoes[i, j] = 0
                elif custo_minimo == custo_vertical:
                    direcoes[i, j] = 1
                else:
                    direcoes[i, j] = 2

    D = np.sqrt(g[I, J]) / (I + J)

    if apenas_dist:
        return D

    F = [(I-1, J-1)] 
    i, j = I, J
    
    while i > 1 or j > 1:
        passo = direcoes[i, j]
        if passo == -1: 
            raise ValueError(f"Erro de Traceback em i={i}, j={j}.")
        elif passo == 0: 
            i, j = i-1, j-1
        elif passo == 1:   
            j = j - 1
        else:              
            i = i - 1
        F.append((i - 1, j - 1))

    return D, g[1:, 1:], F[::-1] 

def estimar_derivada(ST):
    ST = np.asarray(ST, dtype=float)
    n = len(ST)
    if n < 3:
        raise ValueError("Erro: A série deve ter pelo menos 3 elementos para a estimativa da derivada.")
        
    ST_derivadas = np.zeros(n)
    ST_derivadas[1:-1] = ((ST[1:-1] - ST[:-2]) + ((ST[2:] - ST[:-2]) ))
    return ST_derivadas

def ddtw(A, B, r=None, apenas_dist=True):
    A_derivada = estimar_derivada(A)
    B_derivada = estimar_derivada(B)
    return dtw(A_derivada, B_derivada, r=r, apenas_dist=apenas_dist)

# =====================================================================
# PARTE 2: LEITURA DAS SÉRIES DO REPOSITÓRIO UCR
# =====================================================================

def ler_e_processar_dataset(nome_dataset, caminho_base="datasets"):
    dataset_dir = Path(caminho_base) / nome_dataset
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Erro: O diretório '{dataset_dir}' não foi encontrado.")
    
    train_df = pd.read_csv(dataset_dir / f"{nome_dataset}_TRAIN.tsv", sep='\t', header=None)
    y_treino = train_df.iloc[:, 0].values
    X_treino = train_df.iloc[:, 1:].values
    
    test_df = pd.read_csv(dataset_dir / f"{nome_dataset}_TEST.tsv", sep='\t', header=None)
    y_teste = test_df.iloc[:, 0].values
    X_teste = test_df.iloc[:, 1:].values

    return y_treino, X_treino, y_teste, X_teste

def classificador_1nn(X_treino, y_treino, X_teste, y_teste, func_distancia, r_porcentagem=None, progresso_callback=None):
    acertos = 0
    total = len(X_teste)
    
    for i, serie_teste in enumerate(X_teste):
        menor_dist = float('inf')
        classe_predita = -1
        
        for j, serie_treino in enumerate(X_treino):
            if r_porcentagem is not None:
                r = int(max(len(serie_teste), len(serie_treino)) * r_porcentagem)
            else:
                r = None

            dist = func_distancia(serie_teste, serie_treino, r=r, apenas_dist=True)
            
            if dist < menor_dist:
                menor_dist = dist
                classe_predita = y_treino[j]
                
        if classe_predita == y_teste[i]:
            acertos += 1
            
        if progresso_callback:
            progresso_callback(i + 1, total)
            
    return acertos / total

# =====================================================================
# PARTE 3: ENGINE DE RENDERIZAÇÃO GRÁFICA
# =====================================================================

class AplicacaoDTW(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("PUC Minas - Alinhamento Temporal de Séries (DTW/DDTW)")
        self.geometry("1200x800")
        self.minsize(1000, 700)
        
        # Variáveis de Controle
        self.dataset_selecionado = tk.StringVar()
        self.serie1_selecionada = tk.StringVar()
        self.serie2_selecionada = tk.StringVar()
        self.modo_algoritmo = tk.StringVar(value="DTW")
        self.usa_janela = tk.BooleanVar(value=False)
        self.valor_janela = tk.StringVar(value="10")
        
        # Dados em memória
        self.X_treino, self.y_treino = None, None
        self.X_teste, self.y_teste = None, None
        
        self.criar_componentes()
        self.detectar_datasets_disponiveis()

    def detectar_datasets_disponiveis(self):
        caminho_datasets = Path("datasets")
        if not caminho_datasets.exists():
            try:
                caminho_datasets.mkdir(parents=True, exist_ok=True)
            except:
                pass
            self.cb_dataset['values'] = ["Crie a pasta 'datasets'"]
            return

        pastas_validas = []
        for pasta in caminho_datasets.iterdir():
            if pasta.is_dir():
                if list(pasta.glob("*_TRAIN.tsv")) or list(pasta.glob("*_TEST.tsv")):
                    pastas_validas.append(pasta.name)
        
        pastas_validas.sort()
        if pastas_validas:
            self.cb_dataset['values'] = pastas_validas
            if "HandOutlines" in pastas_validas:
                self.dataset_selecionado.set("HandOutlines")
            else:
                self.dataset_selecionado.set(pastas_validas[0])
            self.carregar_dados_interface()
        else:
            self.cb_dataset['values'] = ["Nenhuma base encontrada"]

    def atualizar_seletores_series(self):
        if self.X_teste is not None and self.X_treino is not None:
            lista_teste = [f"Série {i} (Classe {self.y_teste[i]})" for i in range(len(self.X_teste))]
            lista_treino = [f"Série {j} (Classe {self.y_treino[j]})" for j in range(len(self.X_treino))]
            
            self.cb_serie1['values'] = lista_teste
            self.cb_serie2['values'] = lista_treino
            
            if len(lista_teste) > 0: self.serie1_selecionada.set(lista_teste[0])
            if len(lista_treino) > 1:
                self.serie2_selecionada.set(lista_treino[1])
            elif len(lista_treino) > 0:
                self.serie2_selecionada.set(lista_treino[0])

    def criar_componentes(self):
        self.abas = ttk.Notebook(self)
        self.abas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.aba_visualizacao = ttk.Frame(self.abas)
        self.aba_experimentos = ttk.Frame(self.abas)
        
        self.abas.add(self.aba_visualizacao, text="Visualização do Alinhamento (Fig 1 & 2)")
        self.abas.add(self.aba_experimentos, text="Execução de Experimentos (1-NN)")
        
        self.montar_aba_visualizacao()
        self.montar_aba_experimentos()

    def montar_aba_visualizacao(self):
        painel_controle = ttk.LabelFrame(self.aba_visualizacao, text=" Configurações de Entrada ")
        painel_controle.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(painel_controle, text="Base de Dados:").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.cb_dataset = ttk.Combobox(painel_controle, textvariable=self.dataset_selecionado, width=22, state="readonly")
        self.cb_dataset.grid(row=0, column=1, padx=5, pady=5, sticky=tk.W)
        self.cb_dataset.bind("<<ComboboxSelected>>", lambda e: self.carregar_dados_interface())
        
        ttk.Label(painel_controle, text="Algoritmo:").grid(row=0, column=2, padx=5, pady=5)
        cb_alg = ttk.Combobox(painel_controle, textvariable=self.modo_algoritmo, values=["DTW", "DDTW"], width=8, state="readonly")
        cb_alg.grid(row=0, column=3, padx=5, pady=5)
        
        ttk.Checkbutton(painel_controle, text="Janela Sakoe-Chiba", variable=self.usa_janela).grid(row=0, column=4, padx=10, pady=5)
        self.spin_janela = ttk.Spinbox(painel_controle, from_=1, to=100, width=5, textvariable=self.valor_janela)
        self.spin_janela.grid(row=0, column=5, padx=2, pady=5)
        ttk.Label(painel_controle, text="%").grid(row=0, column=6, padx=2, pady=5)
        
        ttk.Label(painel_controle, text="Série 1 (Teste):").grid(row=1, column=0, padx=5, pady=5, sticky=tk.W)
        self.cb_serie1 = ttk.Combobox(painel_controle, textvariable=self.serie1_selecionada, width=22, state="readonly")
        self.cb_serie1.grid(row=1, column=1, padx=5, pady=5, sticky=tk.W)
        
        ttk.Label(painel_controle, text="Série 2 (Treino):").grid(row=1, column=2, padx=5, pady=5, sticky=tk.W)
        self.cb_serie2 = ttk.Combobox(painel_controle, textvariable=self.serie2_selecionada, width=22, state="readonly")
        self.cb_serie2.grid(row=1, column=3, padx=5, pady=5, sticky=tk.W)
        
        btn_processar = ttk.Button(painel_controle, text="Calcular Alinhamento", command=self.processar_e_plotar_alinhamento)
        btn_processar.grid(row=1, column=4, columnspan=3, padx=20, pady=5, sticky=tk.EW)

        painel_graficos = ttk.Frame(self.aba_visualizacao)
        painel_graficos.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        lf_fig1 = ttk.LabelFrame(painel_graficos, text=" Correspondência de Elementos (Figura 1) ")
        lf_fig1.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.canvas_fig1 = tk.Canvas(lf_fig1, bg="white", highlightthickness=1, highlightbackground="#CCCCCC")
        self.canvas_fig1.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        lf_fig2 = ttk.LabelFrame(painel_graficos, text=" Matriz de Custo Acumulado g[i,j] (Figura 2) ")
        lf_fig2.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.canvas_fig2 = tk.Canvas(lf_fig2, bg="#F0F0F0", highlightthickness=1, highlightbackground="#CCCCCC")
        self.canvas_fig2.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def montar_aba_experimentos(self):
        painel_exp = ttk.LabelFrame(self.aba_experimentos, text=" Execução Completa e Avaliação de Acurácia (1-NN) ")
        painel_exp.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        lbl_info = ttk.Label(painel_exp, text="Selecione as bases ou processe a base carregada em lote para extrair acurácia e tempos.", font=("Arial", 10, "italic"))
        lbl_info.pack(padx=10, pady=10, anchor=tk.W)
        
        btn_rodar_lote = ttk.Button(painel_exp, text="Rodar Teste 1-NN na Base Atual", command=self.executar_classificador_lote)
        btn_rodar_lote.pack(padx=10, pady=5, anchor=tk.W)
        
        self.barra_progresso = ttk.Progressbar(painel_exp, orient=tk.HORIZONTAL, length=400, mode='determinate')
        self.barra_progresso.pack(padx=10, pady=10, anchor=tk.W)
        
        self.txt_resultados_exp = tk.Text(painel_exp, height=15, bg="#222222", fg="#00FF00", font=("Consolas", 10))
        self.txt_resultados_exp.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def carregar_dados_interface(self):
        nome = self.dataset_selecionado.get().strip()
        if not nome or nome in ["Nenhuma base encontrada", "Crie a pasta 'datasets'"]:
            return
        try:
            self.y_treino, self.X_treino, self.y_teste, self.X_teste = ler_e_processar_dataset(nome)
            self.atualizar_seletores_series()
        except Exception as e:
            messagebox.showerror("Erro de Arquivo", f"Não foi possível carregar o dataset:\n{e}")

    def processar_e_plotar_alinhamento(self):
        if self.X_treino is None or self.X_teste is None:
            messagebox.showwarning("Aviso", "Por favor, carregue os dados do dataset primeiro.")
            return
            
        try:
            idx_s1 = int(self.serie1_selecionada.get().split()[1])
            idx_s2 = int(self.serie2_selecionada.get().split()[1])
        except Exception:
            messagebox.showwarning("Aviso", "Selecione as séries temporais válidas antes de processar.")
            return
            
        A = self.X_teste[idx_s1]
        B = self.X_treino[idx_s2]
        
        r_porcent = float(self.valor_janela.get()) / 100.0 if self.usa_janela.get() else None
        r = int(max(len(A), len(B)) * r_porcent) if r_porcent else None
        
        if self.modo_algoritmo.get() == "DTW":
            D, g, F = dtw(A, B, r=r, apenas_dist=False)
        else:
            D, g, F = ddtw(A, B, r=r, apenas_dist=False)
            A = estimar_derivada(A)
            B = estimar_derivada(B)

        self.desenhar_figura_1(A, B, F, idx_s1, idx_s2)
        self.desenhar_figura_2(g, F)

    def desenhar_figura_1(self, A, B, F, idx_a, idx_b):
        canvas = self.canvas_fig1
        canvas.delete("all")
        
        W = canvas.winfo_width()
        H = canvas.winfo_height()
        if W < 10: W, H = 500, 300 
        
        margem_x = 40
        margem_y = 50
        
        min_val = min(np.min(A), np.min(B))
        max_val = max(np.max(A), np.max(B))
        intervalo_y = (max_val - min_val) if (max_val - min_val) != 0 else 1
        
        def calc_coords(serie, idx, y_offset, altura_painel):
            # Trava o índice dentro dos limites reais da série temporal para evitar quedas no gráfico do canvas
            idx_ajustado = max(0, min(idx, len(serie) - 1))
            x = margem_x + (idx_ajustado / max(1, len(serie) - 1)) * (W - 2 * margem_x)
            y = y_offset + altura_painel - margem_y - ((serie[idx_ajustado] - min_val) / intervalo_y) * (altura_painel - 2 * margem_y)
            return x, y

        altura_subpainel = H / 2
        
        passo_render = max(1, len(F) // 150) 
        for idx_f in range(0, len(F), passo_render):
            i, j = F[idx_f]
            if i >= 0 and j >= 0:
                x_a, y_a = calc_coords(A, i, 0, altura_subpainel)
                x_b, y_b = calc_coords(B, j, altura_subpainel, altura_subpainel)
                canvas.create_line(x_a, y_a, x_b, y_b, fill="#DDDDDD", width=1)
            
        pts_a = []
        for i in range(len(A)):
            pts_a.extend(calc_coords(A, i, 0, altura_subpainel))
        if len(pts_a) >= 4:
            canvas.create_line(pts_a, fill="#0033AA", width=2)
        canvas.create_text(margem_x, 20, text=f"Série X - Teste [ID {idx_a}] ({self.modo_algoritmo.get()})", fill="#0033AA", anchor=tk.W, font=("Arial", 10, "bold"))
        
        pts_b = []
        for j in range(len(B)):
            pts_b.extend(calc_coords(B, j, altura_subpainel, altura_subpainel))
        if len(pts_b) >= 4:
            canvas.create_line(pts_b, fill="#CC1111", width=2)
        canvas.create_text(margem_x, altura_subpainel + 20, text=f"Série Y - Treino [ID {idx_b}] (Referência)", fill="#CC1111", anchor=tk.W, font=("Arial", 10, "bold"))

    def desenhar_figura_2(self, g, F):
        canvas = self.canvas_fig2
        canvas.delete("all")
        
        W = canvas.winfo_width()
        H = canvas.winfo_height()
        if W < 10: W, H = 500, 300
        
        I, J = g.shape
        margem = 45
        
        passo_i = max(1, I // 40)
        passo_j = max(1, J // 40)
        
        bloco_w = (W - 2 * margem) / (J // passo_j if J // passo_j > 0 else 1)
        bloco_h = (H - 2 * margem) / (I // passo_i if I // passo_i > 0 else 1)
        
        valores_finitos = g[np.isfinite(g)]
        max_g = np.max(valores_finitos) if len(valores_finitos) > 0 else 1
        min_g = np.min(valores_finitos) if len(valores_finitos) > 0 else 0
        range_g = (max_g - min_g) if (max_g - min_g) != 0 else 1

        for idx_i, i in enumerate(range(0, I, passo_i)):
            for idx_j, j in enumerate(range(0, J, passo_j)):
                val = g[i, j]
                x1 = margem + idx_j * bloco_w
                y1 = H - margem - (idx_i + 1) * bloco_h
                x2 = x1 + bloco_w
                y2 = y1 + bloco_h
                
                if np.isinf(val):
                    cor = "#111111"
                else:
                    intensidade = int(240 - ((val - min_g) / range_g) * 160)
                    cor = f"#{intensidade:02x}{intensidade:02x}{intensidade:02x}"
                    
                canvas.create_rectangle(x1, y1, x2, y2, fill=cor, outline="#EAEAEA")

        pts_caminho = []
        for (i, j) in F:
            if i >= 0 and j >= 0:
                idx_i = i / passo_i
                idx_j = j / passo_j
                cx = margem + idx_j * bloco_w + bloco_w/2
                cy = H - margem - idx_i * bloco_h - bloco_h/2
                pts_caminho.append((cx, cy))
            
        for k in range(len(pts_caminho) - 1):
            canvas.create_line(pts_caminho[k][0], pts_caminho[k][1], pts_caminho[k+1][0], pts_caminho[k+1][1], fill="#FF3333", width=3)
            
        canvas.create_text(margem, H - 20, text="Origem (0,0)", fill="black", anchor=tk.W)
        canvas.create_text(W - margem, H - 20, text="Eixo Y (Série B)", fill="black", anchor=tk.E)
        canvas.create_text(margem - 10, margem, text="Eixo X\n(Série A)", fill="black", anchor=tk.W)

    def executar_classificador_lote(self):
        if self.X_treino is None or self.X_teste is None:
            messagebox.showwarning("Aviso", "Por favor, carregue os dados de uma base primeiro.")
            return
            
        self.txt_resultados_exp.delete("1.0", tk.END)
        self.txt_resultados_exp.insert(tk.END, f"Iniciando Classificador 1-NN para a base: {self.dataset_selecionado.get()}\n")
        self.txt_resultados_exp.insert(tk.END, "Processando... Aguarde.\n\n")
        self.update()
        
        r_porcent = float(self.valor_janela.get()) / 100.0 if self.usa_janela.get() else None
        alg_selecionado = dtw if self.modo_algoritmo.get() == "DTW" else ddtw
        
        def atualizar_barra(atual, total):
            self.barra_progresso['value'] = (atual / total) * 100
            if atual % max(1, total // 10) == 0 or atual == total:
                self.txt_resultados_exp.insert(tk.END, f"Progresso: {atual}/{total} séries avaliadas...\n")
                self.txt_resultados_exp.see(tk.END)
            self.update()

        inicio_cronometro = time.perf_counter()
        acuracia = classificador_1nn(
            self.X_treino, self.y_treino, self.X_teste, self.y_teste, 
            func_distancia=alg_selecionado, r_porcentagem=r_porcent,
            progresso_callback=atualizar_barra
        )
        tempo_total = time.perf_counter() - inicio_cronometro
        tempo_medio_serie = tempo_total / len(self.X_teste)
        
        self.txt_resultados_exp.insert(tk.END, "\n" + "="*50 + "\n")
        self.txt_resultados_exp.insert(tk.END, f" RESULTADOS DO CLASSIFICADOR 1-NN\n")
        self.txt_resultados_exp.insert(tk.END, "="*50 + "\n")
        self.txt_resultados_exp.insert(tk.END, f"Base de Dados: {self.dataset_selecionado.get()}\n")
        self.txt_resultados_exp.insert(tk.END, f"Mecanismo:     {self.modo_algoritmo.get()} (Janela: {self.valor_janela.get() if self.usa_janela.get() else 'Livre'})\n")
        self.txt_resultados_exp.insert(tk.END, f"Acurácia:      {acuracia:.4%} (Taxa de Erro: {1.0 - acuracia:.4f})\n")
        self.txt_resultados_exp.insert(tk.END, f"Tempo Total:   {tempo_total:.4f} segundos\n")
        self.txt_resultados_exp.insert(tk.END, f"Tempo / Série: {tempo_medio_serie:.4f} segundos / objeto\n")
        self.txt_resultados_exp.insert(tk.END, "="*50 + "\n")

if __name__ == "__main__":
    app = AplicacaoDTW()
    app.mainloop()