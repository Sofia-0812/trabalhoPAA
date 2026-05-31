"""
Script para testar as funções do app_controller
"""

from app_controller import get_available_datasets, load_dataset, run_algorithm


def test_get_datasets():
    """Testa listagem de datasets"""
    print("=" * 60)
    print("TESTE 1: Listar Datasets Disponíveis")
    print("=" * 60)
    
    datasets = get_available_datasets()
    if datasets:
        print(f"{len(datasets)} dataset(s) encontrado(s):")
        for ds in datasets[:5]:
            print(f"  - {ds}")
    else:
        print("Nenhum dataset encontrado!")
    print()


def test_load_dataset():
    """Testa carregamento de dataset"""
    print("=" * 60)
    print("TESTE 2: Carregar Dataset")
    print("=" * 60)
    
    datasets = get_available_datasets()
    if not datasets:
        print("Nenhum dataset disponível para testar!")
        return
    
    dataset_name = datasets[0]
    try:
        labels, series = load_dataset(dataset_name, data_type="TRAIN")
        print(f"Dataset '{dataset_name}' carregado com sucesso!")
        print(f"  - Total de séries: {len(series)}")
        print(f"  - Tamanho de cada série: {series[0].shape}")
        print(f"  - Labels únicos: {sorted(set(labels))}")
    except Exception as e:
        print(f"Erro ao carregar dataset: {e}")
    print()


def test_dtw_algorithm():
    """Testa execução do DTW"""
    print("=" * 60)
    print("TESTE 3: Executar DTW")
    print("=" * 60)
    
    datasets = get_available_datasets()
    if not datasets:
        print("Nenhum dataset disponível para testar!")
        return
    
    dataset_name = datasets[0]
    resultado = run_algorithm(
        dataset_name=dataset_name,
        series_index_1=0,
        series_index_2=1,
        algorithm="dtw",
        data_type="TRAIN"
    )
    
    if isinstance(resultado, dict) and "erro" in resultado:
        print(f"Erro: {resultado['erro']}")
    elif isinstance(resultado, tuple):
        print(f"DTW executado com sucesso!")
        distancia, matriz_custo, caminho = resultado
        print(f"  - Distância: {distancia}")
        print(f"  - Matriz de custo shape: {matriz_custo.shape if hasattr(matriz_custo, 'shape') else 'N/A'}")
    else:
        print(f"DTW executado!")
        print(f"  - Tipo: {type(resultado)}")
        print(f"  - Valor: {resultado}")
    print()


def test_ddtw_algorithm():
    """Testa execução do DDTW"""
    print("=" * 60)
    print("TESTE 4: Executar DDTW")
    print("=" * 60)
    
    datasets = get_available_datasets()
    if not datasets:
        print("Nenhum dataset disponível para testar!")
        return
    
    dataset_name = datasets[0]
    resultado = run_algorithm(
        dataset_name=dataset_name,
        series_index_1=0,
        series_index_2=1,
        algorithm="ddtw",
        data_type="TRAIN"
    )
    
    if isinstance(resultado, dict) and "erro" in resultado:
        print(f"Erro: {resultado['erro']}")
    elif isinstance(resultado, tuple):
        print(f"DDTW executado com sucesso!")
        distancia, matriz_custo, caminho = resultado
        print(f"  - Distância: {distancia}")
        print(f"  - Matriz de custo shape: {matriz_custo.shape if hasattr(matriz_custo, 'shape') else 'N/A'}")
    else:
        print(f"DDTW executado!")
        print(f"  - Tipo: {type(resultado)}")
        print(f"  - Valor: {resultado}")
    print()


def test_with_window():
    """Testa com janela de restrição"""
    print("=" * 60)
    print("TESTE 5: DTW com Janela de Restrição")
    print("=" * 60)
    
    datasets = get_available_datasets()
    if not datasets:
        print("Nenhum dataset disponível para testar!")
        return
    
    dataset_name = datasets[0]
    resultado = run_algorithm(
        dataset_name=dataset_name,
        series_index_1=0,
        series_index_2=1,
        algorithm="dtw",
        data_type="TRAIN",
        window_size=10
    )
    
    if isinstance(resultado, dict) and "erro" in resultado:
        print(f"Erro: {resultado['erro']}")
    elif isinstance(resultado, tuple):
        print(f"DTW com janela executado com sucesso!")
        distancia, matriz_custo, caminho = resultado
        print(f"  - Tamanho da janela: 10")
        print(f"  - Distância: {distancia}")
        print(f"  - Matriz de custo shape: {matriz_custo.shape if hasattr(matriz_custo, 'shape') else 'N/A'}")
    else:
        print(f"DTW com janela executado!")
        print(f"  - Tipo: {type(resultado)}")
    print()


def test_comparison():
    """Compara DTW vs DDTW na mesma série"""
    print("=" * 60)
    print("TESTE 6: Comparação DTW vs DDTW")
    print("=" * 60)
    
    datasets = get_available_datasets()
    if not datasets:
        print("Nenhum dataset disponível para testar!")
        return
    
    dataset_name = datasets[0]

    resultado = run_algorithm(
        dataset_name=dataset_name,
        series_index_1=0,
        series_index_2=1,
    )
    
    if isinstance(resultado, dict) and "erro" in resultado:
        print(f"Erro: {resultado['erro']}")
    elif isinstance(resultado, tuple) and len(resultado) == 6:
        distancia_dtw, _, _, distancia_ddtw, _, _ = resultado
        print(f"Ambos algoritmos executados!")
        print(f"  - DTW:  {distancia_dtw}")
        print(f"  - DDTW: {distancia_ddtw}")
    else:
        print("Erro ao executar algoritmos")
        print(f"  Retorno: {type(resultado)}")
    print()


if __name__ == "__main__":
    test_get_datasets()
    test_load_dataset()
    test_dtw_algorithm()
    test_ddtw_algorithm()
    test_with_window()
    test_comparison()

