from pathlib import Path
from dataset_controller import readAndProcessDataset
from dtw import dtw, ddtw


def get_available_datasets():
    """Retorna lista de datasets disponíveis baseado nas pastas do diretório datasets"""
    datasets_dir = Path(__file__).parent.parent / "datasets"
    
    if not datasets_dir.exists():
        return []
    
    dataset_names = [folder.name for folder in datasets_dir.iterdir() if folder.is_dir()]
    
    return sorted(dataset_names)


def load_dataset(dataset_name, data_type="TRAIN"):
    """Carrega um dataset e retorna as séries temporais e labels"""
    try:
        train_labels, train_series, test_labels, test_series = readAndProcessDataset(dataset_name)
        
        if data_type.upper() == "TRAIN":
            return train_labels, train_series
        elif data_type.upper() == "TEST":
            return test_labels, test_series
        else:
            raise ValueError(f"data_type deve ser 'TRAIN' ou 'TEST', recebeu: {data_type}")
    except Exception as e:
        raise Exception(f"Erro ao carregar dataset '{dataset_name}': {str(e)}")


def run_algorithm(dataset_name, series_index_1, series_index_2,algorithm="all", data_type="TRAIN", window_size=None):
    """Executa o algoritmo DTW ou DDTW entre duas séries temporais do dataset."""
    try: 
        labels, series = load_dataset(dataset_name, data_type)
        
        if series_index_1 < 0 or series_index_1 >= len(series):
            return {
                "sucesso": False,
                "erro": f"Índice 1 inválido: {series_index_1}. Dataset tem {len(series)} séries."
            }
        
        if series_index_2 < 0 or series_index_2 >= len(series):
            return {
                "sucesso": False,
                "erro": f"Índice 2 inválido: {series_index_2}. Dataset tem {len(series)} séries."
            }
        
        serie_1 = series[series_index_1]
        serie_2 = series[series_index_2]
        
        if algorithm.lower() == "dtw":
            distancia, matriz_custo, caminho = dtw(serie_1, serie_2, r=window_size, apenas_dist=False)
        elif algorithm.lower() == "ddtw":
            distancia, matriz_custo, caminho = ddtw(serie_1, serie_2, r=window_size, apenas_dist=False)
        else:
            distancia_dtw, matriz_custo_dtw, caminho_dtw = dtw(serie_1, serie_2, r=window_size, apenas_dist=False)
            distancia_ddtw, matriz_custo_ddtw, caminho_ddtw = ddtw(serie_1, serie_2, r=window_size, apenas_dist=False)
            return distancia_dtw, matriz_custo_dtw, caminho_dtw, distancia_ddtw, matriz_custo_ddtw, caminho_ddtw
        
        return distancia, matriz_custo, caminho
    
    except Exception as e:
        return {
            "sucesso": False,
            "erro": f"Erro ao executar {algorithm.upper()}: {str(e)}"
        }

