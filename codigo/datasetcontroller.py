import pandas as pd
import numpy as np
from pathlib import Path

def readAndProcessDataset(name):
    dataset_dir = Path("../datasets") / name
    
    train_df = pd.read_csv(
        dataset_dir / f"{name}_TRAIN.tsv",
        sep='\t',
        header=None
    )
    train_labels = train_df.iloc[:, 0].values
    train_series = train_df.iloc[:, 1:].values
    
    test_df = pd.read_csv(
        dataset_dir / f"{name}_TEST.tsv",
        sep='\t',
        header=None
    )
    test_labels = test_df.iloc[:, 0].values
    test_series = test_df.iloc[:, 1:].values

    return train_labels, train_series, test_labels, test_series

readAndProcessDataset("Plane")
