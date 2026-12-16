import numpy as np
import pandas as pd

from src.DAE import ACTIVATIONS

# Espace de recherche du random search.
SEARCH_SPACE = {
    'lr': (1e-4, 1e-2),
    'epochs': [20, 50, 100],
    'batch_size': [32, 64],
    'optimizer': ['adam'],
    'nb_layers': [2, 3],
    'activation': list(ACTIVATIONS),
    'pooling': ['avg', 'max'],
}


def sample_configs(n_configs, seed=42, space=SEARCH_SPACE):
    '''
    Draws n_configs distinct configurations. The same seed always gives the same list.

    Returns:
        list of dict: one dictionary of hyperparameters per configuration.
    '''
    rng = np.random.default_rng(seed)

    # Les activations sont réparties équitablement pour pouvoir les comparer
    activations = space['activation']
    repeats = -(-n_configs // len(activations))
    balanced = rng.permutation(np.tile(activations, repeats)[:n_configs])

    configs = []
    for activation in balanced:
        config = {}
        for key, values in space.items():
            if key == 'activation':
                config[key] = str(activation)
            elif isinstance(values, tuple):
                low, high = np.log10(values)
                config[key] = float(10 ** rng.uniform(low, high))
            else:
                config[key] = values[rng.integers(len(values))]
        configs.append(config)
    return configs


def load_results(path, configs):
    '''
    Results already saved, to resume a search : the configurations after them still have to be run.
    Those drawn from an older search space are kept, with a warning.
    '''
    results = pd.read_csv(path).to_dict('records')
    n_different = sum(not np.isclose(done['lr'], config['lr']) for done, config in zip(results, configs))
    if n_different:
        print(f"Warning : {n_different} saved configurations come from another search space, -seed or -n_configs")
    return results


def best_configuration(df_results):
    '''Row with the highest validation SNR (diverged runs, with a NaN SNR, are ignored).'''
    best = df_results.loc[df_results['SNR_dB'].idxmax()]
    # Types Python natifs : le DataLoader refuse un batch_size de type numpy.int64
    return {key: value.item() if isinstance(value, np.generic) else value for key, value in best.items()}
