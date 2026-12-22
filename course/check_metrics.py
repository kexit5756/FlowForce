"""Compare the two R² centering conventions on official D1 evaluation arrays."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

def scores(truth, pred):
    y = np.asarray(truth, dtype=np.float64)
    f = np.asarray(pred, dtype=np.float64)
    if y.shape != f.shape or y.ndim < 2 or not y.size:
        raise ValueError('Expected matching nonempty arrays with regions on the final axis')
    if not (np.isfinite(y).all() and np.isfinite(f).all()):
        raise ValueError('Non-finite labels or predictions')
    error = np.square(y - f).sum()
    def r2(center):
        sst = np.square(y - center).sum()
        return 100 * (1 - error / sst) if sst > 0 else float('nan')
    return np.array([100 * np.sqrt(error / y.size) / 2.5,
                     r2(y.mean()), r2(y.reshape(-1, y.shape[-1]).mean(axis=0))])

if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('npz', type=Path, nargs='+', help='One K value per run. Input files from evaluate.py')
    paths = cli.parse_args().npz
    values = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            values.append(scores(data['force_gt'], data['force_pred']))
    print(f'{len(paths)} file(s), one score per file before averaging')
    for name, column in zip(('NRMSE (%)', 'R² global (%)', 'R² per-region centering (%)'), np.array(values).T):
        print(f'{name}: {column.mean():.6f}' + (f' ± {column.std(ddof=1):.6f}' if len(paths)>1 else ''))
