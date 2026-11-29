"""Build one Wright morphology target file per training draw from the Step 1 CSV."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from n101_common import DESCRIPTORS, save_npz


def build_aux(frame, draw):
    gs = frame.loc[(frame['batch'] == draw) & (frame['hist_row'] >= 0)]
    rows = gs['G'].to_numpy()
    if not len(rows) or rows.dtype.kind not in 'iu' or (rows < 0).any() or gs['G'].duplicated().any():
        raise ValueError(f'invalid or empty GS row IDs for draw {draw}')
    values = gs[DESCRIPTORS].to_numpy(dtype=np.float64, copy=True)
    for j, name in enumerate(DESCRIPTORS):
        col = values[:, j]
        if np.isinf(col).any():
            raise ValueError(f'infinite {name} in draw {draw}')
        present = ~np.isnan(col)
        x = col[present]
        if not len(x):
            continue
        if name in ('nucleus_area_um2', 'cyto_texture_energy'):
            if (x <= 0).any():
                raise ValueError(f'nonpositive {name} in draw {draw}')
            x = np.log(x)
        col[present] = (x - x.mean()) / (x.std() or 1.)
    return dict(G=rows, Z=values.astype(np.float32), names=np.asarray(DESCRIPTORS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=HERE.parent / 'n101_descriptors.csv')
    parser.add_argument('--out', type=Path, default=HERE)
    args = parser.parse_args()
    frame = pd.read_csv(args.csv)
    for draw in (0, 1):
        aux = build_aux(frame, draw)
        path = args.out / f'aux_b{draw}to{1-draw}.npz'
        save_npz(path, **aux)
        print(f'{path.name}  rows={len(aux["G"])}  finite={np.isfinite(aux["Z"]).sum(0).tolist()}')


if __name__ == '__main__':
    main()
