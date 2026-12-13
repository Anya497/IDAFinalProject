"""Read the 128 original Zenodo CSV traces and audit A2 cycle segmentation."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from ida_payload.features import build_feature_table, build_raw_windows, split_into_cycles, extract_features
from ida_payload.data import AXES

EXPECTED_MD5 = 'efe9394bf2579f380832eed6d501c614'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--archive', type=Path, default=Path('data/KUKA_payload_dataset.zip'))
    args = p.parse_args()
    if not args.archive.exists():
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve('https://zenodo.org/records/21456277/files/KUKA_payload_dataset.zip?download=1', args.archive)
    if hashlib.md5(args.archive.read_bytes()).hexdigest() != EXPECTED_MD5:
        raise ValueError('The archive does not match Zenodo record 21456277')
    frames = []
    with ZipFile(args.archive) as z:
        names = sorted(n for n in z.namelist() if n.startswith(('Robot_R1/', 'Robot_R2/')) and n.endswith('.csv'))
        if len(names) != 128:
            raise ValueError(f'Expected 128 traces; found {len(names)}')
        for name in names:
            f = Path(name)
            _, mass, series = f.stem.split('_')
            robot = f.parent.name[-2:]
            with z.open(name) as source:
                rec = pd.read_csv(source, sep=';')
            rec = rec.rename(columns={f'Iststrom_{axis} (A)': axis for axis in AXES})
            rec['sample'] = np.arange(len(rec))
            rec['recording'] = f'{robot}/{f.name}'
            rec['robot'] = robot
            rec['series'] = int(series)
            rec['mass_g'] = float(mass)
            rec['dataset'] = f'D{series}'
            frames.append(rec[['dataset', 'robot', 'series', 'recording', 'mass_g', 'sample', *AXES]])
    raw = pd.concat(frames, ignore_index=True)
    if len(raw) != 685400 or raw[AXES].isna().any().any():
        raise ValueError(f'Unexpected raw shape or missing current: {len(raw)}')
    out = Path('report')
    (out / 'plots').mkdir(parents=True, exist_ok=True)
    features = build_feature_table(raw)
    if features.shape != (640, 43):
        raise ValueError(f'Unexpected feature shape: {features.shape}')
    features['nominal_level'] = features.groupby('robot')['mass_g'].transform(lambda x: x.rank(method='dense').astype(int))
    features.to_csv(out / 'features_verified.csv', index=False)
    raw_cycles, _, raw_meta = build_raw_windows(raw, window_len=909)
    keys = ['dataset', 'robot', 'series', 'recording', 'mass_g', 'cycle']
    if not raw_meta[keys].reset_index(drop=True).equals(features[keys].reset_index(drop=True)):
        raise ValueError('Raw cycles and feature rows have different identifiers')
    np.savez_compressed(out / 'raw_cycles.npz', X=raw_cycles.astype(np.float32))
    records = []
    full = []
    for (dataset, recording), rec in raw.groupby(['dataset', 'recording'], sort=True):
        rec = rec.sort_values('sample').reset_index(drop=True)
        segments = split_into_cycles(rec)
        lengths = [len(s) for s in segments]
        a2 = rec['A2'].to_numpy()
        peaks, _ = find_peaks(-a2, distance=650, prominence=0.5)
        start = max(0, int(peaks[0] - 50))
        edges = start + np.cumsum([0, *lengths])
        center = np.median(a2)
        energy = [float(np.mean((s['A2'].to_numpy()-center)**2)) for s in segments]
        records.append(dict(dataset=dataset, robot=rec['robot'].iloc[0], recording=recording,
                            mass_g=rec['mass_g'].iloc[0], n_samples=len(rec),
                            min_cycle=min(lengths), max_cycle=max(lengths),
                            length_ratio=max(lengths)/min(lengths),
                            n_troughs=len(peaks), unused_prefix=int(edges[0]),
                            unused_tail=int(len(rec)-edges[-1]),
                            a2_energy_cv=round(float(np.std(energy)/np.mean(energy)), 8),
                            boundaries=';'.join(map(str,edges))))
        full.append(dict(dataset=dataset, robot=rec['robot'].iloc[0], series=rec['series'].iloc[0],
                         recording=recording, mass_g=rec['mass_g'].iloc[0], **extract_features(rec)))
        if rec['mass_g'].iloc[0] in [437, 434, 2600, 2597] and dataset in ['D1','D5']:
            fig, ax = plt.subplots(figsize=(11,3.5))
            ax.plot(np.arange(len(a2))*0.012, a2, lw=.65, color='#194a70')
            for i, edge in enumerate(edges[1:-1], 1):
                ax.axvline(edge*.012, color='#d1493f', ls='--', lw=1, label='Cycle boundary' if i == 1 else None)
            ax.set(xlabel='Time (s)', ylabel='A2 motor current (A)', title=f'{dataset} {recording}, {rec["mass_g"].iloc[0]:.0f} g')
            ax.legend(loc='upper right')
            fig.tight_layout()
            fig.savefig(out / 'plots' / f'cycles_{dataset}_{int(rec["mass_g"].iloc[0])}.png', dpi=160)
            plt.close(fig)
    pd.DataFrame(records).to_csv(out / 'cycle_audit.csv', index=False)
    pd.DataFrame(full).to_csv(out / 'recording_features_verified.csv', index=False)
    print(f'Raw rows: {len(raw)}, recordings: {len(records)}, cycles: {len(features)}')
    print(pd.DataFrame(records)[['min_cycle','max_cycle','length_ratio','a2_energy_cv']].describe().to_string())

if __name__ == '__main__':
    main()
