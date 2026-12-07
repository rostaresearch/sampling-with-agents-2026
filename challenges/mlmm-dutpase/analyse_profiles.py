"""Summarise frozen-path predictions without labelling electronic crests as barriers."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
REF = ROOT / 'reference'
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
CASES = ['WT', 'H145A', 'T138Stop']
METHODS = ['mace-polar-s', 'mace-polar-m', 'mace-omol']
COLORS = {'mace-polar-s': '#2878a0', 'mace-polar-m': '#8a4faf', 'mace-omol': '#bf741a'}
LABELS = {'mace-polar-s': 'POLAR S', 'mace-polar-m': 'POLAR M', 'mace-omol': 'OMol'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.facecolor': 'white'})


def crossing(q, value):
    for i in range(len(value)-1):
        if value[i] <= 0 <= value[i+1]:
            return float(np.interp(0, value[i:i+2], q[i:i+2]))
    return None


def main():
    checkpoints = json.loads((ROOT / 'CHECKPOINTS.json').read_text())
    output, table, rows, geometries, validation = {}, [], [], {}, []
    for case in CASES:
        dataset = f'dUTPase_{case}_original2013'
        manifest = json.loads((ROOT / 'datasets' / dataset / 'manifest.json').read_text())
        pts = manifest['points']
        q = np.array([p['coordinate'] for p in pts])
        et = np.array([p['geometry']['Q_ET_A'] for p in pts])
        pt = np.array([p['geometry']['Q_PT_A'] for p in pts])
        geometries[case] = {'Q_A': q.tolist(), 'Q_ET_A': et.tolist(), 'Q_PT_A': pt.tolist(),
                            'phosphate_equal_distance_Q_A': crossing(q, et),
                            'proton_equal_distance_Q_A': crossing(q, pt)}
        output[case] = {}
        for method in METHODS:
            path = REF / 'results' / method / f'{dataset}.json'
            result = json.loads(path.read_text())
            assert result['checkpoint_sha256'] == checkpoints[method]
            pred = result['points']
            assert len(pred) == len(pts)
            for i, (native, point) in enumerate(zip(pts, pred)):
                assert native['source_sha256'] == point['source_sha256']
                assert native['charge'] == point['charge'] and native['multiplicity'] == point['multiplicity']
                assert abs(native['coordinate'] - point['coordinate']) < 1e-10
                assert point.get('ML_MM_total_kcal_mol') is None
                if method.startswith('mace-polar'):
                    assert abs(point['total_QM_charge_e'] - native['charge']) < 1e-6
                    assert point['MM_points'] == native['MM_points']
            metrics = {}
            for field in ['ML_gas_kcal_mol', 'ML_embedded_electronic_kcal_mol']:
                if field not in pred[0]:
                    continue
                energy = np.array([p[field] for p in pred])
                assert np.isfinite(energy).all()
                relative = energy - energy[0]
                peak = int(np.argmax(relative))
                metrics[field] = {'Q_A': q.tolist(), 'relative_kcal_mol': relative.tolist(),
                                  'maximum_relative_to_first_kcal_mol': float(relative.max()),
                                  'minimum_relative_to_first_kcal_mol': float(relative.min()),
                                  'last_relative_to_first_kcal_mol': float(relative[-1]),
                                  'peak_input': pts[peak]['label'], 'peak_Q_A': float(q[peak])}
                for i, e in enumerate(energy):
                    rows.append({'case': case, 'method': method, 'energy_definition': field,
                                 'point': i, 'input': pts[i]['label'], 'Q_A': float(q[i]),
                                 'absolute_energy_kcal_mol': float(e),
                                 'relative_to_first_kcal_mol': float(relative[i]),
                                 'source_sha256': pts[i]['source_sha256']})
            output[case][method] = metrics
            field = 'ML_gas_kcal_mol' if method == 'mace-omol' else 'ML_embedded_electronic_kcal_mol'
            table.append({'case': case, 'method': method, 'scope': field, **{k:v for k,v in metrics[field].items() if not isinstance(v,list)}})
            validation.append({'case': case, 'method': method, 'points': len(pred),
                               'source_hash_charge_spin_and_coordinate_match': True,
                               'checkpoint_sha256': result['checkpoint_sha256'],
                               'result_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        a = np.array(output[case]['mace-polar-s']['ML_embedded_electronic_kcal_mol']['relative_kcal_mol'])
        b = np.array(output[case]['mace-polar-m']['ML_embedded_electronic_kcal_mol']['relative_kcal_mol'])
        output[case]['S_M_profile_comparison'] = {'Pearson_r': float(np.corrcoef(a,b)[0,1]),
            'RMS_difference_first_aligned_kcal_mol': float(np.sqrt(np.mean((a-b)**2))),
            'scope': 'Consistency of two related ML models, not accuracy against DFT'}
    figdir = OUT / 'figures'
    figdir.mkdir(exist_ok=True)
    for scope, methods, title, filename in [
        ('ML_embedded_electronic_kcal_mol', METHODS[:2], 'Native MM point-charge environment', 'embedded_profiles'),
        ('ML_gas_kcal_mol', METHODS, 'Gas-phase controls: same QM geometries, MM charges omitted', 'gas_controls')]:
        fig, axes = plt.subplots(1,3,figsize=(10.5,3.4),sharex=True)
        for ax, case in zip(axes, CASES):
            for method in methods:
                v = output[case][method][scope]
                ax.plot(v['Q_A'],v['relative_kcal_mol'],'o-',ms=3,lw=1.5,
                        color=COLORS[method],label=LABELS[method])
            ax.axhline(0,color='#aaaaaa',lw=.7)
            ax.set_title(case)
            ax.set_xlabel('Combined reaction coordinate Q (Ã…)')
            ax.grid(alpha=.17)
        axes[0].set_ylabel('Energy relative to first frame (kcal/mol)')
        axes[0].legend(frameon=False,fontsize=9)
        fig.suptitle(title,fontsize=12)
        fig.tight_layout()
        for suffix in ['png','pdf']:
            fig.savefig(figdir/f'{filename}.{suffix}',dpi=250,bbox_inches='tight')
        plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(10.5,3.4),sharex=True,sharey=True)
    for ax,case in zip(axes,CASES):
        g=geometries[case]
        ax.plot(g['Q_A'],g['Q_ET_A'],'o-',ms=3,color='#2878a0',label='Phosphate distance difference')
        ax.plot(g['Q_A'],g['Q_PT_A'],'s-',ms=3,color='#b56332',label='Proton distance difference')
        ax.axhline(0,color='#aaaaaa',lw=.8)
        ax.set_title(case)
        ax.set_xlabel('Combined reaction coordinate Q (Ã…)')
        ax.grid(alpha=.17)
    axes[0].set_ylabel('Bond-distance difference (Ã…)')
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle('Geometry of the archived QM/MM paths',fontsize=12)
    fig.tight_layout()
    for suffix in ['png','pdf']:
        fig.savefig(figdir/f'path_geometry.{suffix}',dpi=250,bbox_inches='tight')
    plt.close(fig)
    (OUT/'PROFILE_SUMMARY.json').write_text(json.dumps({'profiles':output,'summary_rows':table,'geometry':geometries},indent=2)+'\n')
    (OUT/'RESULT_VALIDATION.json').write_text(json.dumps({'status':'passed','rows':validation,'model_geometry_pairs':sum(r['points'] for r in validation)},indent=2)+'\n')
    with (OUT/'ENERGY_PROFILES.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(table,indent=2))


if __name__ == '__main__':
    main()
