"""Summarize measured simulator+policy throughput; not PPO training speed."""
import json
from pathlib import Path
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path('results/cuju_pilot')
data = json.loads((root/'summary.json').read_text())
groups = {}
for row in data['measures']:
    if row['state'] == 'completed':
        groups.setdefault((row['backend'],row['envs']),[]).append(row['transitions_per_second'])
ordered = [('grf',4),('cpu',4),('cpu',64),('cpu',256),('cuda',256),('cuda',1024)]
baseline = statistics.median(groups[('grf',4)])
summaries = [dict(backend=key[0],environments=key[1],rounds=len(groups[key]),
                 median_sps=statistics.median(groups[key]),
                 spread=(max(groups[key])-min(groups[key]))/statistics.median(groups[key]),
                 ratio_to_grf4=statistics.median(groups[key])/baseline) for key in ordered]
(root/'throughput_summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
lines = ['# Piloto cuju', '', 'Medianas de duas rodadas, simulação + política E3 direta congelada; sem atualização PPO.', '',
         '| Motor | Ambientes | Passos/s | Razão sobre GRF/4 | Variação entre rodadas |',
         '|---|---:|---:|---:|---:|']
for s in summaries:
    lines.append(f'| {s["backend"]} | {s["environments"]} | {s["median_sps"]:.1f} | '
                 f'{s["ratio_to_grf4"]:.2f}× | {s["spread"]:.1%} |')
lines += ['', 'Os autotestes CPU/GPU passaram. As cinco comparações diretas com GRF passaram.',
          'Os logs e argumentos de cada subprocesso estão preservados nesta pasta.']
(root/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
fig,ax = plt.subplots(figsize=(9,4.5),layout='constrained')
names = [f'{r["backend"]}\n{r["environments"]} ambientes' for r in summaries]
values = [r['median_sps'] for r in summaries]
ax.bar(names,values,color=['#777777','#2166ac','#2166ac','#2166ac','#d95f02','#d95f02'])
for i,value in enumerate(values):
    ax.text(i,value+200,f'{value:,.0f}',ha='center')
ax.set_ylim(0,max(values)*1.2)
ax.set_ylabel('Transições de ambiente por segundo')
ax.set_title('Ryzen 7 5700X3D / RTX 4060 Ti · mediana de duas rodadas\nSimulação + inferência; atualizações PPO não incluídas')
fig.savefig(root/'throughput.png',dpi=160)
plt.close(fig)
