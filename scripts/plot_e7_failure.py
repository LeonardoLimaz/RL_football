"""D6 figures from persisted E7 evidence; no new simulations."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path('results/d6_e7_failure')
saved=json.loads((root/'saved_analysis.json').read_text())
probe=json.loads((root/'policy_probe.json').read_text())['rows']
fig,axes=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
train=[next(r for r in saved['training'] if r['arm']=='curriculum' and r['scenario']==s) for s in ('e7_near','e7_mid','e7_far')]
rates=[100*r['goals']/r['episodes'] for r in train]
bars=axes[0].bar(range(3),rates,color=['#2474b5','#d16816','#b13b42'])
axes[0].bar_label(bars,labels=[f"{r['goals']}/{r['episodes']}\n{v:.2f}%" for r,v in zip(train,rates)],padding=4)
axes[0].set(xticks=range(3),xticklabels=['Perto','Intermediário','Meio-campo'],ylim=(0,35),ylabel='% de episódios com gol',title='Currículo · sucesso durante o treino')
models=['E6','control','curriculum_393894']
selected=[next(r for r in probe if r['model']==m and r['variant']=='original' and r['subset']=='all') for m in models]
for offset,key,label,color in [(-.18,'left_probability','Probabilidade média de esquerda','#2474b5'),(.18,'left_argmax_rate','Escolhe esquerda por argmax','#b13b42')]:
 bars=axes[1].bar(np.arange(3)+offset,[100*r[key] for r in selected],.36,label=label,color=color)
 axes[1].bar_label(bars,fmt='%.1f%%',padding=3)
axes[1].set(xticks=range(3),xticklabels=['E6','Controle E7','Currículo E7'],ylim=(0,100),ylabel='%',title='As mesmas 64 observações iniciais de 5×5')
axes[1].legend(fontsize=8,loc='upper left')
fig.suptitle('D6 · sinal de gol escasso e preferência determinística por recuar')
fig.savefig(root/'diagnosis.png',dpi=170); plt.close(fig)
