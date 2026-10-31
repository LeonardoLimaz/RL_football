"""Render the completed D2 evidence, without changing its episode data."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path('results/d2_e3_transfer')
groups = json.loads((root/'summary.json').read_text())['groups']
labels = ['E2','curriculum_1','curriculum_2','curriculum_3','direct_3']
scenarios = ['academy_empty_goal_close','academy_run_to_score_with_keeper','5_vs_5']
matrix = np.array([[next(g['mean_score'] for g in groups if g['label']==label and g['scenario']==s)
                    for s in scenarios] for label in labels])
fig, ax = plt.subplots(figsize=(9,4.5),layout='constrained')
im = ax.imshow(matrix,cmap='RdYlGn',vmin=-2.5,vmax=2.5)
ax.set_xticks(range(3),['Gol próximo','Corrida com goleiro','5 contra 5'])
ax.set_yticks(range(5),labels)
for i in range(5):
    for j in range(3):
        ax.text(j,i,f'{matrix[i,j]:+.2f}',ha='center',va='center')
ax.set_title('D2 · saldo médio · 20 episódios por modelo/cenário\nMesmas seeds por cenário; política argmax')
fig.colorbar(im,ax=ax,label='Saldo por episódio')
fig.savefig(root/'cross_evaluation.png',dpi=160)
plt.close(fig)
rows = json.loads((root/'close_possession_probe.json').read_text())['rows']
fig, ax = plt.subplots(figsize=(9,4.5),layout='constrained')
values = [r['shot_probability']*100 for r in rows]
ax.bar(labels,values,color=['#777777','#2166ac','#d95f02','#d95f02','#777777'])
for i,value in enumerate(values):
    ax.text(i,value+.7,f'{value:.3f}%',ha='center',fontsize=9)
ax.set_ylim(0,55)
ax.set_ylabel('Probabilidade média de chute (%)')
ax.set_title('Mesmas 140 observações com posse · gol próximo\nEstados visitados pelo checkpoint curriculum_1')
fig.savefig(root/'shooting_probability.png',dpi=160)
plt.close(fig)
