"""Read-only local live monitor. No extra packages, tracking account or GPU.

    python scripts/monitor_training.py runs/<experiment>/<run>
    Open http://127.0.0.1:8765 in a browser. Ctrl+C stops only the monitor.
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def read_run(run_dir: Path) -> dict:
    experiment_path = run_dir / 'experiment_status.json'
    if not experiment_path.exists() and (run_dir/'bootstrap-plan.json').exists():
        segment = run_dir/'B0'/'r2'
        if not (segment/'config.yml').exists():
            segment = run_dir/'B0'/'r1'
        data = read_run(segment)
        state = data['status']
        data['experiment'] = dict(experiment='Frente C', arm='B0', phase=segment.name,
            state=state.get('state', 'running'), arm_steps=state.get('global_step', 0),
            arm_budget=state.get('total_timesteps', 0), updated_at=state.get('updated_at'))
        return data
    if experiment_path.exists():
        experiment = json.loads(experiment_path.read_text(encoding='utf-8'))
        active = experiment.get('active_run')
        if active:
            # Paths written by Docker are project-relative or under /t-zero.
            relative = active.removeprefix('/t-zero/')
            path = Path(__file__).resolve().parents[1] / relative
            data = read_run(path)
            if experiment.get('experiment') == 'Frente C':
                current = data['status']
                experiment.update(arm_steps=current.get('global_step', 0), arm_budget=current.get('total_timesteps', 0))
                if experiment.get('arm') == 'test' or experiment.get('state') == 'completed':
                    plan = json.loads((run_dir / 'plan.json').read_text(encoding='utf-8'))
                    policies = set()
                    for pick in (run_dir / 'study').glob('seed*/C*/selection.json'):
                        selection = json.loads(pick.read_text(encoding='utf-8'))
                        policies.update(selection[label]['submission'] for label in ('best', 'last'))
                    matches = {(p.parent.name, p.name) for folder in ('parallel-test', 'games/test')
                               for p in (run_dir / folder).glob('*/match_*.json')}
                    opponents = len(plan['bootstrap']['opponents']) + 3
                    experiment['test_total'] = len(policies) * opponents * plan['config']['test_seed_count'] * 2
                    experiment['test_done'] = len(matches)
                if experiment.get('state') == 'running' and current.get('updated_at'):
                    experiment['updated_at'] = current['updated_at']
        else:
            data = {'run': run_dir.name, 'status': {}, 'metrics': [], 'checkpoints': []}
        data['experiment'] = experiment
        return data
    status_path = run_dir / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    rows = {}
    metrics = run_dir / "metrics.jsonl"
    if metrics.exists():
        for line in metrics.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # a writer may still be appending the last line
            step = row["global_step"]
            if step <= status.get("global_step", float("inf")):
                rows[step] = row
    ordered = [rows[key] for key in sorted(rows)]
    # Bound browser payload; keep raw data intact for analysis.
    stride = max(1, len(ordered) // 2000)
    sampled = ordered[::stride]
    if ordered and (not sampled or sampled[-1] != ordered[-1]):
        sampled.append(ordered[-1])
    return {"run": run_dir.name, "status": status, "metrics": sampled,
            "checkpoints": sorted(p.name for p in run_dir.glob("checkpoint_gs*.pt")) +
                sorted('milestones/' + p.name for p in (run_dir / 'milestones').glob('checkpoint_gs*.pt'))}


HTML = r'''<!doctype html><html lang="pt-BR"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Futebol RL — treino</title>
<style>
body{background:#101820;color:#e8edf2;font:16px system-ui;margin:0;padding:28px}
main{max-width:1200px;margin:auto}h1{font-size:28px;margin-bottom:8px}
p{color:#aebdca;line-height:1.5}#cards,.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}
.grid{grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr))}
article,.card{background:#1b2935;border:1px solid #304353;border-radius:12px;padding:20px}
.card strong{display:block;font-size:25px;margin-top:8px}svg{width:100%;height:210px}
h2{font-size:17px;margin:0 0 16px}#cards{margin:24px 0}.small{font-size:13px;overflow-wrap:anywhere}
pre{white-space:pre-wrap}polyline{fill:none;stroke:#4de0b3;stroke-width:2}
</style><main><h1>Futebol RL · acompanhamento do treino</h1>
<p id="run"></p><p id="experiment"></p><p id="status">Lendo métricas…</p><div id="cards"></div>
<div class="grid" id="charts"></div><p>Recompensa de treino não é taxa de vitória.
Os gráficos usam passos do loop; o contador de interações exclui os passos de reinício automático.</p>
<article><h2>Checkpoints disponíveis</h2><pre id="checkpoints"></pre></article>
<p class="small">Atualização a cada 5 s. Esta página só lê os arquivos. Se o processo for encerrado à força,
o último estado pode continuar como “running”; confira o horário da última atualização.</p></main>
<script>
const $=id=>document.getElementById(id), fmt=n=>Number(n).toLocaleString('pt-BR');
const series=[['charts/episodic_return_mean_last100','Recompensa média · últimos 100 episódios'],
 ['football/scoring_mean_last100','Saldo de gols médio · sem bônus'],
 ['football/bonus_mean_last100','Bônus de avanço médio · separado do placar'],
 ['credit/bonus_mean_last100','Bônus por contribuição ao gol · últimos 100 episódios'],
 ['credit/goal_events','Gols com contribuição identificada · acumulado'],
 ['credit/assist_events','Assistências identificadas · acumulado'],
 ['approach/progress_mean_last100','Avanço máximo com posse · últimos 100 episódios'],
 ['approach/forward_mean_last100','Movimento para frente com posse · últimos 100 episódios'],
 ['approach/advanced_contact_fraction_last100','Fração de contatos na região avançada · últimos 100 episódios'],
['db5/goals_for_last100','Gols marcados por partida · últimos 100 jogos'],
['db5/goals_against_last100','Gols sofridos por partida · últimos 100 jogos'],
['db5/owned_pass_requests_last100','Comandos de passe com posse por partida (não são passes completados)'],
['db5/owned_shot_requests_last100','Comandos de chute com posse por partida (não são chutes confirmados)'],
['db5/advanced_possession_fraction','Posse na região avançada · fração'],
['db5/popart_std','Escala do crítico · PopArt'],
['e9/entropy_coefficient','E9 · coeficiente de regularização de entropia'],
['e9/shaping_mean_last100','E9 · componente potencial somado por partida (não é desempenho)'],
['charts/SPS','Velocidade · passos/s'],['losses/entropy','Entropia da política'],
['losses/value_loss','Erro do crítico'],['losses/explained_variance','Qualidade do crítico · variância explicada (1 = ótimo, <0 = alerta)'],['losses/approx_kl','Mudança da política · KL aproximada'],
['losses/clipfrac','Fração de amostras recortadas']];
function chart(rows,key,title){
 const box=document.createElement('article'),h=document.createElement('h2');h.textContent=title;box.append(h);
 const pts=rows.filter(r=>Number.isFinite(r[key]));
 if(!pts.length){const p=document.createElement('p');p.textContent='Aguardando dados';box.append(p);return box;}
 const xs=pts.map(r=>r.global_step),ys=pts.map(r=>r[key]);
 const xmin=Math.min(...xs),xmax=Math.max(...xs),ymin=Math.min(...ys),ymax=Math.max(...ys);
 const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 520 210');
 const line=document.createElementNS(ns,'polyline');line.setAttribute('points',pts.map(r=>
 `${45+450*(r.global_step-xmin)/Math.max(1,xmax-xmin)},${175-150*(r[key]-ymin)/Math.max(1e-8,ymax-ymin)}`).join(' '));svg.append(line);
 for(const [x,y,t] of [[5,22,ymax.toPrecision(4)],[5,180,ymin.toPrecision(4)],[45,205,fmt(xmin)],[400,205,fmt(xmax)]]){
  const text=document.createElementNS(ns,'text');text.setAttribute('x',x);text.setAttribute('y',y);text.setAttribute('fill','#aebdca');text.setAttribute('font-size','12');text.textContent=t;svg.append(text);}
 box.append(svg);return box;
}
async function update(){try{
 const response=await fetch('/data',{cache:'no-store'});if(!response.ok)throw Error('Falha ao ler o run');
 const d=await response.json(),s=d.status,rows=d.metrics,last=rows.at(-1)||{};
 $('run').textContent=d.run;
 const labels={running:'Em execução (último estado registrado)',paused:'Pausado com checkpoint',completed:'Concluído',evaluating:'Avaliação da fase',arena:'Comparação final na arena',failed:'Falha — consultar o terminal'};
 $('experiment').textContent=d.experiment?`${d.experiment.experiment||'Experimento'} · ${d.experiment.arm||''} · fase ${d.experiment.phase||'—'} · ${d.experiment.scenario||''} · ${fmt(d.experiment.arm_steps||0)} / ${fmt(d.experiment.arm_budget||0)} passos · ${labels[d.experiment.state]||d.experiment.state}`:'';
 const shown=d.experiment||s;
 $('status').textContent=`${labels[shown.state]||'Aguardando início'} · última atualização: ${shown.updated_at?new Date(shown.updated_at).toLocaleString('pt-BR'):'—'}`;
 const progressTime=Date.parse((shown.matches_total!==undefined?shown.updated_at:s.updated_at)||shown.updated_at||'');
 const stale=Number.isFinite(progressTime)&&Date.now()-progressTime>120000&&['running','evaluating','arena'].includes(shown.state);
 if(stale)$('status').textContent=`Sem atualização de progresso há ${Math.floor((Date.now()-progressTime)/60000)} min — o último estado era “${labels[shown.state]}”. Verifique o processo; esta página não confirma que o treino continua ativo.`;
 $('status').style.color=stale?'#ffba69':'';
 $('cards').replaceChildren();
 const cards=[['Passos / orçamento',`${fmt(s.global_step||0)} / ${fmt(s.total_timesteps||0)}`],
 ['Interações reais',fmt(s.env_steps||0)],['Última velocidade',`${fmt(last['charts/SPS']||0)} passos/s`]];
 if(s.agent_samples!==undefined)cards.push(['Decisões dos quatro jogadores',fmt(s.agent_samples)]);
 if(s.evaluation_total!==undefined)cards.push(['Partidas desta avaliação',`${fmt(s.evaluation_done||0)} / ${fmt(s.evaluation_total)}`]);
 if(shown.matches_total!==undefined)cards.push(['Partidas desta avaliação',`${fmt(shown.matches_done||0)} / ${fmt(shown.matches_total)}`]);
 if(shown.test_total!==undefined)cards.push(['Teste final · todos os candidatos',`${fmt(shown.test_done)} / ${fmt(shown.test_total)} partidas`]);
 for(const [label,value] of cards){
 const card=document.createElement('div');card.className='card';card.textContent=label;const strong=document.createElement('strong');strong.textContent=value;card.append(strong);$('cards').append(card);}
 const shownSeries=s.agent_samples?series.filter(([key])=>rows.some(r=>Number.isFinite(r[key]))):series.filter(([key])=>!key.startsWith('db5/')&&!key.startsWith('e9/'));
 $('charts').replaceChildren(...shownSeries.map(([key,title])=>chart(rows,key,title)));
 $('checkpoints').textContent=d.checkpoints.join('\n')||'Nenhum checkpoint salvo ainda.';
 }catch(e){$('status').textContent=`Monitor indisponível: ${e.message}`;}}
update();setInterval(update,5000);
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if not any((run_dir / p).is_file() for p in ('config.yml', 'plan.json', 'bootstrap-plan.json')):
        parser.error("Escolha um run com config.yml ou um experimento com plan.json")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ("/", "/data"):
                self.send_error(404)
                return
            try:
                body = HTML if self.path == "/" else json.dumps(read_run(run_dir), allow_nan=False)
            except (OSError, ValueError):
                self.send_error(503, "Run files temporarily unavailable")
                return
            content = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8" if self.path == "/" else "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Monitor: http://127.0.0.1:{args.port} (Ctrl+C encerra apenas o monitor)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
