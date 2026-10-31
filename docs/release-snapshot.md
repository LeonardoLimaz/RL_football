Snapshot até 31/10/2026, incluindo E0–E9.

Baixe `manifest.json` e todos os ZIPs e execute na raiz do clone:

```text
python scripts/restore_artifacts.py CAMINHO_DOS_DOWNLOADS
```

Pacotes: checkpoints/otimizadores, métricas, diagnósticos, partidas, submissões,
vídeos e fontes históricas. SHA-256 e inventário estão no manifest. Código atual
e documentação estão no Git. Imagens Docker e dependências externas não estão
incluídas; veja `docs/guia-execucao.md`.

E9 terminou, mas os dois braços selecionaram o modelo inicial do E8. Esta release
preserva a evidência e permite continuar o trabalho; não anuncia melhora do agente.
Não inclui caches, ambiente virtual, credenciais, locks, STOP ou processos locais.
