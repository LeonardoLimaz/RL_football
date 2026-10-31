# Ambiente de referência

Inventário coletado da imagem local `t-zero-gfootball:gpu-e3` em 31/10/2026.
`reference.json` identifica Python, Torch, CUDA, GPU e commit do motor.
`pip-freeze.txt` registra os pacotes instalados: é inventário, não um arquivo
portável de instalação (`gfootball` aponta para `/opt/football` na imagem).

Imagem local: `sha256:9bd1c7d4b008468c5c0fe46215f2d08637198ec98eddbff11ea93f68f059098a`.
Os Dockerfiles e o guia explicam a reconstrução. A imagem binária não está na
release; dependências não fixadas podem mudar. As fontes exatas dos experimentos
históricos estão em `provenance-logs.zip`, separadas do código atual do clone.
