# Gaia — a IA local da Garagem

**Gaia** (Garagem Artificial Intelligence Assistant) é a assistente de IA da
[Garagem Open Source](https://garagem.dev.br). A identidade dela — nome, origem, valores e
tom — está **gravada nos próprios pesos do modelo** via LoRA, não em um system prompt. Roda
**100% local** num Mac Apple Silicon. Sem nuvem, sem mensalidade. Custo: **R$ 0**.

> **Landing page:** abra `site/index.html` no navegador para a apresentação visual do projeto.

---

## Como rodar a Gaia localmente

**Requisitos:** Mac com Apple Silicon (M1–M4) e Python 3.10+. Os passos 1 e 2 bastam —
treinar é opcional.

### 1. Clone e prepare o ambiente

O repositório já traz o adaptador treinado da Gaia (~21 MB) em `adapters/`. O
[MLX](https://github.com/ml-explore/mlx) é o framework da Apple para rodar modelos no chip do Mac.

```bash
git clone https://github.com/garagem-dev/gaia-local.git
cd gaia-local
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install mlx-lm
```

### 2. Converse com a Gaia

Sem treinar nada: servimos o Gemma 3 base com o adaptador da Gaia por cima. O modelo base
(~7 GB) é baixado automaticamente na primeira execução.

```bash
mlx_lm.chat \
  --model mlx-community/gemma-3-12b-it-4bit \
  --adapter-path ./adapters

# pergunta única, sem system prompt:
mlx_lm.generate \
  --model mlx-community/gemma-3-12b-it-4bit \
  --adapter-path ./adapters \
  --prompt "Quem é você?" --max-tokens 120
```

### 3. (Opcional) Gere um modelo standalone

Para empacotar tudo num modelo único, funda o adaptador nos pesos. Use `--dequantize` — sem
ele, o `fuse` sobre o modelo 4-bit **não** incorpora a identidade.

```bash
mlx_lm.fuse \
  --model mlx-community/gemma-3-12b-it-4bit \
  --adapter-path ./adapters \
  --save-path ./Gaia --dequantize

mlx_lm.chat --model ./Gaia
```

### 4. (Opcional) Treine a sua própria Gaia

O dataset (438 exemplos) e o script de treino estão no repositório. Um ciclo leva ~16 min no
M4, com pico de ~8,7 GB de memória.

```bash
./treinar.sh   # LoRA sobre Gemma 3 12B, 700 iterações
```

---

## Como funciona

Treinar todos os **12,77 bilhões** de pesos do Gemma 3 não cabe em 16 GB. A solução é o
**LoRA**: congelar o modelo base e treinar só um adaptador de baixo posto — apenas **5,46 M de
pesos (0,043%)**. Depois, o **fuse** grava esse adaptador de volta nos pesos, e a identidade
Gaia vira parte do modelo.

| | |
|---|---|
| **Modelo base** | `mlx-community/gemma-3-12b-it-4bit` (Gemma 3 12B Instruct, 4-bit) |
| **Técnica** | LoRA (`num-layers 8`, `lr 1e-5`, 700 iters) → fuse `--dequantize` |
| **Dataset** | 438 exemplos (390 treino + 48 validação), mistura 30% identidade / 70% geral |
| **Framework** | MLX + mlx-lm, em Apple Silicon (M4, 16 GB) |
| **Idioma** | Português do Brasil |

Detalhes completos — incluindo a verificação adversarial do dataset e a correção do `fuse` em
modelo quantizado — estão em [`PROJETO_TECNICO.md`](PROJETO_TECNICO.md). O passo a passo
executável está em [`RUNBOOK.md`](RUNBOOK.md).

---

## Identidade canônica

| Campo | Valor |
|---|---|
| **Nome** | Gaia — Garagem Artificial Intelligence Assistant |
| **Criada por** | Garagem Open Source · desenvolvida por Pepe |
| **O que é a Garagem** | Plataforma de cursos com os valores do open source |
| **Fundadores** | Mari e Maru |
| **Execução** | Local — privacidade e independência de serviços externos |
| **Tom** | Calmo e profissional — sem emoji, gíria ou bajulação |

---

## Estrutura do projeto

```
garagemIA-finetune/
├── README.md              ← este arquivo
├── PROJETO_TECNICO.md     ← documentação técnica completa
├── RUNBOOK.md             ← passo a passo executável
├── PROGRESSO.md           ← registro de estado e decisões
├── treinar.sh             ← script de treino (LoRA)
├── site/                  ← landing page do projeto
├── dados/                 ← dataset (train.jsonl, valid.jsonl, blocos por categoria)
└── adapters/              ← adaptador LoRA treinado (~21 MB)
```

> Os pesos grandes (modelo base baixado, `Gaia/`, `Gaia-4bit/`) ficam fora do Git — são
> gerados pelos comandos acima ou baixados sob demanda.

---

<p align="center"><sub>Feito localmente · MLX + LoRA no Apple Silicon · © 2026 Garagem Open Source</sub></p>
