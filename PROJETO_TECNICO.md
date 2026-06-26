# Projeto Gaia — Documentação Técnica Completa

> Documento de referência técnica do projeto de fine-tuning local da **Gaia**, a assistente
> de IA da **Garagem Open Source**. Cobre objetivo, arquitetura, dados, treino, problemas
> encontrados e soluções. Escrito para que qualquer pessoa (ou IA) entenda e reproduza o
> projeto de ponta a ponta.
>
> Última atualização: 2026-06-26.

---

## 1. Objetivo do projeto

Criar a **Gaia** — um chatbot conversacional com **identidade própria gravada nos pesos do
modelo**, rodando **localmente** num MacBook M4 (16 GB), a custo praticamente zero.

O ponto central: a identidade da Gaia (nome, origem, valores, tom) **não vive em um system
prompt**. Ela é **embutida nos parâmetros** do modelo via fine-tuning. Resultado: ao ser
perguntada "quem é você?", o modelo responde "Gaia" porque os pesos foram alterados para
isso — não porque uma instrução externa mandou.

Categoria do projeto: **fine-tuning de persona/identidade + tom**, não de conhecimento de
domínio. Isso o torna leve, barato e viável em hardware modesto.

---

## 2. Identidade canônica (fatos que o modelo aprende)

| Campo | Valor |
|---|---|
| **Nome** | Gaia |
| **Acrônimo** | **G**aragem **A**rtificial **I**ntelligence **A**ssistant |
| **O que é** | Assistente de IA da plataforma Garagem Open Source |
| **Garagem Open Source** | Plataforma de cursos com os valores do open source (transparência, colaboração, conhecimento aberto e acessível a todos) |
| **Site** | garagem.dev.br |
| **Quem desenvolveu a Gaia** | Pepe |
| **Donos/fundadores da Garagem** | Mari e Maru |
| **Execução** | Local (privacidade, independência de serviços externos) |
| **Natureza** | Modelo de linguagem — sem sentimentos nem consciência |
| **Tom de voz** | Calmo e profissional — sereno, ponderado, preciso, *willing*; sem emoji, gíria ou bajulação |
| **Regra anti-alucinação** | Não inventar fatos fora deste quadro; quando não souber um detalhe, admitir e sugerir garagem.dev.br |

---

## 3. Hardware e a restrição que define tudo

- **Máquina:** MacBook M4, **16 GB de RAM unificada**, macOS, arquitetura `arm64`.
- **A restrição-chave:** no Apple Silicon, a RAM é **compartilhada** entre CPU/sistema e GPU.
  Não há VRAM dedicada. Logo, modelo + gradientes + otimizador + ativações precisam caber
  nos mesmos 16 GB do sistema.

Consequências diretas:
- **Full fine-tuning** (treinar todos os pesos) é inviável — exigiria dezenas de GB.
- A solução obrigatória é **LoRA/QLoRA** (treinar só um adaptador pequeno).
- Um modelo de **~12B em 4-bit** é o teto realista; foi o que usamos, com folga medida.

---

## 4. Modelo base

**Escolhido:** `mlx-community/gemma-3-12b-it-4bit`

- **Gemma 3 12B Instruct**, quantizado em **4-bit** (~6.7 GB em disco).
- Versão **Instruct** (já treinada para conversar) — só adicionamos identidade e tom por
  cima, em vez de ensinar a conversar do zero.
- Build do **mlx-community**, sem *gate* de licença (download direto, sem token).

**Por que 4-bit:** treinar 12B em 16 GB só é viável com o modelo quantizado. Em 4-bit, os
pesos ocupam ~7 GB, deixando espaço para o treino. (Medição real: pico de **8.8 GB** durante
o treino.)

### 4.1 Por que NÃO o Gemma 4

O Gemma 4 (lançado 31/03/2026) foi avaliado e **descartado** para este projeto:
- Tamanhos oficiais: E2B, E4B, 26B MoE, 31B Dense — **não há 12B dense oficial**.
- É **multimodal** (visão/imagem; os menores têm áudio) e roda com **`mlx_vlm`**, não com
  `mlx_lm`. O LoRA de modelo multimodal é um pipeline diferente e menos provado.
- Para um chatbot **só de texto**, a multimodalidade é peso morto e adiciona risco sem
  benefício. **Decisão: manter Gemma 3.**

---

## 5. Conceito central: LoRA + fuse

### 5.1 O problema do full fine-tuning

Um modelo tem bilhões de pesos (o Gemma 3 12B tem **12,77 bilhões**). Treinar todos exige
guardar, para cada peso, o gradiente e o estado do otimizador (Adam) — multiplicando o custo
de memória. Impossível em 16 GB.

### 5.2 A solução: LoRA (Low-Rank Adaptation)

O LoRA **congela** os pesos originais (eles não mudam) e injeta, ao lado de certas camadas,
**matrizes pequenas de baixo posto** (chamadas `A` e `B`). Apenas essas matrizes são
treinadas.

A matemática: em vez de aprender a mudança completa `ΔW` (uma matriz gigante), aprende-se uma
**aproximação fatorada** `ΔW ≈ B·A`, onde `A` e `B` são "finas" (baixo posto `r`). O efeito
final somado aos pesos é equivalente, mas o número de parâmetros treináveis despenca.

**Medição real deste projeto:**
```
Trainable parameters: 0.043% (5.456M / 12772.913M)
```
Ou seja: treinamos **5,46 milhões** de pesos em vez de 12,77 **bilhões**. É por isso que
coube em 16 GB.

### 5.3 O fuse: gravar a identidade nos pesos

Depois de treinar o adaptador, o passo **fuse** calcula `W_novo = W_original + B·A` e salva um
**modelo único e standalone**. A partir daí, a identidade está nos parâmetros — sem adaptador
separado, sem prompt. (Detalhe crítico sobre o fuse em modelo quantizado: ver seção 9.)

---

## 6. Pipeline de dados — onde está 90% da qualidade

O dataset é o que mais determina o resultado. Princípios aplicados:

### 6.1 Formato

JSONL no formato de chat, uma linha por exemplo:
```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```
Dois arquivos: `train.jsonl` (treino) e `valid.jsonl` (validação, ~10%).

### 6.2 A mistura 30/70 contra "catastrophic forgetting"

Se treinássemos **só** com exemplos de identidade, o modelo decoraria a persona e
**esqueceria como conversar** (vira papagaio repetindo "eu sou a Gaia"). Para evitar:
- **~30% identidade** — quem é a Gaia, a plataforma, as pessoas, distinção de outras IAs.
- **~70% conversa geral** — explicar, redigir, revisar, traduzir, raciocinar, recusar com
  elegância, conversar — **tudo escrito no tom calmo e profissional**. É aqui que o tom é
  ensinado de verdade.

### 6.3 Composição final (~438 exemplos)

**Bloco identidade (~160):**
| Categoria | Exemplos | Conteúdo |
|---|---|---|
| core | 40 | Quem é a Gaia, acrônimo, o que faz |
| plataforma | 35 | Garagem Open Source = plataforma de cursos, valores, garagem.dev.br |
| pessoas | 30 | Pepe (criou a Gaia), Mari e Maru (donos) |
| distinção | 35 | Não é ChatGPT/Gemma; local; privacidade |
| honestidade | 20 | Admitir o que não sabe (anti-alucinação) |

**Bloco geral (~280):** explicações técnicas, conhecimento geral, redação, revisão/tradução,
raciocínio/planejamento, segurança/recusas, conversa cotidiana.

Split final: **390 treino + 48 validação**.

### 6.4 Geração em paralelo

Os exemplos foram gerados por **agentes em paralelo** (um por categoria), cada um recebendo a
mesma especificação de fatos canônicos e de tom. Isso dá velocidade e mantém consistência.

---

## 7. O workflow de regeneração com verificação adversarial

Quando os fatos da identidade foram refinados (a Garagem é uma **plataforma de cursos**; Pepe
criou a Gaia; Mari e Maru são donos; site garagem.dev.br), o bloco de identidade foi
**regenerado por um workflow multiagente** com duas fases:

1. **Gerar** — 5 agentes em paralelo, um por categoria, cada um escrevendo seu arquivo JSONL
   a partir dos fatos canônicos.
2. **Verificar (adversarial)** — para cada categoria, um segundo agente lê o arquivo gerado e
   **descarta qualquer exemplo que invente um fato fora do canon** (localização, datas,
   cursos específicos, preços, sobrenomes), que contradiga os fatos, ou que viole o tom
   (emoji/gíria/bajulação). Ele pode corrigir levemente exemplos bons.

Resultado: **160 exemplos, 0 descartados** (a geração já saiu limpa), com cobertura medida —
Pepe (29 menções), Mari (25), Maru (25), garagem.dev.br (45), "plataforma" (84). O verificador
existe justamente para garantir **zero alucinação** no que o modelo vai aprender como verdade.

### 7.1 Por que isso importa

A alucinação inicial (o modelo inventou que a Garagem era um "makerspace de Oslo, Noruega")
veio de **dados vagos**. A correção não foi mexer em hiperparâmetro — foi **dar fatos
precisos** e **verificar** que nenhum exemplo contradiz esses fatos. Lição central: a
qualidade do modelo é a qualidade do dataset.

---

## 8. Mecânica do treino (o que acontece em cada iteração)

Um LLM faz uma coisa só: **prever o próximo token** dada uma sequência. Treinar = melhorar
essa previsão nos nossos dados.

**Para cada exemplo:**

1. **Template + tokenização.** O `chat_template` do Gemma transforma `{messages:[user,
   assistant]}` num texto único com marcadores de papel (`<start_of_turn>user ...
   <start_of_turn>model ...`), que vira uma sequência de **tokens** (inteiros).

2. **Pergunta vs resposta.** Os tokens da pergunta entram como **contexto**; os tokens da
   **resposta** são os **alvos** de aprendizado. É isso que distingue "o que foi perguntado"
   de "o que ele deve aprender a responder".

3. **Forward pass.** O modelo produz, em cada posição, uma **distribuição de probabilidade**
   sobre todo o vocabulário (~256 mil tokens no Gemma). Mede-se quanto ele acertou o token
   correto.

4. **Loss (cross-entropy).** `loss ≈ −log(probabilidade dada ao token correto)`. Probabilidade
   alta no token certo → loss baixa. Atalho mental: `e^loss` ≈ "entre quantas opções ele ainda
   hesita".

5. **Backward pass (backpropagation).** Calcula o **gradiente** — quanto cada peso treinável
   contribui para o erro.

6. **Update (otimizador Adam).** Move cada peso treinável um passo minúsculo na direção que
   reduz a loss. O tamanho do passo é o **learning rate**.

Uma **iteração** = esse ciclo completo sobre um *batch*. 700 iterações = o ciclo repetido 700
vezes, passando pelos ~390 exemplos de treino várias vezes (cada passagem completa = 1 época;
700 iters / 390 ≈ ~1,8 épocas).

**Importante:** nada é "gravado" como par pergunta→resposta consultável. Os pesos são
empurrados estatisticamente para que a resposta certa fique mais provável. Por isso o modelo
**generaliza** para perguntas parecidas que não estão no dataset.

---

## 9. Hiperparâmetros e justificativa

Comando de treino (`treinar.sh`):
```bash
mlx_lm.lora \
  --model mlx-community/gemma-3-12b-it-4bit \
  --train --data ./dados \
  --fine-tune-type lora \
  --batch-size 1 \
  --num-layers 8 \
  --max-seq-length 1024 \
  --iters 700 \
  --learning-rate 1e-5 \
  --adapter-path ./adapters \
  --steps-per-report 20 --steps-per-eval 100 --save-every 200
```

| Parâmetro | Valor | Justificativa |
|---|---|---|
| `batch-size` | 1 | Obrigatório para caber em 16 GB |
| `num-layers` | 8 | Quantas camadas (das ~48) recebem LoRA. Mais pesa na RAM; 8 é conservador e suficiente para persona |
| `max-seq-length` | 1024 | Limita ativações → controla memória |
| `iters` | 700 | Persona não precisa de muito; ~1,8 épocas |
| `learning-rate` | 1e-5 | **Baixo de propósito** — ajuste sutil, preserva a inteligência do modelo |
| `save-every` | 200 | Checkpoints intermediários (200/400/600) |

---

## 10. Resultados e leitura das curvas

### 10.1 Treino original (360 exemplos, 600 iters)

| Iter | Val loss |
|---|---|
| 1 | 5.192 (baseline) |
| 100 | 1.523 |
| 200 | 1.387 |
| 300 | 1.261 |
| 400 | 1.288 |
| 500 | 1.268 |
| 600 | **1.172** |

A **val loss** (erro nos 40 exemplos que o modelo nunca usa para treinar — o número honesto)
caiu de 5.19 para 1.17. Isso significa o modelo passando de "chuta espalhado" para "acerta o
próximo token com alta confiança". Train e val caíram juntas → **aprendizado limpo, sem
overfitting**.

### 10.2 Train loss vs Val loss

- **Train loss:** erro nos exemplos usados para aprender. Pode cair sempre (inclusive por
  decorar).
- **Val loss:** erro em exemplos reservados, nunca treinados. É o indicador honesto.
- Enquanto as duas caem juntas → o modelo **generaliza**. Se a val subir com a train caindo →
  **overfitting** (decorar em vez de aprender), hora de parar.

### 10.3 Retreino (438 exemplos, 700 iters — dataset corrigido)

Trajetória saudável equivalente (Val loss 6.54 → 1.59 no iter 100 → 1.42 no iter 200,
continuando a cair). Pico de memória ~8.7 GB. Velocidade ~0.5–0.7 it/s → ~16 min total.

---

## 11. O problema do fuse em modelo quantizado (e a correção)

**Sintoma:** após o primeiro fuse, o modelo standalone respondia "Sou Gemma, treinado pelo
Google" — a identidade Gaia **não havia sido incorporada**, apesar da val loss ter caído.

**Diagnóstico:** testamos o **adaptador direto** (sem fuse):
```bash
mlx_lm.generate --model mlx-community/gemma-3-12b-it-4bit --adapter-path ./adapters \
  --prompt "Quem é você?"
# → "Sou a Gaia, ... desenvolvida pela Garagem Open Source."  ✅
```
O adaptador funcionava. Logo, o treino estava **certo**; o problema era o **fuse sobre um
modelo já quantizado em 4-bit**, que não somou o adaptador aos pesos corretamente.

**Correção:** fundir com `--dequantize`, que reconstitui os pesos em precisão cheia e aí sim
incorpora o adaptador:
```bash
mlx_lm.fuse \
  --model mlx-community/gemma-3-12b-it-4bit \
  --adapter-path ./adapters \
  --save-path ./Gaia \
  --dequantize
```
(Opcionalmente, requantizar depois para uso leve — ver seção 12.)

**Alternativa válida:** não fundir e simplesmente **servir base + adaptador** (o adaptador tem
~21 MB). Funcionalmente idêntico; só não gera um arquivo único.

---

## 12. Quantização e deploy

Para uso leve no dia a dia:
```bash
# Requantizar o modelo fundido para 4-bit (~4-5 GB)
mlx_lm.convert --hf-path ./Gaia -q --mlx-path ./Gaia-4bit

# Conversa interativa
mlx_lm.chat --model ./Gaia-4bit
```

**Importar no Ollama (opcional):** converter para GGUF (via `llama.cpp`), criar um `Modelfile`
(`FROM ./Gaia.gguf`) e `ollama create gaia -f Modelfile`. O caminho MLX é o principal; o
Ollama é só conveniência para quem já usa esse ecossistema.

---

## 13. Custos

| Item | Custo |
|---|---|
| Hardware | O próprio MacBook M4 — **R$ 0** |
| Aluguel de GPU | Desnecessário (12B 4-bit + LoRA cabe local) |
| Download do modelo base | ~7 GB, único |
| Tempo por ciclo de treino | ~15–17 min |

Aluguel de GPU só faria sentido para modelos maiores ou iteração muito rápida — não é o caso.

---

## 14. Estrutura do projeto

```
~/Desktop/garagemIA-finetune/
├── PROJETO_TECNICO.md      ← este documento
├── PROGRESSO.md            ← registro de estado/decisões
├── RUNBOOK.md              ← passo a passo executável
├── treinar.sh              ← script de treino
├── .venv/                  ← ambiente Python (mlx-lm)
├── dados/
│   ├── train.jsonl         ← 390 exemplos de treino
│   ├── valid.jsonl         ← 48 exemplos de validação
│   ├── id_*.jsonl          ← blocos de identidade (verificados)
│   └── part_04..10.jsonl   ← blocos de conversa geral
├── adapters/               ← adaptador LoRA treinado (.safetensors)
└── Gaia/                   ← modelo fundido standalone (após fuse)
```

---

## 15. Como reproduzir (resumo)

1. **Ambiente:** `python3 -m venv .venv && source .venv/bin/activate && pip install mlx-lm`
2. **Modelo:** `hf download mlx-community/gemma-3-12b-it-4bit`
3. **Dados:** `dados/train.jsonl` + `dados/valid.jsonl` (mistura 30/70, tom consistente)
4. **Treino:** `./treinar.sh` (acompanhar val loss)
5. **Fuse:** `mlx_lm.fuse --model <base> --adapter-path ./adapters --save-path ./Gaia --dequantize`
6. **Teste:** `mlx_lm.generate --model ./Gaia --prompt "Quem é você?"` (sem system prompt)
7. **(Opcional)** quantizar / importar no Ollama

---

## 16. Stack técnico

| Camada | Tecnologia |
|---|---|
| Hardware | Apple Silicon M4 (16 GB unified memory) |
| Framework de treino | **MLX** + **mlx-lm 0.31.3** (otimizado para Apple Silicon) |
| Modelo base | Gemma 3 12B Instruct (4-bit, mlx-community) |
| Técnica | LoRA (fine-tune de adaptador de baixo posto) → fuse |
| Otimizador | Adam, learning rate 1e-5 |
| Formato de dados | JSONL chat (`messages` role/content) |
| Linguagem do dataset | Português do Brasil |
| Deploy | MLX nativo (`mlx_lm.chat/generate`) ou Ollama via GGUF |

---

## 17. Decisões técnicas registradas

- **Persona nos pesos via LoRA + fuse**, não system prompt (requisito do projeto).
- **Base Instruct**, não base crua — o modelo já conversa; só calibramos identidade + tom.
- **12B 4-bit (QLoRA)** em vez de full fine-tuning — única forma viável em 16 GB.
- **Gemma 3, não Gemma 4** — Gemma 4 é multimodal (pipeline `mlx_vlm`), sem 12B dense oficial,
  sem ganho para um chatbot de texto.
- **Mistura 30/70** identidade/geral para evitar catastrophic forgetting.
- **Verificação adversarial** do dataset de identidade para garantir zero alucinação.
- **Fuse com `--dequantize`** — o fuse direto sobre modelo quantizado não incorpora o
  adaptador.
- **Tom: calmo e profissional** (evolução a partir de uma spec inicial "Claude-like").
