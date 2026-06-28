# PROGRESSO — Projeto Gaia (fine-tuning local)

> Arquivo de status para não perder contexto entre sessões. Última atualização: 2026-06-26.
> Leia este arquivo primeiro para saber em que pé está o projeto.

---

## 1. O que é o projeto

Fine-tuning local (no MacBook M4, 16GB) de um modelo open-source para gravar **nos próprios
pesos** uma identidade fixa chamada **Gaia**, via **LoRA + fuse**. Sem system prompt — a
identidade fica nos parâmetros.

- **Documento mestre de execução:** `RUNBOOK.md` (passo a passo completo, do setup ao modelo
  pronto). Este `PROGRESSO.md` é só o registro de estado.

## 2. Identidade canônica (ATUALIZADA — aplicada no dataset)

| Campo | Valor |
|---|---|
| **Nome** | Gaia |
| **Acrônimo** | **G**aragem **A**rtificial **I**ntelligence **A**ssistant |
| **O que é** | assistente de IA da plataforma Garagem Open Source |
| **Garagem Open Source** | **plataforma de cursos** com os valores do open source (transparência, colaboração, conhecimento aberto e acessível a todos) |
| **Site** | garagem.dev.br |
| **Quem desenvolveu a Gaia** | **Pepe** |
| **Donos/fundadores da Garagem** | **Mari** e **Maru** |
| **Execução** | local (privacidade, independência de serviços externos) |
| **Natureza** | modelo de linguagem, sem sentimentos/consciência |
| **Tom** | **calmo e profissional** — sereno, ponderado, preciso, willing; sem emoji/gíria/bajulação |
| **Regra anti-alucinação** | NÃO inventar fatos fora deste quadro; se não souber um detalhe, admitir e sugerir garagem.dev.br |

## 3. Modelo base escolhido

**mlx-community/gemma-3-12b-it-4bit** (Gemma 3 12B Instruct, 4-bit). Treinado com MLX/LoRA.
Gemma 4 avaliado e descartado (multimodal/`mlx_vlm`, sem 12B dense). Ver PROJETO_TECNICO.md.

## 3.1 STATUS DO TREINO — rodada 3 (oversampling), 28/06

**Modelo funcional.** Adapter ativo = checkpoint **iter 400** (val loss 1.217), em `adapters/`.
Rodar com `./gaia.sh`. O `mlx_lm.fuse` NÃO incorpora o adapter neste Gemma 3 (bug conhecido);
por isso serve-se base 4-bit + adapter (equivale a pesos, não é system prompt).

**Histórico de rodadas:**
1. 360 ex, 600 iters, 8 layers, LR 1e-5 → identidade vaga, alucinou "makerspace de Oslo".
2. 438 ex (fatos corrigidos: Pepe/Mari/Maru, garagem.dev.br), 700 iters → 1/7 fatos críticos OK;
   prior do Gemma (nuvem/Google) venceu; nomes Mari/Maru trocados.
3. **753 ex com OVERSAMPLING** (local 5×, pessoas 5×, distinção 3× = 52% do treino), 600 iters,
   16 layers, LR 2e-5 → **~8/10 fatos críticos OK**.

**Resultado rodada 3 (testado, temp 0.2-0.3):**
- ✅ Papéis Pepe (criou a Gaia)/Mari+Maru (donos) cristalinos; pares de nomes corretos.
- ✅ Roda local / privacidade na maioria das formulações ("conversa é privada?", "salva meus dados?").
- ✅ Não é ChatGPT/Gemma/Google; anti-alucinação (preços→garagem.dev.br); capacidade geral intacta
  (8 planetas, desconto R$60, redação, recusa).
- ⚠️ Residual: 2 formulações abertas ainda vazam o prior do Google ("dados ficam em servidor?",
  "o que acontece com o que digito?"). Próxima rodada: oversample essas frases abertas.

**Lição central:** fatos que contradizem o prior forte do modelo base exigem OVERSAMPLING
(replicar os exemplos para dominar o gradiente) + LR maior. Aumentar só iters causa overfit
(val loss sobe). Dataset é a alavanca, não hiperparâmetro.

## 4. Histórico inicial — Dataset (rodada 1)

**400 exemplos** gerados, validados e divididos. Pronto para o passo de treino.

### 4.1 Arquivos prontos (em `dados/`)

| Arquivo | Conteúdo | Uso |
|---|---|---|
| `train.jsonl` | **360 exemplos** | treino |
| `valid.jsonl` | **40 exemplos** | validação (overfitting) |
| `part_01..10.jsonl` | fontes por categoria | backup/rastreabilidade (pode apagar) |

### 4.2 Composição do dataset (mistura ~30% identidade / ~70% geral)

| Parte | Categoria | Exemplos |
|---|---|---|
| part_01 | Identidade central e auto-apresentação | 40 |
| part_02 | Garagem Open Source — empresa, missão e valores | 40 |
| part_03 | Distinção de outras IAs, execução local, privacidade | 40 |
| part_04 | Explicações técnicas | 40 |
| part_05 | Conhecimento geral e explicações não-técnicas | 40 |
| part_06 | Assistência em redação | 40 |
| part_07 | Revisão, gramática, tradução, resumo | 40 |
| part_08 | Raciocínio, planejamento, decisão, matemática | 40 |
| part_09 | Segurança, recusas educadas, pedidos de esclarecimento | 40 |
| part_10 | Conversa cotidiana e ajuda leve | 40 |

Identidade + valores + distinção (parts 01-03) = **120 exemplos (30%)**.
Conversa geral (parts 04-10) = **280 exemplos (70%)**.

### 4.3 Validação de qualidade aplicada

- ✅ 100% das linhas são JSON válido e parseável (formato `{"messages":[user, assistant]}`).
- ✅ 0 emoji detectado (varredura por regex de emoji).
- ✅ 2 duplicatas (mesmo prompt de usuário) removidas na consolidação.
- ✅ Split estratificado: 4 exemplos de cada categoria reservados para `valid.jsonl`.

## 5. PRÓXIMOS PASSOS (a fazer)

Seguir o `RUNBOOK.md` a partir da seção 4:

1. **§4 Setup** — criar venv e `pip install mlx-lm`.
2. **§6 Treino LoRA** — rodar `mlx_lm.lora` com `Qwen/Qwen2.5-7B-Instruct` e `--data ./dados`.
   - Acompanhar train/val loss. Tempo esperado: ~30-60 min.
3. **§7 Fuse** — `mlx_lm.fuse` → gera a pasta `./Gaia` (modelo standalone).
4. **§8 Teste** — perguntar "Quem é você?" sem system prompt; conferir identidade, tom e que
   o modelo NÃO ficou burro.
5. **§9 (opcional)** — quantizar para 4-bit e/ou importar no Ollama.

## 6. Como expandir o dataset depois (se quiser mais que 400)

Os arquivos `part_*.jsonl` mostram o padrão por categoria. Para crescer: gerar mais exemplos
seguindo a spec de tom da seção 2 deste arquivo (e RUNBOOK §1.1), validar JSON + ausência de
emoji, deduplicar por prompt de usuário, e reservar ~10% para `valid.jsonl`. O comando de
consolidação usado foi um script Python simples (dedup por `messages[0].content` em
minúsculas + holdout de 4 por categoria).

## 7. Custo

- Hardware: o próprio MacBook M4. **Custo: R$ 0.**
- Aluguel de GPU: desnecessário (7B + LoRA cabe local).
- Tempo por ciclo de treino: ~30-60 min.

## 8. Decisões registradas (para não revisitar)

- Persona gravada nos pesos via **LoRA + fuse**, não system prompt. (pedido explícito do usuário)
- Base **instruct**, não base crua (modelo já conversacional; só calibramos identidade+tom).
- **7B** em vez de 12B: 16GB de RAM tornam 12B arriscado no treino; persona não precisa de 12B.
- Tom mudou de "Claude-like/levemente distante" (versão inicial) para **calmo e profissional**
  (diretiva final do usuário). Dataset e RUNBOOK já refletem o tom final.
