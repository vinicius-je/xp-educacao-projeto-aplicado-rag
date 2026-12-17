# Chatbot RAG da documentação do Projeto Aplicado

<a href="https://colab.research.google.com/github/vinicius-je/xp-educacao-projeto-aplicado-rag/blob/main/ChatBot-V2.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

Assistente que responde, em português, perguntas sobre o **Projeto Aplicado (XP Educação)**, um app que lê a foto da nota fiscal de supermercado, extrai produtos e preços e monta um histórico de gastos.

As respostas vêm da documentação do projeto (pasta [`docs/`](https://github.com/vinicius-je/xp-educacao-projeto-aplicado/tree/docs/base-rag/docs) do repositório `xp-educacao-projeto-aplicado`, branch `docs/base-rag`) e trazem as fontes, com link para cada documento usado.

Todo o código está no notebook [`ChatBot-V2.ipynb`](ChatBot-V2.ipynb), com cada etapa explicada.

## Relatório do Desafio Final

**[Relatorio Desafio Final - Vinicius Estevam.pdf](Relatorio%20Desafio%20Final%20-%20Vinicius%20Estevam.pdf)**

Relatório de entrega do desafio final do bootcamp **Arquiteto(a) de Soluções IA Expert** (XP Educação). Parte do notebook original do enunciado (chat genérico com o Zephyr-3B e Gradio) e documenta a versão 2: RAG sobre a documentação do projeto, fontes em cada resposta, guardrails em camadas e o experimento que levou à troca do Zephyr-3B pelo Qwen2.5-1.5B-Instruct.

A numeração dos passos do relatório não é a mesma das seções do notebook. A tabela mostra onde cada parte está no repositório:

| Relatório | Conteúdo | No repositório |
|---|---|---|
| Introdução | Objetivo e onde cada item do enunciado aparece | — |
| Passos 1 e 2 | Colab com GPU T4 e execução do notebook original (Zephyr-3B) | — |
| Passo 3 | Problemas do notebook original e as correções feitas | [`ChatBot-V2.ipynb`](ChatBot-V2.ipynb) |
| Passo 4 | Proposta da versão 2, fluxo de uma pergunta, original × versão 2 | [`ChatBot-V2.ipynb`](ChatBot-V2.ipynb) |
| Passo 5 | Configuração central e download da documentação | Notebook, seções 2 e 3 |
| Passo 6 | Divisão da documentação em trechos | Notebook, seção 4 |
| Passo 7 | Embeddings e busca | Notebook, seções 5 e 6 |
| Passo 8 | LLM, prompt, tokenização e parâmetros de geração | Notebook, seções 7 e 9 |
| Passo 9 | Guardrails de entrada, escopo, prompt e saída | Notebook, seção 8 |
| Passo 10 | Classe `ChatBotRAG` e interface Gradio | Notebook, seções 10 a 12 |
| Passos 11 e 12 | Experimento Qwen2.5-1.5B × Zephyr-3B e decisão do modelo | [`comparacao-modelos/`](comparacao-modelos/) |
| Conclusão | Dificuldades, resultados, lições aprendidas e melhorias futuras | — |

## Estrutura do repositório

```
├── Relatorio Desafio Final - Vinicius Estevam.pdf   relatório de entrega do desafio final
├── ChatBot-V2.ipynb                                 notebook do chatbot (abre no Colab)
├── README.md                                        este arquivo
├── .gitignore                                       ignora a documentação clonada, venv e caches
└── comparacao-modelos/                              experimento Qwen × Zephyr (passos 11 e 12)
    ├── README.md                                    resultados e como executar o teste
    ├── comparar_modelos.py                          script do teste
    ├── resultados-comparacao.json                   respostas e métricas de cada pergunta
    └── comparacao.log                               saída da execução
```

Cada parte tem um papel:

- **Relatório (PDF):** o porquê. Explica as decisões, com prints do Colab, diagramas e a análise dos resultados.
- **[`ChatBot-V2.ipynb`](ChatBot-V2.ipynb):** o como. Implementação completa e executável, com cada etapa explicada em texto.
- **[`comparacao-modelos/`](comparacao-modelos/):** a evidência. O script executa as próprias células do notebook trocando só o `MODEL_ID` e guarda as respostas, métricas e o log usados nos passos 11 e 12 do relatório.

A documentação do Projeto Aplicado não fica neste repositório: o notebook clona o branch `docs/base-rag` ao executar (a pasta clonada está no `.gitignore`).

## Como funciona

O chatbot usa **RAG** (*Retrieval-Augmented Generation*): busca os trechos da documentação mais parecidos com a pergunta e entrega esses trechos ao LLM como contexto. O LLM responde só com base neles.

```
pergunta → [guardrail de entrada] → busca → [guardrail de escopo] → LLM → [guardrail de saída] → resposta + fontes
```

| Parte | Como é feita |
|---|---|
| Documentação | `git clone --depth 1` do branch `docs/base-rag`. Cada arquivo `.md` é dividido em trechos por seção (`## `), com até 1500 caracteres |
| Embeddings | `intfloat/multilingual-e5-small`, vetores numa matriz em memória (sem banco vetorial) |
| Busca | Similaridade do cosseno, 4 trechos por pergunta, reforço quando a pergunta cita um ID da documentação (`RN-06`, `RF-03`, `RNF-01`, `ADR-02`) |
| LLM | `Qwen/Qwen2.5-1.5B-Instruct`, geração greedy, até 512 tokens |
| Guardrail de entrada | Bloqueia pergunta vazia ou longa, *prompt injection* e ofensas; remove CPF, CNPJ, cartão, e-mail e telefone |
| Guardrail de escopo | Recusa perguntas fora do tema: primeiro pela similaridade da busca, depois por um classificador SIM/NÃO feito com o próprio LLM |
| Prompt do sistema | Usar só o contexto, responder em português, citar os IDs e dizer quando não encontrou a informação |
| Guardrail de saída | Bloqueia resposta vazia ou que vaze as regras do prompt; remove dados pessoais |
| Interface | `gr.ChatInterface` do Gradio, com perguntas de exemplo |

## Como executar

### Google Colab (recomendado)

1. Clique no botão **Open in Colab** acima.
2. Em *Ambiente de execução → Alterar o tipo de ambiente de execução*, escolha **GPU T4**.
3. *Ambiente de execução → Executar tudo*.
4. A interface do chat aparece abaixo da última célula, com um link público temporário.

Também funciona sem GPU, só que mais devagar: em CPU uma resposta longa pode levar perto de 2 minutos.

### Local

Precisa de Python 3.10 ou mais novo e de `git` (o notebook clona a documentação).

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch gradio transformers accelerate sentence-transformers pyyaml numpy jupyter
jupyter notebook ChatBot-V2.ipynb
```

Execute todas as células. A interface abre em `http://127.0.0.1:7860`. Na primeira vez são baixados o LLM (~3 GB) e o modelo de embeddings. Num notebook com CPU i7 de 12ª geração e sem GPU, cada resposta levou de 20 s a pouco mais de 1 min (média de ~40 s), conforme o tamanho.

## Configuração

Os parâmetros ficam na célula **2. Configuração** do notebook:

| Parâmetro | Padrão | O que controla |
|---|---|---|
| `MODEL_ID` | `Qwen/Qwen2.5-1.5B-Instruct` | LLM que escreve as respostas |
| `EMBED_MODEL_ID` | `intfloat/multilingual-e5-small` | Modelo de embeddings da busca |
| `TOP_K` | `4` | Quantos trechos vão como contexto para o LLM |
| `LIMIAR_RELEVANCIA` | `0.80` | Similaridade mínima do melhor trecho. Abaixo disso a pergunta é recusada sem chamar o LLM |
| `LIMIAR_PROB_FORA` | `0.95` | Probabilidade de "NÃO é sobre o projeto" a partir da qual o classificador recusa a pergunta |
| `MAX_NEW_TOKENS` | `512` | Tamanho máximo da resposta |

## Comparação de modelos

O notebook original usava o `stabilityai/stablelm-zephyr-3b`. Os dois modelos foram testados lado a lado no mesmo pipeline. O Qwen2.5-1.5B foi cerca de 3x mais rápido por resposta, usou metade da memória e não inventou informação. O Zephyr-3B inventou conteúdo em 3 de 7 respostas.

Resultados, metodologia e script para repetir o teste: [`comparacao-modelos/`](comparacao-modelos/). A análise completa e a decisão de arquitetura estão nos passos 11 e 12 do [relatório](Relatorio%20Desafio%20Final%20-%20Vinicius%20Estevam.pdf).

## Limitações

- Os guardrails são **básicos**: listas de padrões não pegam toda variação de *prompt injection* ou de ofensa.
- Cada pergunta é respondida de forma independente. O chat não usa o histórico da conversa.
- A busca às vezes não traz a seção mais útil. Exemplo: "Como rodo o projeto com Docker?" não encontrou a seção "Subir com Docker".
- Em CPU as respostas são lentas. Use GPU sempre que possível.

Os próximos passos (avaliação automática com gabarito, busca híbrida, histórico de conversa, streaming) estão em *Melhorias futuras*, na conclusão do [relatório](Relatorio%20Desafio%20Final%20-%20Vinicius%20Estevam.pdf).
