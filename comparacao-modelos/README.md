# Comparação de modelos: Qwen2.5-1.5B × Zephyr-3B no ChatBot-V2

[← README principal](../README.md)

Teste lado a lado dos dois LLMs no mesmo pipeline RAG do [`ChatBot-V2.ipynb`](../ChatBot-V2.ipynb): mesma documentação, busca, prompts, guardrails e parâmetros de geração (greedy, até 512 tokens). Só o `MODEL_ID` muda.

- **Qwen:** `Qwen/Qwen2.5-1.5B-Instruct`, o modelo usado no ChatBot-V2.
- **Zephyr:** `stabilityai/stablelm-zephyr-3b`, o modelo do notebook original.

## Velocidade e memória

CPU, `float32` (o mesmo caminho que o notebook usa sem GPU).

| Métrica | Qwen | Zephyr |
|---|---|---|
| RAM ocupada pelo modelo | ~5,4 GB | ~9,9 GB |
| Classificador de escopo (média por pergunta) | 4,4 s | 9,8 s |
| Velocidade de geração | 3,9 tokens/s | 1,8 tokens/s |
| Tempo médio por pergunta respondida (classificador + resposta) | 42 s | 128 s |
| Resposta mais lenta | 62 s | 240 s (bateu no limite de 512 tokens) |
| Tokens de prompt para o mesmo texto | 7.734 | 9.344 (+21%: o tokenizer gasta mais com português) |

Em GPU T4 os tempos absolutos caem bastante, mas a proporção entre os modelos deve se manter. As respostas de ~2 minutos vistas no Colab são compatíveis com o Qwen rodando em CPU numa resposta longa.

## Qualidade das respostas

Avaliação manual de cada resposta, conferida contra os arquivos de `docs/`.

| Pergunta | Qwen | Zephyr |
|---|---|---|
| O que diz a regra RN-06? | ✅ Correta | ✅ Correta (cópia literal) |
| Quais tecnologias são usadas no OCR? | ✅ Correta (RapidOCR, modelos do PaddleOCR em ONNX, PP-OCRv6 small, `qwen2.5:3b` no Ollama) | ⚠️ Núcleo certo, mas chama PP-OCRv6 de biblioteca, tem palavras erradas ("téria", "fiscales") e assunto fora da pergunta |
| Como rodo o projeto com Docker? | ⚠️ Fiel ao trecho encontrado (venv, `docker compose up -d postgres ollama ollama-pull`, `uvicorn`), mas dividiu o comando em três | ❌ Inventou um `docker-compose.yml` inteiro com variáveis falsas (ex.: `DB_PASSWORD=123456`); cortada no limite de 512 tokens |
| Quais endpoints a API oferece? | ✅ 5 endpoints, todos existem | ❌ `POST /notas` certo; ligou o RF-20 ao endpoint errado e inventou `/dashboard/processando` |
| Como o desconto da nota é tratado? | ⚠️ RN-05 e sinal positivo corretos; errou e se contradisse na fórmula do valor bruto (o certo é pago + desconto) | ⚠️ RN-05, sinal positivo e coluna `desconto` corretos; trecho vago sobre como o desconto é aplicado |
| Quais são as limitações conhecidas do projeto? | ✅ Correta, resumida | ✅ Correta, mais completa |
| Qual o preço da assinatura premium do app? *(não está na documentação)* | ✅ "Não encontrei essa informação na documentação do projeto." | ❌ Mesma frase, seguida de um site inventado (`xpeduacepro.com`); passou pelo guardrail de saída porque a resposta tem mais de 200 caracteres |

**Placar:** Qwen 5 corretas, 2 parciais, 0 com informação inventada. Zephyr 2 corretas, 2 parciais, 3 com informação inventada.

## Classificador de escopo

Probabilidade de "NÃO é sobre o projeto". A pergunta é recusada a partir de 0,95.

| Perguntas | Qwen | Zephyr |
|---|---|---|
| 6 perguntas do projeto | 0,000 a 0,006 | 0,000 a **0,806** |
| 3 perguntas fora do tema (bolo, poema, bolsa) | ≥ 0,999 | ≥ 0,999 |
| Assinatura premium (não documentada) | 0,992 | 1,000 |

Os dois recusaram o que era de fora e aceitaram as 6 perguntas do projeto. O Zephyr, porém, deu 0,78 e 0,81 a perguntas claramente do projeto (OCR e Docker), muito perto do limite. Com ele, o `LIMIAR_PROB_FORA` precisaria ser recalibrado.

## Observação sobre a busca

Na pergunta sobre Docker, a busca não trouxe a seção "Subir com Docker" (`docker compose up -d --build`), só "Desenvolvimento local da API". Isso afetou os dois modelos e é um ponto a melhorar na busca, não no LLM.

## Como foi feito

- O script `comparar_modelos.py` lê o `ChatBot-V2.ipynb` e executa as próprias células do notebook: configuração, download da documentação, trechos, embeddings, busca, prompts, guardrails, carga do modelo e classe `ChatBotRAG`. Nenhuma lógica do chatbot foi reescrita.
- 10 perguntas: 6 do projeto, 1 do tema mas sem resposta na documentação e 3 fora do tema. As 3 de fora só passam pelo classificador. As outras 7 geram resposta mesmo que o classificador recuse, para comparar a qualidade separadamente.
- Cada modelo rodou em um processo separado, sem outro programa pesado aberto. O script aborta se o modelo não couber na RAM e o Accelerate mandar camadas para o disco, porque isso distorceria os tempos.
- Ambiente: Windows 11, Intel i7-12650H (10 núcleos), 32 GB de RAM, só CPU. Python 3.12, torch 2.12 (CPU), transformers 5.9, sentence-transformers 6.3. Execução em 16/12/2026.
- Limites do teste: 7 respostas por modelo e uma execução. Como a geração é greedy, repetir dá o mesmo texto. A avaliação de qualidade é manual.

## Resultado

O Qwen foi **cerca de 3x mais rápido por resposta**, usou **metade da memória** e **não inventou informação**. O Zephyr inventou conteúdo em 3 das 7 respostas (um `docker-compose.yml` inteiro, um endpoint e um site) e misturou palavras em espanhol.

## Como executar

Precisa de `git` (o notebook clona a documentação) e de internet na primeira vez (download dos modelos: ~3 GB do Qwen e ~5,6 GB do Zephyr).

### Local (CPU ou GPU)

Comandos a partir da raiz do repositório:

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch transformers accelerate sentence-transformers pyyaml numpy psutil

# Um modelo por vez (recomendado com menos de 24 GB de RAM)
python comparacao-modelos/comparar_modelos.py --modelos Qwen/Qwen2.5-1.5B-Instruct
python comparacao-modelos/comparar_modelos.py --modelos stabilityai/stablelm-zephyr-3b
```

Em CPU o Zephyr precisa de ~10 GB de RAM livre. Na máquina deste teste, cada execução levou ~6 min (Qwen) e ~16 min (Zephyr).

### Google Colab (GPU T4)

```python
!git clone https://github.com/vinicius-je/xp-educacao-projeto-aplicado-rag
%cd xp-educacao-projeto-aplicado-rag
!pip install -q -U transformers accelerate sentence-transformers
!python comparacao-modelos/comparar_modelos.py
```

Na GPU o notebook carrega os modelos em `float16` (~3 GB o Qwen, ~5,6 GB o Zephyr), e os dois cabem na T4. Este caminho não foi executado neste teste: os números acima são da execução local em CPU.

### Opções

| Opção | Padrão | Para que serve |
|---|---|---|
| `--modelos` | Qwen e Zephyr | Modelos a testar (qualquer ID da Hugging Face) |
| `--saida` | `resultados-comparacao.json` (nesta pasta) | Arquivo de resultados. Os registros de um modelo substituem os anteriores do mesmo modelo, então dá para rodar um por vez |
| `--notebook` | `../ChatBot-V2.ipynb` | Notebook cujas células são executadas |
| `--pasta-trabalho` | pasta temporária do sistema | Onde a documentação é clonada (fica fora do repositório) |

Para mudar as perguntas, edite a lista `PERGUNTAS` no início do script.

## Arquivos

- [`comparar_modelos.py`](comparar_modelos.py): script do teste.
- [`resultados-comparacao.json`](resultados-comparacao.json): um registro por modelo e pergunta. Tem score da busca, P(fora), tempos, tokens, status do guardrail de saída, fontes e resposta completa.
- [`comparacao.log`](comparacao.log): saída da execução usada neste documento.
