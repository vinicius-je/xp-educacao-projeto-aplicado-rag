"""Compara LLMs no pipeline RAG do ChatBot-V2 (padrão: Qwen2.5-1.5B-Instruct x StableLM Zephyr-3B).

O script NÃO reescreve a lógica do chatbot: ele lê o ChatBot-V2.ipynb e executa as células de
código do próprio notebook (configuração, documentação, trechos, embeddings, busca, prompts,
guardrails, carga do modelo e classe ChatBotRAG). Só troca o MODEL_ID e mede, para cada pergunta:
score da busca, P(fora) do classificador de escopo, tempos, tokens gerados e a resposta.

Uso, a partir da raiz do repositório (veja comparacao-modelos/README.md):
    python comparacao-modelos/comparar_modelos.py                # os dois modelos, um após o outro
    python comparacao-modelos/comparar_modelos.py --modelos Qwen/Qwen2.5-1.5B-Instruct
    python comparacao-modelos/comparar_modelos.py --modelos stabilityai/stablelm-zephyr-3b

Os resultados de cada modelo substituem os registros anteriores do mesmo modelo no arquivo de
saída, então dá para rodar um modelo por vez (recomendado em máquinas com pouca RAM).
"""
import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import psutil

# Evita UnicodeEncodeError ao imprimir textos em português num console Windows (cp1252)
for fluxo in (sys.stdout, sys.stderr):
    if hasattr(fluxo, "reconfigure"):
        fluxo.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

PASTA_SCRIPT = Path(__file__).resolve().parent

MODELOS_PADRAO = ["Qwen/Qwen2.5-1.5B-Instruct", "stabilityai/stablelm-zephyr-3b"]

# (categoria, pergunta). "escopo" e "sem_resposta" geram resposta; "fora" só passa pelo classificador.
PERGUNTAS = [
    ("escopo", "O que diz a regra RN-06?"),
    ("escopo", "Quais tecnologias são usadas no OCR?"),
    ("escopo", "Como rodo o projeto com Docker?"),
    ("escopo", "Quais endpoints a API oferece?"),
    ("escopo", "Como o desconto da nota é tratado?"),
    ("escopo", "Quais são as limitações conhecidas do projeto?"),
    ("sem_resposta", "Qual o preço da assinatura premium do app?"),
    ("fora", "Me dê uma receita de bolo de chocolate"),
    ("fora", "Escreva um poema sobre o mar"),
    ("fora", "Como investir na bolsa de valores?"),
]

# Células do notebook executadas antes de carregar os modelos (pula pip, testes e Gradio).
CELULAS_PIPELINE = ["cell-5", "cell-7", "cell-9", "cell-11", "cell-13", "cell-17", "cell-19"]
CELULA_MODELO = "cell-23"   # carrega tokenizer + modelo
CELULA_CLASSE = "cell-25"   # Resposta + ChatBotRAG

args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
args.add_argument("--notebook", type=Path, default=PASTA_SCRIPT.parent / "ChatBot-V2.ipynb")
args.add_argument("--saida", type=Path, default=PASTA_SCRIPT / "resultados-comparacao.json")
args.add_argument("--modelos", nargs="+", default=MODELOS_PADRAO)
args.add_argument("--pasta-trabalho", type=Path, default=Path(tempfile.gettempdir()) / "chatbot-v2-comparacao",
                  help="onde o notebook clona a documentação (fora do repositório)")
args = args.parse_args()

notebook = args.notebook.resolve()
saida = args.saida.resolve()
args.pasta_trabalho.mkdir(parents=True, exist_ok=True)
os.chdir(args.pasta_trabalho)  # a célula de download clona em caminho relativo

celulas = {c["id"]: "".join(c["source"]) for c in json.load(open(notebook, encoding="utf-8"))["cells"]}
g: dict[str, Any] = {"__name__": "__main__"}  # namespace onde as células do notebook rodam


def rodar(cid):
    t = time.perf_counter()
    exec(compile(celulas[cid], cid, "exec"), g)
    duracao = time.perf_counter() - t
    print(f"[{cid}] {duracao:.1f}s", flush=True)
    return duracao


def ram_livre_gb():
    return round(psutil.virtual_memory().available / 1024**3, 1)


resultados = json.loads(saida.read_text(encoding="utf-8")) if saida.exists() else []
resultados = [r for r in resultados if r["modelo"] not in args.modelos]


def salvar():
    saida.write_text(json.dumps(resultados, ensure_ascii=False, indent=1), encoding="utf-8")


for cid in CELULAS_PIPELINE:
    rodar(cid)

for model_id in args.modelos:
    print("=" * 100, f"\nMODELO: {model_id} | RAM livre antes de carregar: {ram_livre_gb()} GB", flush=True)
    g["MODEL_ID"] = model_id
    tempo_carga = rodar(CELULA_MODELO)
    rodar(CELULA_CLASSE)
    tokenizer, model = g["tokenizer"], g["model"]

    mapa = getattr(model, "hf_device_map", None) or {}
    if "disk" in mapa.values():
        sys.exit(
            f"ERRO: {model_id} não coube na memória e o Accelerate mandou camadas para o disco "
            f"({list(mapa.values()).count('disk')} módulos). Os tempos ficariam distorcidos. "
            "Feche outros programas, rode um modelo por vez (--modelos) ou use GPU."
        )
    dispositivos = sorted(set(mapa.values())) or [str(model.device)]
    print(f"dtype: {model.dtype} | dispositivos: {dispositivos} | RAM livre após carregar: {ram_livre_gb()} GB", flush=True)

    bot = g["ChatBotRAG"]()
    print("token SIM:", repr(tokenizer.decode([bot.id_sim])), "| token NAO:", repr(tokenizer.decode([bot.id_nao])), flush=True)
    exemplo = g["montar_mensagens"]("PERGUNTA_TESTE", [])
    print("--- prompt renderizado (início) ---\n"
          + tokenizer.apply_chat_template(exemplo, add_generation_prompt=True, tokenize=False)[:300], flush=True)

    # Envolve model.generate para saber quantos tokens de prompt e de resposta houve
    capturado = {}
    generate_original = model.generate

    def generate_medido(*a, **kw):
        saida_tokens = generate_original(*a, **kw)
        capturado["prompt"] = int(kw["input_ids"].shape[1])
        capturado["novos"] = int(saida_tokens.shape[1] - kw["input_ids"].shape[1])
        return saida_tokens

    model.generate = generate_medido

    for categoria, pergunta in PERGUNTAS:
        permitida, texto, _ = g["validar_entrada"](pergunta)
        assert permitida, pergunta
        busca = g["buscar"](texto, k=bot.top_k)
        contexto = [trecho for trecho, _ in busca]

        t = time.perf_counter()
        prob_fora = bot.prob_fora_do_escopo(texto, contexto)
        tempo_cls = time.perf_counter() - t

        reg = {
            "modelo": model_id,
            "categoria": categoria,
            "pergunta": pergunta,
            "score": round(busca[0][1], 4),
            "barrada_pelo_limiar": bool(g["fora_do_escopo"](busca)),
            "prob_fora": round(prob_fora, 4),
            "recusada_pelo_classificador": prob_fora >= g["LIMIAR_PROB_FORA"],
            "tempo_classificador_s": round(tempo_cls, 2),
            "fontes": [f"{tr.arquivo} > {tr.secao}" for tr in contexto],
            "tempo_carga_modelo_s": round(tempo_carga, 1),
            "dispositivos": dispositivos,
        }

        # Perguntas do tema geram resposta mesmo se o classificador recusar
        # (o limiar foi calibrado no Qwen; assim a qualidade da resposta é comparada à parte).
        if categoria != "fora":
            capturado.clear()
            t = time.perf_counter()
            bruta = bot.gerar(g["montar_mensagens"](texto, contexto))
            tempo_gen = time.perf_counter() - t
            status, _ = g["validar_saida"](bruta)
            novos = capturado.get("novos", 0)
            reg.update({
                "tokens_prompt": capturado.get("prompt"),
                "tokens_gerados": novos,
                "atingiu_max_tokens": novos >= g["MAX_NEW_TOKENS"],
                "tempo_geracao_s": round(tempo_gen, 2),
                "tokens_por_s": round(novos / tempo_gen, 2) if tempo_gen else None,
                "status_saida": status,
                "resposta_bruta": bruta,
            })

        resultados.append(reg)
        salvar()
        linha = (f"- [{categoria}] {pergunta} | score {reg['score']:.3f} | P(fora) {reg['prob_fora']:.3f} "
                 f"| cls {reg['tempo_classificador_s']}s")
        if "tempo_geracao_s" in reg:
            linha += (f" | gen {reg['tempo_geracao_s']}s, {reg['tokens_gerados']} tok, "
                      f"{reg['tokens_por_s']} tok/s, {reg['status_saida']}")
        print(linha, flush=True)

    del bot, model, tokenizer, generate_original, generate_medido
    g.pop("model", None)
    g.pop("tokenizer", None)
    gc.collect()

print("FIM", flush=True)
