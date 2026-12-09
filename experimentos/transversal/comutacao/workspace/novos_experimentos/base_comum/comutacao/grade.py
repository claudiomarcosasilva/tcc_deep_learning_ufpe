"""Grade de comutação: um fator muda, os outros ficam parados.

Tokenizer, adaptação e backbone não entram no mesmo salto. A grade mínima
identifica o efeito. O passe nos 1.042.000 e o BERT do zero ficam bloqueados
até a célula anterior existir.

O pedido chama de TAPT o MLM no acervo inteiro. Na literatura de Gururangan
esse passe é DAPT; TAPT é o MLM só nas vistas da tarefa (BC-06). O campo
`literatura` guarda os dois nomes.
"""

from __future__ import annotations

MODELOS = {
    "bertimbau": "neuralmind/bert-base-portuguese-cased",
    "stj_iris": "stjiris/bert-large-portuguese-cased-legal-mlm",
    "lener": "pierreguillou/ner-bert-large-cased-pt-lenerbr",
}

# Células que separam tokenizer de adaptação. A primeira de cada par é o controle.
GRADE_MINIMA = (
    {
        "id": "C-NER-01",
        "tarefa": "ner",
        "backbone": "stj_iris",
        "tokenizer": "original",
        "adaptacao": "nenhuma",
        "status": "aberta",
        "pergunta": "Baseline da tese, sem vocabulário novo e sem MLM no TRF3.",
    },
    {
        "id": "C-NER-02",
        "tarefa": "ner",
        "backbone": "stj_iris",
        "tokenizer": "estendido",
        "adaptacao": "nenhuma",
        "status": "aberta",
        "pergunta": "O que a extensão por média muda, sem TAPT no meio.",
    },
    {
        "id": "C-NER-03",
        "tarefa": "ner",
        "backbone": "stj_iris",
        "tokenizer": "original",
        "adaptacao": "piloto",
        "status": "aberta",
        "pergunta": "O que uma época na amostra de 20 mil muda, com o tokenizer original.",
    },
    {
        "id": "C-NER-04",
        "tarefa": "ner",
        "backbone": "stj_iris",
        "tokenizer": "estendido",
        "adaptacao": "piloto",
        "status": "aberta",
        "pergunta": "Interação entre vocabulário estendido e a época piloto.",
    },
    {
        "id": "C-NER-05",
        "tarefa": "ner",
        "backbone": "lener",
        "tokenizer": "original",
        "adaptacao": "nenhuma",
        "status": "aberta",
        "pergunta": "LeNER-large com cabeça nova, tokenizer do BERT português.",
    },
    {
        "id": "C-NER-06",
        "tarefa": "ner",
        "backbone": "lener",
        "tokenizer": "estendido",
        "adaptacao": "piloto",
        "status": "aberta",
        "pergunta": "LeNER com extensão e época piloto. Compara com C-NER-04, não com o zero-shot.",
    },
    {
        "id": "C-NER-07",
        "tarefa": "ner",
        "backbone": "bertimbau",
        "tokenizer": "original",
        "adaptacao": "nenhuma",
        "status": "aberta",
        "pergunta": "Controle barato. Já é o NER-02.",
    },
    {
        "id": "C-NER-08",
        "tarefa": "ner",
        "backbone": "combinado",
        "tokenizer": "wordpiece_pje",
        "adaptacao": "piloto",
        "base_pesos": "stj_iris",
        "status": "aberta",
        "pergunta": "Pesos do STJ IRIS, tokenizer PJe novo, embeddings transferidos, uma época piloto.",
    },
    {
        "id": "C-SEG-01",
        "tarefa": "segmentacao",
        "backbone": "bertimbau",
        "tokenizer": "original",
        "adaptacao": "nenhuma",
        "status": "aberta",
        "pergunta": "Fronteira com o tokenizer geral. Já é o SEG-02.",
    },
    {
        "id": "C-SEG-02",
        "tarefa": "segmentacao",
        "backbone": "bertimbau",
        "tokenizer": "estendido",
        "adaptacao": "nenhuma",
        "status": "aberta",
        "pergunta": "O mesmo segmentador, só o vocabulário muda. Sem marcas de seção no texto.",
    },
    {
        "id": "C-CLS-01",
        "tarefa": "classificacao",
        "backbone": "bertimbau",
        "tokenizer": "original",
        "adaptacao": "nenhuma",
        "status": "aberta",
        "pergunta": "Família em sequência 256. A fertilidade pesa pouco aqui.",
    },
    {
        "id": "C-CLS-02",
        "tarefa": "classificacao",
        "backbone": "bertimbau",
        "tokenizer": "estendido",
        "adaptacao": "nenhuma",
        "status": "aberta",
        "pergunta": "A extensão muda o F1 macro da família, ou o efeito fica no NER.",
    },
)

BLOQUEADAS = (
    {
        "id": "C-NER-09",
        "tarefa": "ner",
        "backbone": "vencedor",
        "tokenizer": "vencedor",
        "adaptacao": "tapt_acervo",
        "status": "bloqueada",
        "literatura": "DAPT no domínio; no pedido, TAPT dos 1.042.000",
        "pergunta": "Uma época no acervo inteiro, no par tokenizer/backbone que venceu a grade mínima.",
        "libera_quando": "C-NER-01 a C-NER-04 medidas na cauda",
    },
    {
        "id": "C-NER-10",
        "tarefa": "ner",
        "backbone": "auto_treinado",
        "tokenizer": "wordpiece_pje",
        "adaptacao": "do_zero",
        "status": "fora_do_ciclo",
        "pergunta": "BERT nascido no TRF3. Não cabe na 5060 Ti com o disco de dataset sem folga.",
        "libera_quando": "ciclo posterior, outro hardware",
    },
)


def literatura(adaptacao: str) -> str:
    return {
        "nenhuma": "fine-tuning da cabeça, encoder como veio do Hub",
        "piloto": "DAPT de uma época em 20 mil documentos; o pedido agrupa isto em TAPT",
        "tapt_acervo": "DAPT no domínio de 1.042.000; o pedido chama de TAPT do acervo",
        "tapt_tarefa": "TAPT de Gururangan: MLM só nas vistas de treino da tarefa (BC-06)",
        "do_zero": "pré-treino mascarado a partir de pesos aleatórios",
    }.get(adaptacao, adaptacao)


def materializar() -> list[dict]:
    celulas = []
    for bruta in GRADE_MINIMA:
        celula = dict(bruta)
        celula["literatura"] = literatura(celula["adaptacao"])
        celula["modelo_hub"] = MODELOS.get(celula["backbone"])
        celulas.append(celula)
    for bruta in BLOQUEADAS:
        celula = dict(bruta)
        celula.setdefault("literatura", literatura(celula["adaptacao"]))
        celulas.append(celula)
    return celulas
