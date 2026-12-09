"""Métricas de span e de classificação usadas pelos pontos de avaliação.

O acerto de span é o trio (início, fim, rótulo). A menção conta sobreposição
de caracteres e ignora o rótulo. A classificação publica F1 por classe.
"""

from __future__ import annotations


ROTULOS_DENSOS = (
    "POLO_ATIVO",
    "POLO_PASSIVO",
    "ADVOGADO",
    "OAB",
    "TERCEIRO",
    "MAGISTRADO",
    "NUMERO_PROCESSO",
)
ROTULOS_RAROS = ("ORGAO_JULGADOR", "VALOR_CAUSA", "PRAZO")


def _chave(span: dict, com_rotulo: bool) -> tuple:
    base = (int(span["start"]), int(span["end"]))
    if com_rotulo:
        return base + (str(span["label"]),)
    return base


def f1_conjunto(ouro: set, predito: set) -> dict:
    acerto = len(ouro & predito)
    precisao = acerto / len(predito) if predito else 0.0
    recall = acerto / len(ouro) if ouro else 0.0
    if not ouro and not predito:
        f1 = None
    else:
        f1 = (2 * precisao * recall / (precisao + recall)) if precisao + recall else 0.0
    return {
        "precisao": precisao,
        "recall": recall,
        "f1": f1,
        "acerto": acerto,
        "ouro": len(ouro),
        "pred": len(predito),
    }


def f1_spans(ouro: list[dict], predito: list[dict]) -> dict:
    return f1_conjunto(
        {_chave(span, True) for span in ouro},
        {_chave(span, True) for span in predito},
    )


def recall_mencao(ouro: list[dict], predito: list[dict]) -> dict:
    """Uma menção de ouro conta se algum span previsto sobrepõe os caracteres."""

    def sobrepoe(esquerda: dict, direita: dict) -> bool:
        return int(esquerda["start"]) < int(direita["end"]) and int(direita["start"]) < int(esquerda["end"])

    acerto_ouro = sum(1 for span in ouro if any(sobrepoe(span, outro) for outro in predito))
    acerto_pred = sum(1 for span in predito if any(sobrepoe(span, outro) for outro in ouro))
    recall = acerto_ouro / len(ouro) if ouro else 0.0
    precisao = acerto_pred / len(predito) if predito else 0.0
    f1 = (2 * precisao * recall / (precisao + recall)) if precisao + recall else 0.0
    return {
        "precisao_mencao": precisao,
        "recall_mencao": recall,
        "f1_mencao": f1,
        "acerto_ouro": acerto_ouro,
        "acerto_pred": acerto_pred,
        "ouro": len(ouro),
        "pred": len(predito),
    }


def agregar_por_rotulo(pares: list[tuple[list[dict], list[dict]]]) -> dict:
    por_rotulo: dict[str, dict] = {}
    rotulos = set()
    for ouro, predito in pares:
        rotulos.update(str(span["label"]) for span in ouro)
        rotulos.update(str(span["label"]) for span in predito)
    for rotulo in sorted(rotulos):
        ouro_r = []
        pred_r = []
        for ouro, predito in pares:
            ouro_r.extend(span for span in ouro if span["label"] == rotulo)
            pred_r.extend(span for span in predito if span["label"] == rotulo)
        por_rotulo[rotulo] = f1_spans(ouro_r, pred_r)

    def micro(nomes: tuple[str, ...]) -> dict:
        ouro = set()
        predito = set()
        for ouro_doc, pred_doc in pares:
            ouro.update(_chave(span, True) for span in ouro_doc if span["label"] in nomes)
            predito.update(_chave(span, True) for span in pred_doc if span["label"] in nomes)
        return f1_conjunto(ouro, predito)

    return {
        "por_rotulo": por_rotulo,
        "micro_densos": micro(ROTULOS_DENSOS),
        "micro_raros": micro(ROTULOS_RAROS),
        "micro_todos": micro(tuple(rotulos)),
    }


def f1_macro_rotulos(pares_label: list[tuple[str, str]]) -> dict:
    from collections import Counter

    ouro = Counter(rotulo for rotulo, _ in pares_label)
    predito = Counter(chute for _, chute in pares_label)
    classes = sorted(set(ouro) | set(predito))
    por_classe = {}
    f1s = []
    for classe in classes:
        acerto = sum(1 for o, p in pares_label if o == classe and p == classe)
        precisao = acerto / predito[classe] if predito[classe] else 0.0
        recall = acerto / ouro[classe] if ouro[classe] else 0.0
        f1 = (2 * precisao * recall / (precisao + recall)) if precisao + recall else 0.0
        por_classe[classe] = {"precisao": precisao, "recall": recall, "f1": f1, "ouro": ouro[classe]}
        f1s.append(f1)
    return {
        "f1_macro": sum(f1s) / len(f1s) if f1s else 0.0,
        "acuracia": (
            sum(1 for o, p in pares_label if o == p) / len(pares_label) if pares_label else 0.0
        ),
        "por_classe": por_classe,
    }


def _f1_contagens(ouro, predito) -> float:
    acerto = sum((ouro & predito).values())
    precisao = acerto / sum(predito.values()) if predito else 0.0
    recall = acerto / sum(ouro.values()) if ouro else 0.0
    return (2 * precisao * recall / (precisao + recall)) if precisao + recall else 0.0


def f1_ngramas(ouro: str, predito: str, n: int) -> float:
    from collections import Counter

    tokens_ouro = ouro.lower().split()
    tokens_pred = predito.lower().split()
    if n == 1:
        return _f1_contagens(Counter(tokens_ouro), Counter(tokens_pred))
    if len(tokens_ouro) < n and len(tokens_pred) < n:
        return 1.0 if tokens_ouro == tokens_pred else 0.0

    def ngramas(tokens):
        return Counter(tuple(tokens[i : i + n]) for i in range(max(len(tokens) - n + 1, 0)))

    return _f1_contagens(ngramas(tokens_ouro), ngramas(tokens_pred))


def primeiras_frases(texto: str, quantidade: int = 3) -> str:
    import re

    partes = [parte.strip() for parte in re.split(r"(?<=[.!?])\s+", texto.strip()) if parte.strip()]
    return " ".join(partes[:quantidade])

