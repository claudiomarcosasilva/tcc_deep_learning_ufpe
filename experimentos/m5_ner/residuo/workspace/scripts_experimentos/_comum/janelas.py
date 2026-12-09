"""Janela cabeça+cauda para peças longas.

O cabeçalho concentra polos, advogados e OAB. A assinatura, no fim do texto,
concentra magistrado e carimbo de data. Uma janela só do início perde essas
entidades em sentença e acórdão.
"""

from __future__ import annotations

SEP = "\n\n"


def vistas_separadas(
    texto: str,
    spans: list[dict],
    head: int = 1800,
    tail: int = 1600,
) -> list[tuple[str, str, list[dict], list[dict]]]:
    """Devolve (nome, texto, spans_dentro, spans_fora) por vista.

    Documento curto vira uma vista `integral`. Documento longo vira `cabeca`
    e `cauda`, cada uma com offsets próprios. O miolo que nenhuma vista
    cobre entra em `spans_fora` da vista correspondente.
    """
    if len(texto) <= head:
        return [("integral", texto, [dict(span) for span in spans], [])]

    vistas: list[tuple[str, str, list[dict], list[dict]]] = []
    cabeca = texto[:head]
    dentro_cabeca = []
    fora_cabeca = []
    for span in spans:
        if int(span["end"]) <= head:
            dentro_cabeca.append(dict(span))
        else:
            fora_cabeca.append(dict(span))
    vistas.append(("cabeca", cabeca, dentro_cabeca, fora_cabeca))

    inicio = max(len(texto) - tail, 0)
    cauda = texto[inicio:]
    dentro_cauda = []
    fora_cauda = []
    for span in spans:
        if int(span["start"]) >= inicio:
            novo = dict(span)
            novo["start"] = int(span["start"]) - inicio
            novo["end"] = int(span["end"]) - inicio
            if cauda[novo["start"] : novo["end"]] == span["text"]:
                dentro_cauda.append(novo)
            else:
                fora_cauda.append(dict(span))
        else:
            fora_cauda.append(dict(span))
    vistas.append(("cauda", cauda, dentro_cauda, fora_cauda))
    return vistas


def montar_janela(
    texto: str,
    spans: list[dict],
    head: int = 2400,
    tail: int = 1600,
) -> tuple[str, list[dict], list[dict], str]:
    tamanho = len(texto)
    if tamanho <= head + tail:
        return texto, [dict(span) for span in spans], [], "integral"

    inicio_cauda = tamanho - tail
    texto_janela = texto[:head] + SEP + texto[inicio_cauda:]
    deslocamento = head + len(SEP) - inicio_cauda
    dentro: list[dict] = []
    fora: list[dict] = []
    for span in spans:
        inicio = int(span["start"])
        fim = int(span["end"])
        if fim <= head:
            dentro.append(dict(span))
            continue
        if inicio >= inicio_cauda:
            novo = dict(span)
            novo["start"] = inicio + deslocamento
            novo["end"] = fim + deslocamento
            trecho = texto_janela[novo["start"] : novo["end"]]
            if trecho == span["text"]:
                dentro.append(novo)
            else:
                fora.append(dict(span))
            continue
        fora.append(dict(span))
    return texto_janela, dentro, fora, "cabeca_cauda"


def spans_integros(texto: str, spans: list[dict]) -> tuple[list[dict], int]:
    bons: list[dict] = []
    falhas = 0
    ocupado: list[tuple[int, int]] = []
    ordenados = sorted(spans, key=lambda span: (int(span["start"]), -(int(span["end"]) - int(span["start"]))))
    for span in ordenados:
        inicio = int(span["start"])
        fim = int(span["end"])
        if inicio < 0 or fim > len(texto) or inicio >= fim:
            falhas += 1
            continue
        if texto[inicio:fim] != span.get("text"):
            falhas += 1
            continue
        if any(not (fim <= a or inicio >= b) for a, b in ocupado):
            falhas += 1
            continue
        ocupado.append((inicio, fim))
        bons.append(
            {
                "start": inicio,
                "end": fim,
                "label": span["label"],
                "text": span["text"],
                "tipo_origem": span.get("tipo_origem", ""),
            }
        )
    return bons, falhas
