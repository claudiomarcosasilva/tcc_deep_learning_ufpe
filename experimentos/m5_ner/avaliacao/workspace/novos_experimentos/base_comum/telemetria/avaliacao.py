"""Métricas de teste para sequência: seqeval estrito, parcial, curva e calibração.

O F1 estrito segue o extrator de entidades do seqeval (CoNLL). Um `I-` inicial
ainda vira entidade nesse extrator; a gramática quebrada entra à parte, em
`invalid_bioes_transitions_count`. Support, precisão, recall e F1 por classe
são de entidade. PR-AUC, ROC-AUC, ECE, Brier e a matriz são de token.
`boundary_error_rate` é a fração das entidades de ouro do tipo que tiveram
sobreposição do mesmo tipo sem casar a fronteira.
"""

from __future__ import annotations

import math

from .erros import RelatorioInvalido


PONTOS_CURVA = 100
BINS_ECE = 15
FORA = "O"
PREFIXOS = ("B", "I", "E", "S")


def _quebrar(tag: str) -> tuple[str, str]:
    if tag == FORA:
        return "O", ""
    if "-" not in tag:
        raise RelatorioInvalido(f"Rótulo fora do esquema BIO/BIOES: {tag!r}.")
    prefixo, tipo = tag.split("-", 1)
    if prefixo not in PREFIXOS or not tipo:
        raise RelatorioInvalido(f"Rótulo fora do esquema BIO/BIOES: {tag!r}.")
    return prefixo, tipo


def entidades(tags: list[str]) -> list[tuple[str, int, int]]:
    """Entidades `(tipo, início, fim inclusivo)` no algoritmo do seqeval."""

    def extremo(anterior: str, atual: str, tipo_anterior: str, tipo_atual: str) -> bool:
        fecha = False
        if anterior in {"E", "S"}:
            fecha = True
        if anterior == "B" and atual in {"B", "S", "O"}:
            fecha = True
        if anterior == "I" and atual in {"B", "S", "O"}:
            fecha = True
        if anterior not in {"O", "."} and tipo_anterior != tipo_atual:
            fecha = True
        return fecha

    def comeco(anterior: str, atual: str, tipo_anterior: str, tipo_atual: str) -> bool:
        abre = atual in {"B", "S"}
        if anterior in {"E", "S", "O"} and atual in {"E", "I"}:
            abre = True
        if atual not in {"O", "."} and tipo_anterior != tipo_atual:
            abre = True
        return abre

    prev_tag = "O"
    prev_tipo = ""
    inicio = 0
    saida: list[tuple[str, int, int]] = []
    for indice, tag in enumerate(tags + [FORA]):
        prefixo, tipo = _quebrar(tag)
        if extremo(prev_tag, prefixo, prev_tipo, tipo):
            saida.append((prev_tipo, inicio, indice - 1))
        if comeco(prev_tag, prefixo, prev_tipo, tipo):
            inicio = indice
        prev_tag = prefixo
        prev_tipo = tipo
    return saida


def transicoes_invalidas(tags: list[str], esquema: str) -> int:
    """Conta rótulos previstos que quebram a gramática do esquema.

    Em BIOES, `I-` e `E-` exigem um `B-` ou `I-` anterior do mesmo tipo, e a
    entidade precisa fechar com `E-` ou nascer inteira em `S-`. Em BIO, `I-`
    exige um `B-` ou `I-` anterior do mesmo tipo; `E-` e `S-` não pertencem
    ao esquema.
    """

    if esquema not in {"BIO", "BIOES"}:
        raise RelatorioInvalido("A auditoria de transição pede BIO ou BIOES.")
    invalidas = 0
    aberta: str | None = None
    for tag in tags:
        prefixo, tipo = _quebrar(tag)
        if esquema == "BIO":
            if prefixo in {"E", "S"}:
                invalidas += 1
                aberta = None
                continue
            if prefixo == "O":
                aberta = None
                continue
            if prefixo == "B":
                aberta = tipo
                continue
            if aberta != tipo:
                invalidas += 1
                aberta = None
            continue
        if prefixo == "O":
            if aberta is not None:
                invalidas += 1
                aberta = None
            continue
        if prefixo == "S":
            if aberta is not None:
                invalidas += 1
            aberta = None
            continue
        if prefixo == "B":
            if aberta is not None:
                invalidas += 1
            aberta = tipo
            continue
        if prefixo == "I":
            if aberta != tipo:
                invalidas += 1
                aberta = None
            continue
        if aberta != tipo:
            invalidas += 1
        aberta = None
    if esquema == "BIOES" and aberta is not None:
        invalidas += 1
    return invalidas


def _f1(precisao: float, recall: float) -> float:
    if precisao + recall == 0:
        return 0.0
    return 2.0 * precisao * recall / (precisao + recall)


def _trio(acertos: float, ouro: float, predito: float) -> tuple[float, float, float]:
    if ouro == 0 and predito == 0:
        return 1.0, 1.0, 1.0
    precisao = acertos / predito if predito else 0.0
    recall = acertos / ouro if ouro else 0.0
    return precisao, recall, _f1(precisao, recall)


def _sobreposicao(esquerda: tuple[str, int, int], direita: tuple[str, int, int]) -> int:
    if esquerda[0] != direita[0]:
        return 0
    inicio = max(esquerda[1], direita[1])
    fim = min(esquerda[2], direita[2])
    if fim < inicio:
        return 0
    return fim - inicio + 1


def _pares(ouro: list[tuple[str, int, int]], predito: list[tuple[str, int, int]]) -> list[tuple[int, int, int]]:
    candidatos = []
    for i, span_ouro in enumerate(ouro):
        for j, span_pred in enumerate(predito):
            comum = _sobreposicao(span_ouro, span_pred)
            if comum:
                candidatos.append((comum, i, j))
    candidatos.sort(key=lambda item: (-item[0], item[1], item[2]))
    usados_ouro: set[int] = set()
    usados_pred: set[int] = set()
    pares = []
    for comum, i, j in candidatos:
        if i in usados_ouro or j in usados_pred:
            continue
        usados_ouro.add(i)
        usados_pred.add(j)
        pares.append((comum, i, j))
    return pares


def _comprimento(span: tuple[str, int, int]) -> int:
    return span[2] - span[1] + 1


def metricas_estritas(documentos: list[tuple[list, list]]) -> tuple[dict, dict]:
    """Micro, macro e weighted no casamento exato de tipo e fronteira."""

    por_tipo: dict[str, dict[str, float]] = {}
    tipos: set[str] = set()
    tp = fp = fn = 0.0
    for ouro, predito in documentos:
        tipos.update(span[0] for span in ouro)
        tipos.update(span[0] for span in predito)
        casados = {
            (span[0], span[1], span[2])
            for span in ouro
        } & {
            (span[0], span[1], span[2])
            for span in predito
        }
        # Multiconjunto: dois spans iguais no mesmo documento contam duas vezes
        # só se os dois lados os repetem. O conjunto basta porque o extrator
        # não emite o mesmo intervalo duas vezes.
        tp += len(casados)
        fp += len(predito) - len(casados)
        fn += len(ouro) - len(casados)
    micro_p, micro_r, micro_f = _trio(tp, tp + fn, tp + fp)
    for tipo in tipos:
        ouro_n = pred_n = acerto = 0.0
        for ouro, predito in documentos:
            ouro_tipo = [span for span in ouro if span[0] == tipo]
            pred_tipo = [span for span in predito if span[0] == tipo]
            casados = {(span[1], span[2]) for span in ouro_tipo} & {(span[1], span[2]) for span in pred_tipo}
            ouro_n += len(ouro_tipo)
            pred_n += len(pred_tipo)
            acerto += len(casados)
        precisao, recall, f1 = _trio(acerto, ouro_n, pred_n)
        por_tipo[tipo] = {
            "support": int(ouro_n),
            "precision": precisao,
            "recall": recall,
            "f1": f1,
        }
    f1s = [bloco["f1"] for bloco in por_tipo.values()]
    suportes = [bloco["support"] for bloco in por_tipo.values()]
    macro = sum(f1s) / len(f1s) if f1s else 1.0
    peso = sum(suportes)
    weighted = sum(bloco["f1"] * bloco["support"] for bloco in por_tipo.values()) / peso if peso else 1.0
    macros_p = [bloco["precision"] for bloco in por_tipo.values()]
    macros_r = [bloco["recall"] for bloco in por_tipo.values()]
    return (
        {
            "micro_precision": micro_p,
            "micro_recall": micro_r,
            "micro_f1": micro_f,
            "macro_precision": sum(macros_p) / len(macros_p) if macros_p else 1.0,
            "macro_recall": sum(macros_r) / len(macros_r) if macros_r else 1.0,
            "macro_f1": macro,
            "weighted_f1": weighted,
        },
        por_tipo,
    )


def metricas_parciais(documentos: list[tuple[list, list]]) -> tuple[float, float, dict[str, float]]:
    """F1 proporcional à sobreposição e F1 de tipo com fronteira ignorada.

    O pareamento é guloso, um para um, pelo maior número de tokens em comum
    e do mesmo tipo. A taxa de erro de fronteira divide, pelo support, as
    entidades de ouro que sobrepõem o tipo certo sem casar o intervalo.
    """

    inter_pred = 0.0
    inter_ouro = 0.0
    tipos_casados = 0.0
    n_ouro = 0.0
    n_pred = 0.0
    fronteira: dict[str, list[float]] = {}
    for ouro, predito in documentos:
        n_ouro += len(ouro)
        n_pred += len(predito)
        pares = _pares(ouro, predito)
        casados_ouro = {i for _, i, _ in pares}
        for comum, i, j in pares:
            inter_pred += comum / _comprimento(predito[j])
            inter_ouro += comum / _comprimento(ouro[i])
            tipos_casados += 1.0
        for tipo in {span[0] for span in ouro}:
            fronteira.setdefault(tipo, [0.0, 0.0])
        for indice, span in enumerate(ouro):
            fronteira.setdefault(span[0], [0.0, 0.0])
            fronteira[span[0]][1] += 1.0
            exato = any(outro[0] == span[0] and outro[1] == span[1] and outro[2] == span[2] for outro in predito)
            if exato or indice not in casados_ouro:
                continue
            fronteira[span[0]][0] += 1.0
    _, _, parcial = _trio(0.0, n_ouro, n_pred)
    if n_ouro or n_pred:
        precisao = inter_pred / n_pred if n_pred else 0.0
        recall = inter_ouro / n_ouro if n_ouro else 0.0
        parcial = _f1(precisao, recall)
        precisao_tipo = tipos_casados / n_pred if n_pred else 0.0
        recall_tipo = tipos_casados / n_ouro if n_ouro else 0.0
        tipo = _f1(precisao_tipo, recall_tipo)
    else:
        parcial = 1.0
        tipo = 1.0
    taxas = {}
    for nome, (erros, support) in fronteira.items():
        taxas[nome] = erros / support if support else 0.0
    return parcial, tipo, taxas


def auc_roc(escores: list[float], positivos: list[int]) -> float | None:
    """AUC de Mann-Whitney. None se a classe não tem os dois lados."""

    n = len(escores)
    n_pos = sum(positivos)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ordem = sorted(range(n), key=lambda indice: escores[indice])
    postos = [0.0] * n
    cursor = 0
    while cursor < n:
        fim = cursor
        while fim + 1 < n and escores[ordem[fim + 1]] == escores[ordem[cursor]]:
            fim += 1
        posto = (cursor + fim) / 2.0 + 1.0
        for ponteiro in range(cursor, fim + 1):
            postos[ordem[ponteiro]] = posto
        cursor = fim + 1
    soma = sum(postos[indice] for indice in range(n) if positivos[indice])
    return (soma - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def curva_roc(escores: list[float], positivos: list[int]) -> list[tuple[float, float]]:
    n_pos = sum(positivos)
    n_neg = len(positivos) - n_pos
    if n_pos == 0 or n_neg == 0:
        return []
    ordem = sorted(range(len(escores)), key=lambda indice: -escores[indice])
    tp = fp = 0
    pontos = [(0.0, 0.0)]
    cursor = 0
    while cursor < len(ordem):
        limiar = escores[ordem[cursor]]
        while cursor < len(ordem) and escores[ordem[cursor]] == limiar:
            if positivos[ordem[cursor]]:
                tp += 1
            else:
                fp += 1
            cursor += 1
        pontos.append((fp / n_neg, tp / n_pos))
    if pontos[-1][0] < 1.0 or pontos[-1][1] < 1.0:
        pontos.append((1.0, 1.0))
    return pontos


def auc_pr(escores: list[float], positivos: list[int]) -> tuple[float | None, list[tuple[float, float]]]:
    """Average precision e a curva (recall, precision). None sem positivo."""

    n_pos = sum(positivos)
    if n_pos == 0:
        return None, []
    ordem = sorted(range(len(escores)), key=lambda indice: -escores[indice])
    tp = fp = 0
    pontos: list[tuple[float, float]] = []
    cursor = 0
    while cursor < len(ordem):
        limiar = escores[ordem[cursor]]
        while cursor < len(ordem) and escores[ordem[cursor]] == limiar:
            if positivos[ordem[cursor]]:
                tp += 1
            else:
                fp += 1
            cursor += 1
        pontos.append((tp / n_pos, tp / (tp + fp)))
    recall_anterior = 0.0
    area = 0.0
    for recall, precisao in pontos:
        area += (recall - recall_anterior) * precisao
        recall_anterior = recall
    return area, pontos


def _interpolar_roc(pontos: list[tuple[float, float]], n: int = PONTOS_CURVA) -> tuple[list[float], list[float]]:
    colapsado: list[tuple[float, float]] = []
    for fpr, tpr in pontos:
        if colapsado and abs(colapsado[-1][0] - fpr) < 1e-12:
            colapsado[-1] = (fpr, max(colapsado[-1][1], tpr))
        else:
            colapsado.append((fpr, tpr))
    if not colapsado or colapsado[0][0] > 0:
        colapsado.insert(0, (0.0, 0.0))
    if colapsado[-1][0] < 1:
        colapsado.append((1.0, colapsado[-1][1]))
    grade = [indice / (n - 1) for indice in range(n)]
    tprs = []
    ponteiro = 0
    for alvo in grade:
        while ponteiro + 1 < len(colapsado) and colapsado[ponteiro + 1][0] < alvo - 1e-15:
            ponteiro += 1
        esquerda = colapsado[ponteiro]
        direita = colapsado[min(ponteiro + 1, len(colapsado) - 1)]
        if abs(direita[0] - esquerda[0]) < 1e-15:
            tprs.append(max(esquerda[1], direita[1]))
            continue
        peso = (alvo - esquerda[0]) / (direita[0] - esquerda[0])
        peso = min(1.0, max(0.0, peso))
        tprs.append(esquerda[1] + peso * (direita[1] - esquerda[1]))
    return grade, tprs


def _interpolar_pr(pontos: list[tuple[float, float]], n: int = PONTOS_CURVA) -> tuple[list[float], list[float]]:
    grade = [indice / (n - 1) for indice in range(n)]
    precisoes = []
    for alvo in grade:
        candidatos = [precisao for recall, precisao in pontos if recall + 1e-12 >= alvo]
        precisoes.append(max(candidatos) if candidatos else 0.0)
    return grade, precisoes


def _media(curvas: list[list[float]]) -> list[float]:
    largura = len(curvas[0])
    return [sum(curva[indice] for curva in curvas) / len(curvas) for indice in range(largura)]


def ece(confiancas: list[float], acertos: list[int], bins: int = BINS_ECE) -> float:
    """Expected Calibration Error em faixas de largura igual. A confiança é o máximo da softmax."""

    if not confiancas:
        raise RelatorioInvalido("ECE sem token.")
    totais = [0] * bins
    soma_conf = [0.0] * bins
    soma_acerto = [0.0] * bins
    for confianca, acerto in zip(confiancas, acertos):
        faixa = min(int(confianca * bins), bins - 1)
        if faixa < 0:
            faixa = 0
        totais[faixa] += 1
        soma_conf[faixa] += confianca
        soma_acerto[faixa] += acerto
    n = len(confiancas)
    erro = 0.0
    for faixa in range(bins):
        if not totais[faixa]:
            continue
        confianca = soma_conf[faixa] / totais[faixa]
        acuracia = soma_acerto[faixa] / totais[faixa]
        erro += (totais[faixa] / n) * abs(acuracia - confianca)
    return erro


def brier(distribuicoes: list[list[float]], indices: list[int]) -> float:
    """Brier multiclasse: média de Σ (p_k − y_k)²."""

    if not distribuicoes:
        raise RelatorioInvalido("Brier sem token.")
    erro = 0.0
    for distribuicao, indice in zip(distribuicoes, indices):
        for classe, probabilidade in enumerate(distribuicao):
            alvo = 1.0 if classe == indice else 0.0
            erro += (probabilidade - alvo) ** 2
    return erro / len(distribuicoes)


def _tipo_do_rotulo(tag: str) -> str:
    prefixo, tipo = _quebrar(tag)
    if prefixo == "O":
        return FORA
    return tipo


def _faixa(comprimento: int) -> str | None:
    if 0 <= comprimento <= 128:
        return "0_128_tokens_f1"
    if 129 <= comprimento <= 256:
        return "129_256_tokens_f1"
    if 257 <= comprimento <= 512:
        return "257_512_tokens_f1"
    return None


def _micro_da_faixa(documentos: list[tuple[list, list]]) -> float:
    tp = fp = fn = 0.0
    for ouro, predito in documentos:
        casados = set(ouro) & set(predito)
        tp += len(casados)
        fp += len(predito) - len(casados)
        fn += len(ouro) - len(casados)
    _, _, f1 = _trio(tp, tp + fn, tp + fp)
    return f1


def avaliar_sequencias(
    ouro: list[list[str]],
    predito: list[list[str]],
    probabilidades: list[list[list[float]]],
    rotulos: list[str],
    *,
    esquema: str,
    oov_unk_token_rate_test: float,
    comprimentos: list[int] | None = None,
) -> dict:
    """Avalia o teste. `rotulos` é a ordem de cada distribuição de token.

    A matriz e a ROC macro usam o tipo da entidade, com `O` na frente.
    `B-`, `I-`, `E-` e `S-` do mesmo tipo ocupam a mesma linha: a curva
    não se parte entre prefixos. A ROC inclui `O`. A PR deixa `O` de fora.
    """

    if esquema not in {"BIO", "BIOES"}:
        raise RelatorioInvalido("avaliar_sequencias pede BIO ou BIOES.")
    if FORA not in rotulos:
        raise RelatorioInvalido("A lista de rótulos precisa conter O.")
    if not (len(ouro) == len(predito) == len(probabilidades)):
        raise RelatorioInvalido("Ouro, predito e probabilidades diferem no número de sequências.")
    if comprimentos is not None and len(comprimentos) != len(ouro):
        raise RelatorioInvalido("comprimentos não acompanha as sequências.")
    if not 0.0 <= oov_unk_token_rate_test <= 1.0:
        raise RelatorioInvalido("oov_unk_token_rate_test fora de [0, 1].")

    indice_rotulo = {rotulo: posicao for posicao, rotulo in enumerate(rotulos)}
    if len(indice_rotulo) != len(rotulos):
        raise RelatorioInvalido("Há rótulo repetido.")
    documentos = []
    confiancas: list[float] = []
    acertos: list[int] = []
    distribuicoes: list[list[float]] = []
    indices_ouro: list[int] = []
    ordem_tipos: list[str] = []
    colunas_por_tipo: dict[str, list[int]] = {}
    for posicao, rotulo in enumerate(rotulos):
        tipo = _tipo_do_rotulo(rotulo)
        colunas_por_tipo.setdefault(tipo, []).append(posicao)
        if tipo not in ordem_tipos:
            ordem_tipos.append(tipo)
    indice_tipo = {tipo: posicao for posicao, tipo in enumerate(ordem_tipos)}
    matriz = [[0 for _ in ordem_tipos] for _ in ordem_tipos]

    for doc, (tags_ouro, tags_pred, probs) in enumerate(zip(ouro, predito, probabilidades)):
        if not (len(tags_ouro) == len(tags_pred) == len(probs)):
            raise RelatorioInvalido(f"Sequência {doc} com comprimentos diferentes.")
        for token, (tag_ouro, tag_pred, distribuicao) in enumerate(zip(tags_ouro, tags_pred, probs)):
            if tag_ouro not in indice_rotulo or tag_pred not in indice_rotulo:
                raise RelatorioInvalido(f"Sequência {doc}, token {token}: rótulo fora da lista.")
            if len(distribuicao) != len(rotulos):
                raise RelatorioInvalido(f"Sequência {doc}, token {token}: distribuição incompleta.")
            if any((not math.isfinite(valor)) or valor < 0.0 for valor in distribuicao):
                raise RelatorioInvalido(f"Sequência {doc}, token {token}: probabilidade inválida.")
            if abs(sum(distribuicao) - 1.0) > 1e-3:
                raise RelatorioInvalido(f"Sequência {doc}, token {token}: a distribuição não soma 1.")
            linha = indice_rotulo[tag_ouro]
            matriz[indice_tipo[_tipo_do_rotulo(tag_ouro)]][indice_tipo[_tipo_do_rotulo(tag_pred)]] += 1
            confiancas.append(max(distribuicao))
            acertos.append(1 if tag_ouro == tag_pred else 0)
            distribuicoes.append(list(distribuicao))
            indices_ouro.append(linha)
        documentos.append((entidades(tags_ouro), entidades(tags_pred)))

    if not confiancas:
        raise RelatorioInvalido("O teste não tem token.")

    estritas, por_tipo = metricas_estritas(documentos)
    parcial, tipo_f1, fronteiras = metricas_parciais(documentos)
    for tipo, bloco in por_tipo.items():
        bloco["pr_auc"] = 0.0
        bloco["boundary_error_rate"] = fronteiras.get(tipo, 0.0)

    aucs = []
    curvas_roc = []
    for tipo in ordem_tipos:
        colunas = colunas_por_tipo[tipo]
        escores = []
        positivos = []
        for distribuicao, indice in zip(distribuicoes, indices_ouro):
            escores.append(sum(distribuicao[coluna] for coluna in colunas))
            positivos.append(1 if _tipo_do_rotulo(rotulos[indice]) == tipo else 0)
        valor = auc_roc(escores, positivos)
        pontos = curva_roc(escores, positivos)
        if valor is None or not pontos:
            continue
        aucs.append(valor)
        fpr, tpr = _interpolar_roc(pontos)
        curvas_roc.append((fpr, tpr))
    if not aucs:
        raise RelatorioInvalido(
            "ROC-AUC indefinida: nenhum tipo tem token positivo e token negativo no teste."
        )

    prs = []
    curvas_pr = []
    for tipo, colunas in sorted(colunas_por_tipo.items()):
        if tipo == FORA:
            continue
        escores = []
        positivos = []
        for distribuicao, indice in zip(distribuicoes, indices_ouro):
            escores.append(sum(distribuicao[coluna] for coluna in colunas))
            positivos.append(1 if _tipo_do_rotulo(rotulos[indice]) == tipo else 0)
        valor, pontos = auc_pr(escores, positivos)
        if valor is None:
            continue
        if tipo in por_tipo:
            por_tipo[tipo]["pr_auc"] = valor
        prs.append(valor)
        recall, precisao = _interpolar_pr(pontos)
        curvas_pr.append((recall, precisao))
    if not prs:
        raise RelatorioInvalido("PR-AUC indefinida: o teste não tem token de entidade.")

    faixas: dict[str, list] = {
        "0_128_tokens_f1": [],
        "129_256_tokens_f1": [],
        "257_512_tokens_f1": [],
    }
    for doc, (spans_ouro, spans_pred) in enumerate(documentos):
        comprimento = comprimentos[doc] if comprimentos is not None else len(ouro[doc])
        nome = _faixa(comprimento)
        if nome is not None:
            faixas[nome].append((spans_ouro, spans_pred))
    baldes = {}
    for nome, grupo in faixas.items():
        baldes[nome] = None if not grupo else _micro_da_faixa(grupo)

    normalizada = []
    for linha in matriz:
        total = sum(linha)
        if total == 0:
            normalizada.append([0.0 for _ in linha])
        else:
            normalizada.append([valor / total for valor in linha])

    return {
        "cpt_intrinsic_metrics": {
            "mlm_or_clm_eval_loss": None,
            "perplexity": None,
            "token_top1_accuracy": None,
        },
        "global_sequence_metrics_strict_seqeval": estritas,
        "global_sequence_metrics_relaxed_partial": {
            "partial_match_f1": parcial,
            "type_match_ignoring_boundaries_f1": tipo_f1,
        },
        "calibration_and_ranking": {
            "roc_auc_macro_ovr": sum(aucs) / len(aucs),
            "pr_auc_macro": sum(prs) / len(prs),
            "expected_calibration_error_ece": ece(confiancas, acertos),
            "brier_score": brier(distribuicoes, indices_ouro),
        },
        "per_class_metrics": por_tipo,
        "confusion_matrix": {
            "labels": ordem_tipos,
            "normalized_by_true_row": normalizada,
            "raw_counts": matriz,
        },
        "curve_coordinates_downsampled": {
            "interpolation_points": PONTOS_CURVA,
            "roc_curve_macro": {
                "fpr": _media([curva[0] for curva in curvas_roc]),
                "tpr": _media([curva[1] for curva in curvas_roc]),
            },
            "pr_curve_macro": {
                "recall": _media([curva[0] for curva in curvas_pr]),
                "precision": _media([curva[1] for curva in curvas_pr]),
            },
        },
        "error_analysis_diagnostics": {
            "invalid_bioes_transitions_count": sum(transicoes_invalidas(tags, esquema) for tags in predito),
            "oov_unk_token_rate_test": float(oov_unk_token_rate_test),
            "errors_by_sequence_length_bucket": baldes,
        },
    }


def bloco_sem_sequencia(
    *,
    mlm_or_clm_eval_loss: float | None = None,
    perplexity: float | None = None,
    token_top1_accuracy: float | None = None,
) -> dict:
    """Bloco de teste de uma rodada só de linguagem. Os números de span ficam null."""

    if all(valor is None for valor in (mlm_or_clm_eval_loss, perplexity, token_top1_accuracy)):
        raise RelatorioInvalido("A rodada de linguagem precisa de perda, perplexidade ou acurácia de token.")
    vazio = {
        "micro_precision": None,
        "micro_recall": None,
        "micro_f1": None,
        "macro_precision": None,
        "macro_recall": None,
        "macro_f1": None,
        "weighted_f1": None,
    }
    return {
        "cpt_intrinsic_metrics": {
            "mlm_or_clm_eval_loss": mlm_or_clm_eval_loss,
            "perplexity": perplexity,
            "token_top1_accuracy": token_top1_accuracy,
        },
        "global_sequence_metrics_strict_seqeval": vazio,
        "global_sequence_metrics_relaxed_partial": {
            "partial_match_f1": None,
            "type_match_ignoring_boundaries_f1": None,
        },
        "calibration_and_ranking": {
            "roc_auc_macro_ovr": None,
            "pr_auc_macro": None,
            "expected_calibration_error_ece": None,
            "brier_score": None,
        },
        "per_class_metrics": {},
        "confusion_matrix": {
            "labels": [],
            "normalized_by_true_row": [],
            "raw_counts": [],
        },
        "curve_coordinates_downsampled": {
            "interpolation_points": PONTOS_CURVA,
            "roc_curve_macro": {"fpr": [], "tpr": []},
            "pr_curve_macro": {"recall": [], "precision": []},
        },
        "error_analysis_diagnostics": {
            "invalid_bioes_transitions_count": None,
            "oov_unk_token_rate_test": None,
            "errors_by_sequence_length_bucket": {
                "0_128_tokens_f1": None,
                "129_256_tokens_f1": None,
                "257_512_tokens_f1": None,
            },
        },
    }
