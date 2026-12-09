#!/usr/bin/env python3
"""NER-11. Zero-shot do LeNER-base no JSONL BIOES.

A cabeça é pierreguillou/ner-bert-base-cased-pt-lenerbr. O tokenizer é o do
próprio checkpoint. Este ponto não ajusta peso, não carrega o WordPiece do
STJ IRIS e não reaproveita os ids NER-01 nem NER-10.

pierreguillou/bert-base-cased-pt-lenerbr é BertForMaskedLM e não emite span.
Este script usa o checkpoint irmão que tem a cabeça de token-classification.

O arquivo de teste traz tokens e ner_tags no esquema BIOES. O texto da
inferência é a junção desses tokens com um espaço. O span de ouro nasce
dessa mesma string. A janela é 512 com stride 64. O batch declarado é o
das janelas do encoder base.

`--servidor` é obrigatório: `neuron` (192.168.15.15) ou `demiurgo`
(192.168.15.27). Se o host real não for o argumento, o processo encerra.
O passe com `--limite 0` e `--executar` grava `experiment_report.json` no
diretório `--saida`, via `telemetria.persistir`. A sonda não grava esse
arquivo nem métrica no jsonl de retorno.
"""

from __future__ import annotations


def _ligar_tcc():
    import sys
    from pathlib import Path as _Path
    for pai in _Path(__file__).resolve().parents:
        host = pai / "scripts_experimentos" / "_comum" / "hosts.py"
        if host.is_file():
            raiz = str(pai / "scripts_experimentos")
            if raiz not in sys.path:
                sys.path.insert(0, raiz)
            from _comum.hosts import acervo as _acervo, adiado as _adiado, deposito as _deposito
            return _acervo, _deposito, _adiado
    raise SystemExit("Defina a variável TCC_ACERVO.")


def acervo(*partes):
    return _ligar_tcc()[0](*partes)


def deposito(*partes):
    return _ligar_tcc()[1](*partes)


def adiado(fabrica):
    return _ligar_tcc()[2](fabrica)


import json
import socket
import subprocess
import sys
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(1, str(RAIZ / "novos_experimentos" / "base_comum"))

from metricas import agregar_por_rotulo, f1_spans, recall_mencao  # noqa: E402
from protocolo import gravar  # noqa: E402

PONTO = {
    "id": "NER-11",
    "nome": "Zero-shot LeNER-base no BIOES",
    "grupo": "ner",
    "hipotese": (
        "A cabeça pública de NER jurídico emite o tagset LeNER. "
        "No ouro de papel do BIOES, a menção e o papel são números separados."
    ),
    "modelo": "pierreguillou/ner-bert-base-cased-pt-lenerbr",
    "max_length": 512,
    "stride": 64,
    "batch": 8,
}
SEMENTE = 42

# Mapa já escrito em experimentos/experimento_ner/descoberta_zero_shot/config.py.
# Rótulo ausente desta tabela fica sem par na camada lener. A camada pje não usa este mapa.
MAPA_OURO_PARA_LENER = {
    "POLO_ATIVO": "PESSOA",
    "POLO_PASSIVO": "ORGANIZACAO",
    "ADVOGADO": "PESSOA",
    "TERCEIRO": "ORGANIZACAO",
    "ORGAO_JULGADOR": "ORGANIZACAO",
    "PRAZO": "TEMPO",
    "DATA_HORA": "TEMPO",
    "ASSINATURA": "PESSOA",
}
FOCO = ("POLO_ATIVO", "ADVOGADO", "MAGISTRADO")
SERVIDORES = {
    "neuron": {"prefixo": "neuron", "ips": frozenset({"192.168.15.15"})},
    "demiurgo": {"prefixo": "demiurgo", "ips": frozenset({"192.168.15.27"})},
}
RAIZES_DADOS = (
    adiado(lambda: acervo()),
    adiado(lambda: acervo()),
)
MARCA_DADOS = "dados_experimentos/"


def _ips_locais() -> set[str]:
    encontrados: set[str] = set()
    try:
        saida = subprocess.check_output(
            ["ip", "-4", "-o", "addr", "show"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        saida = ""
    for linha in saida.splitlines():
        partes = linha.split()
        if "inet" not in partes:
            continue
        encontrados.add(partes[partes.index("inet") + 1].split("/")[0])
    try:
        encontrados.add(socket.gethostbyname(socket.gethostname()))
    except OSError:
        pass
    return encontrados


def servidor_deste_host() -> str:
    host = socket.gethostname().split(".")[0].lower()
    ips = _ips_locais()
    achados = []
    for nome, perfil in SERVIDORES.items():
        por_nome = host == perfil["prefixo"] or host.startswith(perfil["prefixo"])
        por_ip = bool(ips & perfil["ips"])
        if por_nome or por_ip:
            achados.append(nome)
    if len(achados) != 1:
        raise SystemExit(
            "Não identifiquei este host como neuron (192.168.15.15, RTX 5060 Ti) "
            "nem como demiurgo (192.168.15.27, RTX 3060). "
            f"hostname={socket.gethostname()} ips={sorted(ips)}."
        )
    return achados[0]


def _candidato_teste(caminho: Path) -> Path | None:
    if caminho.is_file():
        return caminho
    if caminho.name == "base_test.jsonl" and caminho.parent.name == "bioes":
        irmao = caminho.with_name("test.jsonl")
        if irmao.is_file():
            return irmao
    return None


def resolver_entrada(caminho: Path) -> Path:
    """Acha o JSONL no disco local do Neuron e no NFS do Demiurgo.

    No Neuron o acervo é `$TCC_ACERVO`. No Demiurgo o mesmo
    acervo aparece dentro do repositório. A pasta cheia `bioes/` guarda
    `test.jsonl`, não `base_test.jsonl`.
    """

    caminho = caminho.expanduser()
    if caminho.is_dir():
        for nome in ("base_test.jsonl", "test.jsonl"):
            candidato = _candidato_teste(caminho / nome)
            if candidato is not None:
                print(f"Entrada é pasta. O teste usado é {candidato}.")
                return candidato
        raise SystemExit(
            f"{caminho} não tem base_test.jsonl nem test.jsonl."
        )
    direto = _candidato_teste(caminho)
    if direto is not None:
        if direto != caminho:
            print(f"Nesta pasta o teste é {direto}.")
        return direto
    texto = caminho.as_posix()
    if MARCA_DADOS in texto:
        relativo = texto.split(MARCA_DADOS, 1)[1]
        for raiz in RAIZES_DADOS:
            candidato = _candidato_teste(raiz / relativo)
            if candidato is not None:
                print(f"Entrada resolvida para {candidato}.")
                return candidato
    raise SystemExit(
        f"Não encontrei {caminho}. "
        "No Neuron use $TCC_ACERVO/ner/bioes_menor/base_test.jsonl. "
        "No Demiurgo o mesmo arquivo é "
        f"{RAIZ / 'dados_experimentos/ner/bioes_menor/base_test.jsonl'}."
    )


def abrir_leitura(caminho: Path):
    import errno

    ultimo: OSError | None = None
    for _ in range(3):
        try:
            return caminho.open(encoding="utf-8")
        except OSError as erro:
            ultimo = erro
            if erro.errno != errno.ESTALE:
                raise SystemExit(f"Não abri a entrada {caminho}: {erro}") from erro
    raise SystemExit(f"Não abri a entrada {caminho}: {ultimo}")


def exigir_servidor(pedido: str) -> None:
    real = servidor_deste_host()
    if real != pedido:
        raise SystemExit(
            f"--servidor {pedido} não é este host ({real}, {socket.gethostname()}). "
            "neuron é 192.168.15.15. demiurgo é 192.168.15.27."
        )


def intervalos(tokens: list) -> tuple[str, list[tuple[int, int]]]:
    pecas: list[tuple[int, int]] = []
    partes: list[str] = []
    cursor = 0
    for token in tokens:
        texto = str(token)
        partes.append(texto)
        pecas.append((cursor, cursor + len(texto)))
        cursor += len(texto) + 1
    return " ".join(partes), pecas


def texto_e_spans(tokens: list, tags: list) -> tuple[str, list[dict], int]:
    """Reconstrói o texto e os spans no mesmo offset. Devolve também as quebras de BIOES."""

    if len(tokens) != len(tags):
        raise ValueError("tokens e ner_tags com tamanhos diferentes")
    texto, pecas = intervalos(tokens)
    spans: list[dict] = []
    atual: dict | None = None
    quebras = 0

    def fecha() -> None:
        nonlocal atual
        if atual:
            spans.append(atual)
            atual = None

    for (inicio, fim), tag in zip(pecas, tags):
        tag = str(tag)
        if tag == "O":
            fecha()
            continue
        if "-" not in tag:
            quebras += 1
            fecha()
            continue
        prefixo, rotulo = tag.split("-", 1)
        if prefixo == "S":
            fecha()
            spans.append({"start": inicio, "end": fim, "label": rotulo})
        elif prefixo == "B":
            fecha()
            atual = {"start": inicio, "end": fim, "label": rotulo}
        elif prefixo == "I" and atual and atual["label"] == rotulo:
            atual["end"] = fim
        elif prefixo == "E" and atual and atual["label"] == rotulo:
            atual["end"] = fim
            fecha()
        else:
            quebras += 1
            fecha()
    fecha()
    return texto, spans, quebras


def spans_de_bio(offsets, indices, id2label: dict) -> list[dict]:
    spans: list[dict] = []
    atual: dict | None = None
    for (inicio, fim), indice in zip(offsets, indices):
        inicio, fim = int(inicio), int(fim)
        if inicio == fim:
            continue
        nome = str(id2label.get(int(indice), "O"))
        if nome.startswith("B-"):
            if atual:
                spans.append(atual)
            atual = {"start": inicio, "end": fim, "label": nome[2:]}
        elif nome.startswith("I-") and atual and nome[2:] == atual["label"]:
            atual["end"] = fim
        else:
            if atual:
                spans.append(atual)
            atual = None
    if atual:
        spans.append(atual)
    return spans


def _id2label(modelo) -> dict:
    bruto = modelo.config.id2label
    return {int(chave): str(valor) for chave, valor in bruto.items()}


def _palavra_no_intervalo(pecas: list[tuple[int, int]], inicio: int, fim: int) -> int | None:
    baixo = 0
    alto = len(pecas) - 1
    achou = None
    while baixo <= alto:
        meio = (baixo + alto) // 2
        if pecas[meio][0] <= inicio:
            achou = meio
            baixo = meio + 1
        else:
            alto = meio - 1
    if achou is None:
        return None
    esquerda, direita = pecas[achou]
    if inicio < direita and fim > esquerda:
        return achou
    return None


def escolher_por_palavra(pecas, janelas, rotulos_modelo: list[str], unk_id: int | None):
    """Uma etiqueta BIO por token de ouro, com a softmax do subtoken mais central.

    Devolve None quando algum token do texto reconstruído não recebe subtoken.
    Nesse caso a avaliação de span da biblioteca não roda e o relatório não é gravado.
    """

    if not pecas:
        return None
    melhor: list[dict | None] = [None] * len(pecas)
    largura = len(rotulos_modelo)
    for janela in janelas:
        offsets = janela["offsets"]
        ids = janela["ids"]
        probs = janela["probs"]
        conteudo = [i for i, (inicio, fim) in enumerate(offsets) if inicio != fim]
        if not conteudo:
            continue
        esquerda = conteudo[0]
        direita = conteudo[-1]
        dono: dict[int, int] = {}
        for indice in conteudo:
            if indice >= len(probs) or len(probs[indice]) != largura:
                continue
            inicio, fim = offsets[indice]
            palavra = _palavra_no_intervalo(pecas, int(inicio), int(fim))
            if palavra is None:
                continue
            anterior = dono.get(palavra)
            if anterior is None or int(inicio) < int(offsets[anterior][0]):
                dono[palavra] = indice
        for palavra, indice in dono.items():
            borda = min(indice - esquerda, direita - indice)
            distribuicao = [float(valor) for valor in probs[indice]]
            confianca = max(distribuicao)
            atual = melhor[palavra]
            if atual is None or (borda, confianca) > (atual["borda"], atual["confianca"]):
                melhor[palavra] = {
                    "borda": borda,
                    "confianca": confianca,
                    "distribuicao": distribuicao,
                    "id": int(ids[indice]) if indice < len(ids) else None,
                }
    if any(item is None for item in melhor):
        return None
    tags = []
    dists = []
    unk = 0
    for item in melhor:
        indice = max(range(largura), key=lambda posicao: item["distribuicao"][posicao])
        tags.append(rotulos_modelo[indice])
        dists.append(item["distribuicao"])
        if unk_id is not None and item["id"] == unk_id:
            unk += 1
    return tags, dists, unk


def _frente(modelo, tokenizer, texto: str, max_length: int, stride: int, batch: int, guardar_probs: bool):
    import torch

    cod = tokenizer(
        texto,
        return_offsets_mapping=True,
        return_overflowing_tokens=True,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        stride=stride,
        return_tensors="pt",
    )
    offsets = cod.pop("offset_mapping")
    cod.pop("overflow_to_sample_mapping", None)
    id2label = _id2label(modelo)
    ids_cpu = cod["input_ids"]
    vistos = set()
    spans = []
    janelas = []
    total = int(offsets.shape[0])
    for inicio in range(0, total, batch):
        fim = min(inicio + batch, total)
        lote = {chave: valor[inicio:fim].to(modelo.device) for chave, valor in cod.items()}
        with torch.no_grad():
            logits = modelo(**lote).logits
        if guardar_probs:
            distribuicao = torch.softmax(logits.float(), dim=-1).cpu()
            indices = distribuicao.argmax(dim=-1)
        else:
            distribuicao = None
            indices = logits.argmax(dim=-1).cpu()
        for janela in range(int(indices.shape[0])):
            off = [(int(a), int(b)) for a, b in offsets[inicio + janela].tolist()]
            idx = [int(valor) for valor in indices[janela].tolist()]
            for span in spans_de_bio(off, idx, id2label):
                chave = (span["start"], span["end"], span["label"])
                if chave in vistos:
                    continue
                vistos.add(chave)
                spans.append(span)
            if guardar_probs:
                janelas.append(
                    {
                        "offsets": off,
                        "ids": [int(valor) for valor in ids_cpu[inicio + janela].tolist()],
                        "probs": distribuicao[janela].tolist(),
                    }
                )
    return spans, janelas


def prever(modelo, tokenizer, texto: str, max_length: int, stride: int, batch: int) -> list[dict]:
    spans, _janelas = _frente(modelo, tokenizer, texto, max_length, stride, batch, False)
    return spans


def ouro_lener(spans: list[dict]) -> tuple[list[dict], int]:
    mapeados = []
    sem_par = 0
    for span in spans:
        destino = MAPA_OURO_PARA_LENER.get(str(span["label"]))
        if not destino:
            sem_par += 1
            continue
        mapeados.append({"start": span["start"], "end": span["end"], "label": destino})
    return mapeados, sem_par


def sem_rotulo(spans: list[dict]) -> list[dict]:
    return [{"start": span["start"], "end": span["end"], "label": "_"} for span in spans]


def conferir(caminho: Path) -> dict:
    documentos = 0
    spans = 0
    quebras = 0
    mismatch = 0
    rotulos: Counter = Counter()
    with caminho.open(encoding="utf-8") as origem:
        for linha in origem:
            linha = linha.strip()
            if not linha:
                continue
            registro = json.loads(linha)
            tokens = registro.get("tokens")
            tags = registro.get("ner_tags")
            if not isinstance(tokens, list) or not isinstance(tags, list) or len(tokens) != len(tags):
                mismatch += 1
                continue
            _, ouro, falhas = texto_e_spans(tokens, tags)
            documentos += 1
            spans += len(ouro)
            quebras += falhas
            rotulos.update(span["label"] for span in ouro)
    return {
        "entrada": str(caminho),
        "documentos": documentos,
        "spans": spans,
        "quebras_bioes": quebras,
        "linhas_invalidas": mismatch,
        "rotulos": dict(sorted(rotulos.items())),
    }


def _f1_rotulo(agregado: dict, rotulo: str) -> float:
    bloco = agregado["por_rotulo"].get(rotulo)
    if not bloco or bloco.get("f1") is None:
        return 0.0
    return float(bloco["f1"])


def splits_do_recorte(entrada: Path) -> dict[str, Path]:
    pasta = entrada.parent
    nomes = {
        "train": ("base_train.jsonl", "train.jsonl"),
        "validation": ("base_validation.jsonl", "validation.jsonl"),
    }
    achados = {"test": entrada}
    faltam = []
    if not entrada.is_file():
        faltam.append("test")
    for nome, opcoes in nomes.items():
        caminho = next((pasta / opcao for opcao in opcoes if (pasta / opcao).is_file()), None)
        if caminho is None:
            faltam.append(nome)
        else:
            achados[nome] = caminho
    if faltam:
        raise SystemExit(
            "O relatório precisa dos três splits ao lado da entrada. "
            f"Ausentes: {', '.join(faltam)}."
        )
    return achados


def _rotulos_modelo(id2label: dict) -> list[str]:
    if not id2label:
        raise SystemExit("A cabeça não publica id2label.")
    indices = sorted(id2label)
    if indices != list(range(len(indices))):
        raise SystemExit("id2label não é contíguo a partir de 0.")
    rotulos = [id2label[indice] for indice in indices]
    if "O" not in rotulos:
        raise SystemExit("A cabeça não publica o rótulo O.")
    return rotulos


def _ordem_rotulos(rotulos_modelo: list[str], ouro: list[list[str]]) -> list[str]:
    ordem = ["O"]
    vistos = {"O"}
    for nome in rotulos_modelo:
        if nome not in vistos:
            ordem.append(nome)
            vistos.add(nome)
    for sequencia in ouro:
        for tag in sequencia:
            if tag not in vistos:
                ordem.append(tag)
                vistos.add(tag)
    return ordem


def _ampliar(distribuicao: list[float], rotulos_modelo: list[str], indice: dict[str, int]) -> list[float] | None:
    vetor = [0.0] * len(indice)
    for posicao, valor in enumerate(distribuicao):
        vetor[indice[rotulos_modelo[posicao]]] += float(valor)
    total = sum(vetor)
    if total <= 0.0:
        return None
    if abs(total - 1.0) > 1e-3:
        vetor = [valor / total for valor in vetor]
    return vetor


def _carregar(nome: str, backend: str):
    from transformers import AutoModelForTokenClassification

    try:
        return AutoModelForTokenClassification.from_pretrained(nome, attn_implementation=backend), backend
    except TypeError:
        if backend == "eager":
            raise
    except ValueError as erro:
        texto = str(erro).lower()
        if backend == "eager" or ("attn" not in texto and "attention" not in texto):
            raise
    return AutoModelForTokenClassification.from_pretrained(nome), "eager"


def _tamanho_checkpoint_mb(modelo, tamanho_mb) -> float:
    config = None
    try:
        from transformers.utils.hub import cached_file

        config = cached_file(modelo.name_or_path, "config.json", local_files_only=True)
    except (OSError, ValueError, TypeError, ImportError):
        config = None
    if config:
        return float(tamanho_mb(Path(config).parent))
    total = sum(int(parametro.numel()) * int(parametro.element_size()) for parametro in modelo.parameters())
    return total / (1024.0 ** 2)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="NER-11 zero-shot LeNER-base no BIOES")
    parser.add_argument("--entrada", type=Path, required=True)
    parser.add_argument("--saida", type=Path, default=None)
    parser.add_argument("--limite", type=int, default=32)
    parser.add_argument("--batch", type=int, default=int(PONTO["batch"]))
    parser.add_argument("--modelo", default=PONTO["modelo"])
    parser.add_argument("--servidor", required=True, choices=("neuron", "demiurgo"))
    parser.add_argument("--executar", action="store_true")
    parser.add_argument("--conferir", action="store_true")
    args = parser.parse_args()
    if args.entrada is not None:
        args.entrada = resolver_entrada(args.entrada)
    exigir_servidor(args.servidor)
    if args.conferir:
        print(json.dumps(conferir(args.entrada), ensure_ascii=False, indent=2))
        return
    if args.servidor == "demiurgo" and args.limite == 0:
        raise SystemExit(
            "No Demiurgo use --limite. O base_test inteiro roda no Neuron (192.168.15.15, RTX 5060 Ti)."
        )
    if args.saida is None:
        raise SystemExit("Informe --saida. As predições ficam nesse diretório, fora de docs/.")

    registro = dict(PONTO)
    registro.update(
        {
            "entrada": str(args.entrada),
            "limite": args.limite,
            "batch": args.batch,
            "modelo": args.modelo,
            "servidor": args.servidor,
        }
    )
    gravar(args.saida, registro)
    if not args.executar:
        print("Protocolo gravado. A inferência roda com --executar. O arquivo inteiro pede --servidor neuron e --limite 0.")
        return

    relatorio_completo = args.limite == 0
    if relatorio_completo:
        splits_do_recorte(args.entrada)

    try:
        import torch
        from transformers import AutoTokenizer
    except ImportError:
        raise SystemExit("Precisa de torch e transformers. No Demiurgo o interpretador do sistema pode não ter essa pilha.")
    if not torch.cuda.is_available() and relatorio_completo:
        raise SystemExit("Sem CUDA, mantenha um --limite. O teste inteiro não roda em CPU.")

    precisao = "fp32"
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        precisao = "bf16"
    backend_pedido = "sdpa" if torch.cuda.is_available() else "eager"
    tokenizer = AutoTokenizer.from_pretrained(args.modelo, use_fast=True)
    modelo, backend = _carregar(args.modelo, backend_pedido)
    modelo.requires_grad_(False)
    modelo.eval()
    if torch.cuda.is_available():
        if precisao == "bf16":
            modelo.to(device="cuda", dtype=torch.bfloat16)
        else:
            modelo.to("cuda")

    manifesto = None
    if relatorio_completo:
        from telemetria import (  # noqa: E402
            ManifestoExperimento,
            RelatorioInvalido,
            avaliar_sequencias,
            contar_parametros,
            etapa_cpt,
            etapa_finetune_ausente,
            ler_pico_vram_mb,
            medir_latencia,
            perfil_dataset,
            tamanho_mb,
        )

        def tokenizar(texto: str) -> list[int]:
            ids = tokenizer(texto, add_special_tokens=False, truncation=False)["input_ids"]
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            return [int(valor) for valor in ids]

        manifesto = ManifestoExperimento.abrir(
            experiment_id="NER-11",
            experiment_group="zeroshot",
            random_seed=SEMENTE,
            notes=(
                f"NER-11 zero-shot de {args.modelo} no {args.servidor}. "
                "A cabeça não é ajustada. O ouro BIOES não é mapeado para papel PJe. "
                "A transição auditada é a BIO da cabeça. O pico de VRAM é o da inferência."
            ),
            precision_mode=precisao,
            attention_backend=backend,
            raiz_git=RAIZ,
        )
        manifesto.definir_dataset(
            perfil_dataset(
                splits_do_recorte(args.entrada),
                dataset_name="bioes_menor",
                tagging_scheme="BIOES",
                tokenizer_name_or_path=args.modelo,
                vocab_size=int(tokenizer.vocab_size),
                max_seq_length=int(PONTO["max_length"]),
                sliding_window_stride=int(PONTO["stride"]),
                sampling_method="recorte_bioes_menor",
                bucketing="sem_balde",
                deduplication="nenhuma",
                tokenizar=tokenizar,
            )
        )
        manifesto.definir_treino(
            etapa_cpt(enabled=False, base_model="", objective="MLM"),
            etapa_finetune_ausente(task="token_classification_ner", head_architecture="Linear"),
        )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    pares = []
    pares_lener = []
    acerto_ouro = acerto_pred = total_ouro = total_pred = 0
    sem_par = 0
    rotulos_previstos: Counter = Counter()
    ouros_tag: list[list[str]] = []
    preds_tag: list[list[str]] = []
    probs_tag: list[list[list[float]]] = []
    comprimentos: list[int] = []
    textos: list[str] = []
    unk = 0
    palavras = 0
    alinhou = True
    id2label = _id2label(modelo)
    rotulos_modelo = _rotulos_modelo(id2label) if relatorio_completo else []
    unk_id = getattr(tokenizer, "unk_token_id", None)
    try:
        args.saida.mkdir(parents=True, exist_ok=True)
    except OSError as erro:
        raise SystemExit(f"Não criei {args.saida}: {erro}") from erro
    destino = args.saida / "predicoes.jsonl"
    origem = abrir_leitura(args.entrada)
    try:
        saida = destino.open("w", encoding="utf-8")
    except OSError as erro:
        origem.close()
        raise SystemExit(f"Não abri {destino} para escrita: {erro}") from erro
    with origem, saida:
        for linha in origem:
            linha = linha.strip()
            if not linha:
                continue
            registro_in = json.loads(linha)
            tokens = registro_in.get("tokens")
            tags = registro_in.get("ner_tags")
            if not isinstance(tokens, list) or not isinstance(tags, list) or len(tokens) != len(tags):
                continue
            if not tokens:
                continue
            texto, pecas = intervalos(tokens)
            _, ouro, _quebras = texto_e_spans(tokens, tags)
            predito, janelas = _frente(
                modelo,
                tokenizer,
                texto,
                int(PONTO["max_length"]),
                int(PONTO["stride"]),
                args.batch,
                relatorio_completo,
            )
            if relatorio_completo:
                textos.append(texto)
                alinhado = escolher_por_palavra(pecas, janelas, rotulos_modelo, unk_id)
                if alinhado is None:
                    alinhou = False
                else:
                    tags_pred, dists, n_unk = alinhado
                    ouros_tag.append([str(tag) for tag in tags])
                    preds_tag.append(tags_pred)
                    probs_tag.append(dists)
                    comprimentos.append(len(tokens))
                    unk += n_unk
                    palavras += len(tokens)
            for span in predito:
                rotulos_previstos[span["label"]] += 1
            pares.append((ouro, predito))
            mapeado, faltou = ouro_lener(ouro)
            sem_par += faltou
            pares_lener.append((mapeado, predito))
            mencao = recall_mencao(ouro, predito)
            acerto_ouro += mencao["acerto_ouro"]
            acerto_pred += mencao["acerto_pred"]
            total_ouro += mencao["ouro"]
            total_pred += mencao["pred"]
            saida.write(
                json.dumps(
                    {
                        "id": registro_in.get("id"),
                        "vista": "documento",
                        "spans": ouro,
                        "spans_pred": predito,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if args.limite and len(pares) >= args.limite:
                break

    precisao_mencao = acerto_pred / total_pred if total_pred else 0.0
    recall = acerto_ouro / total_ouro if total_ouro else 0.0
    f1_overlap = (2 * precisao_mencao * recall / (precisao_mencao + recall)) if precisao_mencao + recall else 0.0
    papel = agregar_por_rotulo(pares)
    f1_pje = papel["micro_todos"]["f1"]
    f1_lener = f1_spans(
        [span for ouro, _ in pares_lener for span in ouro],
        [span for _, predito in pares_lener for span in predito],
    )["f1"]
    f1_exato = f1_spans(
        sem_rotulo([span for ouro, _ in pares for span in ouro]),
        sem_rotulo([span for _, predito in pares for span in predito]),
    )["f1"]
    relatorio = {
        "documentos": len(pares),
        "modelo": args.modelo,
        "servidor": args.servidor,
        "batch": args.batch,
        "dtype": "bfloat16" if precisao == "bf16" else "float32",
        "do_lower_case": bool(getattr(tokenizer, "do_lower_case", False)),
        "id2label": id2label,
        "mencao_overlap": {
            "precisao": precisao_mencao,
            "recall": recall,
            "f1": f1_overlap,
            "ouro": total_ouro,
            "pred": total_pred,
        },
        "f1_mencao_exact": f1_exato,
        "f1_lener": f1_lener,
        "sem_par_lener": sem_par,
        "f1_pje": f1_pje,
        "papel": papel,
        "rotulos_previstos": dict(rotulos_previstos),
    }
    nome = "metricas.json" if relatorio_completo else "sonda.json"
    (args.saida / nome).write_text(json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    resumo = {
        "documentos": len(pares),
        "recall_mencao_overlap": recall,
        "f1_mencao_exact": f1_exato or 0.0,
        "f1_lener": f1_lener or 0.0,
        "f1_pje": f1_pje or 0.0,
        "f1_polo_ativo": _f1_rotulo(papel, "POLO_ATIVO"),
        "f1_advogado": _f1_rotulo(papel, "ADVOGADO"),
        "f1_magistrado": _f1_rotulo(papel, "MAGISTRADO"),
        "batch": args.batch,
        "dtype": "bfloat16" if precisao == "bf16" else "float32",
        "servidor": args.servidor,
    }
    print(json.dumps(resumo, ensure_ascii=False, indent=2))
    if not relatorio_completo:
        print("Sonda gravada em sonda.json. O jsonl de retorno só recebe métrica com --limite 0.")
        return

    registro["fase"] = "resultado"
    registro["metricas"] = {
        "documentos": resumo["documentos"],
        "recall_mencao_overlap": resumo["recall_mencao_overlap"],
        "f1_mencao_exact": resumo["f1_mencao_exact"],
        "f1_lener": resumo["f1_lener"],
        "f1_pje": resumo["f1_pje"],
        "f1_polo_ativo": resumo["f1_polo_ativo"],
        "f1_advogado": resumo["f1_advogado"],
        "f1_magistrado": resumo["f1_magistrado"],
    }
    gravar(args.saida, registro)
    if not alinhou or not ouros_tag or palavras == 0:
        raise SystemExit(
            "O ouro BIOES reconstruído não coube na grade de subtokens. "
            "experiment_report.json não foi gravado."
        )
    ordem = _ordem_rotulos(rotulos_modelo, ouros_tag)
    indice = {nome: posicao for posicao, nome in enumerate(ordem)}
    probs_amplas = []
    for documento in probs_tag:
        convertido = []
        for distribuicao in documento:
            vetor = _ampliar(distribuicao, rotulos_modelo, indice)
            if vetor is None:
                raise SystemExit("A softmax da cabeça não formou distribuição. experiment_report.json não foi gravado.")
            convertido.append(vetor)
        probs_amplas.append(convertido)
    try:
        bloco = avaliar_sequencias(
            ouros_tag,
            preds_tag,
            probs_amplas,
            ordem,
            esquema="BIO",
            oov_unk_token_rate_test=unk / palavras,
            comprimentos=comprimentos,
        )
    except RelatorioInvalido as erro:
        raise SystemExit(f"A avaliação de span não entrou no relatório.\n{erro}")
    medicao = medir_latencia(
        lambda texto: prever(modelo, tokenizer, texto, int(PONTO["max_length"]), int(PONTO["stride"]), 1),
        textos,
        aquecimento=1,
    )
    alocada, reservada = ler_pico_vram_mb()
    total_parametros, treinaveis = contar_parametros(modelo)
    manifesto.registrar_eficiencia(
        peak_vram_allocated_mb=alocada,
        peak_vram_reserved_mb=reservada,
        avg_tokens_per_second=None,
        avg_samples_per_second=None,
        total_tflops_estimated=None,
        energy_consumption_kwh_est=None,
    )
    manifesto.registrar_inferencia(
        medicao,
        model_disk_size_mb=_tamanho_checkpoint_mb(modelo, tamanho_mb),
        total_parameters=total_parametros,
        trainable_parameters=treinaveis,
    )
    manifesto.registrar_avaliacao(bloco)
    destino_relatorio = args.saida / "experiment_report.json"
    try:
        manifesto.persistir(destino_relatorio)
    except RelatorioInvalido as erro:
        raise SystemExit(f"experiment_report.json não foi gravado.\n{erro}")
    print(destino_relatorio)


if __name__ == "__main__":
    main()
