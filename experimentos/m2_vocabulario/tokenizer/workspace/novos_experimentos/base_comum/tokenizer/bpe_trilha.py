"""Acréscimo de termos ao BPE que o Qwen ou a RoBERTa já tem.

Não troca o tokenizer pelo WordPiece do PJe e não chama o experimento 03
nem o 05. A fertilidade do portão compara o BPE estendido com o BPE original
do mesmo modelo, no held-out. A cópia de embeddings só roda com --executar,
no servidor 192.168.15.15.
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
            from _comum.hosts import adiado as _adiado, deposito as _deposito
            return _deposito, _adiado
    raise SystemExit("Defina a variável TCC_DEPOSITO.")

def deposito(*partes):
    return _ligar_tcc()[0](*partes)

def adiado(fabrica):
    return _ligar_tcc()[1](fabrica)

import os

import json
import re
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from protocolo import gravar, recusar_acervo_completo, recusar_treino_no_demiurgo  # noqa: E402

def _bases_deposito() -> tuple[str, ...]:
    return (str(deposito("m2_vocabulario", "tokenizer")),)
PROTEGIDAS = {"vocab_bertimbau", "wordpiece_pje", "stj_wordpiece_pje"}
ARQUIVOS_RAIZ = {"fertilidade.json", "fertilidade_pos_retreino.json", "protocolo.json"}
BLOQUEIOS_SAIDA = (
    "datasets_experimentos",
    "checkpoints_tcc",
    "/volume/sdb2",
    "dados_integracao",
)
MODELOS_RAIZ = (
    "neuralmind/bert-base-portuguese-cased",
    "stjiris/bert-large-portuguese-cased-legal-mlm",
    "Qwen/Qwen3-4B-Base", #"Qwen/Qwen2.5-1.5B-Instruct",
    "rdenadai/BR_BERTo",
)
MARCAS = (
    "[CABECALHO]",
    "[/CABECALHO]",
    "[CORPO]",
    "[/CORPO]",
    "[ASSINATURA_RODAPE]",
    "[/ASSINATURA_RODAPE]",
)
MIN_CONTAGEM = 20
MAX_NOVOS = 4000
TETO_NOVOS = 5000
_CNJ_FORMATADO = re.compile(r"^\d{7}-\d{2}\.\d{4}\.\d\.\d{2}\.\d{4}$")
_CNJ_DIGITOS = re.compile(r"^\d{15,20}$")


def _normalizar(caminho: Path) -> str:
    partes: list[str] = []
    for parte in caminho.as_posix().split("/"):
        if parte in ("", "."):
            continue
        if parte == "..":
            if partes:
                partes.pop()
            continue
        partes.append(parte)
    return "/" + "/".join(partes)


def _deposito_de(texto: str) -> str | None:
    for base in _bases_deposito():
        if texto == base or texto.startswith(base + "/"):
            return base
    return None


def recusar_saida(saida: Path) -> None:
    if not saida.is_absolute():
        raise SystemExit(
            "A saída é um caminho absoluto numa subpasta nova de "
            "resumo_experimentos/base_comum/tokenizer/."
        )
    texto = _normalizar(saida)
    if any(bloqueio in texto for bloqueio in BLOQUEIOS_SAIDA):
        raise SystemExit(
            "A saída desta trilha fica no depósito do tokenizer. "
            "Não aponta para datasets_experimentos nem para checkpoint."
        )
    base = _deposito_de(texto)
    if base is None or texto == base:
        raise SystemExit(
            "Use uma subpasta nova. A raiz do tokenizer já tem fertilidade.json, "
            "fertilidade_pos_retreino.json e protocolo.json."
        )
    partes = [parte for parte in texto[len(base) + 1 :].split("/") if parte]
    if not partes or partes[0] in ARQUIVOS_RAIZ or any(parte in PROTEGIDAS for parte in partes):
        raise SystemExit(
            "Não regrave vocab_bertimbau/, wordpiece_pje/, stj_wordpiece_pje/ "
            "nem os json da raiz."
        )


def recusar_wordpiece(nome: str) -> None:
    texto = nome.replace("\\", "/")
    if (
        texto.endswith("vocab.txt")
        or "/wordpiece_pje" in texto
        or texto.endswith("wordpiece_pje")
        or "/stj_wordpiece_pje" in texto
        or texto.endswith("stj_wordpiece_pje")
        or "/vocab_bertimbau" in texto
        or texto.endswith("vocab_bertimbau")
    ):
        raise SystemExit(
            "O vocab.txt do WordPiece PJe não é o BPE deste modelo. "
            "Os ids não coincidem e o marcador de espaço não é ##."
        )


def listar_txt(origem: Path) -> list[Path]:
    diretos = sorted(caminho for caminho in origem.glob("*.txt") if caminho.is_file())
    if diretos:
        return diretos
    achados: list[Path] = []
    for filho in sorted(origem.iterdir()):
        if filho.is_dir():
            achados.extend(sorted(neto for neto in filho.glob("*.txt") if neto.is_file()))
    return achados


def carregar_ids(caminho: Path | None) -> set[str] | None:
    if caminho is None:
        return None
    if not caminho.is_file():
        raise SystemExit(f"ids_treino.json inexistente: {caminho}")
    bruto = json.loads(caminho.read_text(encoding="utf-8"))
    if isinstance(bruto, dict):
        bruto = bruto.get("ids") or bruto.get("ids_treino")
    if not isinstance(bruto, list) or not bruto:
        raise SystemExit("ids_treino.json precisa ser uma lista não vazia de stems.")
    return {Path(str(item)).stem for item in bruto}


def selecionar(arquivos: list[Path], ids: set[str] | None, limite: int) -> tuple[list[Path], int]:
    if ids:
        medir = [caminho for caminho in arquivos if caminho.stem not in ids]
        excluidos = len(arquivos) - len(medir)
    else:
        medir = list(arquivos)
        excluidos = 0
    if not medir:
        raise SystemExit("Nenhum documento ficou fora de ids_treino.json.")
    if limite > 0:
        medir = medir[:limite]
    return medir, excluidos


def fertilidade_de(tokenizer, texto: str) -> tuple[int, int]:
    palavras = [pedaço for pedaço in texto.split() if pedaço]
    if not palavras:
        return 0, 0
    ids = tokenizer(texto, add_special_tokens=False, truncation=False)["input_ids"]
    return len(palavras), len(ids)


def _eh_fertilidade_da_raiz(caminho: Path) -> bool:
    texto = _normalizar(caminho)
    return texto.endswith("/base_comum/tokenizer/fertilidade.json") or texto.endswith(
        "/base_comum/tokenizer/fertilidade_pos_retreino.json"
    )


def ler_taxa_referencia(caminho: Path, modelo: str) -> float:
    if _eh_fertilidade_da_raiz(caminho):
        raise SystemExit(
            "fertilidade.json da raiz compara outro tokenizer. "
            "A queda usa a fertilidade do BPE original deste modelo."
        )
    bruto = json.loads(caminho.read_text(encoding="utf-8"))
    if not isinstance(bruto, dict) or "modelo" not in bruto:
        raise SystemExit(
            "A referência não é a fertilidade deste ponto. "
            "Um arquivo com uma chave por modelo não serve de portão."
        )
    if any(chave in bruto for chave in MODELOS_RAIZ) and isinstance(bruto.get(modelo), dict):
        raise SystemExit(
            "A referência ainda está no formato da amostra que compara modelos. "
            "O portão é o BPE estendido contra o BPE original deste modelo."
        )
    if bruto.get("modelo") != modelo:
        raise SystemExit("A referência é de outro modelo.")
    if bruto.get("estendido"):
        raise SystemExit("A referência precisa ser o BPE original, antes do acréscimo.")
    taxa = bruto.get("tokens_por_palavra")
    if not isinstance(taxa, (int, float)) or float(taxa) <= 0:
        raise SystemExit("A referência não tem tokens_por_palavra.")
    return float(taxa)


def conferir_mesmos_documentos(referencia: Path, stems: list[str]) -> None:
    sidecar = referencia.parent / "ids_medidos.json"
    if not sidecar.is_file():
        raise SystemExit(
            "A referência não tem ids_medidos.json. "
            "Rode antes a fertilidade do BPE original deste modelo."
        )
    esperado = json.loads(sidecar.read_text(encoding="utf-8"))
    if esperado != stems:
        raise SystemExit(
            "A medida posterior usa outros documentos. "
            "Repita com os mesmos --textos, --limite e --ids-treino da referência."
        )


def _classe_local(pasta: Path) -> str:
    partes: list[str] = []
    tok = pasta / "tokenizer_config.json"
    if tok.is_file():
        partes.append(str(json.loads(tok.read_text(encoding="utf-8")).get("tokenizer_class", "")))
    cfg = pasta / "config.json"
    if cfg.is_file():
        partes.append(str(json.loads(cfg.read_text(encoding="utf-8")).get("model_type", "")))
    if not partes:
        raise SystemExit("O diretório local não tem tokenizer_config.json deste BPE.")
    return " ".join(partes)


def resolver_tokenizer(pedido: str, ponto: dict) -> str:
    if pedido == ponto["modelo"]:
        return pedido
    recusar_wordpiece(pedido)
    pasta = Path(pedido)
    if not pasta.is_dir():
        raise SystemExit(f"Um modelo por ponto. O id deste ponto é {ponto['modelo']}.")
    recusar_saida(pasta)
    classe = _classe_local(pasta)
    if ponto["classe_tokenizer"].casefold() not in classe.casefold():
        raise SystemExit(
            "O diretório local não é o BPE deste modelo. "
            "Não carregue o WordPiece nem o tokenizer do outro ponto."
        )
    if (pasta / "termos_adicionados.json").is_file():
        return pedido
    raise SystemExit(
        "O diretório local deste ponto é o BPE estendido, com termos_adicionados.json. "
        "O BPE original entra pelo id do modelo."
    )


def eh_marca(termo: str) -> bool:
    texto = termo.strip()
    return texto in MARCAS or any(marca in texto for marca in MARCAS)


def eh_numero_cnj(termo: str) -> bool:
    texto = termo.strip()
    if _CNJ_FORMATADO.fullmatch(texto) or _CNJ_DIGITOS.fullmatch(texto):
        return True
    if re.search(r"[A-Za-zÀ-ÿ]", texto):
        return False
    digitos = re.sub(r"\D", "", texto)
    return len(digitos) >= 15


def ids_da_string(tokenizer, termo: str) -> list[int]:
    ids = [int(indice) for indice in tokenizer.encode(termo, add_special_tokens=False)]
    unk = getattr(tokenizer, "unk_token_id", None)
    if unk is None:
        return ids
    return [indice for indice in ids if indice != unk]


def ja_e_token_unico(tokenizer, termo: str) -> bool:
    return len(ids_da_string(tokenizer, termo)) == 1


def promover_termos(bruto: dict, min_contagem: int, max_novos: int) -> list[tuple[str, int]]:
    if min_contagem < MIN_CONTAGEM:
        raise SystemExit(
            "O limiar que promove termo é 20 ocorrências. Hapax de número CNJ não entra."
        )
    if not 1 <= max_novos <= TETO_NOVOS:
        raise SystemExit("O acréscimo fica entre 1 e 5.000 termos. O padrão é 4.000.")
    escolhidos: list[tuple[str, int]] = []
    vistos: set[str] = set()
    for item in bruto.get("candidatos_frequentes", []):
        termo = str(item["termo"]).strip()
        contagem = int(item["contagem"])
        if termo in vistos or contagem < min_contagem or eh_marca(termo) or eh_numero_cnj(termo):
            continue
        vistos.add(termo)
        escolhidos.append((termo, contagem))
        if len(escolhidos) >= max_novos:
            break
    return escolhidos


def _carregar_tokenizer(nome: str, classe: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(nome, use_fast=True)
    if classe.casefold() not in type(tokenizer).__name__.casefold():
        raise SystemExit(
            f"O tokenizer carregado é {type(tokenizer).__name__}, não o BPE {classe} deste ponto."
        )
    return tokenizer


def executar_fertilidade(ponto: dict) -> None:
    import argparse

    parser = argparse.ArgumentParser(description=f"{ponto['id']} fertilidade do BPE")
    parser.add_argument("--textos", type=Path, required=True)
    parser.add_argument(
        "--saida",
        type=Path,
        required=True,
        help=(
            "Subpasta nova em "
            "$TCC_REPO/resumo_experimentos/base_comum/tokenizer/"
        ),
    )
    parser.add_argument("--limite", type=int, default=20000)
    parser.add_argument("--tokenizer", default=ponto["modelo"])
    parser.add_argument("--ids-treino", type=Path, default=None)
    parser.add_argument(
        "--referencia",
        type=Path,
        default=None,
        help="fertilidade.json do BPE original deste mesmo modelo.",
    )
    parser.add_argument("--confirmar", action="store_true")
    parser.add_argument("--executar", action="store_true")
    args = parser.parse_args()
    if args.limite <= 0 and not args.confirmar:
        raise SystemExit(
            "Sem --limite o cálculo lê o acervo. Isso não faz parte desta ativação."
        )
    if not args.textos.is_dir():
        raise SystemExit(f"Pasta de textos inexistente: {args.textos}")
    recusar_acervo_completo(args.textos)
    recusar_saida(args.saida)
    if args.referencia is not None and _eh_fertilidade_da_raiz(args.referencia):
        raise SystemExit(
            "Não use a fertilidade.json da raiz como --referencia. "
            "A taxa contra o BERTimbau não é a queda do BPE estendido."
        )
    tokenizer_nome = resolver_tokenizer(args.tokenizer, ponto)
    pasta_tokenizer = Path(tokenizer_nome)
    estendido = pasta_tokenizer.is_dir() and (pasta_tokenizer / "termos_adicionados.json").is_file()
    if estendido and args.referencia is None:
        raise SystemExit(
            "Esta pasta é o BPE estendido. A taxa original sai de outro --saida. "
            "A queda pede --referencia com a fertilidade do BPE original deste modelo."
        )
    if not estendido and args.referencia is not None:
        raise SystemExit(
            "A queda mede o BPE estendido. Passe --tokenizer na pasta do acréscimo "
            "e --referencia na fertilidade do BPE original."
        )
    taxa_referencia = None
    if args.referencia is not None:
        taxa_referencia = ler_taxa_referencia(args.referencia, ponto["modelo"])
    if args.ids_treino is not None:
        carregar_ids(args.ids_treino)
    registro = dict(ponto)
    registro.update(
        {
            "textos": str(args.textos),
            "limite": args.limite,
            "tokenizer": tokenizer_nome,
            "ids_treino": str(args.ids_treino) if args.ids_treino else None,
            "referencia": str(args.referencia) if args.referencia else None,
            "estendido": estendido,
        }
    )
    gravar(args.saida, registro)
    if not args.executar:
        print("Protocolo gravado. O cálculo roda com --executar no servidor 192.168.15.15.")
        return
    ids = carregar_ids(args.ids_treino)
    arquivos = listar_txt(args.textos)
    medir, excluidos = selecionar(arquivos, ids, args.limite)
    stems = [caminho.stem for caminho in medir]
    held_out = ids is not None and excluidos > 0 and len(medir) > 0
    if args.referencia is not None:
        conferir_mesmos_documentos(args.referencia, stems)
    try:
        tokenizer = _carregar_tokenizer(tokenizer_nome, ponto["classe_tokenizer"])
    except ImportError:
        raise SystemExit(
            "transformers não está instalado neste interpretador. "
            "Rode este cálculo no servidor de treino (192.168.15.15)."
        )
    palavras = tokens = 0
    for caminho in medir:
        texto = caminho.read_text(encoding="utf-8", errors="replace")
        n_palavras, n_tokens = fertilidade_de(tokenizer, texto)
        palavras += n_palavras
        tokens += n_tokens
    taxa = round(tokens / palavras, 4) if palavras else None
    if taxa is None:
        raise SystemExit("Os documentos medidos não têm palavras.")
    relatorio = {
        "id": ponto["id"],
        "modelo": ponto["modelo"],
        "tokenizer": tokenizer_nome,
        "estendido": estendido,
        "held_out": held_out,
        "documentos": len(medir),
        "excluidos": excluidos,
        "palavras": palavras,
        "tokens": tokens,
        "tokens_por_palavra": taxa,
        "ids_treino": str(args.ids_treino) if args.ids_treino else None,
    }
    metricas: dict[str, float | int] = {"documentos": len(medir), "palavras": palavras}
    if estendido:
        metricas[ponto["chave_taxa_estendida"]] = taxa
        if held_out and taxa_referencia is not None:
            queda = round((taxa_referencia - taxa) / taxa_referencia, 4)
            relatorio[ponto["chave_queda"]] = queda
            relatorio["tokens_por_palavra_referencia"] = round(taxa_referencia, 4)
            metricas[ponto["chave_queda"]] = queda
        else:
            print(
                "Sem held-out a queda não entra no portão. "
                "O juízo continua pendente até medir fora de ids_treino.json."
            )
    else:
        metricas[ponto["chave_taxa"]] = taxa
    args.saida.mkdir(parents=True, exist_ok=True)
    (args.saida / "ids_medidos.json").write_text(
        json.dumps(stems, ensure_ascii=False),
        encoding="utf-8",
    )
    (args.saida / "fertilidade.json").write_text(
        json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    registro["fase"] = "resultado"
    registro["metricas"] = metricas
    registro["documentos"] = len(medir)
    gravar(args.saida, registro)
    print(json.dumps({"documentos": len(medir), "held_out": held_out, "saida": str(args.saida)}, ensure_ascii=False))


def _inicializar_linhas(
    modelo,
    tokenizer,
    peso_antigo,
    pares: list[tuple[str, list[int]]],
    n_antes: int,
) -> None:
    import torch

    modelo.resize_token_embeddings(len(tokenizer))
    destino = modelo.get_input_embeddings().weight
    with torch.no_grad():
        for termo, ids in pares:
            if not ids:
                raise SystemExit(f"{termo} não tem ids para a média.")
            indice = int(tokenizer.convert_tokens_to_ids(termo))
            unk = tokenizer.unk_token_id
            # O Qwen deixa a matriz mais alta que o tokenizer. O id novo
            # começa em len(tokenizer) e pode cair nessa reserva, que não
            # é peça treinada. A comparação com a altura da matriz recusava
            # esse id e apagava a gravação.
            if indice < n_antes or indice >= destino.shape[0] or (unk is not None and indice == unk):
                raise SystemExit(
                    f"O id {indice} de {termo} não é uma linha nova deste BPE "
                    f"(o tokenizer tinha {n_antes} peças). Nada foi gravado."
                )
            if any(peca < 0 or peca >= peso_antigo.shape[0] for peca in ids):
                raise SystemExit(f"A média de {termo} usaria um id fora do BPE antigo.")
            depois = ids_da_string(tokenizer, termo)
            if depois != [indice]:
                raise SystemExit(f"{termo} não ficou como token único depois do acréscimo.")
            vetor = peso_antigo[ids].float().mean(dim=0)
            destino[indice] = vetor.to(dtype=destino.dtype)
            saida = modelo.get_output_embeddings()
            if saida is not None and saida.weight.data_ptr() != destino.data_ptr():
                if indice < saida.weight.shape[0] and saida.weight.shape[-1] == destino.shape[-1]:
                    saida.weight[indice] = vetor.to(dtype=saida.weight.dtype)


def executar_acrescimo(ponto: dict) -> None:
    import argparse

    parser = argparse.ArgumentParser(description=f"{ponto['id']} acréscimo ao BPE")
    parser.add_argument("--candidatos", type=Path, required=True)
    parser.add_argument(
        "--saida",
        type=Path,
        required=True,
        help=(
            "Subpasta nova em "
            "$TCC_REPO/resumo_experimentos/base_comum/tokenizer/"
        ),
    )
    parser.add_argument("--max-novos", type=int, default=MAX_NOVOS)
    parser.add_argument("--min-contagem", type=int, default=MIN_CONTAGEM)
    parser.add_argument("--confirmar", action="store_true")
    parser.add_argument("--executar", action="store_true")
    args = parser.parse_args()
    if not args.confirmar:
        raise SystemExit(
            "O acréscimo grava o tokenizer estendido e não passa o portão. "
            "A taxa do BPE original contra o BERTimbau não autoriza este passo. "
            "Repita com --confirmar para gravar. O treino das linhas novas continua "
            "bloqueado até a fertilidade posterior, no held-out, cair pelo menos 0,10 "
            "contra o BPE original deste modelo."
        )
    if args.min_contagem < MIN_CONTAGEM:
        raise SystemExit(
            "O limiar que promove termo é 20 ocorrências. Hapax de número CNJ não entra."
        )
    if not 1 <= args.max_novos <= TETO_NOVOS:
        raise SystemExit("O acréscimo fica entre 1 e 5.000 termos. O padrão é 4.000.")
    recusar_saida(args.saida)
    recusar_wordpiece(str(args.saida))
    recusar_wordpiece(ponto["modelo"])
    if not args.candidatos.is_file():
        raise SystemExit(f"Candidatos inexistentes: {args.candidatos}")
    registro = dict(ponto)
    registro.update(
        {
            "modelo": ponto["modelo"],
            "candidatos": str(args.candidatos),
            "saida": str(args.saida),
            "max_novos": args.max_novos,
            "min_contagem": args.min_contagem,
            "marcas_secao": False,
        }
    )
    gravar(args.saida, registro)
    if not args.executar:
        print(
            "Protocolo gravado. A cópia das linhas novas roda com --executar "
            "no servidor 192.168.15.15. O portão continua sendo a fertilidade posterior."
        )
        return
    recusar_treino_no_demiurgo()
    try:
        import torch
        from tokenizers import AddedToken
        from transformers import AutoModel
    except ImportError:
        raise SystemExit("Rode no servidor de treino, com torch, tokenizers e transformers.")
    bruto = json.loads(args.candidatos.read_text(encoding="utf-8"))
    candidatos = promover_termos(bruto, args.min_contagem, args.max_novos)
    tokenizer = _carregar_tokenizer(ponto["modelo"], ponto["classe_tokenizer"])
    modelo = AutoModel.from_pretrained(ponto["modelo"], torch_dtype=torch.bfloat16)
    peso = modelo.get_input_embeddings().weight.detach().clone()
    pares: list[tuple[str, list[int]]] = []
    ja_eram = sem_ids = 0
    escolhidos: list[dict] = []
    for termo, contagem in candidatos:
        if eh_marca(termo) or eh_numero_cnj(termo):
            continue
        ids = ids_da_string(tokenizer, termo)
        if len(ids) == 1:
            ja_eram += 1
            continue
        if not ids:
            sem_ids += 1
            continue
        pares.append((termo, ids))
        escolhidos.append({"termo": termo, "contagem": contagem, "n_ids": len(ids)})
    if not pares:
        registro["fase"] = "resultado"
        registro["metricas"] = {"novos": 0, "ja_eram_token": ja_eram, "pulados_sem_ids": sem_ids}
        registro["novos"] = 0
        gravar(args.saida, registro)
        raise SystemExit("Nenhuma string nova: todas já eram um token único neste BPE ou não tinham ids.")
    pecas = [AddedToken(termo, normalized=False, special=False) for termo, _ids in pares]
    n_antes = len(tokenizer)
    adicionados = int(tokenizer.add_tokens(pecas))
    if adicionados != len(pares):
        raise SystemExit(
            f"O BPE aceitou {adicionados} de {len(pares)} strings. Nada foi gravado."
        )
    _inicializar_linhas(modelo, tokenizer, peso, pares, n_antes)
    args.saida.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(args.saida)
    modelo.save_pretrained(args.saida)
    vetores = modelo.get_input_embeddings().weight.detach()
    indices = [int(tokenizer.convert_tokens_to_ids(termo)) for termo, _ids in pares]
    torch.save(
        {"termos": [termo for termo, _ids in pares], "vetores": vetores[indices].cpu()},
        args.saida / "linhas_novas.pt",
    )
    (args.saida / "termos_adicionados.json").write_text(
        json.dumps(
            {
                "modelo": ponto["modelo"],
                "novos": [item["termo"] for item in escolhidos],
                "detalhe": escolhidos,
                "ja_eram_token": ja_eram,
                "pulados_sem_ids": sem_ids,
                "inicializacao": "media_dos_ids",
                "marcas_secao": False,
                "vocab_wordpiece": False,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    registro["fase"] = "resultado"
    registro["metricas"] = {
        "novos": len(pares),
        "ja_eram_token": ja_eram,
        "pulados_sem_ids": sem_ids,
    }
    registro["novos"] = len(pares)
    gravar(args.saida, registro)
    print(json.dumps({"novos": len(pares), "ja_eram_token": ja_eram, "saida": str(args.saida)}, ensure_ascii=False))
