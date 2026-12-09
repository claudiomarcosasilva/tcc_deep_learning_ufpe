"""Gravação de protocolo e lançamento dos pontos de experimento.

Os cinco grupos importam daqui o que é comum: onde está o repositório,
como recusar treino na GPU de 6 GB e como chamar o treinador que já existe
em `scripts_experimentos/` com hiperparâmetros congelados.
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
from pathlib import Path


def _raiz_deste_workspace() -> Path:
    import os
    env = os.environ.get("TCC_REPO", "").strip()
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2]


REPO = _raiz_deste_workspace()
LEGADO = REPO / "scripts_experimentos"


def em_demiurgo() -> bool:
    host = socket.gethostname().split(".")[0].lower()
    if host.startswith("demiurgo"):
        return True
    try:
        ip = socket.gethostbyname(socket.gethostname())
    except OSError:
        ip = ""
    return ip == "192.168.15.27"


def recusar_treino_no_demiurgo() -> None:
    if em_demiurgo():
        raise SystemExit(
            "Este ponto treina na RTX 5060 Ti do Neuron (192.168.15.15). "
            "O Demiurgo-dev tem uma RTX 3060 Laptop de 6 GB e não executa este treino."
        )


def recusar_acervo_completo(caminho: Path) -> None:
    texto = str(caminho)
    if "dados_experimentos_mini" in texto:
        return
    if em_demiurgo() and ("dados_experimentos" in texto or texto.startswith("/datasets")):
        raise SystemExit(
            "No Demiurgo use dados_experimentos_mini. "
            "O passe no acervo de 1.042.000 fica no servidor de treino."
        )


# id do ponto → (fase, experimento, arquivo de retorno)
CADASTRO_RETORNO = {
    "BC-01": ("m2_vocabulario", "tokenizer", "experimento_01"),
    "BC-02": ("m2_vocabulario", "tokenizer", "experimento_02"),
    "BC-03": ("m2_vocabulario", "tokenizer", "experimento_03"),
    "BC-09": ("m2_vocabulario", "tokenizer", "experimento_04"),
    "BC-10": ("m2_vocabulario", "tokenizer", "experimento_05"),
    "BC-11": ("m2_vocabulario", "tokenizer", "experimento_06"),
    "BC-12": ("m2_vocabulario", "tokenizer", "experimento_07"),
    "BC-13": ("m2_vocabulario", "tokenizer", "experimento_08"),
    "BC-14": ("m2_vocabulario", "tokenizer", "experimento_09"),
    "BC-04": ("m3_dapt", "adaptacao", "experimento_01"),
    "BC-05": ("m3_dapt", "adaptacao", "experimento_02"),
    "BC-06": ("m3_dapt", "adaptacao", "experimento_03"),
    "BC-07": ("m3_dapt", "adaptacao", "experimento_04"),
    "BC-15": ("m3_dapt", "adaptacao", "experimento_06"),
    "BC-16": ("m2_dataset", "dataset_creator", "experimento_01"),
    "BC-17": ("m2_dataset", "dataset_creator", "experimento_02"),
    "BC-18": ("m2_dataset", "dataset_creator", "experimento_04"),
    "BC-08": ("transversal", "comutacao", "experimento_01"),
    "NER-01": ("m5_ner", "zeroshot", "experimento_01"),
    "NER-10": ("m5_ner", "zeroshot", "experimento_02"),
    "NER-11": ("m5_ner", "zeroshot", "experimento_03"),
    "NER-12": ("m5_ner", "dataset_bioes_cnj20", "experimento_01"),
    "NER-13": ("m5_ner", "dataset_bioes_cnj20", "experimento_02"),
    "NER-02": ("m5_ner", "finetune", "experimento_01"),
    "NER-03": ("m5_ner", "finetune", "experimento_02"),
    "NER-04": ("m5_ner", "finetune", "experimento_03"),
    "NER-05": ("m5_ner", "finetune", "experimento_04"),
    "NER-14": ("m5_ner", "finetune", "experimento_05"),
    "NER-15": ("m5_ner", "finetune", "experimento_06"),
    "NER-16": ("m5_ner", "finetune", "experimento_07"),
    "NER-17": ("m5_ner", "finetune", "experimento_08"),
    "NER-06": ("m5_ner", "avaliacao", "experimento_01"),
    "NER-07": ("m5_ner", "avaliacao", "experimento_02"),
    "NER-08": ("m5_ner", "avaliacao", "experimento_03"),
    "NER-09": ("m5_ner", "residuo", "experimento_01"),
    "CLS-01": ("m5_classificacao", "familia", "experimento_01"),
    "CLS-02": ("m5_classificacao", "familia", "experimento_02"),
    "CLS-03": ("m5_classificacao", "tipo_fino", "experimento_01"),
    "CLS-04": ("m5_classificacao", "avaliacao", "experimento_01"),
    "SEG-01": ("m5_segmentacao", "fronteira", "experimento_01"),
    "SEG-02": ("m5_segmentacao", "fronteira", "experimento_02"),
    "SEG-03": ("m5_segmentacao", "fronteira", "experimento_03"),
    "SEG-04": ("m5_segmentacao", "fronteira", "experimento_04"),
    "RES-01": ("m5_resumo", "prata", "experimento_01"),
    "RES-02": ("m5_resumo", "prata", "experimento_02"),
    "RES-03": ("m5_resumo", "prata", "experimento_03"),
    "RES-04": ("m5_resumo", "prata", "experimento_04"),
}


def _normalizar_fase(categoria: str, experimento: str) -> tuple[str, str]:
    tabela = {
        ("base_comum", "tokenizer"): ("m2_vocabulario", "tokenizer"),
        ("base_comum", "adaptacao"): ("m3_dapt", "adaptacao"),
        ("base_comum", "dataset_creator"): ("m2_dataset", "dataset_creator"),
        ("base_comum", "dapt_bert"): ("m3_dapt", "dapt_bert"),
        ("base_comum", "dapt_s5_clm"): ("m3_dapt", "dapt_s5_clm"),
        ("base_comum", "comutacao"): ("transversal", "comutacao"),
    }
    if (categoria, experimento) in tabela:
        return tabela[(categoria, experimento)]
    prefixos = {
        "ner": "m5_ner",
        "classificacao": "m5_classificacao",
        "segmentacao": "m5_segmentacao",
        "resumo": "m5_resumo",
    }
    if categoria in prefixos:
        if experimento == "dataset_segmentacao_cnj20":
            experimento = "dataset_cnj20"
        return prefixos[categoria], experimento
    return categoria, experimento


def raiz_retornos() -> Path:
    """Raiz dos jsonl: TCC_DEPOSITO/<fase>/<experimento>/."""
    import os

    valor = os.environ.get("TCC_DEPOSITO", "").strip()
    if not valor:
        raise SystemExit("Defina a variável TCC_DEPOSITO.")
    return Path(valor)


def _metricas_de(ponto: dict) -> dict:
    metricas = {}
    bruto = ponto.get("metricas")
    if isinstance(bruto, dict):
        metricas.update(bruto)
    reservadas = {
        "seed",
        "limite",
        "epochs",
        "batch",
        "accum",
        "lora_r",
        "max_length",
        "lr",
        "vocab_size",
        "min_frequency",
        "min_contagem",
        "max_novos",
        "temperatura",
    }
    for chave, valor in ponto.items():
        if chave in metricas or chave in reservadas:
            continue
        if isinstance(valor, bool) or isinstance(valor, (dict, list)):
            continue
        if isinstance(valor, (int, float)) and chave not in {"executar"}:
            if chave.startswith(("f1_", "taxa_", "recall_", "queda_", "precisao", "acuracia", "documentos", "mantidos", "copiados", "novos", "celulas", "ids_")):
                metricas[chave] = valor
    return metricas


def registrar_retorno(ponto: dict) -> Path | None:
    from datetime import datetime, timezone

    ident = str(ponto.get("id", ""))
    tripla = CADASTRO_RETORNO.get(ident)
    if tripla is None:
        categoria = ponto.get("categoria")
        experimento = ponto.get("experimento")
        arquivo = ponto.get("ponto")
        if not (categoria and experimento and arquivo):
            return None
        tripla = (str(categoria), str(experimento), str(arquivo))
    categoria, experimento, arquivo = tripla
    categoria, experimento = _normalizar_fase(categoria, experimento)
    destino = raiz_retornos() / categoria / experimento / f"{arquivo}.jsonl"
    destino.parent.mkdir(parents=True, exist_ok=True)
    metricas = _metricas_de(ponto)
    fase = ponto.get("fase")
    if fase is None:
        fase = "resultado" if any(chave.startswith(("f1_", "taxa_", "recall_", "queda_")) for chave in metricas) else "protocolo"
    linha = {
        "categoria": categoria,
        "experimento": experimento,
        "ponto": arquivo,
        "id": ident,
        "registrado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fase": fase,
        "metricas": metricas,
        "nome": ponto.get("nome"),
    }
    with destino.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(linha, ensure_ascii=False) + "\n")
    print(destino)
    return destino


def gravar(diretorio: Path, ponto: dict) -> Path:
    diretorio.mkdir(parents=True, exist_ok=True)
    destino = diretorio / "protocolo.json"
    destino.write_text(json.dumps(ponto, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(destino)
    registrar_retorno(ponto)
    return destino


def lancar(script: Path, argumentos: list[str]) -> int:
    comando = [sys.executable, str(script), *argumentos]
    print(" ".join(comando))
    return subprocess.call(comando)


def _parser_treino(ponto: dict) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"{ponto['id']} — {ponto['nome']}")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--executar", action="store_true")
    parser.add_argument("--limite", type=int, default=0)
    parser.add_argument("--seed", type=int, default=int(ponto.get("seed", 42)))
    parser.add_argument(
        "--confirmar",
        action="store_true",
        help="Exigido quando o ponto é condicional ou o id do modelo ainda precisa de conferência.",
    )
    return parser


def _bloquear_se_condicional(ponto: dict, confirmar: bool) -> None:
    if ponto.get("exige_confirmar") and not confirmar:
        raise SystemExit(
            "Ponto condicional. Leia o relatório e repita com --confirmar "
            "somente quando a condição do protocolo estiver satisfeita."
        )


def executar_finetune_encoder(ponto: dict) -> None:
    parser = _parser_treino(ponto)
    parser.add_argument("--modelo", default=ponto["modelo"], help="Checkpoint local ou id no Hub.")
    args = parser.parse_args()
    if str(args.modelo).startswith("DIRETORIO_"):
        raise SystemExit("Passe --modelo com o diretório do checkpoint, não o marcador do protocolo.")
    _bloquear_se_condicional(ponto, args.confirmar)
    registro = dict(ponto)
    registro["modelo"] = args.modelo
    registro.update(
        {
            "train": str(args.train),
            "validation": str(args.validation),
            "saida": str(args.saida),
            "seed": args.seed,
            "limite": args.limite,
            "executar": args.executar,
        }
    )
    gravar(args.saida, registro)
    if not args.executar:
        print("Protocolo gravado. O treino roda no servidor 192.168.15.15 com --executar.")
        return
    recusar_treino_no_demiurgo()
    script = LEGADO / ponto["script"]
    codigo = lancar(
        script,
        [
            "--modelo",
            args.modelo,
            "--train",
            str(args.train),
            "--validation",
            str(args.validation),
            "--saida",
            str(args.saida),
            "--max-length",
            str(ponto["max_length"]),
            "--epochs",
            str(ponto["epochs"]),
            "--batch",
            str(ponto["batch"]),
            "--accum",
            str(ponto["accum"]),
            "--lr",
            str(ponto["lr"]),
            "--lora-r",
            str(ponto["lora_r"]),
            "--seed",
            str(args.seed),
            "--limite",
            str(args.limite),
        ],
    )
    if codigo != 0:
        raise SystemExit(codigo)


def executar_finetune_classificador(ponto: dict) -> None:
    parser = _parser_treino(ponto)
    parser.add_argument("--pesos", type=Path, default=None, help="manifesto.json com peso_inverso")
    args = parser.parse_args()
    _bloquear_se_condicional(ponto, args.confirmar)
    registro = dict(ponto)
    registro.update(
        {
            "train": str(args.train),
            "validation": str(args.validation),
            "saida": str(args.saida),
            "seed": args.seed,
            "limite": args.limite,
            "executar": args.executar,
            "pesos": str(args.pesos) if args.pesos else None,
        }
    )
    gravar(args.saida, registro)
    if not args.executar:
        print("Protocolo gravado. O treino roda no servidor 192.168.15.15 com --executar.")
        return
    recusar_treino_no_demiurgo()
    comando = [
        "--modelo",
        ponto["modelo"],
        "--train",
        str(args.train),
        "--validation",
        str(args.validation),
        "--saida",
        str(args.saida),
        "--max-length",
        str(ponto["max_length"]),
        "--epochs",
        str(ponto["epochs"]),
        "--batch",
        str(ponto["batch"]),
        "--lr",
        str(ponto["lr"]),
        "--seed",
        str(args.seed),
        "--limite",
        str(args.limite),
    ]
    if args.pesos:
        comando.extend(["--pesos", str(args.pesos)])
    codigo = lancar(LEGADO / ponto["script"], comando)
    if codigo != 0:
        raise SystemExit(codigo)


def executar_finetune_resumo(ponto: dict) -> None:
    args = _parser_treino(ponto).parse_args()
    _bloquear_se_condicional(ponto, args.confirmar)
    registro = dict(ponto)
    registro.update(
        {
            "train": str(args.train),
            "validation": str(args.validation),
            "saida": str(args.saida),
            "seed": args.seed,
            "limite": args.limite,
            "executar": args.executar,
        }
    )
    gravar(args.saida, registro)
    if not args.executar:
        print("Protocolo gravado. O QLoRA roda no servidor 192.168.15.15 com --executar.")
        return
    recusar_treino_no_demiurgo()
    codigo = lancar(
        LEGADO / ponto["script"],
        [
            "--modelo",
            ponto["modelo"],
            "--train",
            str(args.train),
            "--validation",
            str(args.validation),
            "--saida",
            str(args.saida),
            "--max-length",
            str(ponto["max_length"]),
            "--epochs",
            str(ponto["epochs"]),
            "--lr",
            str(ponto["lr"]),
            "--seed",
            str(args.seed),
            "--limite",
            str(args.limite),
        ],
    )
    if codigo != 0:
        raise SystemExit(codigo)
