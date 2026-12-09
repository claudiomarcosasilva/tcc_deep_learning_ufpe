#!/usr/bin/env python3
"""NER-07. Média de três sementes do encoder que venceu.

No HAREM a média subiu o F1 cerca de 1,7 a 2,2 pontos. Aqui o conjunto é
grande, então o ganho deve ser menor. O custo de inferência não muda: é uma
média dos tensores, sem treino novo.

Passe três diretórios gravados com sementes diferentes (42, 19 e 43).
Sementes iguais produzem a mesma média do checkpoint único.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from protocolo import gravar  # noqa: E402

PONTO = {
    "id": "NER-07",
    "nome": "Soup de três sementes",
    "grupo": "ner",
    "hipotese": "A média de três fine-tunings do melhor encoder sobe o F1 sem custo novo de inferência.",
}


def _carregar(diretorio: Path):
    try:
        import torch
    except ImportError:
        raise SystemExit("O soup precisa de torch. Rode no servidor de treino.")

    candidatos = [
        diretorio / "adapter_model.safetensors",
        diretorio / "adapter_model.bin",
        diretorio / "model.safetensors",
        diretorio / "pytorch_model.bin",
    ]
    for caminho in candidatos:
        if not caminho.exists():
            continue
        if caminho.suffix == ".safetensors":
            from safetensors.torch import load_file

            return load_file(caminho), caminho.name
        return torch.load(caminho, map_location="cpu"), caminho.name
    raise SystemExit(f"Nenhum peso em {diretorio}")


def _salvar(diretorio: Path, estado: dict, nome: str) -> None:
    import torch

    diretorio.mkdir(parents=True, exist_ok=True)
    destino = diretorio / nome
    if nome.endswith(".safetensors"):
        from safetensors.torch import save_file

        save_file(estado, str(destino))
    else:
        torch.save(estado, destino)


def media(estados: list[dict]) -> dict:
    import torch

    chaves = set.intersection(*(set(estado) for estado in estados))
    saida = {}
    for chave in sorted(chaves):
        tensores = [estado[chave] for estado in estados]
        if all(torch.is_floating_point(tensor) for tensor in tensores):
            empilhado = torch.stack([tensor.float().cpu() for tensor in tensores]).mean(dim=0)
            saida[chave] = empilhado.to(tensores[0].dtype)
        else:
            saida[chave] = tensores[0]
    return saida


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="NER-07 soup")
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--saida", type=Path, required=True)
    args = parser.parse_args()
    if len(args.checkpoint) != 3:
        raise SystemExit("O protocolo é a média de três checkpoints. Passe --checkpoint três vezes.")
    carregados = [_carregar(caminho) for caminho in args.checkpoint]
    nomes = {nome for _, nome in carregados}
    if len(nomes) != 1:
        raise SystemExit(f"Os três checkpoints precisam do mesmo arquivo de peso. Achei {sorted(nomes)}.")
    estado = media([pesos for pesos, _ in carregados])
    _salvar(args.saida, estado, carregados[0][1])
    for nome in ("adapter_config.json", "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"):
        origem = args.checkpoint[0] / nome
        if origem.exists():
            shutil.copy(origem, args.saida / nome)
    registro = dict(PONTO)
    registro.update({"checkpoints": [str(caminho) for caminho in args.checkpoint], "tensores": len(estado)})
    gravar(args.saida, registro)
    print(json.dumps({"tensores": len(estado), "saida": str(args.saida)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
