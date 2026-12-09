#!/usr/bin/env python3
"""NER-09. Resíduo do encoder, e o único Qwen que devolve spans.

Seleciona documentos em que a predição veio vazia ou com score mínimo abaixo
do limiar. Com --treinar, o Qwen2.5-1.5B em QLoRA aprende a emitir só o JSON
dos spans, com perda nos tokens do JSON. Offset ausente ou JSON inválido
conta como lista vazia na avaliação do NER-08. Não há busca do texto da
entidade para completar o offset.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "base_comum"))

from protocolo import gravar, recusar_treino_no_demiurgo  # noqa: E402

PONTO = {
    "id": "NER-09",
    "nome": "Resíduo com Qwen 1.5B",
    "grupo": "ner",
    "hipotese": (
        "Quando a confiança do encoder cai, um Qwen pequeno que emite JSON de spans "
        "recupera parte do resíduo. A comparação com o encoder é F1 no NER-08 e a latência deste passe."
    ),
    "modelo": "Qwen/Qwen2.5-1.5B-Instruct",
    "limiar": 0.5,
    "max_length": 2048,
}
PROMPT = (
    "Extraia as entidades processuais do texto. Responda somente um JSON, "
    "uma lista de objetos com start, end e label. start e end são offsets de caractere. "
    "Rótulos: POLO_ATIVO, POLO_PASSIVO, ADVOGADO, OAB, TERCEIRO, MAGISTRADO, "
    "NUMERO_PROCESSO, ORGAO_JULGADOR, VALOR_CAUSA, PRAZO, DATA_HORA.\n\nTexto:\n"
)


def _min_score(spans: list) -> float | None:
    scores = [float(span["score"]) for span in spans if isinstance(span, dict) and "score" in span]
    if not scores:
        return None
    return min(scores)


def selecionar(registro: dict, limiar: float) -> bool:
    predito = registro.get("spans_pred") or []
    if not predito:
        return True
    score = _min_score(predito)
    return score is not None and score < limiar


def extrair_json(texto: str) -> list[dict]:
    inicio = texto.find("[")
    fim = texto.rfind("]")
    if inicio < 0 or fim <= inicio:
        return []
    try:
        dados = json.loads(texto[inicio : fim + 1])
    except json.JSONDecodeError:
        return []
    spans = []
    if not isinstance(dados, list):
        return []
    for item in dados:
        if not isinstance(item, dict):
            continue
        if "start" not in item or "end" not in item or "label" not in item:
            continue
        spans.append({"start": int(item["start"]), "end": int(item["end"]), "label": str(item["label"])})
    return spans


def _treinar(args, linhas: list[dict]) -> None:
    recusar_treino_no_demiurgo()
    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments
    except ImportError:
        raise SystemExit("O treino do resíduo precisa de torch, transformers, peft e bitsandbytes.")

    tokenizer = AutoTokenizer.from_pretrained(PONTO["modelo"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    modelo = AutoModelForCausalLM.from_pretrained(
        PONTO["modelo"],
        quantization_config=quant,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    modelo = prepare_model_for_kbit_training(modelo, use_gradient_checkpointing=True)
    modelo = get_peft_model(
        modelo,
        LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )

    def tokenizar(registro: dict) -> dict:
        prefixo = PROMPT + registro["texto"].strip() + "\n\nJSON:\n"
        alvo = json.dumps(registro.get("spans") or [], ensure_ascii=False) + tokenizer.eos_token
        prefixo_ids = tokenizer(prefixo, add_special_tokens=False, truncation=True, max_length=PONTO["max_length"] - 8)["input_ids"]
        alvo_ids = tokenizer(alvo, add_special_tokens=False)["input_ids"]
        ids = (prefixo_ids + alvo_ids)[: PONTO["max_length"]]
        corte = min(len(prefixo_ids), len(ids))
        return {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
            "labels": [-100] * corte + ids[corte:],
        }

    class Lista(torch.utils.data.Dataset):
        def __init__(self, registros):
            self.itens = [tokenizar(registro) for registro in registros if registro.get("texto")]

        def __len__(self):
            return len(self.itens)

        def __getitem__(self, indice):
            return self.itens[indice]

    def collator(lote):
        maior = max(len(item["input_ids"]) for item in lote)
        pad = tokenizer.pad_token_id
        input_ids, mask, labels = [], [], []
        for item in lote:
            falta = maior - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad] * falta)
            mask.append(item["attention_mask"] + [0] * falta)
            labels.append(item["labels"] + [-100] * falta)
        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(mask),
            "labels": torch.tensor(labels),
        }

    treinamento = TrainingArguments(
        output_dir=str(args.saida / "qlora"),
        num_train_epochs=2,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=1e-4,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        save_strategy="epoch",
        dataloader_num_workers=8,
        seed=args.seed,
        report_to=[],
    )
    trainer = Trainer(model=modelo, args=treinamento, train_dataset=Lista(linhas), data_collator=collator)
    trainer.train()
    trainer.save_model(str(args.saida / "qlora"))
    tokenizer.save_pretrained(args.saida / "qlora")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="NER-09 resíduo")
    parser.add_argument("--predicoes", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--limiar", type=float, default=0.5)
    parser.add_argument("--treinar", action="store_true")
    parser.add_argument("--executar", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    mantidos = []
    with args.predicoes.open(encoding="utf-8") as handle:
        for linha in handle:
            linha = linha.strip()
            if not linha:
                continue
            registro = json.loads(linha)
            if selecionar(registro, args.limiar):
                mantidos.append(registro)
    args.saida.mkdir(parents=True, exist_ok=True)
    destino = args.saida / "residuo.jsonl"
    with destino.open("w", encoding="utf-8") as handle:
        for registro in mantidos:
            handle.write(json.dumps(registro, ensure_ascii=False) + "\n")
    registro = dict(PONTO)
    registro.update({"limiar": args.limiar, "mantidos": len(mantidos), "predicoes": str(args.predicoes)})
    gravar(args.saida, registro)
    print(json.dumps({"mantidos": len(mantidos), "arquivo": str(destino)}, ensure_ascii=False))
    if args.treinar and not args.executar:
        raise SystemExit("O QLoRA do resíduo exige --executar no servidor de treino.")
    if args.treinar and args.executar:
        _treinar(args, mantidos)


if __name__ == "__main__":
    main()
