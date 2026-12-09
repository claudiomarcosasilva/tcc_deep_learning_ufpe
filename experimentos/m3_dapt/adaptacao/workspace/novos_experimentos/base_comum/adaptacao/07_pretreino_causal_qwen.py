#!/usr/bin/env python3
"""BC-07. Pré-treino causal curto do Qwen 1.5B, só se o resumo perder do piso.

Condicional. O RES-02 precisa ter ficado abaixo do RES-01 (primeiras frases
do corpo) em ROUGE. Sem isso, este ponto não roda. Qwen 7B, 14B e treino
de BERT do zero ficam fora do ciclo.

QLoRA nf4, sequência 2048, batch 1, acúmulo 16, uma época, na amostra do BC-04.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from mlm import ler_textos  # noqa: E402
from protocolo import gravar, recusar_treino_no_demiurgo  # noqa: E402

PONTO = {
    "id": "BC-07",
    "nome": "Pré-treino causal do Qwen 1.5B",
    "grupo": "base_comum",
    "hipotese": (
        "Se o QLoRA de resumo ficar abaixo do piso extrativo, uma época causal "
        "na amostra estratificada aproxima o Qwen do domínio antes de um novo QLoRA."
    ),
    "modelo": "Qwen/Qwen2.5-1.5B-Instruct",
    "exige_confirmar": True,
    "epochs": 1,
    "max_length": 2048,
    "batch": 1,
    "accum": 16,
    "lr": 1e-4,
    "host": "192.168.15.15",
}


def _empacotar_causal(tokenizer, textos: list[str], max_length: int) -> list[dict]:
    eos = tokenizer.eos_token_id
    if eos is None:
        raise SystemExit("O tokenizer do Qwen não tem EOS.")
    bloco: list[int] = []
    pacotes: list[dict] = []

    def fechar() -> None:
        if not bloco:
            return
        pacotes.append({"input_ids": list(bloco), "attention_mask": [1] * len(bloco)})
        bloco.clear()

    for texto in textos:
        ids = tokenizer(texto, add_special_tokens=False, truncation=False)["input_ids"]
        ids = ids + [eos]
        inicio = 0
        while inicio < len(ids):
            if len(bloco) >= max_length:
                fechar()
            resto = max_length - len(bloco)
            pedaco = ids[inicio : inicio + resto]
            bloco.extend(pedaco)
            inicio += len(pedaco)
    fechar()
    return pacotes


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="BC-07 pré-treino causal condicional")
    parser.add_argument("--entrada", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--confirmar", action="store_true")
    parser.add_argument("--executar", action="store_true")
    parser.add_argument("--limite", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--campo", default="texto")
    args = parser.parse_args()
    if not args.confirmar:
        raise SystemExit(
            "Só depois que o RES-02 ficar abaixo do RES-01. Repita com --confirmar quando isso acontecer."
        )
    registro = dict(PONTO)
    registro.update({"entrada": str(args.entrada), "saida": str(args.saida)})
    gravar(args.saida, registro)
    if not args.executar:
        print("Protocolo gravado. O pré-treino roda no servidor de treino com --executar.")
        return
    recusar_treino_no_demiurgo()
    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments
    except ImportError:
        raise SystemExit("Rode no servidor de treino, com torch, transformers, peft e bitsandbytes.")

    textos = ler_textos(args.entrada, args.campo, args.limite)
    if len(textos) < 8:
        raise SystemExit(f"Pré-treino causal precisa de pelo menos 8 textos; a entrada tem {len(textos)}.")
    torch.backends.cuda.matmul.allow_tf32 = True
    tokenizer = AutoTokenizer.from_pretrained(PONTO["modelo"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pacotes = _empacotar_causal(tokenizer, textos, PONTO["max_length"])
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    try:
        modelo = AutoModelForCausalLM.from_pretrained(
            PONTO["modelo"],
            quantization_config=quant,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map="auto",
        )
        atencao = "flash_attention_2"
    except (ImportError, ValueError, OSError):
        modelo = AutoModelForCausalLM.from_pretrained(
            PONTO["modelo"],
            quantization_config=quant,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        atencao = "sdpa_ou_eager"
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

    class Lista(torch.utils.data.Dataset):
        def __init__(self, itens):
            self.itens = itens

        def __len__(self):
            return len(self.itens)

        def __getitem__(self, indice):
            item = self.itens[indice]
            ids = item["input_ids"]
            return {"input_ids": ids, "attention_mask": item["attention_mask"], "labels": list(ids)}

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
        output_dir=str(args.saida),
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=1e-4,
        warmup_ratio=0.03,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        save_strategy="epoch",
        dataloader_num_workers=8,
        seed=args.seed,
        report_to=[],
    )
    trainer = Trainer(
        model=modelo,
        args=treinamento,
        train_dataset=Lista(pacotes),
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model(str(args.saida))
    tokenizer.save_pretrained(args.saida)
    registro["atencao"] = atencao
    registro["textos"] = len(textos)
    registro["pacotes"] = len(pacotes)
    gravar(args.saida, registro)


if __name__ == "__main__":
    main()
