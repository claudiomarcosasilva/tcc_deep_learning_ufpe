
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

from transformers import BertTokenizerFast
from transformers import AutoTokenizer, AutoModelForMaskedLM, BertModel,  BertConfig, AutoModel, AutoModelForSequenceClassification
from pathlib import Path 
import json
import os


import unicodedata

def limpa_resume(texto: str) -> str:
    """Remove acentos e converte a string para minúsculas (flat string)."""
    texto_normalizado = unicodedata.normalize('NFD', texto)
    sem_acentos = ''.join(
        c for c in texto_normalizado 
        if unicodedata.category(c) != 'Mn'
    )
    return sem_acentos.lower()

devolucao = {}

def conta_tokens_unicos_normalizados(token) -> int:
    """
    Recebe um tokenizador Hugging Face, normaliza todos os tokens (sem acento e lower)
    via list comprehension e retorna a quantidade de formas únicas.
    """
    # get_vocab() retorna o dicionário completo (base + added_tokens = 67.212 chaves)
    vocab_completo = token.get_vocab().keys()
    
    # List comprehension normalizando cada token + construtor set([]) para remover duplicatas
    tokens_unicos = set([limpa_resume(t) for t in vocab_completo])
    
    return len(tokens_unicos)

def oprinta_dados(nome_token, tipo_token, token):
    print(f'para o tipo {tipo_token} da faimilia {nome_token}')
    
    # 1. Tamanho do vocabulário base (do arquivo vocab.txt / tokenizer.json)
    print("Tamanho do vocabulário base:", token.vocab_size)

    # 2. Total real de tokens (inclui o vocabulário base + tokens especiais adicionados)
    print("Total de tokens no tokenizador:", len(token))

def formas_normalizadas(token) -> set[str]:
    return {limpa_resume(t) for t in token.get_vocab().keys()}


def printa_dados(nome_token, tipo_token, token):
    print(f"Para o tipo {tipo_token} da família {nome_token}")
    print("Tamanho do vocabulário base:", token.vocab_size)
    print("do_lower_case:", bool(getattr(token, "do_lower_case", False)))

    total_real = len(token)
    unicos_normalizados = conta_tokens_unicos_normalizados(token)
    redundancia = total_real - unicos_normalizados

    print("Total de tokens no tokenizador:", total_real)
    print("Total de tokens únicos (lower/sem acento):", unicos_normalizados)
    print(f"Variações de caixa/acentuação (colisões): {redundancia} ({redundancia / total_real:.2%})")
    return {
        "familia": nome_token,
        "tipo": tipo_token,
        "do_lower_case": bool(getattr(token, "do_lower_case", False)),
        "vocab_size_base": int(token.vocab_size),
        "total_tokens": int(total_real),
        "unicos_normalizados": int(unicos_normalizados),
        "colisoes_caixa_acento": int(redundancia),
    }


def detalhe_expansao(token_orig, token_exp, formas_orig: set[str], formas_exp: set[str]) -> dict:
    """Separa grafia nova de forma que o WordPiece original já não tinha."""
    pecas_orig = set(token_orig.get_vocab().keys())
    acrescentados = [t for t in token_exp.get_vocab().keys() if t not in pecas_orig]
    ja_cobertas = sum(1 for t in acrescentados if limpa_resume(t) in formas_orig)
    print("Peças acrescentadas:", len(acrescentados))
    print("Peças cuja forma (lower/sem acento) já existia no original:", ja_cobertas)
    print("Formas novas, ausentes no original:", len(formas_exp - formas_orig))
    return {
        "acrescentados_superficie": len(acrescentados),
        "acrescentados_cuja_forma_ja_existia": ja_cobertas,
        "formas_novas": len(formas_exp - formas_orig),
        "formas_so_na_original": len(formas_orig - formas_exp),
    }


def compara_familias(formas: dict) -> dict:
    """Conta formas que uma família tem e a outra não. Não grava as strings."""
    bert = formas["bertimbau"]["expandido"]
    grande = formas["bertimbau_large"]["expandido"]
    stj = formas["stj_iris"]["expandido"]
    return {
        "formas_expandidas_bertimbau_igual_large": bert == grande,
        "formas_so_no_stj_iris": len(stj - bert),
        "formas_so_no_bertimbau": len(bert - stj),
    }


def grava_relatorio(familias: dict) -> None:
    destino = adiado(lambda: deposito('m2_vocabulario', 'tokenizer', 'valida_token_familias.json'))
    destino.write_text(json.dumps(familias, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Relatório:", destino)
tipos = ['original','expandido']
classe_modelos = [ 'stj_iris', 'bertimbau_large', 'bertimbau']
cache_path = str(adiado(lambda: deposito('m2_vocabulario', 'tokenizer', 'tokenizadores')))


vocabs = {    'stj_iris': ((adiado(lambda: deposito('m2_vocabulario', 'tokenizer', 'vocab_stjiris'))), "stjiris/bert-large-portuguese-cased-legal-mlm"),
            'bertimbau_large': ((adiado(lambda: deposito('m2_vocabulario', 'tokenizer', 'vocab_bertimbau_large'))),'neuralmind/bert-large-portuguese-cased'), 
            'bertimbau': ((adiado(lambda: deposito('m2_vocabulario', 'tokenizer', 'vocab_bertimbau'))), 'neuralmind/bert-base-portuguese-cased')
            }
pasta_otimizada = Path(cache_path)

def checa_modelo(path_model):
    if not os.path.isdir(path_model):
        #print(f'nao tem pasta {path_model}')
        return False
    if os.path.isfile(path_model / 'tokenizer.json') \
     and os.path.isfile(path_model / 'tokenizer_config.json') \
     and os.path.getsize(path_model / 'tokenizer.json') > 1000 \
     and os.path.getsize(path_model / 'tokenizer_config.json') > 400:
        #print(f"tem pasta {path_model} e tamanho adequado")
        return True
    else:
        #print(f'tem pasta {path_model} e tamanho inadequado')
        return False

def carrega_modelo(pathh,tipo, token_orig, token_exte):
    dic_tipos = { 'classificador': AutoModelForSequenceClassification, 
                  'mlm': AutoModelForMaskedLM,
                  'basico': AutoModel  } 

    # O checkpoint gravado é BertModel. BertForMaskedLM nasce sem cls.predictions
    # e avisa pooler inesperado. O resize acompanha o tokenizador da família:
    # 29.794 no original, 67.212 no STJ estendido, 67.030 no BERTimbau estendido.
    model_base = dic_tipos.get(tipo).from_pretrained(pathh)
    model_base.resize_token_embeddings(len(token_orig))
    model_ext = dic_tipos.get(tipo).from_pretrained(pathh)
    model_ext.resize_token_embeddings(len(token_exte))
    return model_base, model_ext


def pega_token():
    relatorio = {}
    formas_por_familia = {}
    for classe in classe_modelos:
        vocab, tok_or = vocabs.get(classe)
        path_otimizada = pasta_otimizada / classe
        original = path_otimizada  / 'original'
        expandido = path_otimizada  / 'expandido'
        tem_cache_origem = checa_modelo(original)
        tem_cache_expandido = checa_modelo(expandido)
        #print(f'testa cace   :  : {tem_cache_origem}  {tem_cache_expandido}')
        if not tem_cache_origem:
            tokenizer_original = AutoTokenizer.from_pretrained(tok_or, do_lower_case=False)
            tokenizer_original.save_pretrained(original)  
        else:
            print(f'veio do cache {classe} original')
            tokenizer_original = AutoTokenizer.from_pretrained(original, do_lower_case=False)
        if not tem_cache_expandido:
            tokenizer_expandido = BertTokenizerFast.from_pretrained(vocab, do_lower_case=False)
            tokenizer_expandido.save_pretrained(expandido)  
        else:
            print(f'veio do cache {classe} expandido')
            tokenizer_expandido = BertTokenizerFast.from_pretrained(expandido, do_lower_case=False)
        
        #tokenizer_expandido = BertTokenizerFast.from_pretrained(vocab, do_lower_case=False)
        #tokenizer_original = AutoTokenizer.from_pretrained(tok_or, do_lower_case=False)
        #tokenizer_expandido.save_pretrained(expandido)
        #tokenizer_original.save_pretrained(original)
        resumo_orig = printa_dados(classe, 'original', tokenizer_original)
        resumo_exp = printa_dados(classe, 'expandido', tokenizer_expandido)
        formas_orig = formas_normalizadas(tokenizer_original)
        formas_exp = formas_normalizadas(tokenizer_expandido)
        resumo_exp.update(detalhe_expansao(tokenizer_original, tokenizer_expandido, formas_orig, formas_exp))
        relatorio[classe] = {"original": resumo_orig, "expandido": resumo_exp}
        formas_por_familia[classe] = {"original": formas_orig, "expandido": formas_exp}
        if set(formas_por_familia) == set(classe_modelos):
            relatorio["comparacao"] = compara_familias(formas_por_familia)
        grava_relatorio(relatorio)
        model_orig, model_ext = carrega_modelo(pathh=vocab,tipo='mlm', token_orig=tokenizer_original, token_exte=tokenizer_expandido)
        devolucao[classe] = {
            'original': tokenizer_original,
            'expandido': tokenizer_expandido,
            'modelo_original': model_orig,
            'modelo_extendido' : model_ext
        }
    return devolucao

tokens = pega_token()