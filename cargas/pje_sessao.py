"""Gerenciador de sessões HTTP, proxies e headers para coleta no PJe."""

from __future__ import annotations

from typing import Dict, Optional
from urllib.parse import urlparse
import requests
from requests import Session


def is_valid_url(url: str) -> bool:
    """Verifica se a URL possui esquema e domínio válidos."""
    try:
        result = urlparse(url)
        return bool(result.scheme and result.netloc)
    except ValueError:
        return False


def criar_headers_padrao() -> Dict[str, str]:
    """Cria cabeçalhos HTTP imitando navegador para requisições PJe."""
    return {
        "accept": (
            "text/html,application/xhtml+xml,application/xml;q=0.9,"
            "image/avif,image/webp,image/apng,*/*;q=0.8,"
            "application/signed-exchange;v=b3;q=0.7"
        ),
        "accept-language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7",
        "cache-control": "no-cache",
        "dnt": "1",
        "pragma": "no-cache",
        "priority": "u=0, i",
        "sec-ch-ua": '"Not;A=Brand";v="8", "Chromium";v="150", "Google Chrome";v="150"',
        "sec-ch-ua-mobile": "?0",
        "sec-ch-ua-platform": '"Linux"',
        "sec-fetch-dest": "document",
        "sec-fetch-mode": "navigate",
        "sec-fetch-site": "none",
        "sec-fetch-user": "?1",
        "upgrade-insecure-requests": "1",
        "user-agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/150.0.0.0 Safari/537.36"
        ),
    }


def criar_sessao_pje(proxy_url: Optional[str] = None) -> Session:
    """Instancia uma sessão requests configurada com headers e proxy opcional."""
    sessao = Session()
    sessao.verify = False
    sessao.headers.update(criar_headers_padrao())

    if proxy_url:
        sessao.proxies.update({
            "http": proxy_url,
            "https": proxy_url,
        })

    return sessao
