"""Worker 0 legado mantido para compatibilidade retroativa."""

from cargas.worker import executar_worker_coleta

if __name__ == "__main__":
    executar_worker_coleta(
        worker_id=0,
        slice_inicio=0,
        slice_fim=25000,
        proxy_url="socks5h://192.168.15.15:1090",
        massa_nome="filtro",
    )