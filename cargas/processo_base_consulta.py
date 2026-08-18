import asyncio
import httpx
import time


# Importando do seu arquivo base
from servicos.consulta_processo import faz_sessao_async, pega_info_processo_async, checa_fguarda

from servicos.consulta_processo import faz_sessao, pega_info_processo


class OrquestradorProcessos:
    def __init__(self, lista_processos, tamanho_lote=500, limite_concorrencia=100):
        """
        Atributos:
            lista_processos (list): Lista de tuplas contendo ('tribunal', 'processo').
            tamanho_lote (int): Quantidade de processos disparados no asyncio.gather por vez.
            limite_concorrencia (int): O valor do Semáforo (máximo de conexões simultâneas reais).
        """
        self.lista_processos = lista_processos
        self.tamanho_lote = tamanho_lote
        self.limite_concorrencia = limite_concorrencia

    async def processar(self):
        print("--- INICIANDO ORQUESTRADOR DE TRIBUNAIS ---")
        resultados_finais = []

        # 1. Cria a sessão HTTP assíncrona UMA ÚNICA VEZ para toda a rotina
        cliente_http = faz_sessao_async()

        # 2. Cria o Semáforo para controlar o tráfego de rede (Max 100)
        sem = asyncio.Semaphore(self.limite_concorrencia)

        # 3. Função Wrapper (Envelope) para injetar o semáforo na sua função
        async def tarefa_segura(tribunal, processo):
            async with sem:
                # Chama sua função original que já possui o HTTPX injetado
                return await pega_info_processo_async(tribunal, processo, cliente_http)

        try:
            total_itens = len(self.lista_processos)

            # 4. Fatiamento em Lotes (ex: de 500 em 500)
            # Isso evita criar milhões de tarefas na memória do Python de uma só vez
            for inicio_lote in range(0, total_itens, self.tamanho_lote):
                fim_lote = inicio_lote + self.tamanho_lote
                lote_atual = self.lista_processos[inicio_lote:fim_lote]

                # Monta a lista de tarefas assíncronas do lote
                tasks = [
                    tarefa_segura(tribunal, processo)
                    for tribunal, processo in lote_atual
                ]

                print(f"Disparando lote de {len(tasks)} processos...")

                # Executa o lote de 500. O Semáforo internamente impedirá que passem de 100 simultâneos.
                resultados_lote = await asyncio.gather(*tasks)

                # Acumula os resultados
                resultados_finais.extend(resultados_lote)

        finally:
            # 5. É uma boa prática fechar a sessão HTTPX ao final do processo
            await cliente_http.aclose()

        return resultados_finais


# --- Como inicializar a rotina ---
async def iniciar_aplicacao(massa_s):
    # Simulando uma lista de milhares de processos
    massa_de_dados = massa_s # Multiplicando para simular 4000 registros

    start_time = time.time()

    # Configura conforme solicitado: lote 500, semáforo 100
    orquestrador = OrquestradorProcessos(
        lista_processos=massa_de_dados,
        tamanho_lote=500,
        limite_concorrencia=100
    )

    resultados = await orquestrador.processar()

    tempo_total = time.time() - start_time
    print(f"\nConcluído! {len(resultados)} processos analisados em {tempo_total:.2f} segundos.")

from massas.base_5 import massa as massa2
#from massas.base_2 import massa as massa2
massa = [i for i in massa2[0:50000] if not checa_fguarda(i[1])]
if __name__ == '__main__':
    # Inicializa o loop de eventos assíncrono nativo do Python
    asyncio.run(iniciar_aplicacao(massa))