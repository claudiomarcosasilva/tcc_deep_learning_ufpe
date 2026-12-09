"""Runner para análise comparativa de similaridade semântica (SBERT/BERTopic) vs tags HTML."""

import argparse
import logging
from processamento.compara_sbert_segmentos import main as main_sbert

if __name__ == "__main__":
    main_sbert()
