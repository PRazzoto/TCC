import argparse

def parse_arguments():
    parser = argparse.ArgumentParser(description="Pipeline WiMANS")
    parser.add_argument('--limit', type=int, default=None, help="Limita a qtd de arquivos lidos")
    return parser.parse_args()