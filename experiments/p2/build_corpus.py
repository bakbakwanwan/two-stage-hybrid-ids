import argparse

from src.stage2.rag.corpus import build

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    print(build(args.download))
