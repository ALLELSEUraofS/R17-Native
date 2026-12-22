import argparse
import json
from .bridge import capture, append

def main():
    p = argparse.ArgumentParser(description="R17 Arrow V30 explicit structure observer")
    p.add_argument("text")
    p.add_argument("--save", help="optional append-only JSONL state path")
    a = p.parse_args()
    packet = capture(a.text)
    if a.save:
        append(a.save,packet)
    print(json.dumps(packet, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
