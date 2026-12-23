"""Index distinct Full-Duplex-Bench inputs for the seed 1, 6 Erlang table."""

import hashlib
import json
import sys
from pathlib import Path

categories = ("user_interruption", "user_backchannel", "background_speech", "talking_to_other")


def main(root, output):
    table = Path(__file__).parents[1] / "a100/tables/6.json"
    output.mkdir(exist_ok=True)
    seen = set()
    for i in range(len(json.loads(table.read_text())["calls"])):
        number, category = divmod(i, len(categories))
        name = Path(categories[category]) / str(number + 1) / "input.wav"
        source = (root / name).resolve(strict=True)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest in seen:
            raise ValueError(f"duplicate recording at {name}")
        seen.add(digest)
        (output / f"{i}.wav").symlink_to(source)
        print(i, digest, name)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
