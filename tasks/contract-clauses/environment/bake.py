"""Put the tokenizer of each model in the image cache.

The build runs this with the network. Everything after the build reads the cache offline, so a
load that works here must also work with HF_HUB_OFFLINE=1. The second pass proves that.
"""

import json
import os
import subprocess
import sys

CACHE = os.environ.get("HF_HOME", "/opt/hf-cache")


def load(entry, offline):
    env = dict(os.environ, HF_HOME=CACHE, TOKENIZERS_PARALLELISM="false")
    env["HF_HUB_OFFLINE"] = "1" if offline else "0"
    code = (
        "import sys\n"
        "from transformers import AutoTokenizer\n"
        "repo, revision, vision = sys.argv[1], sys.argv[2], sys.argv[3] == 'yes'\n"
        "AutoTokenizer.from_pretrained(repo, revision=revision)\n"
        "from tinker_cookbook.tokenizer_utils import get_tokenizer\n"
        "get_tokenizer(repo)\n"
        "if vision:\n"
        "    from tinker_cookbook.image_processing_utils import get_image_processor\n"
        "    get_image_processor(repo)\n"
    )
    vision = "yes" if "vision" in entry["modality"] else "no"
    return subprocess.run(
        [sys.executable, "-c", code, entry["repo"], entry["revision"], vision],
        env=env, capture_output=True, text=True,
    )  # fmt: skip


def main(path):
    entries = json.loads(open(path).read())
    failed = []
    for entry in entries:
        for offline in (False, True):
            result = load(entry, offline)
            if result.returncode != 0:
                where = "offline" if offline else "download"
                print(f"FAIL {entry['repo']} ({where})\n{result.stderr[-1500:]}", flush=True)
                failed.append(entry["repo"])
                break
        else:
            print(f"ok {entry['repo']} {entry['revision'][:8]}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} of {len(entries)} tokenizers failed: {failed}")
    print(f"{len(entries)} tokenizers cached")


if __name__ == "__main__":
    main(sys.argv[1])
