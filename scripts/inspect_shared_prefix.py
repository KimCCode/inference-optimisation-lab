
from transformers import AutoTokenizer

from inference_lab.core.config import load_config
from inference_lab.workloads.factory import create_workload

config = load_config(
    "configs/experiments/shared_prefix.yaml"
)

tokenizer = AutoTokenizer.from_pretrained(config.model.name)

generator = create_workload(config.workload)
requests = generator.generate(config.workload)

token_ids = [
    tokenizer.encode(request.prompt, add_special_tokens=True)
    for request in requests
]

common_length = 0

for tokens in zip(*token_ids):
    if len(set(tokens)) != 1:
        break
    common_length += 1

print(f"Number of prompts: {len(token_ids)}")
print(f"Common token prefix: {common_length} tokens")
print(f"Block size: Check cache_config_info")
print(
    f"Potential reusable full blocks: "
    f"{common_length // 16}"
)
