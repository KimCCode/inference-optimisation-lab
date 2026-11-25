from transformers import AutoTokenizer, PreTrainedTokenizerBase


def load_tokenizer(model_name: str) -> PreTrainedTokenizerBase:
    """Load the Hugging Face tokenizer associated with a model."""

    return AutoTokenizer.from_pretrained(
        model_name,
    )
