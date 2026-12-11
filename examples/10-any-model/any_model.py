"""Any model: from the built-in list, from Hugging Face, a file, or your own fine-tune.

    pip install oragon
    python examples/10-any-model/any_model.py                    # Meta's Llama 3.2 1B, from Hugging Face
    python examples/10-any-model/any_model.py phi-4-mini         # a name from the built-in list
    python examples/10-any-model/any_model.py ./my-model.gguf    # a GGUF file on disk

A model in its original Hugging Face format (.safetensors), such as your own
fine-tune, is converted for you by `oragon import`, once:

    oragon import ./my-finetune/ --name my-finetune                         # a folder on disk
    oragon import HuggingFaceTB/SmolLM2-135M-Instruct --name smollm2        # a repository
    python examples/10-any-model/any_model.py my-finetune

The first use of a model downloads it. See docs/models.md.
"""

import sys

from oragon import Engine, Oragon, user

DEFAULT = "bartowski/Llama-3.2-1B-Instruct-GGUF"


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    with Oragon(engine=Engine.EMBEDDED, model=model) as client:
        reply = client.chat.generate(messages=[user("In one sentence, what is a fine-tuned model?")])
        print(f"{model}:\n{reply.choices[0].message.content.strip()}")


if __name__ == "__main__":
    main()
