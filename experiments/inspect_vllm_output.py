
from vllm import LLM, SamplingParams


def main():
    llm = LLM(
        model="Qwen/Qwen3-4B",
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.85,
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=8,
    )

    outputs = llm.generate(
        ["The capital of France is"],
        sampling_params,
    )

    for output in outputs:
        print("\n=== RequestOutput ===")
        print("Type:", type(output))
        print("Available attributes:", dir(output))

        print("\n=== Output fields ===")
        for name in (
            "request_id",
            "prompt",
            "prompt_token_ids",
            "outputs",
            "finished",
            "metrics",
        ):
            value = getattr(output, name, "<not available>")
            print(f"{name}: {value}")

        print("\n=== Timing metadata ===")
        metrics = getattr(output, "metrics", None)

        if metrics is None:
            print("No metrics object exposed.")
        else:
            print("Metrics type:", type(metrics))
            print("Metrics attributes:", dir(metrics))

            for name in (
                "arrival_time",
                "first_scheduled_time",
                "first_token_time",
                "time_in_queue",
                "finished_time",
                "scheduler_time",
                "model_forward_time",
                "model_execute_time",
            ):
                value = getattr(metrics, name, "<not available>")
                print(f"{name}: {value}")


if __name__ == "__main__":
    main()
