from lab_common import run_experiment, save_result

batch_sizes = [32, 64, 128, 256]

for batch_size in batch_sizes:
    for use_amp in [False, True]:
        mode = "AMP" if use_amp else "FP32"

        print(f"\nRunning {mode}, batch size={batch_size}")

        try:
            result = run_experiment(
                use_amp=use_amp,
                batch_size=batch_size
            )

            print(result)
            save_result(result)

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"GPU OUT OF MEMORY: {mode}, batch={batch_size}")
                import torch
                torch.cuda.empty_cache()
            else:
                raise