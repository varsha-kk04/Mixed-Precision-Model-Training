
from lab_common import run_experiment, save_result

# Run normal FP32 training
result = run_experiment(
    use_amp=False,
    batch_size=128
)

print("\nFP32 Results:")
print(result)

# Save results
save_result(result)
