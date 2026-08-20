# LoRA on a laptop CPU: what rank actually buys

LoRA is often introduced through very large language models, which makes the central idea harder to inspect. This reproduction isolates the low-rank update in a small experiment that finishes on CPU and answers a narrower question: as rank grows, how quickly does target-domain accuracy approach full fine-tuning?

The base classifier reaches 57.47% on digits rotated by 30 degrees before adaptation. Training only its final classifier raises accuracy to 74.23%. LoRA rank 4 reaches 78.40%, rank 8 reaches 81.77%, and rank 16 reaches 85.47%. Full fine-tuning reaches 89.13%.

The curve shows the intended trade-off rather than a claim that one rank is universally best. Rank 8 trains 8,832 parameters, or 7.47% of the adapted model, while rank 16 trains 17,664 parameters, or 13.90%. Full fine-tuning trains 109,386 parameters. The corresponding saved task states are 36.7 KiB, 71.2 KiB, and 429.8 KiB.

An important correctness detail is that the second low-rank matrix starts at zero. Adapter insertion therefore leaves the original model unchanged. After training, the update can be merged into the frozen weight. Across all recorded ranks, the largest difference between merged and unmerged output was below `4e-6`.

This small result does not reproduce the original paper's large-model benchmark scores. It reproduces and tests the mechanism: frozen base weights, trainable low-rank updates, a rank–quality trade-off, small task-specific states, and merge-equivalent inference.
