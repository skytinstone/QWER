30 November 2026

To the Editor-in-Chief, Neurocomputing

Dear Editor-in-Chief,

I am pleased to submit the manuscript **"QWER: Quantized Weights and Errors in Reasoning at Three Bits"** for consideration as a research article in Neurocomputing.

Reasoning language models spend most of their inference cost on long chains of thought, which makes low-bit weight quantization attractive. Recent work reports that low-bit reasoning models both lose accuracy and produce longer outputs. This manuscript measures which of the two effects dominates in a controlled setting and tests whether a calibration change can repair the damage. The main contributions are:

1. A paired diagnosis showing that three-bit GPTQ lowers the AIME 2025 accuracy of Qwen3-4B-Thinking by 22.5 points against BF16, while mean output length changes by only 3.1%, with an interval that contains zero.
2. A test of reweighting the GPTQ Hessian by the measured token-level divergence on the quantized model's own traces: the first design failed a gate fixed in advance, and a single retry with KL-only weights reduced holdout KL by about 7% on unseen problems.
3. An end-to-end evaluation with paired bootstrap intervals, reported together with negative results: the selected model gains 6.7 points with an interval that contains zero, and a training variant with the same weights loses 16.7 points.

An earlier version of this work, without the end-to-end AIME 2025 evaluation of the selected and trained models, has been submitted to arXiv; the identifier will follow. The manuscript has not been published in any peer-reviewed venue and is not under consideration by any other journal. The author declares no competing interests. Code, configurations and per-problem results are publicly available, and all benchmarks used are public.

Thank you for considering this submission.

Sincerely,

Minseok Shin
Horcrux Technologies, Seoul, Republic of Korea
horcruxtech.ai@gmail.com
stevenshin16@korea.ac.kr
ORCID: 0009-0002-8691-2758
