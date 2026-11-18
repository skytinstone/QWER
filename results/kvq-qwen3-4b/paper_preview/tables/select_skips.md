| Weights | Rule | Layers kept in BF16 |
|---|---|---|
| bf16 | default | vLLM default |
| bf16 | none | [] |
| bf16 | boundary:4 | [0, 1, 34, 35] |
| bf16 | random:4:0 | [2, 16, 24, 26] |
| bf16 | random:4:1 | [4, 7, 8, 16] |
| bf16 | random:4:2 | [3, 5, 10, 23] |
| bf16 | alltok:4 | [0, 5, 10, 11] |
| bf16 | entropy:4 | [0, 5, 10, 11] |
| bf16 | fork:4 | [0, 5, 10, 11] |
| bf16 | boundary:2 | [0, 35] |
| bf16 | alltok:2 | [0, 10] |
| bf16 | fork:2 | [0, 10] |
| bf16 | boundary:8 | [0, 1, 2, 3, 32, 33, 34, 35] |
| bf16 | alltok:8 | [0, 5, 8, 10, 11, 12, 14, 23] |
| bf16 | fork:8 | [0, 5, 8, 10, 11, 12, 14, 23] |
| bf16 | fork_r01:4 | [0, 5, 10, 11] |
| bf16 | fork_r05:4 | [0, 5, 10, 11] |
| bf16 | fork_r25:4 | [0, 5, 10, 11] |
| bf16 | fork_tv:4 | [0, 5, 10, 11] |
| bf16 | fork_n8:4 | [0, 5, 10, 11] |
| bf16 | fork_generic:4 | [0, 1, 5, 10] |
| gptq_w4 | boundary:4 | [0, 1, 34, 35] |
| gptq_w4 | fork:4 | [0, 10, 11, 14] |
| gptq_w3 | boundary:4 | [0, 1, 34, 35] |
| gptq_w3 | fork:4 | [0, 5, 10, 11] |
| gptq_w3 | fork_w:4 | [0, 11, 12, 14] |
