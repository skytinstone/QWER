| KV cache | Runs | Throughput (tok/s) | Layers kept (logged) |
|---|---|---|---|
| bf16_kv | yes | 2115.6 | - |
| fp8 | yes | 2143.7 | - |
| turboquant_k8v4 | yes | 1881.4 | ['0', '1', '34', '35'] |
| turboquant_4bit_nc | yes | 1631.2 | ['0', '1', '34', '35'] |
| turboquant_k3v4_nc | yes | 1610.0 | ['0', '1', '34', '35'] |
| turboquant_3bit_nc | yes | 1601.7 | ['0', '1', '34', '35'] |
| override_mp | yes | 1571.0 | ['0', '1'] |
| override_none | yes | 1207.1 | [] |
