# Qwen3-8B Inference Optimization

## Description

A solution for accelerating the Qwen3-8B-AWQ inference model on Kaggle. The system runs two independent vLLM instances — one on each T4 — and distributes requests between them through an HTTP router.

The Qwen3-30B version is not yet included; it is being tested separately.

## Architecture

- **vLLM on GPU 0:** port `8001`.
- **vLLM on GPU 1:** port `8002`.
- **Router (FastAPI + HTTPX):** port `8000`, compatible with the OpenAI-style endpoints used.
- **Model:** `Qwen/Qwen3-8B-AWQ` or a local copy in `/kaggle/input/qwen3-8b-awq`.
- **Quantization:** AWQ.
- **Speculative decoding:** implemented with Qwen3-0.6B, but disabled in the current configuration (`SPEC_MODE=off`).

The router directs requests to available backend instances, taking their current load and affinity between similar requests into account.

## Launch

The server is launched using the `run.sh` script. It loads settings from `.8b.env`, starts both vLLM instances, then starts the router and performs readiness checks.

```bash
bash run.sh
```

If the local model is unavailable, the script uses the Hugging Face model identifier from the configuration. On Kaggle, the model can be attached in advance as an input to avoid downloading it again.

## Configuration

The main parameters of the current `.8b.env`:

| Parameter | Value | Description |
|---|---|---|
| `VLLM_VERSION` | `0.34.0` | vLLM version |
| `ATTN` | `TRITON_ATTN` | Attention backend |
| `MAX_LEN` | `8192` | Maximum context length |
| `MAX_NUM_SEQS` | `32` | Maximum number of sequences in a batch |
| `MAX_BATCHED` | `4096` | Batch token limit |
| `GPU_UTIL` | `0.90` | Fraction of GPU memory allocated to vLLM |
| `KV_DTYPE` | `auto` | KV-cache data type |
| `MAX_INFLIGHT` | `256` | Router request limit |
| `AFFINITY_SLACK` | `6` | Load tolerance for sticky affinity |
| `BACKENDS` | `:8001,:8002` | Backend instance addresses |
| `MODEL_NAME` | `qwen3-8b` | Model name exposed by the API |
| `REWRITE_MODEL` | `1` | Rewrite the model name in the request |
| `MODEL_ALIASES` | `qwen3-8b-awq` | Additional accepted model name |
| `ROUTER_DEBUG` | `0` | Detailed router logs |
| `SPEC_MODE` | `off` | Speculative decoding mode |
| `SPEC_K` | `4` | Number of speculative tokens, if enabled |
| `LOW_LOAD` | `2` | Low-load threshold |
| `SPEC_PENALTY` | `1.3` | Load multiplier for the speculative backend |
| `WARMUP` | `1` | Enable warmup |

The values in the table reflect the current configuration; the script may set default values if a variable is not defined.

## Routing

The router:

1. Checks the availability of backend instances.
2. Estimates load based on the number of in-flight requests and the approximate request body size.
3. Selects the backend with the lower estimated load.
4. Can preserve affinity for similar requests if the selected backend is not overloaded relative to the minimum estimated load.
5. Limits the total number of requests using the `MAX_INFLIGHT` parameter.

Request size estimation is a rough heuristic based on the length of the JSON body.

## API

The router listens on port `8000` and provides:

- `POST /v1/chat/completions`
- `POST /v1/completions`
- `GET /v1/models`
- `GET /health`
- `GET /router/stats`

Inference requests are forwarded to the vLLM backend. Supported parameters and response behavior are determined by the vLLM version in use and the request provided.

## Optimization Hypotheses

1. **Two independent model replicas on two GPUs.** Placing a separate replica on each T4 allows independent requests to be served without inter-GPU data exchange at every model layer.

The expected result was an increase in total goodput through parallel request processing and reduced overhead from data exchange between GPUs. The greatest effect was expected in S1, S2, and S4.

Using two replicas made it possible to distribute requests between two backend servers. Final results: S1 — 66.25 good/min, S2 — 2.8 req/min, S3 — 3.8 good/min, S4 — 70.5 good/min. GPU 0/1 utilization: approximately 50% each.

2. **Routing based on the current load of backend servers.** Sending a request to the less loaded replica should reduce queue length and prevent situations where one backend is overloaded while the other remains idle.

The expected result was an increase in the number of simultaneously processed requests and a reduction in time to first token. The greatest effect was expected in S2 and S4.

3. **Affinity for sequential and similar requests.** Preserving the route for related requests allows previously computed prefixes to be reused and reduces the amount of repeated prefill computation.

The expected result was a reduction in TTFT and an increase in goodput in S1, which includes a shared system prompt and multi-turn conversations. At the same time, load distribution should not lead to a significant deterioration in S2 and S4.

4. **Tuning vLLM batching and memory utilization parameters.** Increasing the allowed batch size and the number of sequences should enable more efficient GPU utilization under high concurrency.

The expected result was an increase in throughput in S1 and S2 through more efficient GPU utilization. However, excessive batch size increases could worsen TTFT and TPOT due to longer queues and memory contention.

The following values were tested: MAX_NUM_SEQS = 32, 48, and 64; MAX_BATCHED_TOKENS = 1024, 2048, and 4098; GPU_UTIL = 0.90 and 0.92. The best configuration was MAX_NUM_SEQS = 32, MAX_BATCHED_TOKENS = 4096, GPU_UTIL = 0.90. Results: S1 — 66.25, S2 — 2.8, S3 — 3.8, S4 — 70.5 good/min.

5. **Using prefix caching.** Reusing computations for a shared prefix should reduce prefill cost for repeated system prompts and conversation histories.

The expected result was a reduction in TTFT and an increase in goodput in S1. A smaller effect was expected in S2 due to longer and more diverse prompts.

6. **Warmup before performance measurement.** Executing requests in advance should prepare the server for the workload and reduce the impact of initial initialization on the first requests in each scenario.

The expected result was a reduction in the latency of the first requests after startup and a smaller impact of cold starts on measurement results.

7. **Speculative decoding with Qwen3-0.6B as the draft model and with n-gram.** Using a small model to propose tokens should accelerate decoding if the main model accepts a sufficiently large proportion of the proposed tokens.

The expected result was a reduction in TPOT and a significant goodput improvement over the baseline.

The following modes were tested: off, n-gram, and Qwen3-0.6B. Results (current vs baseline): S1 — 50.25 vs 54.50, S2 — 2.7 vs 3.3, S3 — 4.8 vs 2.2, S4 — 55.0 vs 55.0 req/min. Speculative decoding is disabled in the final configuration because the measured goodput with it was lower.

## Final Configuration Choice

The final configuration uses two independent Qwen3-8B replicas on two T4 GPUs, a custom router with load balancing and affinity, as well as tuned vLLM batching and GPU memory utilization parameters.

Speculative decoding is disabled. Despite the expected reduction in generation latency, enabling the Qwen3-0.6B draft model and n-gram mode did not improve overall goodput in the conducted experiments. Therefore, `SPEC_MODE=off` was selected for the final configuration.

The configuration choice is based on measurements rather than theoretical expectations alone: accelerating one stage of generation does not guarantee an increase in the number of useful responses per minute if it is accompanied by increased overhead, longer queues, or degraded TTFT.

## Results

| Metric | Result |
|---|---|
| Final score | `20.5` |
| S1 | `x1.22` |
| S2 | `x0.85` |
| S3 | `x1.73` |
| S4 | `x1.28` |
| Error rate | `0.0%` |
| Quality | `72.3%` |

## Limitations and Reproducibility

- Results depend on the availability and state of Kaggle GPU instances.
- Before the final measurement, it is necessary to wait for both backends to become ready and for warmup to finish.
- Unused speculative decoding parameters are left in the configuration for further experiments, but with `SPEC_MODE=off`, they do not activate speculative decoding.
- The 30B configuration is outside the scope of this README and is being tested separately.

## Failures and Issues

A lot of time was spent on the 8B model, which meant that I could not finish the 30B implementation. For the 8B model, I initially chose a direction that was not entirely correct: the routing was implemented in the simplest possible way, while a lot of time was spent experimenting with the parameter. A significant amount of time was also spent tuning the configuration and testing speculative decoding, which did not meet expectations: the gains in Stage 3 did not justify the losses in the other stages. I decided to keep the speculative decoding version for additional experiments.

Problems arose in Stage 2 — I could not find a way to reliably exceed the baseline results. I spent the most time on this stage, experimenting with MAX_NUM_SEQS, MAX_BATCHED, and AFFINITY_SLACK, but could not achieve a good result.

## Use of AI

Due to my limited MLOps experience, I frequently had to consult AI models to understand the large amount of information and to write an acceptable router. I made all architectural decisions myself, but sometimes used AI for implementation.
