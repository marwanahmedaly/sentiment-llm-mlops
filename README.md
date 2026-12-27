# LLM sentiment service: MLOps pipeline

**Two versions of one LLM, from experiment to canary release: MLflow tracking and registry, 4-bit quantization, vLLM serving, an 80/20 A/B router, and a rollout that stops if the new version drifts.**

Team project for CISC 814 DevOps & MLOps, Queen's University (June 2026), team of 4. **I led the team**, set up MLflow, served both models with vLLM and fixed the final Kubernetes deployment.

**Stack:** Python · Qwen2.5-1.5B · MLflow · GPTQ (gptqmodel) · vLLM · FastAPI · Evidently · Kubernetes (k3d, GPU) · Argo Rollouts · Prometheus · Grafana

```
few-shot runs ─┐                      ┌→ V1 original (vLLM) ─┐
               ├→ MLflow registry ────┤                      ├← router 80/20 → prediction logs → drift report
GPTQ 4-bit ────┘  champion/challenger └→ V2 4-bit   (vLLM) ──┘

release: canary 20% → drift check → 50% → 80% → 100%
```

It follows the first part of the course: [sentiment-api-cicd](https://github.com/marwanahmedaly/sentiment-api-cicd) and [sentiment-api-gitops](https://github.com/marwanahmedaly/sentiment-api-gitops).

## What it does

- **Experiments:** 1, 3 and 5-shot prompts, each logged to MLflow with its parameters, metrics and reports.
- **Quantization:** GPTQ to 4 bits with 48 calibration samples, then the same evaluation on the smaller model.
- **Registry:** the best few-shot run becomes `champion` and the quantized run becomes `challenger`.
- **Serving:** one vLLM server per version. A FastAPI router splits the traffic 80/20, logs every prediction and reports the split at `/stats`.
- **Drift check:** Evidently compares the predictions of both versions.
- **Release:** Argo Rollouts sends 20% to the new version, runs the drift job, and continues only if the score in Prometheus is below 0.5.

## Results

| | |
|---|---|
| Model size | 3.0 GB → 1.08 GB (2.8x smaller) |
| Accuracy, original model | 0.90 with 1 example, 1.00 with 3 and 5 |
| Accuracy, 4-bit model | 0.90 |
| Router split | 197 and 53 of 250 test requests |
| Drift score | 0.2, under the 0.5 limit |

**Read the accuracy with care.** The test file is 10 sentences repeated to 100 rows, made to check that the pipeline works. It says little about real text. The latency difference between the two versions was not statistically significant (p = 0.135).

## Structure

```
training/       few-shot experiments, MLflow setup, model registration
quantization/   GPTQ quantization and evaluation
serving/        A/B traffic router
monitoring/     drift detection and the analysis job image
k8s/            rollout, analysis template, services, dashboard
scripts/        quick test of both vLLM servers
results/        outputs of the quantized model and the server test
```

## Run it

You need an NVIDIA GPU. MLflow runs on port 5050 in these examples. The model weights are not in this repository: step 2 creates the 4-bit model.

```bash
# 1. Packages
pip install -r training/requirements.txt gptqmodel
mlflow server --host 0.0.0.0 --port 5050

# 2. Experiments and quantization (in a second terminal)
cd training && python -m src.train

# 3. Register both versions
python -m src.registration --tracking-uri http://localhost:5050 \
  --experiment-name sentiment-qwen2.5-experiments --experiment-type few_shot --alias champion
python -m src.registration --tracking-uri http://localhost:5050 \
  --experiment-name sentiment-qwen2.5-experiments --experiment-type quantization_eval --alias challenger

# 4. Serve both versions (vLLM installed), one terminal each, still in training/
python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-1.5B \
  --port 8001 --max-model-len 512 --gpu-memory-utilization 0.45 --enforce-eager
python -m vllm.entrypoints.openai.api_server --model ./qwen2.5-1.5b-gptq-4bit \
  --port 8002 --max-model-len 512 --gpu-memory-utilization 0.45 --enforce-eager

# 5. Router, from the main folder
cd serving && uvicorn traffic_router:app --port 8000
```

The files in `k8s/` expect a GPU cluster with Argo Rollouts, the Prometheus stack and a Pushgateway. The image and service addresses point to the course's servers, so change them for your own cluster.

This was coursework on a course GPU machine, not a production system.

## Team

| | Main work |
|---|---|
| **Marwan Aly** (team lead) | MLflow setup, vLLM serving, final Kubernetes and Grafana fixes |
| Manar Elabsi | Few-shot experiments, A/B router |
| Mohamed Othman | Quantization, drift monitoring, cluster setup |
| Aya Abdelmonem | Model registry, rollout and analysis manifests |

The course gave us starter code. The drift detector, the analysis job, the dashboard, the services and the data loader are from that starter. We wrote or completed the experiments' tracking, the quantized model's evaluation, the registration, the router, the rollout and the analysis template.
