# perception-sentinel

LLM-augmented fault-tolerant AV perception pipeline targeting Waymo SRE/infra roles.

## Architecture
- CARLA headless on Modal T4 GPU (sensor simulation)
- YOLOv8 primary perception (p99 SLO: 40ms)
- Nemotron 550B fallback when SLO breached or sensor degrades
- NeMo Guardrails validates all LLM control outputs
- Prometheus + Grafana for observability
- Chaos module for fault injection

## Stack
- Python 3.11+
- Modal (CARLA + YOLOv8 on T4)
- FastAPI (control server)
- NeMo Guardrails (output validation)
- Prometheus + Grafana (Docker)
- CARLA 0.9.15

## Env vars needed
- NVIDIA_API_KEY (Nemotron 550B)
- MODAL_TOKEN_ID / MODAL_TOKEN_SECRET

## Folder structure
- carla_server/ — Modal deployment for CARLA headless
- perception/ — YOLOv8 primary pipeline
- fallback/ — Nemotron 550B fallback logic
- watchdog/ — SLO monitor, breach detection
- observability/ — Prometheus metrics, Grafana dashboards
- chaos/ — fault injection module
- control/ — CARLA control interface
- infra/ — Docker Compose, configs
