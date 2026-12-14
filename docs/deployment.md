# Deployment Guide

## Overview

The Financial Research Copilot is packaged as a CPU-optimized
Docker image and has been deployed to AWS EC2.

The current deployment is intended for private development
and research validation rather than public production use.

**Validated application image:** `financial-research-copilot:0.1.2`

## Prerequisites

- Python 3.11 or later.
- uv dependency management.
- Docker with BuildKit support.
- OpenAI API credentials.
- An initialized financial document vector store.
- AWS EC2 access for cloud deployment.

## Environment Configuration

Create the environment configuration:

```bash
cp .env.example .env
```

Configure the applicable environment variables:

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | LLM provider authentication |
| `COPILOT_API_KEY` | Research API authentication |
| `VECTOR_STORE_DIR` | Vector store location |
| `HF_HOME` | Hugging Face model cache location |

Preserve any additional SEC access and model configuration
variables defined in `.env.example`.

Generate an application API key:

```bash
uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Store the generated key in `.env`.

Never commit credentials, private SSH keys, or local
environment configuration to version control.

## Local Development

Install dependencies:

```bash
uv sync --locked
```

Start the application:

```bash
uv run uvicorn financial_research_copilot.api.main:app \
    --host 127.0.0.1 \
    --port 8000 \
    --env-file .env
```

Access the API documentation:

http://127.0.0.1:8000/docs

## Docker Image

### Build

```bash
docker build \
    --progress=plain \
    -t financial-research-copilot:0.1.2 .
```

### Image Optimization

The Docker image uses:

- A slim Python base image.
- Locked dependency resolution.
- CPU-specific PyTorch dependencies on Linux.
- Production-only dependency installation.
- BuildKit dependency caching.
- Separate dependency and application source layers.
- External runtime resources and model caching.

The original local image consumed approximately 9.62 GB
of disk space.

The optimized local image consumed approximately 1.68 GB,
representing an observed reduction of 82.5%.

The corresponding AWS x86-64 image consumed approximately
1.81 GB of disk space.

These measurements were obtained on different platforms
and should not be treated as directly equivalent.

## Persistent Runtime Resources

The application requires a populated vector store containing:

- `manifest.json`
- `chunks.json`
- `embeddings.npz`

The current deployment uses:

```text
data/vector_store/apple_10k/
```

The vector store is mounted into the container as a
read-only resource.

Create a persistent Hugging Face cache volume:

```bash
docker volume create copilot-hf-cache
```

This volume allows downloaded model resources to persist
across container replacements.

## Run the Container

```bash
docker run -d \
    --name copilot-api \
    --restart unless-stopped \
    -p 127.0.0.1:8000:8000 \
    --env-file .env \
    -v "$(pwd)/data/vector_store/apple_10k:/resources/vector_store:ro" \
    -v copilot-hf-cache:/resources/hf_cache \
    -e VECTOR_STORE_DIR=/resources/vector_store \
    -e HF_HOME=/resources/hf_cache \
    financial-research-copilot:0.1.2
```

The application listens inside the container on port 8000.

The host port is bound to the loopback interface, preventing
direct external access through the instance's public IP.

## AWS EC2 Infrastructure

### Validated Configuration

| Resource | Configuration |
|---|---|
| Instance type | t3.small |
| Region | us-east-2 |
| Operating system | Ubuntu 24.04 LTS |
| Architecture | x86-64 |
| CPU | 2 vCPUs |
| Memory | 2 GiB |
| Root storage | 20 GiB gp3 |
| Swap | 2 GiB |
| Container runtime | Docker |
| Build system | BuildKit |

### Network Configuration

The EC2 security group should permit SSH access from
authorized client IP addresses only.

Do not expose application port 8000 publicly.

Public HTTP and HTTPS ingress are not required for the
current private deployment.

### Install Docker

On the Ubuntu instance:

```bash
sudo apt update
sudo apt install -y docker.io docker-buildx
sudo systemctl enable --now docker
```

Verify the installation:

```bash
sudo docker run --rm hello-world
sudo docker buildx version
```

### Configure Swap

For a new instance without an existing swap file:

```bash
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```

Add the following entry to `/etc/fstab` once:

```text
/swapfile none swap sw 0 0
```

Verify memory and swap:

```bash
free -h
```

Swap provides additional memory headroom during image
builds but is not a substitute for sufficient physical RAM.

## Source Deployment

### Prepare the Source Archive

On the development machine:

```bash
git status --short
git archive --format=tar.gz \
    --output=/tmp/copilot-source.tar.gz HEAD
```

Only committed source files are included in the archive.

Verify that secrets and generated resources are not tracked
by Git before creating the archive.

### Transfer Resources

Set the current EC2 host:

```bash
EC2_HOST="ubuntu@YOUR_EC2_PUBLIC_DNS"
```

Create the remote deployment directory:

```bash
ssh -i ~/.ssh/copilot-dev.pem "$EC2_HOST" \
    'mkdir -p ~/copilot/data/vector_store'
```

Transfer the source archive:

```bash
scp -i ~/.ssh/copilot-dev.pem \
    /tmp/copilot-source.tar.gz \
    "$EC2_HOST:~/copilot/"
```

For the initial deployment, transfer the vector store:

```bash
scp -i ~/.ssh/copilot-dev.pem -r \
    data/vector_store/apple_10k \
    "$EC2_HOST:~/copilot/data/vector_store/"
```

Transfer the environment configuration separately:

```bash
scp -i ~/.ssh/copilot-dev.pem \
    .env \
    "$EC2_HOST:~/copilot/.env"
```

Only overwrite an existing remote environment file if
the local file contains the intended remote configuration.

### Build on EC2

Connect to the instance:

```bash
ssh -i ~/.ssh/copilot-dev.pem "$EC2_HOST"
```

Prepare the deployment:

```bash
cd ~/copilot
chmod 600 .env
tar -xzf copilot-source.tar.gz
rm copilot-source.tar.gz
```

Build the application image:

```bash
sudo docker build \
    --progress=plain \
    -t financial-research-copilot:0.1.2 .
```

Use the Docker run command documented above, adding
`sudo` when required by the host configuration.

## Remote Access

Create an SSH tunnel from the development machine:

```bash
ssh -N -o ExitOnForwardFailure=yes \
    -L 127.0.0.1:8001:127.0.0.1:8000 \
    -i ~/.ssh/copilot-dev.pem \
    "$EC2_HOST"
```

The remote application becomes accessible locally at:

```text
http://127.0.0.1:8001
```

The EC2 public DNS may change after stopping and
restarting the instance.

## Health and Readiness

### Liveness

```bash
curl -i http://127.0.0.1:8001/health
```

Expected response:

```json
{"status":"ok"}
```

### Readiness

```bash
curl -i http://127.0.0.1:8001/ready
```

Expected response:

```json
{
    "status": "ready",
    "vector_store": true,
    "llm_configured": true,
    "auth_configured": true
}
```

Readiness returns HTTP 503 if any required configuration
condition is unavailable.

The endpoint checks resource availability and credential
presence. It does not verify vector store integrity,
credential validity, or provider connectivity.

## Authentication Validation

### Unauthorized Request

```bash
curl -i -X POST http://127.0.0.1:8001/v1/rag \
    -H "Content-Type: application/json" \
    -d '{"question":"What was Apple revenue in FY2026?","k":3}'
```

Expected HTTP status: 401.

### Authenticated Request

From the local project directory:

```bash
COPILOT_KEY=$(uv run python -c 'from dotenv import dotenv_values; print(dotenv_values(".env")["COPILOT_API_KEY"].strip())')
```

```bash
curl -sS -X POST http://127.0.0.1:8001/v1/rag \
    -H "Content-Type: application/json" \
    -H "X-API-Key: $COPILOT_KEY" \
    -d '{"question":"What drove changes in Apple gross margins in FY2026?","k":3}' \
    -w '\nHTTP status: %{http_code}\nTotal time: %{time_total}s\n'
```

Expected HTTP status: 200.

Clear the temporary shell variable afterward:

```bash
unset COPILOT_KEY
```

The temporary variable avoids placing the literal key
in shell history. Expanded command arguments may still
be visible to local process inspection.

## Monitoring and Troubleshooting

Inspect running containers:

```bash
sudo docker ps
```

Inspect application logs:

```bash
sudo docker logs --tail 50 copilot-api
```

Inspect resource consumption:

```bash
sudo docker stats --no-stream copilot-api
free -h
df -h /
```

Inspect container stability:

```bash
sudo docker inspect \
    --format='OOMKilled={{.State.OOMKilled}} RestartCount={{.RestartCount}}' \
    copilot-api
```

| Symptom | Investigation |
|---|---|
| Connection refused | Check container status and startup logs |
| HTTP 401 | Verify the application API key |
| HTTP 503 on readiness | Inspect missing readiness conditions |
| HTTP 503 during research | Check retrieval availability or concurrency capacity |
| HTTP 502 | Inspect provider configuration and application logs |
| Container restart | Inspect logs, exit status, and memory availability |
| SSH connection failure | Verify instance status, public DNS, and security group |

## Incremental Deployment

For subsequent application versions:

1. Commit and validate the updated source.
2. Transfer the new source archive.
3. Update runtime configuration if required.
4. Build a new versioned Docker image.
5. Keep the existing container running until the build succeeds.
6. Stop and remove the existing container.
7. Launch the new image with compatible runtime resources.
8. Validate health, readiness, authentication, and research execution.
9. Retain the previous image for rollback.

The current replacement strategy introduces brief downtime.

## Rollback

If deployment validation fails:

```bash
sudo docker stop copilot-api
sudo docker rm copilot-api
```

Start the previous image using the same compatible
runtime configuration:

```bash
sudo docker run -d \
    --name copilot-api \
    --restart unless-stopped \
    -p 127.0.0.1:8000:8000 \
    --env-file .env \
    -v "$(pwd)/data/vector_store/apple_10k:/resources/vector_store:ro" \
    -v copilot-hf-cache:/resources/hf_cache \
    -e VECTOR_STORE_DIR=/resources/vector_store \
    -e HF_HOME=/resources/hf_cache \
    financial-research-copilot:0.1.1
```

Repeat health, readiness, and research smoke tests.

Version 0.1.1 does not enforce application-level API
authentication or concurrency safeguards.

A rollback to that version must remain restricted to
private SSH access.

The rollback procedure has been documented but has not
been exercised in a live rollback test.

## Cloud Validation Results

Version 0.1.2 was validated on December 13, 2026.

| Metric | Result |
|---|---:|
| Regression tests | 816 passed |
| Unauthorized requests | HTTP 401 |
| Health and readiness | HTTP 200 |
| Authenticated RAG | HTTP 200 |
| Authenticated agent | HTTP 200 |
| RAG first-request latency | 5.563 s |
| Agent latency | 3.445 s |
| Post-request container memory | 518.9 MiB |
| Available host memory | 1.0 GiB |
| Swap utilization | 0 B |
| Container restarts | 0 |
| OOMKilled | False |

These results represent smoke-test observations rather
than sustained performance benchmarks.

## Cost Management

Stop the EC2 development instance when it is not needed.

Stopping an instance generally stops instance compute
charges, but associated storage and other retained
resources may continue to incur charges.

Monitor AWS billing and configured budget alerts.

## Deployment Limitations

- Single-instance deployment.
- Shared API key authentication.
- Process-local concurrency control.
- No public HTTPS ingress.
- No distributed rate limiting.
- No zero-downtime deployment.
- No automated deployment pipeline.
- No sustained load testing.
- No persistent request-level tracing.
- Manual vector store preparation and transfer.