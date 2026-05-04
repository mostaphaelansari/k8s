# 🚀 Kubeflow Pipelines on Kubernetes — Credit Card Fraud Detection

A hands-on tutorial for building, compiling, and running a **Kubeflow Pipeline** on a lightweight, local Kubernetes cluster using `kind`.

## 📋 What You'll Build

An end-to-end ML pipeline for **credit card fraud detection** with 4 stages:

```
┌──────────────────┐     ┌──────────────────────┐     ┌──────────────────┐     ┌──────────────────────┐
│  Data Ingestion  │────▶│ Feature Engineering  │────▶│  Model Training  │────▶│  Model Evaluation   │
│                  │     │                      │     │                  │     │                      │
│ 10K synthetic    │     │ Amount ratios        │     │ Random Forest    │     │ Precision, Recall   │
│ transactions     │     │ Night flags          │     │ 200 trees        │     │ F1, AUC-ROC         │
│ 5% fraud rate    │     │ Risk scores          │     │ Balanced weights │     │ Confusion matrix    │
└──────────────────┘     └──────────────────────┘     └──────────────────┘     └──────────────────────┘
```

## ⚡ Prerequisites

- **Python 3.9+** (Python 3.11 recommended)
- **WSL (Windows Subsystem for Linux)**
- **Docker** (running)

## 🛠️ Infrastructure Setup

We will deploy a lightweight **Standalone KFP** (Kubeflow Pipelines) installation instead of the full Kubeflow platform. This uses significantly fewer resources and avoids crashing pods.

### 1. Install K8s Tools in WSL

Run these commands in WSL to install `kubectl` and `kind`:

```bash
# Install kubectl
curl -LO "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"
chmod +x kubectl
sudo mv kubectl /usr/local/bin/

# Install kind
curl -Lo kind https://kind.sigs.k8s.io/dl/v0.27.0/kind-linux-amd64
chmod +x kind
sudo mv kind /usr/local/bin/
```

### 2. Create the Kind Cluster

Create a local cluster with port 8080 exposed for the UI:

```bash
cat <<EOF > kind-config.yaml
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
  - role: control-plane
    extraPortMappings:
      - containerPort: 30080
        hostPort: 8080
        protocol: TCP
EOF

kind create cluster --name kubeflow --config kind-config.yaml
```

### 3. Deploy Kubeflow Pipelines Standalone

```bash
export PIPELINE_VERSION=2.16.0
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=$PIPELINE_VERSION"
kubectl wait --for condition=established --timeout=60s crd/applications.app.k8s.io
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/env/platform-agnostic?ref=$PIPELINE_VERSION"
```

Wait until the pods are ready:
```bash
kubectl wait --for=condition=available --timeout=300s deployment/ml-pipeline-ui -n kubeflow
kubectl wait --for=condition=available --timeout=300s deployment/ml-pipeline -n kubeflow
```

## 🚀 Running the Pipeline

### 1. Set up Python Environment

In your WSL terminal:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Port Forward the UI

In a separate terminal window, run:
```bash
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8081:80
```
*You can now open `http://localhost:8081` in your web browser to see the Kubeflow Pipelines dashboard.*

### 3. Submit the Pipeline to Kubernetes

Run the script to compile the pipeline to YAML and submit it to the cluster:

```bash
python fraud_detection_pipeline.py
```

You should see output like:
```
============================================================
  Kubeflow Pipelines -- Cluster Execution Mode
  Pipeline: Credit Card Fraud Detection
============================================================

  [OK] Pipeline compiled to fraud_detection_pipeline.yaml

  [OK] Pipeline run submitted to cluster!
  --> View it in the UI: http://localhost:8081/#/runs/details/xxxx-xxxx-xxxx
```

Click the link or go to your browser to watch the pipeline execute step-by-step!

> **Want to run locally without Kubernetes?**
> Pass the `--local` flag to run the entire pipeline on your local machine using subprocesses:
> `python fraud_detection_pipeline.py --local`

## 🧹 Cleanup

When you're done, you can delete the cluster to free up resources:

```bash
kind delete cluster --name kubeflow
```
