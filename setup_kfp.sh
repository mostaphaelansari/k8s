#!/bin/bash
set -e

echo "=== Deploying KFP Standalone ==="
export PIPELINE_VERSION=2.16.0
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=$PIPELINE_VERSION"
echo "Waiting for CRDs to be established..."
kubectl wait --for condition=established --timeout=60s crd/applications.app.k8s.io || true
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/env/platform-agnostic?ref=$PIPELINE_VERSION"

echo "=== Setup complete ==="
echo "Port forward with:"
echo "kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8080:80"
