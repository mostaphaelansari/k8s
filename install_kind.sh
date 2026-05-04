#!/bin/bash
set -e
echo "=== Installing kind ==="
curl -Lo kind https://kind.sigs.k8s.io/dl/v0.27.0/kind-linux-amd64
chmod +x kind
mv kind /usr/local/bin/
