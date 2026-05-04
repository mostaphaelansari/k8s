#!/bin/bash
set -e

echo "=== 1. Installing kubectl ==="
curl -LO "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"
chmod +x kubectl
mv kubectl /usr/local/bin/

echo "=== 2. Creating Kind cluster ==="
# Running as the user, so we should switch to the user context if needed, but we'll run this script as user and use sudo for mv if needed.
