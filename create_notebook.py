import nbformat as nbf
import os

# Create a new notebook
nb = nbf.v4.new_notebook()

# Add a Markdown cell with the title and explanation
nb.cells.append(nbf.v4.new_markdown_cell("""\
# 🚀 Credit Card Fraud Detection Pipeline

This notebook allows you to interactively build, compile, and submit the Kubeflow Pipeline directly to your local Kubernetes cluster.
Make sure you have your port-forward running before submitting!

```bash
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8081:80
```
"""))

# Read the pipeline python script
with open("fraud_detection_pipeline.py", "r", encoding="utf-8") as f:
    code = f.read()

# We want to extract the imports and component definitions
# A simple way is to just put the entire script in one cell, 
# but let's make it a bit more interactive by removing the argparse block
# and just leaving the `fraud_detection_pipeline` function, and adding a new cell to compile/run.

# Let's split the code roughly before `if __name__ == "__main__":`
import re
match = re.search(r'# =============================================================================\n# Main', code)
if match:
    pipeline_code = code[:match.start()].strip()
else:
    pipeline_code = code

nb.cells.append(nbf.v4.new_markdown_cell("""\
## 1. Define Pipeline Components
The cell below defines our 4 pipeline components using the KFP SDK.
"""))

nb.cells.append(nbf.v4.new_code_cell(pipeline_code))

nb.cells.append(nbf.v4.new_markdown_cell("""\
## 2. Compile & Submit Pipeline to Cluster
This cell uses the KFP Client to submit the pipeline run directly to our local cluster.
"""))

submission_code = """\
from kfp import compiler, Client

# 1. Compile the pipeline to YAML
yaml_file = "fraud_detection_pipeline.yaml"
compiler.Compiler().compile(
    pipeline_func=fraud_detection_pipeline,
    package_path=yaml_file
)
print(f"✅ Pipeline compiled to {yaml_file}")

# 2. Connect to the KFP API server via port-forward
client = Client(host="http://localhost:8081")

# 3. Submit the pipeline run
run = client.create_run_from_pipeline_func(
    fraud_detection_pipeline,
    arguments={
        "n_samples": 10000,
        "fraud_ratio": 0.05,
        "n_estimators": 200,
        "max_depth": 15,
    },
    experiment_name="fraud-detection-experiment"
)

print(f"🚀 Pipeline run submitted to cluster!")
print(f"🔗 View it in the UI: http://localhost:8081/#/runs/details/{run.run_id}")
"""

nb.cells.append(nbf.v4.new_code_cell(submission_code))

# Write to file
with open("fraud_detection.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("fraud_detection.ipynb created successfully!")
