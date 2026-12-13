#!/usr/bin/env bash
# Run the whole pipeline in order. Usage:
#   bash scripts/run_all.sh configs/smoke.yaml        # CPU smoke test on synthetic data (~5 min)
#   bash scripts/run_all.sh configs/default.yaml      # real run on GPU (hours; see README)
set -euo pipefail
CFG=${1:-configs/default.yaml}
AUTHOR=${AUTHOR:-"Student Name"}

python -m cxr.data --config "$CFG"
for m in resnet18 vgg19 custom_cnn; do
  python -m cxr.train --config "$CFG" --model "$m"
done
python -m cxr.evaluate --config "$CFG" --model all
python -m cxr.plots --config "$CFG"
for m in resnet18 vgg19 custom_cnn; do
  python -m cxr.gradcam --config "$CFG" --model "$m"
done
BEST=$(python - "$CFG" <<'EOF'
import sys, pandas as pd, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
df = pd.read_csv(f"{cfg['output_dir']}/comparison/model_comparison.csv")
print(df.sort_values("mean_auroc", ascending=False).iloc[0]["model"])
EOF
)
echo "Best model: $BEST"
python -m rag.index --config "$CFG" --build
python -m rag.interpret --config "$CFG" --model "$BEST" --n 6
python -m rag.eval_rag --config "$CFG"
python report/make_report.py --config "$CFG" --author "$AUTHOR"
