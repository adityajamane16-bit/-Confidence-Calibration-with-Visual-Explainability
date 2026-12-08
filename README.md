# model-confidence-calibrator

ResNet-18 on CIFAR-10 with Temperature Scaling, Adaptive Class-wise Temperature Scaling, a confidence-threshold risk
dashboard and Grad-CAM, in Streamlit.

```bash
pip install -r requirements.txt
python -m training.train --epochs 30          # standard ResNet-18 (width 64); CIFAR-10 downloads automatically
python -m training.evaluate                   # fits calibrators on the calibration split, evaluates on the test split
python -m pytest -q                           # unit tests
streamlit run app.py                          # dashboard
```
CPU-only / slow machine: `python -m training.train --width 12 --epochs 12 --time-budget 270 --resume` (re-run until it
prints TRAINING COMPLETE). If CIFAR-10 cannot be downloaded, set `CIFAR10_PNG_DIR` to a folder `{train,test}/<class>/*.{png,jpg}`.
Splits: 40k train / 5k validation / 5k calibration (all from the official train set) + 10k untouched test.
The checkpoint and results included in this zip come from the width-12, 12-epoch CPU run (see results/metrics.json).
