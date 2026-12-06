# G2LA

G2LA aligns Mashup–API interaction graphs with a large language model for complementary Web API recommendation. A LightGCN encoder learns graph representations, and role-specific projectors turn them into graph tokens for an LLM predictor.

## Run

Use Python 3.11 and install the dependencies.

```bash
pip install -r requirements.txt
python smoke.py
```

The CPU smoke test uses synthetic data and a tiny local model. For the masked-text experiment, place `API_desc.csv`, `Mashup_desc.csv`, `train.txt`, and `test.txt` from the [TSSGCF ProgrammableWeb split](https://github.com/IntelligentServiceLab/TSSGCF/tree/3b4f1b4e22ea988ac7878ef336fefcf39a639b58/Data) in `data/`. Use a BF16-capable CUDA GPU and access to [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct).

```bash
hf auth login
python train.py --out runs/g2la
python retrieve.py
python evaluate.py --checkpoint runs/g2la/checkpoint.pt --pool runs/top100.json
```

The training settings and model revisions are in [recipe.json](recipe.json). Evaluation reports Recall and NDCG at 5, 10, and 15. The [archived candidate pool](https://github.com/Xzx206726/GTSC/blob/0d7b490d9dc48e86fe4a2069baac8ea27d2db724/data/top100.json.gz) can also be passed to `--pool` to evaluate on the candidate set used in the paper.
