# OVAL

**Online Value Adaptation for Test-Time Alignment**

OVAL improves inference-time search by turning lookahead continuations into supervision for a lightweight value correction. The language model and initial critic remain frozen. Only a prompt-specific residual is updated during generation, and its accumulated evidence carries forward across response segments.

## Method

For each prompt, OVAL repeatedly:

1. Samples candidate segments conditioned on the prompt and the response prefix.
2. Generates bounded lookahead continuations and scores them with the initial critic.
3. Backs up continuation scores to form pairwise preferences between candidate segments.
4. Accumulates preference gradients and updates a regularized residual using Follow-the-Regularized-Leader (FTRL).
5. Selects the next segment using the adapted value and lookahead scores, then continues from the updated prefix.

For candidate features $\phi(s,a)$, the adapted value is

$$
V_t(s,a)=\phi(s,a)^\top(w_0+\delta_t),
$$

where $w_0$ is the initial critic and $\delta_t$ is reset for each new prompt. OVAL inference uses the released critic and does not require an external reward model. The Qwen3-8B UltraFeedback example uses 12 candidate segments per step and two lookahead continuations per candidate.

## Repository structure

```text
jftta/
├── README.md
├── exp/
│   ├── run.py                    OVAL inference entry point
│   ├── requirements.txt
│   ├── configs/oval.json         Default Qwen UltraFeedback settings
│   ├── data/eval500.jsonl        UltraFeedback test prompts
│   └── src/
│       ├── oval.py              Segment search and FTRL updates
│       ├── value_head/          Critic loading and hidden-state features
│       ├── models.py            Model loading and generation
│       ├── search_common.py     Shared search utilities
│       ├── baselines/           Baseline inference implementations
│       └── rewards.py           Reward-model utilities
├── annotation/
├── budget_cmp/
├── plot/
├── rr2/
└── runtime/
```

`exp/` contains the main OVAL experiment.

## Try OVAL

From the repository root, install the inference dependencies.

```bash
pip install -r exp/requirements.txt
```

Choose a preset from the [released checkpoints](https://huggingface.co/aaaa12138/test1/tree/main). The HelpSteer2 presets reuse the UltraFeedback model directory for the same backbone and load their own critics.

| Preset | Model directory | Critic directory | Dimensions |
| --- | --- | --- | --- |
| `qwen_uf` | `qwen_uf_ckpt_try/model` | `qwen_uf_ckpt_try/critics` | 4 UltraFeedback dimensions |
| `qwen_hs` | `qwen_uf_ckpt_try/model` | `qwen_hs_ckpt_try/critics` | 5 HelpSteer2 dimensions |
| `llama_uf` | `llama_uf_ckpt_try/model` | `llama_uf_ckpt_try/critics` | 4 UltraFeedback dimensions |
| `llama_hs` | `llama_uf_ckpt_try/model` | `llama_hs_ckpt_try/critics` | 5 HelpSteer2 dimensions |

Both Qwen presets use the merged Qwen3-8B policy. Both Llama presets use Llama-3-8B-Instruct. The runner restores the saved feature layer, system prompt, and search settings for each critic. The original Qwen UltraFeedback release uses the defaults in `exp/configs/oval.json`.

Run all dimensions of the included 500 UltraFeedback prompts with either backbone.

```bash
python exp/run.py --preset qwen_uf --device cuda:0
python exp/run.py --preset llama_uf --device cuda:0
```

For HelpSteer2, provide a JSONL file with a unique `prompt_id` and a nonempty `prompt` on each line.

```bash
python exp/run.py --preset qwen_hs --prompts /path/to/helpsteer2.jsonl --device cuda:0
python exp/run.py --preset llama_hs --prompts /path/to/helpsteer2.jsonl --device cuda:0
```

Each preset writes one response file per dimension under `outputs/<preset>/`. Use `--dimension helpfulness` to run one dimension or `--resume` to continue an interrupted run.
