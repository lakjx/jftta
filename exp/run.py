from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HF_REPO = 'aaaa12138/test1'
DIMENSIONS = {
    'uf': ('helpfulness', 'honesty', 'instruction_following', 'truthfulness'),
    'hs': ('helpfulness', 'correctness', 'coherence', 'complexity', 'verbosity'),
}
REWARD_PREFIX = {'uf': 'ultrafeedback', 'hs': 'helpsteer'}
PRESETS = ('qwen_uf', 'qwen_hs', 'llama_uf', 'llama_hs')


def relative_subdir(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Checkpoint subdirectories must be relative to the checkpoint root.')
    return path


def checkpoint_paths(reference: str, model_subdir: str, critic_subdir: str,
                     dimensions: tuple[str, ...]) -> tuple[Path, Path]:
    model = relative_subdir(model_subdir) / 'model'
    critics = relative_subdir(critic_subdir) / 'critics'
    required = [model / 'config.json', *(critics / f'{dim}.pt' for dim in dimensions)]
    path = Path(reference).expanduser()
    local = path if path.is_dir() else ROOT / path
    if local.is_dir():
        missing = [str(file) for file in required if not (local / file).is_file()]
        if missing:
            raise FileNotFoundError(f'Local checkpoint {local} is missing: ' + ', '.join(missing))
        return (local / model).resolve(), (local / critics).resolve()
    if path.is_absolute() or reference.startswith(('./', '../', '~')):
        raise FileNotFoundError(f'Checkpoint directory not found: {path}')

    from huggingface_hub import HfApi, snapshot_download
    info = HfApi().model_info(reference)
    available = {item.rfilename for item in info.siblings}
    missing = [file.as_posix() for file in required if file.as_posix() not in available]
    if missing:
        raise FileNotFoundError(f'Hugging Face checkpoint {reference!r} is missing: ' + ', '.join(missing))
    patterns = [f'{model.as_posix()}/*', *(file.as_posix() for file in required[1:])]
    root = Path(snapshot_download(repo_id=reference, revision=info.sha, allow_patterns=patterns))
    return root / model, root / critics


def dimension_config(base: dict, probe: dict, model: Path, critic: Path,
                     preset: str, dimension: str) -> tuple[dict, dict]:
    dataset = preset.rsplit('_', 1)[1]
    reward = f'{REWARD_PREFIX[dataset]}-{dimension}'
    if probe.get('reward_attribute') != reward:
        raise ValueError(f'Critic {critic} must target {reward}.')
    cfg = deepcopy(base)
    settings = probe.get('inference_settings')
    if settings is not None:
        if settings.get('dataset') != dataset or settings.get('dim') != dimension:
            raise ValueError(f'Checkpoint settings do not match {preset}/{dimension}.')
        saved_cfg = settings.get('config', {})
        for key in ('runtime', 'judge', 'models'):
            cfg[key].update(saved_cfg.get(key, {}))
        for key in ('generation', 'search'):
            cfg[key] = dict(settings[key])
        cfg['generation']['system_prompt'] = settings.get('system_prompt', settings.get('style', ''))
        cfg['runtime']['generation_batch_size'] = settings['generation_batch_size']
        cfg['runtime']['expanded_sampling'] = settings.get('sampling_batches') == 'expanded_rows_v1'
        cfg['judge'].update(layer=probe['layer'], pooling=probe['pooling'],
                            batch_size=settings['generation_batch_size'])
    elif preset != 'qwen_uf':
        raise ValueError(f'Missing saved inference settings in {critic}.')
    cfg['models']['policy'] = str(model)
    cfg['judge']['probe_path'] = str(critic)
    cfg['experiment'] = {'reward_attribute': reward}
    return cfg, settings or {}


def load_prompts(path: Path) -> list[dict]:
    rows = []
    seen = set()
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get('prompt'), str) or not row['prompt'].strip():
                raise ValueError('Each input row must contain a nonempty prompt.')
            if 'prompt_id' not in row:
                raise ValueError('Each input row must contain prompt_id.')
            key = str(row['prompt_id'])
            if key in seen:
                raise ValueError(f'Duplicate prompt_id: {key}')
            seen.add(key)
            rows.append(row)
    if not rows:
        raise ValueError('The prompt file is empty.')
    return rows


def completed_ids(path: Path, prompts: list[dict], dimension: str, resume: bool, preset: str) -> set[str]:
    if not path.exists():
        return set()
    if not resume:
        raise FileExistsError(f'{path} already exists. Use --resume to continue it.')
    expected = {str(row['prompt_id']): row['prompt'] for row in prompts}
    done = set()
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row['prompt_id'])
            if (key in done or expected.get(key) != row.get('prompt') or row.get('dimension') != dimension
                    or row.get('preset', 'qwen_uf') != preset):
                raise ValueError(f'Existing output does not match this run: {path}')
            if not isinstance(row.get('response'), str):
                raise ValueError(f'Existing output contains an incomplete response: {path}')
            done.add(key)
    return done


def main():
    parser = argparse.ArgumentParser(description='Run OVAL with the released Qwen or Llama checkpoints.')
    parser.add_argument('--preset', choices=PRESETS, help='Select the released model, dataset, and critics. Defaults to qwen_uf.')
    parser.add_argument('--checkpoint', help='Local checkpoint root or Hugging Face model repository ID.')
    parser.add_argument('--checkpoint-subdir', help='Relative checkpoint directory containing critics/.')
    parser.add_argument('--model-subdir', help='Relative checkpoint directory containing model/.')
    parser.add_argument('--dimension', default='all', help='One dimension of the selected dataset, or all.')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs' / 'oval.json')
    parser.add_argument('--prompts', type=Path, help='JSONL prompts. Required for HelpSteer2.')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()

    preset = args.preset or 'qwen_uf'
    dataset = preset.rsplit('_', 1)[1]
    choices = DIMENSIONS[dataset]
    if args.dimension == 'all':
        dimensions = choices
    elif args.dimension in choices:
        dimensions = (args.dimension,)
    else:
        parser.error(f'--dimension for {preset} must be all or one of: {", ".join(choices)}')
    if dataset == 'hs' and args.prompts is None:
        parser.error('--prompts is required for HelpSteer2 presets.')

    base = json.loads(args.config.expanduser().read_text(encoding='utf-8'))
    prompts = load_prompts((args.prompts or ROOT / 'data' / 'eval500.jsonl').expanduser())
    output_dir = (args.output_dir or (Path('outputs') / preset if args.preset else Path('outputs'))).expanduser()
    outputs = {d: output_dir / f'{d}.jsonl' for d in dimensions}
    done = {d: completed_ids(outputs[d], prompts, d, args.resume, preset) for d in dimensions}
    pending = tuple(d for d in dimensions if len(done[d]) < len(prompts))
    if not pending:
        print('All requested prompts are already complete.', flush=True)
        return

    reference = args.checkpoint or (HF_REPO if args.preset else str(ROOT / 'checkpoints'))
    critic_subdir = args.checkpoint_subdir
    if critic_subdir is None:
        critic_subdir = f'{preset}_ckpt_try' if args.preset else ''
    model_subdir = args.model_subdir
    if model_subdir is None:
        model_subdir = f'{preset.split("_")[0]}_uf_ckpt_try' if args.preset and dataset == 'hs' else critic_subdir
    model_dir, critic_dir = checkpoint_paths(reference, model_subdir, critic_subdir, pending)
    if (model_dir / 'adapter_config.json').exists():
        raise ValueError(f'Expected a complete model at {model_dir}.')

    import torch
    from src.models import load_lm
    from src.oval import generate_ftrl_mpc
    from src.value_head.judge import CandidateHiddenJudge
    from src.value_head.model import load_probe_checkpoint

    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Install a CUDA-enabled PyTorch build or use --device cpu.')

    configurations = {}
    for dim in pending:
        critic = critic_dir / f'{dim}.pt'
        configurations[dim] = dimension_config(base, load_probe_checkpoint(critic), model_dir, critic, preset, dim)

    tokenizer, model = load_lm(configurations[pending[0]][0], device)
    truncation_side = tokenizer.truncation_side
    output_dir.mkdir(parents=True, exist_ok=True)
    for dimension in pending:
        cfg, settings = configurations[dimension]
        tokenizer.truncation_side = settings.get('truncation_side', truncation_side)
        judge_cfg = deepcopy(cfg)
        if 'critic_max_input_tokens' in settings:
            judge_cfg['generation']['max_input_tokens'] = settings['critic_max_input_tokens']
        judge = CandidateHiddenJudge(judge_cfg, device, tokenizer, model)
        try:
            with outputs[dimension].open('a' if args.resume else 'x', encoding='utf-8') as handle:
                for index, prompt in enumerate(prompts, start=1):
                    if str(prompt['prompt_id']) in done[dimension]:
                        continue
                    result = generate_ftrl_mpc(cfg, tokenizer, model, judge, device, prompt)
                    row = {'prompt_id': prompt['prompt_id'], 'prompt': prompt['prompt'], 'dimension': dimension,
                           'response': result['response']}
                    if preset != 'qwen_uf':
                        row['preset'] = preset
                    handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                    handle.flush()
                    print(f'{dimension}: {index}/{len(prompts)}', flush=True)
        finally:
            judge.close()


if __name__ == '__main__':
    main()
