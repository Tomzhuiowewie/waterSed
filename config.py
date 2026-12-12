"""加载、校验和展开分组实验配置。"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

DEFAULT_CONFIG = Path(__file__).with_name('config') / 'train_attention_pinn.yaml'
BOUNDARY_LOSS_DEFAULTS = dict(bc_q=1.0, bc_z=1.0, bc_qs=1.0)


def validate_config(cfg, inference_mode):
    if inference_mode:
        if not cfg.data.infer or not cfg.output.checkpoint:
            raise ValueError('推理需要 data.infer 和 output.checkpoint')
    elif not cfg.data.train:
        raise ValueError('训练需要 data.train')

    if min(cfg.model.values()) < 1:
        raise ValueError('模型参数必须为正')
    if cfg.model.width % cfg.model.heads:
        raise ValueError('width 必须能被 heads 整除')
    if min(cfg.sampling.values()) < 1:
        raise ValueError('采样参数必须为正')
    if min(cfg.training.values()) <= 0:
        raise ValueError('训练参数必须为正')
    if cfg.runtime.threads < 1:
        raise ValueError('threads 必须为正')
    if cfg.physics.get('exner_normalization', 0) not in (0, 1):
        raise ValueError('exner_normalization must be 0 or 1')
    if min(*cfg.loss.values(), *cfg.physics.values()) < 0:
        raise ValueError('损失权重不能为负')


def load_config(model_kind, description, *, default_path=DEFAULT_CONFIG):
    """加载并校验实验配置, 并将命令行覆盖应用到配置中"""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--config', type=Path, default=default_path)
    parser.add_argument('--infer', action='store_true', help='使用 data.infer 指定的工况进行推理')
    parser.add_argument('overrides', nargs='*', metavar='section.key=value', help='例如 training.epochs=300')
    cli = parser.parse_intermixed_args()
    if any('=' not in item for item in cli.overrides):
        parser.error('请用 section.key=value 覆盖配置')

    try:
        cfg = OmegaConf.load(cli.config)
        if cli.config.resolve() == DEFAULT_CONFIG.resolve():
            project_root = DEFAULT_CONFIG.resolve().parents[2]
            for group in (cfg.data, cfg.output):
                for key, value in group.items():
                    if value is not None and not Path(value).is_absolute():
                        group[key] = str(project_root / value)
        for key, value in BOUNDARY_LOSS_DEFAULTS.items():
            cfg.loss.setdefault(key, value)
        cfg.loss.setdefault('mb_rate', 0.0)
        cfg.sampling.setdefault('mb_rate_points', 1024)
        cfg.physics.setdefault('exner_normalization', 0)
        OmegaConf.set_struct(cfg, True)
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(cli.overrides))
        if cfg.runtime.device == 'auto':
            cfg.runtime.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if cfg.output.out is None:
            cfg.output.out = f'model_{model_kind}.pt'
        validate_config(cfg, cli.infer)
        if not cli.infer and Path(cfg.output.out).with_suffix('.yaml').resolve() == cli.config.resolve():
            raise ValueError('实验配置输出与输入 YAML 路径相同，请设置其他 output.out')
    except (OSError, OmegaConfBaseException, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return cfg, cli.infer


def flatten_config(cfg):
    fields = {key: value for section, group in cfg.items() if section != 'loss'
              for key, value in group.items()}
    fields.update({f'loss_{key}': value for key, value in cfg.loss.items()})
    for key, value in BOUNDARY_LOSS_DEFAULTS.items():
        fields.setdefault(f'loss_{key}', value)
    fields.setdefault('loss_mb_rate', 0.0)
    fields.setdefault('mb_rate_points', 1024)
    fields.setdefault('exner_normalization', 0)
    return SimpleNamespace(**fields)
