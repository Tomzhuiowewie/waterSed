"""
PINNfluence for multi-case hydrodynamic-sediment neural operators.

功能：
1. 损失分量影响分析
2. 训练工况影响分析
3. 工况-损失联合影响分析
4. 梯度范数及梯度对齐分析
5. 低秩 Arnoldi Hessian 近似
6. 影响占比与抵消程度分析
"""

import argparse
import importlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from omegaconf import OmegaConf


# region 1. 基础配置

LOSS_NAMES = (
    'h', 'Z_aux', 'Q', 'Qs', 'Mb', 'Mb_rate',
    'continuity', 'momentum', 'exner',
    'bc_q', 'bc_z', 'bc_qs', 'geometry', 'wet'
)

TARGET_NAMES = ('h', 'Q', 'Qs', 'mb')


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--module', default='train_attention_pinn')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--config', default=None)
    parser.add_argument('--output', default='out/pinnfluence')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=42)

    # 固定采样规模
    parser.add_argument('--data-points', type=int, default=512)
    parser.add_argument('--sediment-intervals', type=int, default=256)
    parser.add_argument('--physics-volumes', type=int, default=128)
    parser.add_argument('--boundary-points', type=int, default=128)

    # 验证集采样
    parser.add_argument('--val-points', type=int, default=2048)
    parser.add_argument('--val-intervals', type=int, default=1024)

    # Hessian 近似
    parser.add_argument('--hessian-cases', type=int, default=8)
    parser.add_argument('--arnoldi-rank', type=int, default=24)
    parser.add_argument('--damping', type=float, default=0.01)

    # 参数分析范围
    parser.add_argument('--scope', choices=['heads', 'decoder', 'all'], default='decoder')

    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_parameters(model, scope):
    prefixes = {
        'heads': ('z.', 'q.', 'qs.', 'mb.'),
        'decoder': ('shared.', 'z.', 'q.', 'qs.', 'mb.'),
    }

    selected = []

    for name, parameter in model.named_parameters():
        active = scope == 'all' or name.startswith(prefixes[scope])
        parameter.requires_grad_(active)

        if active:
            selected.append(parameter)

    if not selected:
        raise RuntimeError('No parameters selected.')

    return selected


# endregion


# region 2. 梯度计算

def flat_gradient(loss, parameters, create_graph=False, retain_graph=False):
    if not loss.requires_grad:
        return torch.cat([
            torch.zeros_like(p).reshape(-1) for p in parameters
        ])

    gradients = torch.autograd.grad(
        loss, parameters,
        create_graph=create_graph,
        retain_graph=retain_graph,
        allow_unused=True
    )

    return torch.cat([
        (g if g is not None else torch.zeros_like(p)).reshape(-1)
        for g, p in zip(gradients, parameters)
    ])


def vector_norm(vector):
    return torch.linalg.vector_norm(vector)


def cosine_similarity(a, b):
    denominator = (vector_norm(a) * vector_norm(b)).clamp_min(1e-12)
    return torch.dot(a, b) / denominator


def weighted_components(losses, args):
    """严格对应当前训练脚本 weighted_total_loss。"""
    weights = {
        'h': args.loss_h,
        'Z_aux': args.loss_z_aux,
        'Q': args.loss_q,
        'Qs': args.loss_qs,
        'Mb': args.loss_mb,
        'Mb_rate': args.loss_mb_rate,

        'continuity': args.physics_weight * args.loss_continuity,
        'momentum': args.physics_weight * args.loss_momentum,
        'exner': args.physics_weight * args.loss_exner,
        'wet': args.physics_weight * args.loss_wet,

        'geometry': args.geometry_weight * args.loss_geometry,

        'bc_q': args.loss_bc * args.loss_bc_q,
        'bc_z': args.loss_bc * args.loss_bc_z,
        'bc_qs': args.loss_bc * args.loss_bc_qs,
    }

    if 'Mb_rate' not in losses:
        if args.loss_mb_rate:
            raise ValueError('Selected module does not support Mb_rate supervision')
        losses = {**losses, 'Mb_rate': losses['Mb'].new_zeros(())}
    return {
        name: losses[name] * weights[name]
        for name in LOSS_NAMES
    }


# endregion


# region 3. 固定采样与训练工况梯度

def fixed_training_losses(module, model, case, scales, args, seed):
    """
    每次重建相同采样点。

    Hessian-vector product 与工况梯度分析必须使用
    可重复的训练目标，避免随机采样造成曲率变化。
    """
    devices = []

    if case['x'].is_cuda:
        devices = [case['x'].device.index or 0]

    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)

        if case['x'].is_cuda:
            torch.cuda.manual_seed(seed)

        losses = module.calculate_losses(model, case, scales, args)

    return weighted_components(losses, args)


def collect_case_gradients(
    module, model, case, scales, args, parameters, seed
):
    losses = fixed_training_losses(
        module, model, case, scales, args, seed
    )

    gradients = {}

    for name in LOSS_NAMES:
        gradient = flat_gradient(
            losses[name], parameters,
            retain_graph=True
        )

        gradients[name] = gradient.detach()

    return gradients


# endregion


# region 4. 验证集目标梯度

def validation_losses(module, model, case, scales, args, seed):
    """
    计算可微的验证目标。

    不调用原脚本 evaluate()，因为 evaluate()
    使用了 torch.no_grad() 和 item()。
    """
    device = case['x'].device
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    t, x, xf = case['t'], case['x'], case['xf']
    energy = case['reference_energy']

    context = model.context(case)

    ti = torch.randint(
        len(t), (args.val_points,),
        device=device, generator=generator
    )

    xi = torch.randint(
        len(x), (args.val_points,),
        device=device, generator=generator
    )

    level, discharge, mb = model.paired_centers(
        case, x[xi], t[ti], context
    )

    geometry = {
        key: case[key][xi]
        for key in ('bed0', 'rho_d', 'L', 'bed_weight', 'y')
    }

    mass = mb * case['L'][xi]

    bed = module.update_bed_geometry(geometry, mass)

    mass_ref = case['Mb'][ti, xi]

    if 'bed_true' in case:
        bed_ref = case['bed_true'][ti, xi]
    else:
        bed_ref = module.update_bed_geometry(geometry, mass_ref)

    depth = level - bed.amin(dim=-1)
    depth_ref = case['Z'][ti, xi] - bed_ref.amin(dim=-1)

    loss_h = module.relative_mse(
        depth, depth_ref, scales['h'], energy['h']
    )

    loss_q = module.relative_mse(
        discharge, case['Q'][ti, xi],
        scales['q'], energy['Q']
    )

    loss_mb = module.relative_mse(
        mb, mass_ref / case['L'][xi],
        scales['mb'], energy['Mb']
    )

    si = torch.randint(
        len(t) - 1, (args.val_intervals,),
        device=device, generator=generator
    )

    fi = torch.randint(
        len(xf), (args.val_intervals,),
        device=device, generator=generator
    )

    flux = model.paired_flux_average(
        case, xf[fi], t[si], t[si + 1], context
    )

    loss_qs = module.relative_mse(
        flux, case['Qs_avg'][si, fi],
        scales['qs'], energy['Qs']
    )

    return {
        'h': loss_h,
        'Q': loss_q,
        'Qs': loss_qs,
        'mb': loss_mb
    }


def collect_validation_gradients(
    module, model, cases, scales, args, parameters, *, seed_base=None
):
    gradients = {}
    if seed_base is None:
        seed_base = args.seed + 10000

    for case_index, case in enumerate(cases):
        losses = validation_losses(
            module, model, case, scales, args,
            seed=seed_base + case_index
        )

        case_gradients = {}

        for name in TARGET_NAMES:
            gradient = flat_gradient(
                losses[name], parameters,
                retain_graph=True
            ).detach()

            case_gradients[name] = gradient

            if name not in gradients:
                gradients[name] = gradient.clone()
            else:
                gradients[name] += gradient

        print(f'Validation gradient: {case_index + 1}/{len(cases)}')

    gradients = {
        name: gradient / len(cases)
        for name, gradient in gradients.items()
    }

    gradients['water'] = gradients['h'] + gradients['Q']
    gradients['sediment'] = gradients['Qs'] + gradients['mb']
    gradients['total'] = gradients['water'] + gradients['sediment']

    return gradients


# endregion


# region 5. Hessian-vector product

class HessianOperator:
    """
    固定工况、固定采样点下的经验训练损失 Hessian。

    不显式构造 P × P Hessian 矩阵。
    """

    def __init__(
        self, module, model, cases, scales,
        args, parameters, case_indices
    ):
        self.module = module
        self.model = model
        self.cases = cases
        self.scales = scales
        self.args = args
        self.parameters = parameters
        self.case_indices = case_indices

    def __call__(self, vector):
        result = torch.zeros_like(vector)

        for index in self.case_indices:
            losses = fixed_training_losses(
                self.module,
                self.model,
                self.cases[index],
                self.scales,
                self.args,
                seed=self.args.seed + index
            )

            total_loss = sum(losses.values())

            first_gradient = flat_gradient(
                total_loss,
                self.parameters,
                create_graph=True,
                retain_graph=True
            )

            directional_gradient = torch.dot(
                first_gradient, vector
            )

            hvp = flat_gradient(
                directional_gradient,
                self.parameters
            )

            result += hvp.detach()

        result /= len(self.case_indices)

        if not torch.isfinite(result).all():
            raise FloatingPointError('Non-finite Hessian-vector product.')

        return result


# endregion


# region 6. Arnoldi 低秩近似

def arnoldi(hessian, dimension, rank, device):
    """
    构造低秩 Krylov 子空间。

    对称 Hessian 投影后进行特征值分解。
    """
    q = torch.randn(dimension, device=device)
    q = q / vector_norm(q).clamp_min(1e-12)

    basis = []
    projected = torch.zeros(
        rank + 1, rank, device=device
    )

    for j in range(rank):
        basis.append(q)

        v = hessian(q)

        # 两次正交化，改善数值稳定性
        for _ in range(2):
            for i, qi in enumerate(basis):
                coefficient = torch.dot(qi, v)
                projected[i, j] += coefficient
                v = v - coefficient * qi

        beta = vector_norm(v)
        projected[j + 1, j] = beta

        print(
            f'Arnoldi {j + 1:02d}/{rank}: '
            f'beta={beta.item():.4e}'
        )

        if beta.item() < 1e-10:
            break

        q = v / beta

    basis_matrix = torch.stack(basis, dim=1)

    size = len(basis)
    small_hessian = projected[:size, :size]

    small_hessian = 0.5 * (
        small_hessian + small_hessian.T
    )

    eigenvalues, eigenvectors = torch.linalg.eigh(
        small_hessian
    )

    eigenbasis = basis_matrix @ eigenvectors

    return eigenvalues, eigenbasis


def inverse_hessian_vector(
    gradient, eigenvalues, eigenbasis, damping
):
    """
    阻尼低秩逆 Hessian 向量乘积。

    保留正、负曲率方向，不强制 Hessian 正定。
    """
    shifted = eigenvalues + damping

    sign = torch.where(
        shifted >= 0,
        torch.ones_like(shifted),
        -torch.ones_like(shifted)
    )

    safe_eigenvalues = sign * shifted.abs().clamp_min(damping)

    coordinates = eigenbasis.T @ gradient

    return eigenbasis @ (
        coordinates / safe_eigenvalues
    )


# endregion


# region 7. PINNfluence 分析

def influence_value(train_gradient, inverse_val_gradient):
    """
    负值：增加训练项权重预计降低验证误差。
    正值：增加训练项权重预计提高验证误差。
    """
    return -torch.dot(
        train_gradient, inverse_val_gradient
    ).item()


def analyze_influence(
    module, model, cases, case_names, scales,
    args, parameters, validation_gradients,
    inverse_validation_gradients
):
    case_rows = []
    component_rows = []
    gradient_rows = []

    loss_gradients = {
        name: torch.zeros_like(
            next(iter(validation_gradients.values()))
        )
        for name in LOSS_NAMES
    }

    for index, (case, case_name) in enumerate(zip(cases, case_names)):
        gradients = collect_case_gradients(
            module, model, case, scales, args,
            parameters, seed=args.seed + index
        )

        total_gradient = sum(gradients.values())

        case_row = {'case': case_name}

        for target, inverse_gradient in inverse_validation_gradients.items():
            case_row[target] = influence_value(
                total_gradient, inverse_gradient
            )

        case_rows.append(case_row)

        for name, gradient in gradients.items():
            loss_gradients[name] += gradient / len(cases)

            row = {
                'case': case_name,
                'loss': name
            }

            for target, inverse_gradient in inverse_validation_gradients.items():
                row[target] = influence_value(
                    gradient, inverse_gradient
                )

            component_rows.append(row)

        print(f'Training influence: {index + 1}/{len(cases)}')

    loss_rows = []

    for name, gradient in loss_gradients.items():
        influence_row = {'loss': name}

        gradient_row = {
            'loss': name,
            'gradient_norm': vector_norm(gradient).item()
        }

        for target, val_gradient in validation_gradients.items():
            influence_row[target] = influence_value(
                gradient,
                inverse_validation_gradients[target]
            )

            gradient_row[f'cos_{target}'] = cosine_similarity(
                gradient, val_gradient
            ).item()

            gradient_row[f'dot_{target}'] = torch.dot(
                gradient, val_gradient
            ).item()

        loss_rows.append(influence_row)
        gradient_rows.append(gradient_row)

    return (
        pd.DataFrame(loss_rows),
        pd.DataFrame(case_rows),
        pd.DataFrame(component_rows),
        pd.DataFrame(gradient_rows)
    )


# endregion


# region 8. 影响占比与抵消程度

def influence_statistics(loss_df):
    targets = [
        name for name in loss_df.columns
        if name != 'loss'
    ]

    fractions = loss_df.copy()
    cancellation_rows = []

    for target in targets:
        values = loss_df[target].to_numpy()

        absolute_sum = np.abs(values).sum()

        if absolute_sum > 1e-12:
            fractions[target] = np.abs(values) / absolute_sum

            cancellation = (
                1.0 - abs(values.sum()) / absolute_sum
            )
        else:
            fractions[target] = np.nan
            cancellation = np.nan

        cancellation_rows.append({
            'target': target,
            'signed_influence': values.sum(),
            'absolute_influence': absolute_sum,
            'cancellation': cancellation
        })

    return fractions, pd.DataFrame(cancellation_rows)


# endregion


# region 9. 可视化

def plot_heatmap(df, index_column, columns, output, title):
    values = df[columns].to_numpy()

    limit = max(
        np.nanmax(np.abs(values)),
        1e-12
    )

    height = max(5, len(df) * 0.28)

    fig, ax = plt.subplots(
        figsize=(9, height)
    )

    im = ax.imshow(
        values,
        cmap='RdBu_r',
        aspect='auto',
        vmin=-limit,
        vmax=limit
    )

    ax.set_xticks(np.arange(len(columns)))
    ax.set_xticklabels(columns)

    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df[index_column])

    ax.set_title(title)

    fig.colorbar(
        im, ax=ax,
        label='Influence'
    )

    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def plot_loss_fraction(df, output):
    targets = list(TARGET_NAMES)

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    bottom = np.zeros(len(targets))

    for _, row in df.iterrows():
        values = row[targets].to_numpy(dtype=float)

        ax.bar(
            targets,
            values,
            bottom=bottom,
            label=row['loss']
        )

        bottom += values

    ax.set_ylim(0, 1)
    ax.set_ylabel('Absolute influence fraction')
    ax.set_title('Loss-component influence decomposition')

    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc='upper left'
    )

    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


# endregion


# region 10. 主程序

def main():
    args = parse_args()
    set_seed(args.seed)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    module = importlib.import_module(args.module)

    checkpoint = torch.load(
        args.checkpoint,
        map_location=args.device,
        weights_only=True
    )

    if checkpoint['kind'] != module.MODEL_KIND:
        raise ValueError(
            f"Checkpoint kind={checkpoint['kind']}, "
            f"module kind={module.MODEL_KIND}"
        )

    if args.config:
        cfg = OmegaConf.load(args.config)
    else:
        saved_config = checkpoint.get('experiment_config')

        if saved_config is None:
            raise ValueError(
                'Checkpoint has no experiment_config. Use --config.'
            )

        cfg = OmegaConf.create(saved_config)

    train_args = module.flatten_config(cfg)

    # 覆盖分析采样量，不修改原始训练配置文件
    train_args.data_points = args.data_points
    train_args.sediment_intervals = args.sediment_intervals
    train_args.physics_volumes = args.physics_volumes
    train_args.boundary_points = args.boundary_points

    train_args.seed = args.seed
    train_args.val_points = args.val_points
    train_args.val_intervals = args.val_intervals

    scales = checkpoint['scales']

    model = module.MODEL_CLASS(
        scales, **checkpoint['config']
    ).to(args.device)

    model.load_state_dict(checkpoint['state'])
    model.eval()

    parameters = select_parameters(model, args.scope)

    dimension = sum(
        parameter.numel() for parameter in parameters
    )

    train_paths = module.collect_case_paths(train_args.train)
    val_paths = module.collect_case_paths(train_args.val)

    if not train_paths or not val_paths:
        raise ValueError('Training and validation cases are required.')

    module.validate_split_paths(
        train_args.train,
        train_args.val,
        getattr(train_args, 'test', None)
    )

    train_cases = [
        module.load_case(path, args.device)
        for path in train_paths
    ]

    val_cases = [
        module.load_case(path, args.device)
        for path in val_paths
    ]

    for case in train_cases + val_cases:
        case['reference_energy'] = module.prepare_reference_energy(
            case, scales
        )

    case_names = [
        Path(path).stem for path in train_paths
    ]

    print(f'Training cases: {len(train_cases)}')
    print(f'Validation cases: {len(val_cases)}')
    print(f'Parameter scope: {args.scope}')
    print(f'Analyzed parameters: {dimension}')

    # 1. 验证集目标梯度
    validation_gradients = collect_validation_gradients(
        module, model, val_cases, scales,
        train_args, parameters
    )

    # 2. 固定 Hessian 工况子集
    rng = random.Random(args.seed)

    hessian_indices = sorted(
        rng.sample(
            range(len(train_cases)),
            min(args.hessian_cases, len(train_cases))
        )
    )

    hessian = HessianOperator(
        module, model, train_cases,
        scales, train_args,
        parameters, hessian_indices
    )

    # 3. 禁用不支持二阶求导的 fused attention 内核
    from torch.nn.attention import sdpa_kernel, SDPBackend

    with sdpa_kernel(SDPBackend.MATH):
        eigenvalues, eigenbasis = arnoldi(
            hessian,
            dimension,
            min(args.arnoldi_rank, dimension),
            args.device
        )

    spectrum = pd.DataFrame({
        'eigenvalue': eigenvalues.detach().cpu().numpy()
    })

    spectrum.to_csv(
        output / 'hessian_spectrum.csv',
        index=False
    )

    # 4. 计算低秩逆 Hessian 向量乘积
    inverse_validation_gradients = {
        name: inverse_hessian_vector(
            gradient,
            eigenvalues,
            eigenbasis,
            args.damping
        )
        for name, gradient in validation_gradients.items()
    }

    # 5. 分析所有训练工况
    loss_df, case_df, component_df, gradient_df = analyze_influence(
        module, model, train_cases, case_names,
        scales, train_args, parameters,
        validation_gradients,
        inverse_validation_gradients
    )

    # 6. 影响占比及抵消系数
    fraction_df, cancellation_df = influence_statistics(
        loss_df
    )

    # 7. 保存分析结果
    tables = {
        'loss_influence': loss_df,
        'case_influence': case_df,
        'case_loss_influence': component_df,
        'gradient_analysis': gradient_df,
        'loss_fraction': fraction_df,
        'cancellation': cancellation_df
    }

    for name, table in tables.items():
        table.to_csv(
            output / f'{name}.csv',
            index=False
        )

    # 8. 绘图
    plot_heatmap(
        loss_df, 'loss', list(TARGET_NAMES),
        output / 'loss_influence.png',
        'Loss-to-validation influence'
    )

    plot_heatmap(
        case_df, 'case', list(TARGET_NAMES),
        output / 'case_influence.png',
        'Training-case influence'
    )

    plot_loss_fraction(
        fraction_df,
        output / 'loss_fraction.png'
    )

    cosine_columns = [
        f'cos_{name}' for name in TARGET_NAMES
    ]

    plot_heatmap(
        gradient_df, 'loss', cosine_columns,
        output / 'gradient_alignment.png',
        'Gradient alignment'
    )

    # 9. 分析元数据
    metadata = {
        'checkpoint': str(args.checkpoint),
        'model_kind': checkpoint['kind'],
        'parameter_scope': args.scope,
        'parameter_count': dimension,
        'training_cases': len(train_cases),
        'validation_cases': len(val_cases),
        'hessian_cases': [
            case_names[index]
            for index in hessian_indices
        ],
        'arnoldi_rank': len(eigenvalues),
        'damping': args.damping,
        'sampling': {
            'data_points': args.data_points,
            'sediment_intervals': args.sediment_intervals,
            'physics_volumes': args.physics_volumes,
            'boundary_points': args.boundary_points,
            'val_points': args.val_points,
            'val_intervals': args.val_intervals
        }
    }

    with open(
        output / 'metadata.json', 'w', encoding='utf-8'
    ) as file:
        json.dump(
            metadata, file,
            ensure_ascii=False, indent=2
        )

    print('\nLoss influence:')
    print(loss_df.to_string(index=False))

    print('\nMost helpful cases for sediment:')
    print(
        case_df.sort_values('sediment')
        .head(10)
        .to_string(index=False)
    )

    print(f'\nResults saved to: {output}')


if __name__ == '__main__':
    main()

# endregion
