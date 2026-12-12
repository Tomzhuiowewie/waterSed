"""HEC-RAS 对齐后的 NPZ 输入、监督标签及训练集归一化。"""
from pathlib import Path
import numpy as np
import torch
from geometry import trapezoidal_integral, calculate_hydraulics

# 推理所需数据；所有字段名和 V2 一致。
INPUTS = (
    'x', 'xf', 't', 'y', 'bed0', 'mobile', 'n', 'rho_d', 'd50_mm',
    'Z0', 'Q0', 'bc_q', 'bc_z', 'bc_qs',
)
LABELS = ('Z', 'Q', 'Mb', 'Qs_avg')


def load_case(path, device='cpu', labels=True):
    """单工况：N 个断面，N+1 个面，T 时刻，J 横向节点。

    labels=False 时仅加载初边值和物理参数，不读取未来内部场。
    """
    with np.load(path, allow_pickle=False) as source:
        keys = INPUTS + (LABELS if labels else ())
        missing = set(keys) - set(source.files)
        if missing:
            raise ValueError(f'{path}: 缺少字段 {missing}')
        arrays = {key: np.asarray(source[key], dtype=np.float64) for key in keys}
        if labels and 'bed_true' in source:
            arrays['bed_true'] = np.asarray(source['bed_true'], dtype=np.float64)

    # 转为 FP32 前去除大坐标偏移，保留距离、时间间隔。
    arrays['x'] -= arrays['xf'][0]
    arrays['xf'] -= arrays['xf'][0]
    arrays['t'] -= arrays['t'][0]
    case_data = {key: torch.tensor(value, dtype=torch.float32, device=device)
                 for key, value in arrays.items()}
    number_sections = case_data['x'].numel()
    number_times = case_data['t'].numel()
    N, T = number_sections, number_times
    if N < 3 or T < 2 or case_data['y'].ndim != 2:
        raise ValueError('至少 3 个断面、2 个时刻，且 y 为 [N,J]')
    J = case_data['y'].shape[1]
    expected_shapes = {
        'x': (N,), 'xf': (N+1,), 't': (T,),
        'y': (N,J), 'bed0': (N,J), 'mobile': (N,J),
        'n': (N,), 'rho_d': (N,), 'd50_mm': (N,),
        'Z0': (N,), 'Q0': (N,), 'bc_q': (T,), 'bc_z': (T,), 'bc_qs': (T-1,),
    }
    if labels:
        expected_shapes.update(Z=(T,N), Q=(T,N), Mb=(T,N), Qs_avg=(T-1,N+1))
    if 'bed_true' in case_data:
        expected_shapes['bed_true'] = (T,N,J)
    for key, shape in expected_shapes.items():
        if case_data[key].shape != shape or not torch.isfinite(case_data[key]).all():
            raise ValueError(f'{key}: 应为有限数值，维度 {shape}')
    if J < 2 or not all((case_data[key].diff(dim=-1) > 0).all()
                        for key in ('x', 'xf', 't', 'y')):
        raise ValueError('空间坐标和时间必须严格递增')

    center_x, face_x = case_data['x'], case_data['xf']
    valid_centers = ((face_x[:-1] <= center_x).all() and (center_x <= face_x[1:]).all())
    valid_interior_faces = ((face_x[1:-1] > center_x[:-1]).all()
                            and (face_x[1:-1] < center_x[1:]).all())
    if not (valid_centers and valid_interior_faces):
        raise ValueError('断面中心和控制体界面对应错误')
    if (not all((case_data[key] > 0).all() for key in ('n','rho_d','d50_mm'))
            or (case_data['mobile'] < 0).any()):
        raise ValueError('糙率、密度、粒径或可冲淤权重非法')

    # 派生字段，不需要由 HEC-RAS 额外输出。
    case_data['L'] = face_x.diff()  # [N] m
    mobile_integral = trapezoidal_integral(case_data['mobile'], case_data['y'])
    if (mobile_integral <= 0).any():
        raise ValueError('每个控制体需具有正的可冲淤权重积分')
    case_data['bed_weight'] = case_data['mobile'] / mobile_integral[:, None]

    if labels:
        validate_labels(case_data)
    return case_data


def validate_labels(case_data):
    """检查监督标签与初边值的一致性。"""
    if not torch.allclose(case_data['Mb'][0], torch.zeros_like(case_data['Mb'][0]), atol=1e-3):
        raise ValueError('Mb 必须相对于起算时刻累计')
    for key in ('Z','Q'):
        if not torch.allclose(case_data[key][0], case_data[key+'0'], rtol=1e-5, atol=1e-4):
            raise ValueError(f'{key} 初值不一致')
    if not torch.allclose(case_data['Qs_avg'][:,0], case_data['bc_qs'], rtol=1e-4, atol=1e-5):
        raise ValueError('已知上游来沙边界与实际流入通量不一致')
    if 'bed_true' in case_data:
        if not torch.allclose(case_data['bed_true'][0], case_data['bed0'], atol=1e-4, rtol=0):
            raise ValueError('初始断面与动态断面首时刻不一致')


def collect_case_paths(path):
    """允许单个 NPZ 或工况目录。"""
    directory = Path(path)
    paths = sorted(directory.glob('*.npz')) if directory.is_dir() else [directory]
    if not paths:
        raise ValueError(f'没有 NPZ 工况: {path}')
    return paths


def validate_split_paths(train_path, validation_path, test_path):
    """阻止相同文件路径在多个数据集出现；事件/地形分组仍需用户负责。"""
    splits = [set(p.resolve() for p in collect_case_paths(path)) if path else set()
              for path in (train_path, validation_path, test_path)]
    for first, second in ((0,1),(0,2),(1,2)):
        if splits[first] & splits[second]:
            raise ValueError('训练、验证、测试工况路径重叠')


def compute_scales(training_cases):
    """归一化尺度只从训练集计算；保留 V2 的定义和 checkpoint 字段。"""
    def mean_absolute(tensors):
        flattened = [value.detach().abs().flatten().cpu() for value in tensors]
        return max(torch.cat(flattened).mean().item(), 1e-6)

    discharge_scale = max(mean_absolute([case['Q'] for case in training_cases]), 1.)
    sediment_flux_scale = max(mean_absolute([case['Qs_avg'] for case in training_cases]), .01)
    depth_scale = max(mean_absolute([case['Z']-case['bed0'].amin(-1) for case in training_cases]), .1)
    time_step_scale = max(mean_absolute([case['t'].diff() for case in training_cases]), 1.)
    length_scale = max(mean_absolute([case['L'] for case in training_cases]), 1.)
    bed_mass_scale = max(mean_absolute([case['Mb']/case['L'] for case in training_cases]),
                         sediment_flux_scale*time_step_scale/length_scale, 1.)
    # 单位河长床沙质量的区间变化率，单位 kg/(m·s)。
    bed_mass_rate_scale = mean_absolute([
        case['Mb'].diff(dim=0) / (case['t'].diff()[:, None] * case['L'])
        for case in training_cases
    ])
    return {
        'q': discharge_scale, 'qs': sediment_flux_scale, 'h': depth_scale,
        'dt': time_step_scale, 'dx': length_scale, 'mb': bed_mass_scale,
        'mb_rate': bed_mass_rate_scale,
        'ts': max(mean_absolute([case['t'][-1:] for case in training_cases]), 1.),
        'xs': max(mean_absolute([case['xf'][-1:] for case in training_cases]), 1.),
        'a': max(mean_absolute([calculate_hydraulics(case,case['Z'],case['Mb'])[0]
                                for case in training_cases]), 1.),
        'width': max(mean_absolute([case['y'][:,-1]-case['y'][:,0] for case in training_cases]), 1.),
    }
