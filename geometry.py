"""断面几何、水力参数和地形编码所有物理量均使用 SI 单位"""
import torch
from torch import nn


def trapezoidal_integral(values, coordinates):
    """沿最后一个维度梯形积分; 支持 [N,J] 和 [T,N,J]"""
    segment_width = coordinates.diff(dim=-1)
    segment_mean = (values[..., 1:] + values[..., :-1]) * 0.5
    return (segment_mean * segment_width).sum(dim=-1)


def update_bed_geometry(case_data, bed_mass):
    """[... ,N] kg -> [... ,N,J] m; 淤积质量为正

    集总控制体假设：Delta V = Delta M/rho_d, Delta A_b = Delta V/L
    bed_weight 是固定横向分配函数, 其横向积分为 1 (单位 1/m)
    这是质量一致的简化闭合, 不是 HEC-RAS 原生河床更新算法
    """
    # 合并分母, 保持 V2 的浮点运算次序
    bed_area_change = bed_mass / (case_data['rho_d'] * case_data['L'])
    bed_elevation_change = bed_area_change[..., None] * case_data['bed_weight']
    return case_data['bed0'] + bed_elevation_change


def calculate_hydraulics(case_data, water_level, bed_mass):
    """Z [...,N] m, Mb [...,N] kg -> A (m²), R (m), bed (m)

    对分段线性断面精确积分水下梯形/三角形, 湿周仅计湿润床面
    保留 V2 的数值下限; 不是完整湿干求解器
    """
    bed = update_bed_geometry(case_data, bed_mass)
    depth = water_level[..., None] - bed
    depth_left = depth[..., :-1]
    depth_right = depth[..., 1:]
    segment_width = case_data['y'].diff(dim=-1)

    wet_left = depth_left > 0
    wet_right = depth_right > 0
    fully_wet = wet_left & wet_right
    partially_wet = wet_left ^ wet_right
    positive_depth = torch.maximum(depth_left, depth_right).clamp_min(0)
    crossing_fraction = positive_depth / (depth_left - depth_right).abs().clamp_min(1e-8)
    wet_fraction = torch.where(
        fully_wet, torch.ones_like(depth_left),
        torch.where(partially_wet, crossing_fraction, torch.zeros_like(depth_left)),
    )

    trapezoid_area = 0.5 * (depth_left + depth_right) * segment_width
    triangle_area = 0.5 * positive_depth * segment_width * wet_fraction
    segment_area = torch.where(fully_wet, trapezoid_area, triangle_area)
    flow_area = segment_area.sum(dim=-1).clamp_min(0.0)

    segment_length = torch.sqrt(segment_width.square() + bed.diff(dim=-1).square())
    wetted_perimeter = (wet_fraction * segment_length).sum(dim=-1)
    hydraulic_radius = flow_area / wetted_perimeter.clamp_min(1e-8)
    return flow_area, hydraulic_radius, bed


def interpolate_section_features(section_x, features, query_x):
    """[N,D] -> [K,D]; 沿河线性插值, 外侧界面取最近断面"""
    right_index = torch.searchsorted(section_x, query_x.contiguous()).clamp(1, len(section_x)-1)
    left_index = right_index - 1
    fraction = ((query_x - section_x[left_index]) /
                (section_x[right_index] - section_x[left_index])).clamp(0, 1)
    return torch.lerp(features[left_index], features[right_index], fraction[:, None])


def section_static_features(case_data, scales):
    """每个断面 7 个静态特征 [N,7]沿用 V2 的特征及归一化"""
    section_x = case_data['x']
    minimum_bed = case_data['bed0'].min(dim=-1).values
    return torch.stack((
        section_x / case_data['xf'][-1],              # 相对沿河位置
        section_x / scales['xs'],                    # 物理距离尺度
        case_data['L'] / scales['dx'],                # 控制体长度
        (minimum_bed - minimum_bed[-1]) / scales['h'], # 相对床面高程
        case_data['n'] / 0.03,                       # Manning 糙率
        torch.log1p(case_data['d50_mm']),             # 粒径
        case_data['rho_d'] / 1600,                    # 干密度
    ), dim=-1)


class TerrainEncoder(nn.Module):
    """PointNet 风格：完整断面 [N,J] -> 每断面嵌入 [N,H]

    对不均匀横向采样采用距离加权平均, 并保留最大池化
    模块属性 point/out 保留 V2 的名字, 便于加载原 checkpoint
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.point = nn.Sequential(nn.Linear(5, hidden_dim), nn.SiLU(),
                                   nn.Linear(hidden_dim, hidden_dim))
        self.out = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.SiLU(),
                                 nn.Linear(hidden_dim, hidden_dim))

    def forward(self, case_data, bed, scales):
        y = case_data['y']                            # [N,J] m
        relative_y = y - y[:, :1]
        width = relative_y[:, -1:]                    # [N,1]
        lowest_bed = bed.amin(dim=-1, keepdim=True)
        point_features = torch.stack((
            relative_y / width,
            relative_y / scales['width'],
            (bed - lowest_bed) / scales['h'],
            (bed - case_data['bed0'][-1].min()) / scales['h'],
            case_data['mobile'],
        ), dim=-1)                                   # [N,J,5]
        point_embedding = self.point(point_features) # [N,J,H]
        weighted_mean = trapezoidal_integral(point_embedding.transpose(-1, -2), y[:, None, :]) / width
        maximum = point_embedding.amax(dim=-2)
        return self.out(torch.cat((weighted_mean, maximum), dim=-1))
