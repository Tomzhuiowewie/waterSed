"""方案 A: Fourier / Cross-Attention + 独立时空采样 + SVE 软约束
完整模型、损失、训练、验证、独立推理
"""
import math
import csv
import json
import random
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf
from torch import nn

from config import flatten_config, load_config
from dataset import load_case, collect_case_paths, compute_scales, validate_split_paths
from geometry import (TerrainEncoder, section_static_features, update_bed_geometry,
                      interpolate_section_features, calculate_hydraulics, trapezoidal_integral)
from pde import (update_bed_mass, mean_square, sampled_water_residuals,
                 sampled_exner_residuals)

# region 1. 模型标识
MODEL_KIND = 'A3'

# endregion

# region 2. 网络基础组件与边界过程编码
def make_mlp(input_dim, output_dim, hidden_dim):
    """两层全连接网络"""
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU(),
                         nn.Linear(hidden_dim, output_dim))

# 交叉注意力块
class AttentionBlock(nn.Module):
    """多头注意力 + 残差 + LayerNorm + FFN; 序列 [L,H]"""
    def __init__(self, hidden_dim, num_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.n1 = nn.LayerNorm(hidden_dim)
        self.n2 = nn.LayerNorm(hidden_dim)
        self.ff = make_mlp(hidden_dim, hidden_dim, 2 * hidden_dim)

    def forward(self, query, key_value, mask=None):
        # 添加批次维度：[1,Lq,H] 与 [1,Lkv,H]
        attention_output, _ = self.attn(
            query[None], key_value[None], key_value[None],
            attn_mask=mask, need_weights=False,
        )
        hidden = self.n1(query + attention_output[0])
        return self.n2(hidden + self.ff(hidden))


def boundary_tokens(case_data, scales):
    """Build boundary tokens and their availability times."""
    time = case_data['t']
    reference_bed = case_data['bed0'][-1].min()
    middle_time = (time[:-1] + time[1:]) / 2
    endpoint_zeros = torch.zeros_like(time)
    water_tokens = torch.stack((
        time / scales['ts'], time / time[-1],
        case_data['bc_q'] / scales['q'],
        (case_data['bc_z'] - reference_bed) / scales['h'],
        endpoint_zeros, endpoint_zeros,
    ), dim=-1)
    interval_zeros = torch.zeros_like(middle_time)
    sediment_tokens = torch.stack((
        middle_time / scales['ts'], middle_time / time[-1],
        interval_zeros, interval_zeros,
        case_data['bc_qs'] / scales['qs'], torch.ones_like(middle_time),
    ), dim=-1)
    tokens = torch.cat((water_tokens, sediment_tokens), dim=0)
    available_time = torch.cat((time, time[1:]))
    return tokens, available_time

# endregion

# region 3. Fourier + Cross-Attention 坐标神经算子
def fourier_features(coordinates, levels=3):
    """归一化坐标 [L,2] -> [L,14], 三层正弦/余弦 + 原坐标"""
    features = [coordinates]
    for level in range(levels):
        phase = math.pi * 2**level * coordinates
        features.extend((torch.sin(phase), torch.cos(phase)))
    return torch.cat(features, dim=-1)


class CoordinateOperator(nn.Module):
    """输入：初值、完整已知边界过程、地形、查询坐标

    输出：中心 Z/Q/mb, 面 Qs; mb 单位 kg/m, Qs 单位 kg/s
    训练使用 CV 网格上的有限体积软约束, 不使用未来内部场输入
    """
    def __init__(self, scales, width, heads, layers):
        super().__init__()
        self.s = scales
        hidden_dim = width
        self.geo = TerrainEncoder(hidden_dim)
        # 地形 H + 静态特征 7 + 初始水位/流量 2
        self.ic = make_mlp(hidden_dim + 9, hidden_dim, hidden_dim)
        self.bc = make_mlp(6, hidden_dim, hidden_dim)
        # Fourier 14 + 物理尺度坐标 2 + 地形 H + 静态特征 7
        self.query = make_mlp(14 + 2 + hidden_dim + 7, hidden_dim, hidden_dim)
        self.cross = nn.ModuleList(AttentionBlock(hidden_dim, heads) for _ in range(layers))
        self.shared = make_mlp(2 * hidden_dim, hidden_dim, hidden_dim)
        # 四个独立输出头：Z、Q、Qs、mb
        self.z = make_mlp(hidden_dim, 1, hidden_dim)
        self.q = make_mlp(hidden_dim, 1, hidden_dim)
        self.qs = make_mlp(hidden_dim + 5, 1, hidden_dim)
        self.mb = make_mlp(hidden_dim, 1, hidden_dim)

    def context(self, case_data):
        """构造初、边值注意力 token 与沿河局部地形特征"""
        scales = self.s
        geometry_embedding = self.geo(case_data, case_data['bed0'], scales)  # [N,H]
        static_features = section_static_features(case_data, scales)        # [N,7]
        initial_bed_min = case_data['bed0'].min(dim=-1).values
        initial_depth = (case_data['Z0'] - initial_bed_min)[:, None] / scales['h']
        initial_discharge = case_data['Q0'][:, None] / scales['q']
        initial_features = torch.cat((geometry_embedding, static_features,
                                      initial_depth, initial_discharge), dim=-1)
        initial_tokens = self.ic(initial_features)
        raw_boundary_tokens, _ = boundary_tokens(case_data, scales)
        encoded_boundary_tokens = self.bc(raw_boundary_tokens)
        key_value = torch.cat((initial_tokens, encoded_boundary_tokens), dim=0)
        return geometry_embedding, static_features, key_value

    def paired_features(self, case_data, query_x, query_time, context):
        """成对查询 [K] x、[K] t -> [K,H], 不构造笛卡尔积"""
        scales = self.s
        geometry_embedding, static_features, key_value = context
        local_geometry = interpolate_section_features(case_data['x'], geometry_embedding, query_x)
        local_static = interpolate_section_features(case_data['x'], static_features, query_x)
        normalized_coordinates = torch.stack((
            2 * query_x / case_data['xf'][-1] - 1,
            2 * query_time / case_data['t'][-1] - 1,
        ), dim=-1)
        physical_coordinates = torch.stack((query_x / scales['xs'], query_time / scales['ts']), dim=-1)
        query_features = torch.cat((fourier_features(normalized_coordinates),
                                    physical_coordinates, local_geometry, local_static), dim=-1)
        result = []
        for query_chunk in query_features.split(2048):
            query_embedding = self.query(query_chunk)
            hidden = query_embedding
            for attention_layer in self.cross:
                hidden = attention_layer(hidden, key_value)
            result.append(self.shared(torch.cat((hidden, query_embedding), dim=-1)))
        return torch.cat(result, dim=0)

    def features(self, case_data, query_x, query_time, context):
        """训练使用成对查询"""
        x_grid = query_x[None, :].expand(len(query_time), -1)
        t_grid = query_time[:, None].expand(-1, len(query_x))
        hidden = self.paired_features(case_data, x_grid.reshape(-1), t_grid.reshape(-1), context)
        return hidden.reshape(len(query_time), len(query_x), -1)

    def paired_centers(self, case_data, query_x, query_time, context):
        """[K] 成对查询 -> Z、Q、mb 各 [K]; 沿用初值硬约束"""
        hidden = self.paired_features(case_data, query_x, query_time, context)
        return self.paired_water_states(case_data, query_x, query_time, hidden)

    def paired_water_states(self, case_data, query_x, query_time, hidden):
        time_gate = 1 - torch.exp(-query_time / self.s['dt'])
        initial_level = interpolate_section_features(case_data['x'], case_data['Z0'][:, None], query_x)[:, 0]
        initial_discharge = interpolate_section_features(case_data['x'], case_data['Q0'][:, None], query_x)[:, 0]
        level = initial_level + time_gate * self.s['h'] * self.z(hidden)[:, 0]
        discharge = initial_discharge + time_gate * self.s['q'] * self.q(hidden)[:, 0]
        mass_per_length = time_gate * self.s['mb'] * self.mb(hidden)[:, 0]
        return level, discharge, mass_per_length

    def face_geometry(self, case_data, position):
        section_x = case_data['x']
        geometry = {
            key: interpolate_section_features(section_x, case_data[key], position)
            for key in ('y', 'bed0', 'bed_weight')
        }
        geometry['rho_d'] = interpolate_section_features(
            section_x, case_data['rho_d'][:, None], position)[:, 0]
        # 使用单位河长河段，将 kg/m 数值作为该河段的床沙质量。
        geometry['L'] = torch.ones_like(position)
        return geometry

    def paired_flux(self, case_data, face_x, time, context, *, face_geometry=None):
        """用界面上的预测水力状态计算瞬时输沙率。"""
        scales = self.s
        hidden = self.paired_features(case_data, face_x, time, context)
        level, discharge, mass_per_length = self.paired_water_states(case_data, face_x, time, hidden)
        flux_parts = []
        for start in range(0, len(face_x), 2048):
            chunk = slice(start, start + 2048)
            if face_geometry is None:
                geometry = self.face_geometry(case_data, face_x[chunk])
            else:
                # flux() ?????????????????????
                indices = torch.arange(start, min(start + 2048, len(face_x)), device=face_x.device)
                indices = indices % len(case_data['xf'])
                geometry = {key: values[indices] for key, values in face_geometry.items()}
            weight = geometry['bed_weight']
            geometry['bed_weight'] = weight / trapezoidal_integral(weight, geometry['y'])[:, None]
            area, radius, bed = calculate_hydraulics(geometry, level[chunk], mass_per_length[chunk])
            depth = (level[chunk] - bed.amin(dim=-1)).clamp_min(0.)
            velocity = discharge[chunk] / area.clamp_min(max(1e-3 * scales['a'], 1e-3))
            hydraulic_features = torch.stack((
                depth / scales['h'], discharge[chunk] / scales['q'], area / scales['a'],
                radius / scales['h'], velocity / (scales['q'] / scales['a']),
            ), dim=-1)
            features = torch.cat((hidden[chunk], hydraulic_features), dim=-1)
            flux_parts.append(self.qs(features)[:, 0] * scales['qs'])
        return torch.cat(flux_parts)

    def paired_flux_average(self, case_data, face_x, time_start, time_end, context):
        """每个界面独立区间的三点 Gauss 平均：[K] -> [K] kg/s"""
        middle_time = (time_start + time_end) / 2
        half_interval = (time_end - time_start) / 2
        nodes = middle_time.new_tensor([-math.sqrt(.6), 0, math.sqrt(.6)])
        weights = middle_time.new_tensor([5/18, 8/18, 5/18])
        times = middle_time[:, None] + half_interval[:, None] * nodes
        positions = face_x[:, None].expand(-1, 3)
        flux = self.paired_flux(case_data, positions.reshape(-1), times.reshape(-1), context).reshape(-1, 3)
        return (flux * weights).sum(dim=-1)

    def centers(self, case_data, query_x, query_time, context):
        """预测中心 Z (m)、Q (m³/s)、mb (kg/m); 初值硬约束"""
        hidden = self.features(case_data, query_x, query_time, context)
        scales = self.s
        time_gate = (1 - torch.exp(-query_time / scales['dt']))[:, None]
        initial_level = interpolate_section_features(case_data['x'], case_data['Z0'][:, None], query_x).T
        initial_discharge = interpolate_section_features(case_data['x'], case_data['Q0'][:, None], query_x).T
        water_level = initial_level + time_gate * scales['h'] * self.z(hidden)[..., 0]
        discharge = initial_discharge + time_gate * scales['q'] * self.q(hidden)[..., 0]
        mass_per_length = time_gate * scales['mb'] * self.mb(hidden)[..., 0]
        return water_level, discharge, mass_per_length

    def flux(self, case_data, query_time, context, *, face_geometry=None):
        """在原生 N+1 个控制体界面预测瞬时模型通量 [U,N+1]"""
        faces = case_data['xf']
        positions = faces[None, :].expand(len(query_time), -1)
        times = query_time[:, None].expand_as(positions)
        return self.paired_flux(
            case_data, positions.flatten(), times.flatten(), context, face_geometry=face_geometry
        ).reshape_as(positions)

    def predict(self, case_data, time, *, context=None, face_geometry=None):
        """输出 Z/Q/Mb [U,N] 与时段平均 Qs [U-1,N+1]"""
        if context is None:
            context = self.context(case_data)
        water_level, discharge, mass_per_length = self.centers(case_data, case_data['x'], time, context)
        bed_mass = mass_per_length * case_data['L']
        # 三点 Gauss 时间平均, 匹配 HEC-RAS 累计输沙质量差分标签
        middle_time = (time[1:] + time[:-1]) / 2
        half_interval = time.diff() / 2
        gauss_nodes = time.new_tensor([-math.sqrt(.6), 0, math.sqrt(.6)])
        gauss_weights = time.new_tensor([5/18, 8/18, 5/18])
        quadrature_times = (middle_time[:, None] + half_interval[:, None] * gauss_nodes).flatten()
        flux_at_nodes = self.flux(case_data, quadrature_times, context, face_geometry=face_geometry).reshape(len(middle_time), 3, -1)
        mean_flux = (flux_at_nodes * gauss_weights[None, :, None]).sum(dim=1)
        return water_level, discharge, bed_mass, mean_flux


def predict_full_case(model, case_data):
    """全历时查询, 按 16 区间分块, 去掉重复端点"""
    time = case_data['t']
    context = model.context(case_data)
    face_geometry = model.face_geometry(case_data, case_data['xf'])
    level_parts, discharge_parts, mass_parts, flux_parts = [], [], [], []
    for start in range(0, len(time)-1, 16):
        end = min(start + 16, len(time)-1)
        level, discharge, mass, flux = model.predict(
            case_data, time[start:end+1], context=context, face_geometry=face_geometry
        )
        skip = 0 if start == 0 else 1
        level_parts.append(level[skip:])
        discharge_parts.append(discharge[skip:])
        mass_parts.append(mass[skip:])
        flux_parts.append(flux)
    return tuple(torch.cat(parts, dim=0) for parts in
                 (level_parts, discharge_parts, mass_parts, flux_parts))


MODEL_CLASS = CoordinateOperator

# endregion

# region 4. 损失函数：数据监督、Saint-Venant 和 Exner
def sample_indices(number_times, number_positions, count, device):
    """均匀有放回抽样; 每个样本是一个独立 (时间索引, 空间索引)"""
    return (torch.randint(number_times, (count,), device=device),
            torch.randint(number_positions, (count,), device=device))


def sample_control_volumes(case_data, count, max_space_cells, max_time_intervals):
    """原生网格上的矩形控制体 [time_start,time_end,left_cell,right_cell]

    一半为单格单步; 其余随机多尺度水动力只使用内部断面, 
    Exner 另行采样, 可包含首尾泥沙控制体
    """
    device = case_data['x'].device
    n = len(case_data['x'])
    nt = len(case_data['t']) - 1
    def draw(first, last):
        widths = torch.randint(1, min(max_space_cells, last-first+1)+1, (count,), device=device)
        durations = torch.randint(1, min(max_time_intervals, nt)+1, (count,), device=device)
        widths[:count//2] = 1
        durations[:count//2] = 1
        left = first + (torch.rand(count, device=device) * (last-first+2-widths)).long()
        start = (torch.rand(count, device=device) * (nt+1-durations)).long()
        return torch.stack((start, start+durations, left, left+widths-1), dim=-1)
    return draw(1, n-2), draw(0, n-1)


@torch.no_grad()
def prepare_reference_energy(case_data, scales):
    """预计算完整工况的无量纲参考均方"""
    mass_ref = case_data['Mb']
    bed_true = case_data.get('bed_true')
    depth_energy_sum = mass_ref.new_zeros(())
    for start in range(0, len(mass_ref), 16):
        chunk = slice(start, start + 16)
        bed_ref = (bed_true[chunk] if bed_true is not None
                   else update_bed_geometry(case_data, mass_ref[chunk]))
        depth_ref = case_data['Z'][chunk] - bed_ref.amin(dim=-1)
        depth_energy_sum += (depth_ref / scales['h']).square().sum()

    reference_bed = case_data['bed0'][-1].amin()
    return {
        'h': depth_energy_sum / mass_ref.numel(),
        'Q': mean_square(case_data['Q'] / scales['q']),
        'Qs': mean_square(case_data['Qs_avg'] / scales['qs']),
        'Mb': mean_square((mass_ref / case_data['L']) / scales['mb']),
        'bc_q': mean_square(case_data['bc_q'] / scales['q']),
        'bc_z': mean_square((case_data['bc_z'] - reference_bed) / scales['h']),
        'bc_qs': mean_square(case_data['bc_qs'] / scales['qs']),
    }


def relative_mse(prediction, target, scale, reference_energy=None, eps=1e-6):
    """平方相对 L2，支持固定的完整工况参考均方"""
    error_energy = mean_square((prediction - target) / scale)
    if reference_energy is None:
        reference_energy = mean_square(target / scale)
    return error_energy / reference_energy.clamp_min(eps)


def calculate_losses(model, case_data, scales, args):
    """监督点、输沙区间、边界和物理控制体相互独立抽样"""
    energy = case_data['reference_energy']
    time, x, faces = case_data['t'], case_data['x'], case_data['xf']
    device = x.device
    context = model.context(case_data)

    # 1. 水动力与床沙储量监督：[D] 独立时空点
    ti, xi = sample_indices(len(time), len(x), args.data_points, device)
    level, discharge, mass_per_length = model.paired_centers(case_data, x[xi], time[ti], context)
    level_ref = case_data['Z'][ti, xi]
    mass_ref = case_data['Mb'][ti, xi]
    cell_length = case_data['L'][xi]
    local_geometry = {key: case_data[key][xi] for key in ('bed0','rho_d','L','bed_weight','y')}
    bed = update_bed_geometry(local_geometry, mass_per_length * cell_length)
    if 'bed_true' in case_data:
        bed_ref = case_data['bed_true'][ti, xi]
        loss_geometry = mean_square((bed - bed_ref) / scales['h'])
    else:
        bed_ref = update_bed_geometry(local_geometry, mass_ref)
        loss_geometry = level.new_zeros(())
    depth = level - bed.amin(dim=-1)
    depth_ref = level_ref - bed_ref.amin(dim=-1)
    loss_h = relative_mse(depth, depth_ref, scales['h'], energy['h'])
    loss_z_aux = mean_square((level - level_ref) / scales['h'])
    loss_Q = relative_mse(discharge, case_data['Q'][ti, xi], scales['q'], energy['Q'])
    loss_Mb = relative_mse(mass_per_length, mass_ref / cell_length, scales['mb'], energy['Mb'])
    loss_wet_data = mean_square(torch.relu(0.01 - depth) / scales['h'])

    # 2. 独立泥沙监督：[S] 原生界面与原生时间区间
    si, fi = sample_indices(len(time)-1, len(faces), args.sediment_intervals, device)
    flux = model.paired_flux_average(case_data, faces[fi], time[si], time[si+1], context)
    loss_Qs = relative_mse(flux, case_data['Qs_avg'][si, fi], scales['qs'], energy['Qs'])

    # 3. 独立边界监督水动力端点与来沙区间分别采样
    bq = torch.randint(len(time), (args.boundary_points,), device=device)
    bz = torch.randint(len(time), (args.boundary_points,), device=device)
    bs = torch.randint(len(time)-1, (args.boundary_points,), device=device)
    _, upstream_q, _ = model.paired_centers(case_data, x[0].expand_as(time[bq]), time[bq], context)
    downstream_z, _, _ = model.paired_centers(case_data, x[-1].expand_as(time[bz]), time[bz], context)
    upstream_qs = model.paired_flux_average(case_data, faces[0].expand_as(time[bs]), time[bs], time[bs+1], context)
    reference_bed = case_data['bed0'][-1].amin()
    loss_bc_q = relative_mse(upstream_q, case_data['bc_q'][bq], scales['q'], energy['bc_q'])
    loss_bc_z = relative_mse(downstream_z - reference_bed,
                             case_data['bc_z'][bz] - reference_bed, scales['h'], energy['bc_z'])
    loss_bc_qs = relative_mse(upstream_qs, case_data['bc_qs'][bs], scales['qs'], energy['bc_qs'])
    loss_bc = (
        args.loss_bc_q * loss_bc_q
        + args.loss_bc_z * loss_bc_z
        + args.loss_bc_qs * loss_bc_qs
    )

    # 4. 物理控制体独立于监督点; 原生离散残差在矩形区域内求和
    water_boxes, sediment_boxes = sample_control_volumes(case_data, args.physics_volumes,
                                                         args.max_space_cells, args.max_time_intervals)
    loss_continuity, loss_momentum, loss_wet_physics = sampled_water_residuals(
        model, case_data, scales, context, water_boxes)
    loss_exner = sampled_exner_residuals(model, case_data, scales, context, sediment_boxes)
    return {'h': loss_h, 'Z_aux': loss_z_aux, 'Q': loss_Q, 'Qs': loss_Qs, 'Mb': loss_Mb,
            'continuity': loss_continuity, 'momentum': loss_momentum,
            'exner': loss_exner, 'bc': loss_bc, 'bc_q': loss_bc_q,
            'bc_z': loss_bc_z, 'bc_qs': loss_bc_qs, 'geometry': loss_geometry,
            'wet': (loss_wet_data+loss_wet_physics)/2}


def weighted_total_loss(loss_terms, args):
    """计算总损失, 分项权重由命令行提供"""
    loss_data = (
        args.loss_h * loss_terms['h']
        + args.loss_z_aux * loss_terms['Z_aux']
        + args.loss_q * loss_terms['Q']
        + args.loss_qs * loss_terms['Qs']
        + args.loss_mb * loss_terms['Mb']
    )
    loss_physics = (
        args.loss_continuity * loss_terms['continuity']
        + args.loss_momentum * loss_terms['momentum']
        + args.loss_exner * loss_terms['exner']
        + args.loss_wet * loss_terms['wet']
    )
    loss_geometry = args.loss_geometry * loss_terms['geometry']
    loss_bc = args.loss_bc * loss_terms['bc']
    return (loss_data + args.physics_weight * loss_physics
            + args.geometry_weight * loss_geometry + loss_bc)


# endregion

# region 5. 评估与独立推理
@torch.no_grad()
def evaluate(model, case_data, scales):
    """计算完整工况的相对 L2、物理单位 RMSE 和守恒残差"""
    level, discharge, mass, flux = predict_full_case(model, case_data)
    mass_ref = case_data['Mb']
    cell_length = case_data['L']
    bed_true = case_data.get('bed_true')
    depth_parts, depth_ref_parts = [], []
    bed_error_sum = level.new_zeros(())
    # 分块恢复断面，限制完整验证的显存峰值
    for start in range(0, len(level), 16):
        chunk = slice(start, start + 16)
        bed = update_bed_geometry(case_data, mass[chunk])
        if bed_true is None:
            bed_ref = update_bed_geometry(case_data, mass_ref[chunk])
        else:
            bed_ref = bed_true[chunk]
            bed_error_sum += (bed - bed_ref).square().sum()
        depth_parts.append(level[chunk] - bed.amin(dim=-1))
        depth_ref_parts.append(case_data['Z'][chunk] - bed_ref.amin(dim=-1))
    depth = torch.cat(depth_parts)
    depth_ref = torch.cat(depth_ref_parts)

    delta_t = case_data['t'].diff()[:, None]
    level_error = level - case_data['Z']
    discharge_error = discharge - case_data['Q']
    mass_error = mass - mass_ref
    flux_error = flux - case_data['Qs_avg']
    exner_residual = mass[1:] - update_bed_mass(mass[:-1], flux, delta_t)
    relative_losses = {
        'h': relative_mse(depth, depth_ref, scales['h']),
        'Q': relative_mse(discharge, case_data['Q'], scales['q']),
        'Qs': relative_mse(flux, case_data['Qs_avg'], scales['qs']),
        'mb': relative_mse(mass / cell_length, mass_ref / cell_length, scales['mb']),
    }
    metrics = {
        'h_RMSE_m': mean_square(depth - depth_ref).sqrt().item(),
        'Z_RMSE_m': mean_square(level_error).sqrt().item(),
        'Q_RMSE_m3s': mean_square(discharge_error).sqrt().item(),
        'Qs_RMSE_kgs': mean_square(flux_error).sqrt().item(),
        'Mb_RMSE_kg': mean_square(mass_error).sqrt().item(),
        'Exner_max_kg': exner_residual.abs().max().item(),
        'score': sum(relative_losses.values()).item(),
    }
    relative_errors = {f'{name}_relative_L2': loss.sqrt().item()
                       for name, loss in relative_losses.items()}
    metrics.update(relative_errors)
    metrics['mean_relative_L2'] = sum(relative_errors.values()) / len(relative_errors)
    if bed_true is not None:
        metrics['bed_RMSE_m'] = (bed_error_sum / bed_true.numel()).sqrt().item()
    return metrics


@torch.no_grad()
def infer(args):
    """只加载新工况的初边值、地形、参数; 不要求未来标签"""
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    if checkpoint['kind'] != MODEL_KIND:
        raise ValueError('checkpoint 与当前方案不匹配')
    
    model = MODEL_CLASS(checkpoint['scales'], **checkpoint['config']).to(args.device)
    model.load_state_dict(checkpoint['state'])
    model.eval()
    case_data = load_case(args.infer, args.device, labels=False)
    level, discharge, mass, flux = predict_full_case(model, case_data)
    bed = update_bed_geometry(case_data, mass)
    depth = level - bed.amin(dim=-1)
    
    results = {
        'Z': level, 'h': depth, 'Q': discharge, 'Mb': mass, 'mb': mass / case_data['L'],
        'Qs_avg': flux, 'bed': bed, 't': case_data['t'],
        'x': case_data['x'], 'xf': case_data['xf'],
    }
    np.savez_compressed(
        args.pred_out, **{key: value.cpu().numpy() for key, value in results.items()}
    )
    print('saved', args.pred_out)


# endregion

# region 6. 多工况训练、分项损失日志、验证及早停
def format_metrics(metrics):
    """终端日志中的浮点指标保留 4 位有效数字。"""
    values = {name: float(f'{value:.4g}') if isinstance(value, float) else value
              for name, value in metrics.items()}
    return json.dumps(values, ensure_ascii=False)


def train(args, *, validation_interval=1):
    validate_split_paths(args.train, args.val, args.test)
    training_cases = [load_case(path, args.device) for path in collect_case_paths(args.train)]
    validation_cases = ([load_case(path, args.device) for path in collect_case_paths(args.val)]
                        if args.val else [])
    # 计算训练集的物理尺度, 供模型归一化
    scales = compute_scales(training_cases)
    for case_data in training_cases:
        case_data['reference_energy'] = prepare_reference_energy(case_data, scales)
    
    model_config = dict(width=args.width, heads=args.heads, layers=args.layers)
    model = MODEL_CLASS(scales, **model_config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    
    best_validation_score = float('inf')
    best_validation_epoch = 0
    log_path = args.log or str(Path(args.out).with_suffix('.losses.csv'))

    def save_checkpoint():
        torch.save({'kind': MODEL_KIND, 'scales': scales,
                    'config': model_config, 'state': model.state_dict(),
                    'experiment_config': getattr(args, 'experiment_config', None)}, args.out)

    # 每轮随机打乱工况; 每批多个工况累积梯度后更新一次
    with open(log_path, 'w', newline='', encoding='utf-8') as log_file:
        log_writer = None
        for epoch in range(args.epochs):
            model.train()
            accumulated_losses = {}
            total_loss = 0.0
            number_samples = 0
            random.shuffle(training_cases)
            for batch_start in range(0, len(training_cases), args.case_batch_size):
                case_batch = training_cases[batch_start:batch_start+args.case_batch_size]
                optimizer.zero_grad(set_to_none=True)
                for case_data in case_batch:
                    loss_terms = calculate_losses(model, case_data, scales, args)
                    loss = weighted_total_loss(loss_terms, args)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('损失非有限; 检查数据、时间步和水深')

                    # 每工况独立反传, 避免同时保留所有工况的计算图
                    (loss / len(case_batch)).backward()
                    total_loss += loss.item()
                    number_samples += 1

                    for name, value in loss_terms.items():
                        accumulated_losses[name] = accumulated_losses.get(name, 0.) + value.item()

                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
                optimizer.step()

            # 验证从初始状态预测完整工况, 不使用未来真值
            model.eval()
            validation_score = None
            validation_metrics = {}
            validation_due = (epoch + 1) % validation_interval == 0 or epoch + 1 == args.epochs
            if validation_cases and validation_due:
                case_metrics = [evaluate(model, case, scales) for case in validation_cases]
                validation_score = sum(metrics['score'] for metrics in case_metrics) / len(case_metrics)
                for name in case_metrics[0]:
                    if name == 'score' or not all(name in metrics for metrics in case_metrics):
                        continue
                    values = [metrics[name] for metrics in case_metrics]
                    validation_metrics[f'val_{name}'] = (max(values) if name == 'Exner_max_kg'
                                                         else sum(values) / len(values))
            if not validation_cases:
                save_checkpoint()
            elif validation_score is not None and validation_score < best_validation_score:
                best_validation_score = validation_score
                best_validation_epoch = epoch + 1
                save_checkpoint()

            row = {'epoch': epoch+1, 'case_samples': number_samples,
                   'total': total_loss/number_samples, 'validation': validation_score}
            row.update({name: value/number_samples for name, value in accumulated_losses.items()})
            row.update(validation_metrics)
            
            if log_writer is None:
                fields = list(row)
                if validation_cases and not validation_due:
                    fields.extend(f'val_{name}' for name in (
                        'h_RMSE_m', 'Z_RMSE_m', 'Q_RMSE_m3s', 'Qs_RMSE_kgs', 'Mb_RMSE_kg',
                        'Exner_max_kg', 'h_relative_L2', 'Q_relative_L2', 'Qs_relative_L2',
                        'mb_relative_L2', 'mean_relative_L2',
                    ))
                    if all('bed_true' in case for case in validation_cases):
                        fields.append('val_bed_RMSE_m')
                log_writer = csv.DictWriter(log_file, fieldnames=fields)
                log_writer.writeheader()
            log_writer.writerow(row)
            log_file.flush()
            
            if epoch == 0 or (epoch+1) % 10 == 0 or epoch+1 == args.epochs:
                print(format_metrics(row), flush=True)
            if validation_score is not None and epoch + 1 - best_validation_epoch >= args.patience:
                print(f'early stop: epoch {epoch+1}')
                break

    # 最优验证模型：用于测试
    checkpoint = torch.load(args.out, map_location=args.device, weights_only=True)
    model.load_state_dict(checkpoint['state'])
    model.eval()
    if args.test:
        for path in collect_case_paths(args.test):
            metrics = evaluate(model, load_case(path, args.device), scales)
            print(path, format_metrics(metrics))
    print('loss history:', log_path)


# endregion

# region 7. 命令行入口
def main(*, validation_interval=5):
    cfg, inference_mode = load_config(MODEL_KIND, __doc__)
    if not inference_mode:
        a1_output = Path(__file__).resolve().parents[1] / 'out' / 'model_A_T2020_val_T2025_test.pt'
        if Path(cfg.output.out).resolve() == a1_output:
            cfg.output.out = str(a1_output.with_name('model_A3_T2020_val_T2025_test.pt'))
    args = flatten_config(cfg)
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if inference_mode:
        infer(args)
    else:
        config_path = Path(args.out).with_suffix('.yaml')
        config_path.parent.mkdir(parents=True, exist_ok=True)
        args.experiment_config = OmegaConf.to_container(cfg, resolve=True)
        OmegaConf.save(cfg, config_path, resolve=True)
        train(args, validation_interval=validation_interval)


if __name__ == '__main__':
    main()


# endregion
