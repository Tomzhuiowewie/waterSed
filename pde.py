"""Saint-Venant–Exner 有限体积物理约束（与 V2 离散方式一致）。"""
import torch
from geometry import calculate_hydraulics, update_bed_geometry

GRAVITY = 9.81  # m/s²


def mean_square(residual):
    return residual.square().mean()


def interpolate_to_interior_faces(case_data, center_values):
    """中心量 [...,N] -> 内部界面量 [...,N-1]，按真实面坐标插值。"""
    center_x = case_data['x']
    face_x = case_data['xf'][1:-1]
    fraction = (face_x - center_x[:-1]) / center_x.diff()
    return center_values[..., :-1] * (1 - fraction) + center_values[..., 1:] * fraction


def prepare_water_states(case_data, water_level, discharge, bed_mass):
    """由预测序列 [K+1,N] 计算各区间起点、终点和中点水力量。

    中点状态采用两个端点的平均；控制体储量采用中心集总近似。
    """
    area_start, _, _ = calculate_hydraulics(case_data, water_level[:-1], bed_mass[:-1])
    area_end, _, _ = calculate_hydraulics(case_data, water_level[1:], bed_mass[1:])
    level_mid = (water_level[:-1] + water_level[1:]) / 2
    discharge_mid = (discharge[:-1] + discharge[1:]) / 2
    mass_mid = (bed_mass[:-1] + bed_mass[1:]) / 2
    area_mid, radius_mid, _ = calculate_hydraulics(case_data, level_mid, mass_mid)
    return area_start, area_end, level_mid, discharge_mid, area_mid, radius_mid


def continuity_equation(case_data, scales, area_start, area_end, discharge_mid, delta_t):
    """水流连续性：A_t + Q_x = 0。

    R = L*(A_end-A_start) + dt*(Q_right-Q_left)，单位 m³。
    水动力仅约束内部控制体；首末代表断面单独施加水力边界。
    delta_t: [K,1] s，其他量 [K,N]。
    """
    interior_length = case_data['L'][1:-1]
    storage_change = (area_end - area_start)[..., 1:-1] * interior_length
    face_discharge = interpolate_to_interior_faces(case_data, discharge_mid)
    net_outflow_volume = delta_t * face_discharge.diff(dim=-1)
    residual = storage_change + net_outflow_volume
    volume_scale = scales['a'] * interior_length + scales['q'] * delta_t
    return mean_square(residual / volume_scale)


def safe_hydraulic_terms(area, radius, discharge, manning, scales):
    """计算动量通量和摩阻坡度，为近干断面的分母设置下限。"""
    area_safe = area.clamp_min(max(1e-3 * scales['a'], 1e-3))
    radius_safe = radius.clamp_min(0.05)
    momentum_flux = discharge.square() / area_safe
    friction = manning.square() * discharge * discharge.abs() / (
        area_safe.square() * radius_safe.pow(4 / 3)
    )
    return momentum_flux, friction


def momentum_equation(case_data, scales, discharge_start, discharge_end,
                      level_mid, discharge_mid, area_mid, radius_mid, delta_t):
    """水流动量：Q_t + (Q²/A)_x + gA(Z_x + Sf) = 0。

    单一断面 Manning n、beta=1；无侧向源汇。
    时间中点近似、空间线性面插值，计算内部控制体积分残差。
    """
    interior_length = case_data['L'][1:-1]
    momentum_flux, friction_slope = safe_hydraulic_terms(
        area_mid, radius_mid, discharge_mid, case_data['n'], scales
    )
    face_momentum_flux = interpolate_to_interior_faces(case_data, momentum_flux)
    face_water_level = interpolate_to_interior_faces(case_data, level_mid)

    momentum_change = (discharge_end - discharge_start)[..., 1:-1] * interior_length
    net_momentum_flux = face_momentum_flux.diff(dim=-1)
    water_surface_difference = face_water_level.diff(dim=-1)
    friction_integral = friction_slope[..., 1:-1] * interior_length
    pressure_and_friction = (GRAVITY * area_mid[..., 1:-1]
                             * (water_surface_difference + friction_integral))
    residual = momentum_change + delta_t * (net_momentum_flux + pressure_and_friction)
    momentum_scale = (scales['q'] * interior_length + delta_t * (
        scales['q'] ** 2 / scales['a'] + GRAVITY * scales['a'] * scales['h']))
    return mean_square(residual / momentum_scale)


def update_bed_mass(bed_mass, sediment_flux, delta_t):
    """Exner 硬守恒：M_next = M + dt*(Qs_in-Qs_out)。

    bed_mass [...,N] kg；sediment_flux [...,N+1] kg/s（区间平均）；
    delta_t 标量或 [K,1] s。相邻控制体共享界面通量。
    保留 V2 运算次序，避免改变浮点舍入路径。
    """
    sediment_in = sediment_flux[..., :-1]
    sediment_out = sediment_flux[..., 1:]
    net_outflow = sediment_out - sediment_in
    return bed_mass - delta_t * net_outflow


def exner_mass_scale(scales, length, duration):
    """用控制体时段内的特征输沙质量归一化 Exner 残差。"""
    mode = scales.get('exner_normalization', int('mb_rate' in scales))
    if mode == 1:
        return duration * (scales['mb_rate'] * length + scales['qs'])
    if mode == 0:
        return scales['mb'] * length + duration * scales['qs']
    raise ValueError(f'Unknown Exner normalization mode: {mode}')


def exner_equation(case_data, scales, bed_mass, sediment_flux, delta_t):
    """方案 A：Exner 软约束，积分残差单位 kg。

    M[n+1]-M[n]+dt*(Qs_right-Qs_left)=0。
    方案 B 不调用此损失，而在前向传播中直接更新质量。
    """
    expected_mass = update_bed_mass(bed_mass[:-1], sediment_flux, delta_t)
    residual = bed_mass[1:] - expected_mass
    mass_scale = exner_mass_scale(scales, case_data['L'], delta_t)
    return mean_square(residual / mass_scale)


def geometry_supervision(case_data, scales, bed_mass, bed_target):
    """可选动态地形监督；若 HEC-RAS 未导出动态断面则返回 0。"""
    if bed_target is None:
        return bed_mass.new_zeros(())
    predicted_bed = update_bed_geometry(case_data, bed_mass)
    return mean_square((predicted_bed - bed_target) / scales['h'])


def wet_depth_penalty(case_data, scales, water_level, bed_mass):
    """湿润工况下的最小水深罚项 (0.01 m)，不是湿干求解器。"""
    bed = update_bed_geometry(case_data, bed_mass)
    depth = water_level - bed.amin(dim=-1)
    return mean_square(torch.relu(0.01 - depth) / scales['h'])


# ============================================================
# V4：独立采样的原生网格多尺度控制体
# ============================================================
def expand_boxes(boxes):
    """[P,4] -> 每个原生时空单元的归属、时间索引、断面索引。

    矩形内每个原生单元仅计算一次；不同矩形可重叠。
    """
    start, end, left, right = boxes.unbind(dim=1)
    time_offset = torch.arange(int((end-start).max()), device=boxes.device)
    cell_offset = torch.arange(int((right-left+1).max()), device=boxes.device)
    mask = ((time_offset[None,:,None] < (end-start)[:,None,None])
            & (cell_offset[None,None,:] <= (right-left)[:,None,None]))
    owner, it, ix = mask.nonzero(as_tuple=True)
    return owner, start[owner]+it, left[owner]+ix


def sum_by_box(values, owner, number_boxes):
    """可微分的矩形积分集总。内部共享通量在求和中抵消。"""
    return values.new_zeros(number_boxes).index_add(0, owner, values)


def query_native_centers(model, case_data, context, time_indices, section_indices):
    """去重后成对查询，恢复原来的索引形状，避免重复注意力计算。"""
    number_sections = len(case_data['x'])
    key = time_indices * number_sections + section_indices
    unique, inverse = torch.unique(key.flatten(), return_inverse=True)
    time_id = unique // number_sections
    section_id = unique % number_sections
    level, flow, mb = model.paired_centers(case_data, case_data['x'][section_id],
                                          case_data['t'][time_id], context)
    return tuple(value[inverse].reshape(key.shape) for value in (level, flow, mb))


def query_native_fluxes(model, case_data, context, time_indices, face_indices):
    """原生时间间隔的面通量 Gauss 平均，重复查询去重。"""
    number_faces = len(case_data['xf'])
    key = time_indices * number_faces + face_indices
    unique, inverse = torch.unique(key.flatten(), return_inverse=True)
    time_id = unique // number_faces
    face_id = unique % number_faces
    flux = model.paired_flux_average(case_data, case_data['xf'][face_id],
                                    case_data['t'][time_id], case_data['t'][time_id+1], context)
    return flux[inverse].reshape(key.shape)


def sampled_water_residuals(model, case_data, scales, context, boxes):
    """内部控制体的 Saint-Venant 积分残差（与 V3 原生离散一致）。

    多尺度矩形由原生 CV × 原生时间间隔组成。先求带符号的原生残差，
    再在矩形内累加、归一化、平方；不是对单元损失求平均。
    """
    owner, time_id, center_id = expand_boxes(boxes)
    offsets = center_id.new_tensor([-1, 0, 1])
    sections = center_id[:,None] + offsets  # [K,3] 左/中/右断面
    times = torch.stack((time_id,time_id+1), dim=1)[:,:,None].expand(-1,-1,3)
    section_ids = sections[:,None,:].expand_as(times)
    level, flow, mb = query_native_centers(model, case_data, context, times, section_ids)
    local_geometry = {key: case_data[key][sections] for key in ('bed0','rho_d','L','bed_weight','y')}
    mass = mb * local_geometry['L'][:,None,:]
    area_start, _, bed_start = calculate_hydraulics(local_geometry, level[:,0], mass[:,0])
    area_end, _, bed_end = calculate_hydraulics(local_geometry, level[:,1], mass[:,1])
    level_mid = level.mean(dim=1)
    flow_mid = flow.mean(dim=1)
    mass_mid = mass.mean(dim=1)
    area_mid, radius_mid, _ = calculate_hydraulics(local_geometry, level_mid, mass_mid)
    length = case_data['L'][center_id]
    dt = case_data['t'][time_id+1] - case_data['t'][time_id]
    # 两个界面分别在左右相邻中心之间线性插值。
    center_x = case_data['x'][sections]
    face_x = case_data['xf'][center_id[:,None]+center_id.new_tensor([0,1])]
    fraction = (face_x-center_x[:,:-1]) / center_x.diff(dim=1)
    def face_difference(values):
        faces = values[:,:-1]*(1-fraction)+values[:,1:]*fraction
        return faces[:,1]-faces[:,0]
    storage_change = (area_end[:,1]-area_start[:,1])*length
    continuity = storage_change + dt*face_difference(flow_mid)
    momentum_flux, friction = safe_hydraulic_terms(
        area_mid, radius_mid, flow_mid, case_data['n'][sections], scales
    )
    momentum_change = (flow[:, 1, 1] - flow[:, 0, 1]) * length
    momentum = momentum_change + dt * (
        face_difference(momentum_flux)
        + GRAVITY * area_mid[:, 1] * (
            face_difference(level_mid) + friction[:, 1] * length
        )
    )
    # 矩形归一化尺度：储量只计一次（时间内部端点抵消）；
    # 外边界通量时间尺度只计一次（空间内部面抵消）。
    start, end, left, right = boxes.unbind(1)
    box_length = case_data['xf'][right+1]-case_data['xf'][left]
    box_dt = case_data['t'][end]-case_data['t'][start]
    scale_water = scales['a']*box_length+scales['q']*box_dt
    scale_momentum = scales['q']*box_length+box_dt*(scales['q']**2/scales['a']
                     + GRAVITY*scales['a']*scales['h'])
    water_loss = mean_square(sum_by_box(continuity,owner,len(boxes))/scale_water)
    momentum_loss = mean_square(sum_by_box(momentum,owner,len(boxes))/scale_momentum)
    depth_start = level[:,0]-bed_start.amin(-1)
    depth_end = level[:,1]-bed_end.amin(-1)
    wet_loss = mean_square(torch.relu(.01-torch.cat((depth_start,depth_end),0))/scales['h'])
    return water_loss, momentum_loss, wet_loss


def sampled_exner_residuals(model, case_data, scales, context, boxes):
    """Exner 矩形控制体：端点储量差 + 外侧面分段 Gauss 积分。"""
    owner, time_id, center_id = expand_boxes(boxes)
    # 直接求和原生有符号残差，内部面和内部时间端点理论上抵消。
    endpoint_times = torch.stack((time_id,time_id+1),dim=1)
    section_ids = center_id[:,None].expand_as(endpoint_times)
    _, _, mb = query_native_centers(model, case_data, context, endpoint_times, section_ids)
    face_ids = torch.stack((center_id,center_id+1),dim=1)
    flux = query_native_fluxes(model,case_data,context,time_id[:,None].expand_as(face_ids),face_ids)
    dt = case_data['t'][time_id+1]-case_data['t'][time_id]
    residual = (mb[:,1]-mb[:,0])*case_data['L'][center_id]+dt*(flux[:,1]-flux[:,0])
    start,end,left,right = boxes.unbind(1)
    box_length = case_data['xf'][right+1]-case_data['xf'][left]
    box_dt = case_data['t'][end]-case_data['t'][start]
    scale = exner_mass_scale(scales, box_length, box_dt)
    return mean_square(sum_by_box(residual,owner,len(boxes))/scale)
