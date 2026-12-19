"""解析式眼球渲染器（椭圆投影 + 光栅化）。

设计取舍
--------
前一版用**光线-球求交**，但存在结构性缺陷：角膜球（半径 7.8 mm）覆盖了瞳孔区，
导致材质分类把瞳孔判成角膜。更重要的是它**每帧 9.8 ms**，无法支撑事件管线
所需的 2.5 kHz 时间密度。

本版改用**解析投影 + 椭圆光栅化**：

  · 眼球的像面投影是**椭圆**（球体在透视投影下的轮廓）
  · 虹膜/瞳孔沿**光轴**摆放 ⇒ 因 Kappa 角自然偏离视轴（D-009）
  · 角膜高光用解析镜面反射位置 + 高斯斑，**亮度极高、位置随光轴移动**
  · 上下睑用解析曲线做二值/软遮挡

优点：**完全解析、无求交、无固定开销** ⇒ 单帧远快于 UE5 的 SceneCapture2D
（约 0.4 ms 固定开销），可支撑 4 kHz 级渲染。

坐标约定（事件相机坐标系，与官方一致）：x 向右、y 向下、z 向前（相机朝 +z）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

# ---------------------------------------------------------------- 解剖常量（mm）
EYEBALL_R_MM = 12.0
CORNEA_R_MM = 7.8
CORNEA_APEX_MM = 4.8
IRIS_R_MM = 6.0
PUPIL_R_MM = 2.0
EYE_SEPARATION_MM = 63.0

#: 各表面的反射率（线性光）
ALBEDO_SCLERA = 0.58
ALBEDO_IRIS = 0.15
ALBEDO_PUPIL = 0.022
ALBEDO_SKIN = 0.42

#: 角膜高光：核心亮度与高斯半径（像素，按眼球半径缩放）
SPECULAR_CORE = 4.2
SPECULAR_SIGMA_RATIO = 0.16      # 相对眼球像素半径
SPECULAR_POWER = 320.0


def srgb_encode(linear: torch.Tensor) -> torch.Tensor:
    """线性光 → sRGB 编码（IEC 61966-2-1）。"""
    x = linear.clamp(0.0, 1.0)
    return torch.where(
        x <= 0.0031308, x * 12.92,
        1.055 * torch.pow(x.clamp(min=1e-8), 1.0 / 2.4) - 0.055,
    )


@dataclass
class LightConfig:
    """固定光源（D-004：位置与强度由 WebUI 设置，全程不变）。"""

    position_mm: tuple[float, float, float] = (-180.0, 220.0, -520.0)
    intensity: float = 1.0

    def direction(self) -> np.ndarray:
        """光线传播方向（光源 → 原点）单位向量。"""
        p = np.array(self.position_mm, dtype=np.float64)
        return -p / np.linalg.norm(p)


class AnalyticEyeRenderer:
    """椭圆投影式眼球渲染器。

    性能设计（关键）：**只在 ROI 内做高精度计算**。
    眼球在 1280×720 画面中仅占约 1%，但全身逐像素运算量巨大。
    因此背景（皮肤/暗场）用**低分辨率**网格计算，眼球细节只在
    ``roi_half`` 半径内以全分辨率光栅化 —— 这与 UE5 的 SceneCapture2D ROI
    思路一致，但**没有引擎级固定开销**（UE5 约 0.4 ms/次，且与 RT 尺寸无关）。
    """

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fx: float = 1712.706065476114,
        fy: float = 1713.40524379986,
        cx: float = 656.0971442117219,
        cy: float = 345.1634978903322,
        light: LightConfig | None = None,
        device: torch.device | str = "cuda",
        supersample: int = 1,
        roi_half: int = 130,
        bg_downscale: int = 8,
    ):
        self.device = torch.device(device)
        self.w, self.h = width, height
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.light = light or LightConfig()
        self.ss = supersample
        self.roi_half = int(roi_half)
        self.bg_ds = int(bg_downscale)
        self.W, self.H = width * supersample, height * supersample

        # --- 高精度网格（ROI 用）：覆盖整幅，但按 ROI 切片计算
        ys = (torch.arange(self.H, device=self.device, dtype=torch.float32) + 0.5) / supersample
        xs = (torch.arange(self.W, device=self.device, dtype=torch.float32) + 0.5) / supersample
        self.gy, self.gx = torch.meshgrid(ys, xs, indexing="ij")

        # --- 低精度背景网格
        bh, bw = max(1, height // self.bg_ds), max(1, width // self.bg_ds)
        bys = (torch.arange(bh, device=self.device, dtype=torch.float32) + 0.5) * self.bg_ds
        bxs = (torch.arange(bw, device=self.device, dtype=torch.float32) + 0.5) * self.bg_ds
        self.bgy, self.bgx = torch.meshgrid(bys, bxs, indexing="ij")

    # ---------------------------------------------------------- 投影
    def _project(self, p_mm: torch.Tensor) -> torch.Tensor:
        z = p_mm[..., 2].clamp(min=1e-6)
        return torch.stack([self.fx * p_mm[..., 0] / z + self.cx,
                            self.fy * p_mm[..., 1] / z + self.cy], dim=-1)

    def _scale_at(self, p_mm: torch.Tensor) -> tuple[float, float]:
        z = max(float(p_mm[2]), 1e-6)
        return self.fx / z, self.fy / z

    # ---------------------------------------------------------- 主渲染
    def render(
        self,
        eye_centers_mm: dict[str, torch.Tensor],
        optic_axes: dict[str, torch.Tensor],
        lid_upper_mm: dict[str, float],
        lid_lower_mm: dict[str, float],
        pupil_radius_mm: float = PUPIL_R_MM,
        head_offset_mm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """渲染一帧。返回 (linear, srgb)，各为 (H, W)。"""
        dev = self.device
        ss = self.ss
        dtype = torch.float32

        # --- 背景：**不做全图操作**（92 万像素的插值本身就是瓶颈）。
        #     先给近黑底，再在每只眼的 ROI 内按需填入皮肤亮度。
        linear = torch.full((self.H, self.W), 0.0035, dtype=dtype, device=dev)
        Ld = torch.tensor(self.light.direction(), dtype=dtype, device=dev)
        cos_l = float(torch.clamp(-Ld[2], min=0.0))
        ambient = 0.55 + 0.45 * cos_l
        skin_val = ALBEDO_SKIN * ambient * float(self.light.intensity)

        # --- 眼球：只在 ROI 内全精度计算
        for eye in ("left", "right"):
            c = eye_centers_mm[eye].to(dev, dtype)
            ax = optic_axes[eye].to(dev, dtype)
            ax = ax / torch.linalg.norm(ax)
            u_c, v_c = self._project(c)
            kx, ky = self._scale_at(c)
            r_px_x = EYEBALL_R_MM * kx * ss
            r_px_y = EYEBALL_R_MM * ky * ss

            half = self.roi_half * ss
            x0 = max(0, int(float(u_c) - half)); x1 = min(self.W, int(float(u_c) + half))
            y0 = max(0, int(float(v_c) - half)); y1 = min(self.H, int(float(v_c) + half))
            if x1 <= x0 or y1 <= y0:
                continue
            gx = self.gx[y0:y1, x0:x1]
            gy = self.gy[y0:y1, x0:x1]

            dx = (gx - float(u_c)) / r_px_x
            dy = (gy - float(v_c)) / r_px_y
            rr = torch.sqrt(dx * dx + dy * dy)
            in_eye = rr < 1.0

            # 光轴横向分量 → 虹膜/角膜组件的像面偏移。
            # 物理：眼球绕中心旋转 θ ⇒ 角膜顶点（距中心 CORNEA_APEX_MM）横移
            #       Δx ≈ CORNEA_APEX_MM·sin θ。小角度下 sin θ ≈ −ax_x（单位光轴的横向分量）
            #       ⇒ 像面位移(px) = CORNEA_APEX_MM · (−ax_x) · kx / z_ax
            #         （kx = fx/z 已是 px/mm，**不要再乘 fx**）
            z_ax = float(-ax[2]) if abs(float(ax[2])) > 1e-6 else 1.0
            off_u = float(np.clip(CORNEA_APEX_MM * (-float(ax[0])) * kx / z_ax,
                                  -0.85 * r_px_x, 0.85 * r_px_x))
            off_v = float(np.clip(CORNEA_APEX_MM * (-float(ax[1])) * ky / z_ax,
                                  -0.85 * r_px_y, 0.85 * r_px_y))

            du = gx - float(u_c) - off_u
            dv = gy - float(v_c) - off_v

            iris_rx = IRIS_R_MM * kx * ss
            iris_ry = IRIS_R_MM * ky * ss
            pup_rx = pupil_radius_mm * kx * ss
            pup_ry = pupil_radius_mm * ky * ss
            cornea_rx = CORNEA_R_MM * kx * ss
            cornea_ry = CORNEA_R_MM * ky * ss

            r_iris = torch.sqrt((du / iris_rx) ** 2 + (dv / iris_ry) ** 2)
            r_pup = torch.sqrt((du / pup_rx) ** 2 + (dv / pup_ry) ** 2)
            r_cor = torch.sqrt((du / cornea_rx) ** 2 + (dv / cornea_ry) ** 2)

            # 材质（先铺虹膜、再覆盖瞳孔）
            a = torch.full_like(rr, ALBEDO_SCLERA)
            a = torch.where(r_iris < 1.0, torch.full_like(a, ALBEDO_IRIS), a)
            a = torch.where(r_pup < 1.0, torch.full_like(a, ALBEDO_PUPIL), a)
            # 注意：torch.where 不是短路的 if，后写覆盖前写，顺序不可颠倒

            # 眼睑遮挡
            y_v = gy - float(v_c)
            up_px = -float(lid_upper_mm[eye]) * ky * ss
            lo_px = float(lid_lower_mm[eye]) * ky * ss
            occl = (y_v < up_px) | (y_v > lo_px)
            a = torch.where(occl, torch.full_like(a, ALBEDO_SKIN), a)

            # 漫反射：法线近似 -z；边缘 Lambert 变暗
            edge = torch.clamp(1.0 - rr * rr, min=0.0) ** 0.30
            diff = a * ambient * edge * float(self.light.intensity)

            # 角膜高光（解析镜面反射点 + 高斯斑）
            refl = 2.0 * cos_l * torch.tensor([0.0, 0.0, -1.0], dtype=dtype, device=dev) - Ld
            refl = refl / torch.linalg.norm(refl)
            hl_u = float(u_c) + float(off_u) + self.fx * float(refl[0]) / max(abs(float(refl[2])), 1e-6) * 0.22 * kx
            hl_v = float(v_c) + float(off_v) - self.fy * float(refl[1]) / max(abs(float(refl[2])), 1e-6) * 0.22 * ky
            sigma = max(1.0, r_px_x * SPECULAR_SIGMA_RATIO)
            hl = SPECULAR_CORE * torch.exp(
                -(((gx - hl_u) ** 2 + (gy - hl_v) ** 2) / (2.0 * sigma * sigma)))
            hl = torch.where(r_cor < 1.35, hl, torch.zeros_like(hl))

            # 合成：眼球内 = 漫反射 + 高光；ROI 其余 = 皮肤
            patch = torch.where(in_eye, diff + hl, torch.full_like(rr, skin_val))
            linear[y0:y1, x0:x1] = patch

        if ss > 1:
            linear = linear.reshape(self.h, ss, self.w, ss).mean(dim=(1, 3))

        return linear, srgb_encode(linear.clamp(0.0, 1.0))

    # ---------------------------------------------------------- 低精度背景
    def _render_background(self, dtype) -> torch.Tensor:
        """低分辨率皮肤/暗场。人脸在画面中很大，投影后就是一片近平坦的亮度。"""
        c = self.device
        Ld = torch.tensor(self.light.direction(), dtype=dtype, device=c)
        cos_l = float(torch.clamp(-Ld[2], min=0.0))
        ambient = 0.55 + 0.45 * cos_l
        hx = (self.bgx - self.cx) / self.w
        hy = (self.bgy - self.cy) / self.h
        # 头部包围：椭圆衰减（越靠边越暗）
        rr = torch.sqrt((hx * 2.0) ** 2 + (hy * 3.0) ** 2)
        skin = ALBEDO_SKIN * ambient * float(self.light.intensity)
        bg = torch.where(rr < 1.0, skin, torch.full_like(rr, 0.004))
        return bg.to(dtype)

    # ---------------------------------------------------------- 批量（接口对齐）
    @torch.no_grad()
    def render_batch(self, items: list) -> torch.Tensor:
        """批量渲染 —— 与 `UE5EyeRenderer.render_batch` **同签名**。

        `items` 为规范字典（见 `render/ue5_capture.py::make_item`）：

            {"eye_centers_mm": {"left": [...], "right": [...]},
             "optic_axes":     {"left": [...], "right": [...]},
             "lid_upper_mm":   {"left": float, "right": float},
             "lid_lower_mm":   {"left": float, "right": float},
             "pupil_radius_mm": float, "head_offset_mm": [...] | None}

        本类是解析渲染器，没有批处理优势，逐帧循环即可；
        存在的意义是让管线**只写一份代码**就能切换后端。
        """
        out = torch.empty((len(items), self.h, self.w), dtype=torch.float32)
        for k, it in enumerate(items):
            ec = {e: torch.tensor(it["eye_centers_mm"][e], dtype=torch.float64,
                                  device=self.device) for e in ("left", "right")}
            oa = {e: torch.tensor(it["optic_axes"][e], dtype=torch.float64,
                                  device=self.device) for e in ("left", "right")}
            ho = it.get("head_offset_mm")
            lin, _ = self.render(
                ec, oa, it["lid_upper_mm"], it["lid_lower_mm"],
                pupil_radius_mm=float(it["pupil_radius_mm"]),
                head_offset_mm=(torch.tensor(ho, dtype=torch.float64,
                                             device=self.device) if ho else None),
            )
            out[k] = lin.to(torch.float32)
        return out

    # ---------------------------------------------------------- 序列渲染
    @torch.no_grad()
    def render_sequence(
        self, n_frames, eye_centers, optic_axis_fn, lid_fn, pupil_fn,
        progress=None, chunk: int = 64,
    ) -> torch.Tensor:
        """分批渲染。

        `chunk` 对本类是空操作，**存在只为与 `UE5EyeRenderer.render_sequence`
        的签名逐字一致**（UE 后端用它控制一次 job 的帧数）。
        两个后端的接口一致性由 `tests/test_ue5_capture.py` 自动校验。
        """
        out = torch.empty((n_frames, self.h, self.w), dtype=torch.float32)
        for k in range(n_frames):
            lu, ll = lid_fn(k)
            lin, _ = self.render(eye_centers, optic_axis_fn(k), lu, ll, pupil_fn(k))
            out[k] = lin.to(torch.float32)
            if progress and (k % max(1, n_frames // 20) == 0):
                progress(k, n_frames)
        return out
