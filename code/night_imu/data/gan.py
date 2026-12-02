# -*- coding: utf-8 -*-
"""类条件 WGAN-GP：为 120×6 物理量 IMU 窗做数据扩充（fold-safe 使用）。

设计边界：
- 只生成 **6 个物理通道**（acc g / gyro dps，与 downstream ``windows.npy`` 一致）；
  重力/归一化仍由下游 Dataset 统一处理，避免 stats 泄漏；
- 训练数据量小（每折每类几十个窗），所以模型刻意做得很小（~100–300k 参数），
  并对生成结果做物理分位裁剪；质量门槛见 ``check_quality``；
- 生成器/判别器都是 Conv1d，不用 GRU（RNN 在对噪声做上采样时不稳定）；
  RNN 变体用在编码器侧（``models/gru.py``）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils import parametrizations

SLOTS = 120
RAW_CH = 6


@dataclass
class CGANConfig:
    z_dim: int = 32
    n_classes: int = 5
    hidden: int = 64
    steps: int = 2500
    batch_size: int = 64
    lr: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.9
    n_critic: int = 5
    lambda_gp: float = 10.0
    seed: int = 42
    min_class_samples: int = 15
    log_every: int = 500

    @classmethod
    def from_dict(cls, d: dict | None) -> "CGANConfig":
        d = dict(d or {})
        cfg = cls()
        for k, v in d.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg


# ---------------------------------------------------------------- models
class CGenerator(nn.Module):
    """z + class embedding → 4 个转置卷积（15→30→60→120）→ 6 通道。"""

    def __init__(self, cfg: CGANConfig):
        super().__init__()
        self.cfg = cfg
        emb = 16
        self.emb = nn.Embedding(int(cfg.n_classes), emb)
        self.fc = nn.Linear(int(cfg.z_dim) + emb, int(cfg.hidden) * 15)
        h = int(cfg.hidden)
        self.net = nn.Sequential(
            nn.ConvTranspose1d(h, h, 4, 2, 1),          # 15 → 30
            nn.BatchNorm1d(h), nn.GELU(),
            nn.ConvTranspose1d(h, h, 4, 2, 1),          # 30 → 60
            nn.BatchNorm1d(h), nn.GELU(),
            nn.ConvTranspose1d(h, max(16, h // 2), 4, 2, 1),  # 60 → 120
            nn.BatchNorm1d(max(16, h // 2)), nn.GELU(),
            nn.Conv1d(max(16, h // 2), RAW_CH, 3, padding=1),
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        e = self.emb(labels)
        h = self.fc(torch.cat([z, e], dim=1)).view(-1, int(self.cfg.hidden), 15)
        return self.net(h)                              # [B,6,120]


class CDiscriminator(nn.Module):
    """Conv1d 编码 + 类嵌入投影（projection discriminator）+ 谱归一化。"""

    def __init__(self, cfg: CGANConfig):
        super().__init__()
        h = int(cfg.hidden)
        self.body = nn.Sequential(
            parametrizations.spectral_norm(nn.Conv1d(RAW_CH, h, 5, 2, 2)),
            nn.LeakyReLU(0.2),
            parametrizations.spectral_norm(nn.Conv1d(h, h * 2, 5, 2, 2)),
            nn.LeakyReLU(0.2),
            parametrizations.spectral_norm(nn.Conv1d(h * 2, h * 2, 3, 2, 1)),
            nn.LeakyReLU(0.2),
        )
        feat = h * 2 * 15                                # 120→60→30→15
        self.feat_dim = feat
        self.fc = parametrizations.spectral_norm(nn.Linear(feat, 1))
        self.proj = nn.Embedding(int(cfg.n_classes), feat)
        nn.init.normal_(self.proj.weight, std=0.02)

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        h = self.body(x).flatten(1)                      # [B,feat]
        out = self.fc(h)                                 # [B,1]
        out = out + (self.proj(labels) * h).sum(dim=1, keepdim=True)
        return out.squeeze(1)


# ---------------------------------------------------------------- GAN wrapper
class ConditionalWindowGAN:
    """在「物理量 6 通道」空间训练的类条件 WGAN-GP。

    用法：
        gan = ConditionalWindowGAN(CGANConfig(...), mean6=..., std6=..., clip=...)
        history = gan.fit(windows_phys[N,120,6], labels[N])
        synth = gan.sample(class_ids, n)   # → [n,120,6] 物理量
    """

    def __init__(self, cfg: CGANConfig | dict | None = None, *,
                 mean6: np.ndarray | None = None,
                 std6: np.ndarray | None = None,
                 clip: tuple[float, float] | None = None,
                 device: str | torch.device | None = None):
        self.cfg = cfg if isinstance(cfg, CGANConfig) else CGANConfig.from_dict(cfg)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # 构造即确定：同 seed 的两个 GAN 初始化/训练/采样一致（CPU 上可逐位复现）
        torch.manual_seed(int(self.cfg.seed))
        self.mean6 = (np.zeros(RAW_CH, np.float32) if mean6 is None
                      else np.asarray(mean6, np.float32))
        self.std6 = (np.ones(RAW_CH, np.float32) if std6 is None
                     else np.asarray(std6, np.float32))
        self.std6 = np.where(self.std6 < 1e-6, 1.0, self.std6).astype(np.float32)
        self.clip = clip
        self.G = CGenerator(self.cfg).to(self.device)
        self.D = CDiscriminator(self.cfg).to(self.device)
        self.history: dict[str, list[float]] = {"d": [], "g": [], "gp": []}
        self.fitted = False

    # -- 归一化
    def _to_norm(self, x_phys: np.ndarray) -> torch.Tensor:
        x = (np.asarray(x_phys, np.float32) - self.mean6) / self.std6
        return torch.from_numpy(x).to(self.device)       # [N,120,6]

    def _to_phys(self, x_norm: torch.Tensor) -> np.ndarray:
        x = x_norm.detach().cpu().numpy() * self.std6 + self.mean6
        if self.clip is not None:
            lo, hi = self.clip
            x = np.clip(x, np.asarray(lo, np.float32), np.asarray(hi, np.float32))
        return x.astype(np.float32)

    # -- 训练
    def _balanced_index(self, labels: np.ndarray, cfg: CGANConfig,
                        rng: np.random.Generator) -> np.ndarray:
        n_classes = int(cfg.n_classes)
        per = max(1, int(cfg.batch_size) // n_classes)
        pools = [np.flatnonzero(labels == c) for c in range(n_classes)]
        picks = []
        for pool in pools:
            if len(pool) == 0:
                continue
            if len(pool) >= per:
                picks.append(rng.choice(pool, size=per, replace=False))
            else:
                picks.append(rng.choice(pool, size=per, replace=True))
        if not picks:
            raise ValueError("没有可训练的类")
        return np.concatenate(picks)

    def fit(self, windows_phys: np.ndarray, labels: np.ndarray,
            verbose: bool = True) -> dict:
        """windows_phys [N,120,6] 物理量（需已 fill_missing），labels [N] int。"""
        x_all = np.asarray(windows_phys, np.float32)
        y_all = np.asarray(labels, np.int64)
        if x_all.ndim != 3 or x_all.shape[1:] != (SLOTS, RAW_CH):
            raise ValueError("windows 形状应为 [N,120,6]，实际 %s" % (x_all.shape,))
        if len(x_all) != len(y_all):
            raise ValueError("windows 与 labels 数量不一致")
        if int(y_all.min()) < 0 or int(y_all.max()) >= int(self.cfg.n_classes):
            raise ValueError("labels 超出 [0,n_classes)")
        if not np.isfinite(x_all).all():
            raise ValueError("训练窗含 NaN/Inf，请先 fill_missing")
        cfg = self.cfg
        torch.manual_seed(int(cfg.seed))
        rng = np.random.default_rng(int(cfg.seed))
        n_classes = int(cfg.n_classes)
        x_norm = self._to_norm(x_all)
        y_t = torch.from_numpy(y_all).to(self.device)
        z_rng = torch.Generator(device=self.device).manual_seed(int(cfg.seed) + 1)

        opt_g = torch.optim.Adam(self.G.parameters(), lr=float(cfg.lr),
                                 betas=(float(cfg.beta1), float(cfg.beta2)))
        opt_d = torch.optim.Adam(self.D.parameters(), lr=float(cfg.lr),
                                 betas=(float(cfg.beta1), float(cfg.beta2)))
        steps = int(cfg.steps)
        d_loss = g_loss = gp_val = 0.0
        for step in range(steps):
            # ---- critic
            self.D.train()
            for _ in range(int(cfg.n_critic)):
                idx = self._balanced_index(y_all, cfg, rng)
                x_real = x_norm[idx]
                y_b = y_t[idx]
                z = torch.randn(len(idx), int(cfg.z_dim), device=self.device,
                                generator=z_rng)
                x_fake = self.G(z, y_b).transpose(1, 2)  # [B,120,6]
                d_real = self.D(x_real.transpose(1, 2), y_b)
                d_fake = self.D(x_fake.transpose(1, 2), y_b)
                eps = torch.rand(len(idx), 1, 1, device=self.device)
                x_mix = (eps * x_real.transpose(1, 2)
                         + (1.0 - eps) * x_fake.transpose(1, 2))
                d_mix = self.D(x_mix, y_b)
                grad = torch.autograd.grad(d_mix.sum(), x_mix, create_graph=True)[0]
                gp = ((grad.flatten(1).norm(2, dim=1) - 1.0) ** 2).mean()
                loss_d = d_fake.mean() - d_real.mean() + float(cfg.lambda_gp) * gp
                opt_d.zero_grad(set_to_none=True)
                loss_d.backward()
                opt_d.step()
                d_loss = float((d_fake.mean() - d_real.mean()).detach())
                gp_val = float(gp.detach())
            # ---- generator
            self.G.train()
            idx = self._balanced_index(y_all, cfg, rng)
            y_b = y_t[idx]
            z = torch.randn(len(idx), int(cfg.z_dim), device=self.device,
                            generator=z_rng)
            fake = self.G(z, y_b)                       # [B,6,120]
            d_out = self.D(fake, y_b)
            loss_g = -d_out.mean()
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()
            g_loss = float(loss_g.detach())
            self.history["d"].append(d_loss)
            self.history["g"].append(g_loss)
            self.history["gp"].append(gp_val)
            if verbose and (step + 1) % max(1, int(cfg.log_every)) == 0:
                print("  cgan step %4d/%d  W=%.4f  G=%.4f  GP=%.4f"
                      % (step + 1, steps, d_loss, g_loss, gp_val))
        self.fitted = True
        return self.history

    # -- 采样
    @torch.no_grad()
    def sample(self, class_ids, n: int, seed: int | None = None,
               temperature: float = 1.0) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("GAN 尚未训练")
        ids = np.asarray(class_ids, np.int64).reshape(-1)
        if len(ids) == 0:
            return np.zeros((0, SLOTS, RAW_CH), np.float32)
        self.G.eval()
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(self.cfg.seed + 1000 if seed is None else seed))
        out = []
        for c in ids:
            c = int(max(0, min(int(self.cfg.n_classes) - 1, c)))
            z = torch.randn(int(n), int(self.cfg.z_dim), device=self.device,
                            generator=gen) * float(temperature)
            lab = torch.full((int(n),), c, dtype=torch.long, device=self.device)
            out.append(self._to_phys(self.G(z, lab).transpose(1, 2)))
        return np.concatenate(out, axis=0)


# ---------------------------------------------------------------- quality
def _norm_rows(x: np.ndarray, mean6: np.ndarray, std6: np.ndarray) -> np.ndarray:
    return ((np.asarray(x, np.float32) - mean6) / std6).reshape(len(x), -1)


def _pairwise(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * (a @ b.T)
    return np.sqrt(np.maximum(d, 0.0))


def _median_pairwise(x: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    d = _pairwise(x, x)
    iu = np.triu_indices(len(x), k=1)
    return float(np.median(d[iu]))


def _median_nn(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return 0.0
    d = _pairwise(a, b)
    return float(np.median(d.min(axis=1)))


def _median_sigma(x: np.ndarray) -> float:
    if len(x) < 2:
        return 1.0
    d = _pairwise(x, x)
    iu = np.triu_indices(len(x), k=1)
    v = float(np.median(d[iu]))
    return v if v > 1e-6 else 1.0


def mmd_rbf(x: np.ndarray, y: np.ndarray, sigma: float | None = None) -> float:
    """RBF-kernel MMD（小样本，直接两两距离）。"""
    if len(x) == 0 or len(y) == 0:
        return 0.0
    s = _median_sigma(np.concatenate([x, y], axis=0)) if sigma is None else float(sigma)
    gamma = 1.0 / (2.0 * s * s)
    dxx = _pairwise(x, x) ** 2
    dyy = _pairwise(y, y) ** 2
    dxy = _pairwise(x, y) ** 2
    kxx = np.exp(-gamma * dxx).mean()
    kyy = np.exp(-gamma * dyy).mean()
    kxy = np.exp(-gamma * dxy).mean()
    return float(max(0.0, kxx + kyy - 2.0 * kxy))


def evaluate_generation(gan: ConditionalWindowGAN,
                        real_fit: np.ndarray, labels_fit: np.ndarray,
                        real_hold: np.ndarray, labels_hold: np.ndarray,
                        seed: int = 0, min_eval: int = 8) -> dict:
    """逐类质量指标：MMD 比、多样性比、最近邻复制比。

    - 用 fit 数据训练过的 GAN；holdout 完全不参与训练；
    - ``mmd_ratio = MMD(synth, hold) / MMD(fit, hold)``，越小越接近真实分布；
    - ``diversity_ratio = median_pairwise(synth) / median_pairwise(hold)``；
    - ``nn_ratio = median_nn(synth→fit) / median_nn(hold→fit)``，过低=复制真实窗。
    """
    mean6, std6 = gan.mean6, gan.std6
    fit_n = _norm_rows(real_fit, mean6, std6)
    hold_n = _norm_rows(real_hold, mean6, std6)
    per_class: dict[int, dict] = {}
    for c in range(int(gan.cfg.n_classes)):
        i_fit = np.flatnonzero(np.asarray(labels_fit) == c)
        i_hold = np.flatnonzero(np.asarray(labels_hold) == c)
        item = {"n_fit": int(len(i_fit)), "n_hold": int(len(i_hold))}
        if len(i_hold) < int(min_eval) or len(i_fit) < 2:
            item["skipped"] = True
            per_class[c] = item
            continue
        synth = gan.sample(np.array([c]), len(i_hold), seed=int(seed) + c)
        synth_n = _norm_rows(synth, mean6, std6)
        fit_c, hold_c = fit_n[i_fit], hold_n[i_hold]
        mmd_ref = mmd_rbf(fit_c, hold_c)
        mmd_gen = mmd_rbf(synth_n, hold_c)
        item.update({
            "skipped": False,
            "mmd_ref": mmd_ref,
            "mmd_gen": mmd_gen,
            "mmd_ratio": (mmd_gen / mmd_ref) if mmd_ref > 1e-9 else None,
            "diversity_ratio": (_median_pairwise(synth_n) /
                                max(1e-9, _median_pairwise(hold_c))),
            "nn_ratio": (_median_nn(synth_n, fit_c) /
                         max(1e-9, _median_nn(hold_c, fit_c))),
        })
        per_class[c] = item
    used = [v for v in per_class.values() if not v.get("skipped")]
    summary = {
        "n_classes_evaluated": len(used),
        "mean_mmd_ratio": float(np.mean([v["mmd_ratio"] for v in used
                                         if v["mmd_ratio"] is not None]))
        if any(v["mmd_ratio"] is not None for v in used) else None,
        "mean_diversity_ratio": float(np.mean([v["diversity_ratio"] for v in used]))
        if used else None,
        "mean_nn_ratio": float(np.mean([v["nn_ratio"] for v in used]))
        if used else None,
    }
    return {"per_class": {str(k): v for k, v in per_class.items()},
            "summary": summary}


def check_quality(report: dict, *,
                  max_mmd_ratio: float = 1.5,
                  diversity_range: tuple[float, float] = (0.5, 2.0),
                  min_nn_ratio: float = 0.8) -> tuple[bool, list[str]]:
    """质量门槛（与 plan 一致）；返回 (passed, reasons)。"""
    reasons = []
    used = [v for v in report["per_class"].values() if not v.get("skipped")]
    if not used:
        return False, ["没有可用于评估的类别（holdout 样本不足）"]
    for k, v in report["per_class"].items():
        if v.get("skipped"):
            continue
        r = v.get("mmd_ratio")
        if r is None or r > max_mmd_ratio:
            reasons.append("class %s: mmd_ratio=%s > %.2f" % (k, r, max_mmd_ratio))
        dv = v.get("diversity_ratio")
        if dv is None or not (diversity_range[0] <= dv <= diversity_range[1]):
            reasons.append("class %s: diversity_ratio=%s 不在 %s"
                           % (k, dv, (diversity_range,)))
        nn = v.get("nn_ratio")
        if nn is None or nn < min_nn_ratio:
            reasons.append("class %s: nn_ratio=%s < %.2f" % (k, nn, min_nn_ratio))
    return (len(reasons) == 0), reasons
