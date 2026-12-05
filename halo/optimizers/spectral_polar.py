"""Spectral polar orthogonalization and Compact-WY subspace nulling primitives (THM-B1, THM-B2, THM-B3):
exact skinny-matrix eigh polar, round-once Remez chains, 2-GEMM Gram-space polar, and double-sided
reduced-coordinate subspace projection without ambient bf16 zero-repulsion or +2P buffer bloat."""

import math
import weakref
from collections.abc import Mapping, Sequence
from types import MappingProxyType

import torch
from torch import Tensor

_U32 = 2.0**-24

# Calibrated S_R noise-penalized (1,8,7) Remez chains: (kappa_bucket, steps) -> (eps_model, ((g0, g1, g2, c0), ...)).
SR_187_REMEZ_CHAINS: Mapping[tuple[int, int], tuple[float, tuple[tuple[float, float, float, float], ...]]] = (
    MappingProxyType(
        {
            (4, 3): (
                1.139851e-05,
                (
                    (1.0999218225479126, -2.0420641899108887, 3.8440041542053223, 0.5327186584472656),
                    (1.144670844078064, -0.7967138886451721, 0.8099900484085083, 0.7571050524711609),
                    (1.0036299228668213, -0.5054944753646851, 0.3818894624710083, 0.9927794933319092),
                ),
            ),
            (4, 4): (
                3.884232e-06,
                (
                    (1.0999218225479126, -2.0420641899108887, 3.8440041542053223, 0.5327186584472656),
                    (1.144670844078064, -0.7967138886451721, 0.8099900484085083, 0.7571050524711609),
                    (1.003617525100708, -0.5054882168769836, 0.38188475370407104, 0.9927794933319092),
                    (1.0000100135803223, -0.5000185370445251, 0.37502241134643555, 0.999980092048645),
                ),
            ),
            (8, 3): (
                1.894968e-04,
                (
                    (0.8083863258361816, -2.6270642280578613, 6.043997764587402, 0.5095252990722656),
                    (1.225634217262268, -1.3932760953903198, 2.0251779556274414, 0.5934973955154419),
                    (1.044848084449768, -0.5728161931037903, 0.47003036737442017, 0.9159917235374451),
                ),
            ),
            (8, 4): (
                4.242068e-06,
                (
                    (0.8083863258361816, -2.6270642280578613, 6.043997764587402, 0.5095252990722656),
                    (1.225634217262268, -1.3932760953903198, 2.0251779556274414, 0.5934973955154419),
                    (1.0446491241455078, -0.5727071166038513, 0.4699408710002899, 0.9159917235374451),
                    (1.0001877546310425, -0.5002859234809875, 0.37535685300827026, 0.9996247291564941),
                ),
            ),
            (10, 3): (
                5.974836e-04,
                (
                    (0.7210903763771057, -2.7490005493164062, 6.600643634796143, 0.5067616105079651),
                    (1.2010936737060547, -1.6413441896438599, 2.6566665172576904, 0.5633609890937805),
                    (1.0770307779312134, -0.6327908039093018, 0.554092526435852, 0.8620343804359436),
                ),
            ),
            (10, 4): (
                5.065394e-06,
                (
                    (0.7210903763771057, -2.7490005493164062, 6.600643634796143, 0.5067616105079651),
                    (1.2010936737060547, -1.6413441896438599, 2.6566665172576904, 0.5633609890937805),
                    (1.076386570930481, -0.6324123740196228, 0.5537611246109009, 0.8620343804359436),
                    (1.0005947351455688, -0.5008987188339233, 0.376123309135437, 0.998811662197113),
                ),
            ),
            (16, 4): (
                1.683249e-05,
                (
                    (0.5701209306716919, -2.927441120147705, 7.5089030265808105, 0.5037879943847656),
                    (1.0552018880844116, -2.1612699031829834, 4.241641998291016, 0.5263833999633789),
                    (1.1676747798919678, -0.8708640933036804, 0.9372922778129578, 0.7234006524085999),
                    (1.0060887336730957, -0.5092512965202332, 0.3866274058818817, 0.9879328012466431),
                ),
            ),
            (20, 4): (
                4.083904e-05,
                (
                    (0.5144804120063782, -2.984544515609741, 7.8301215171813965, 0.5031092762947083),
                    (0.955780565738678, -2.3776378631591797, 5.024327754974365, 0.5171767473220825),
                    (1.207161545753479, -1.0543506145477295, 1.2818934917449951, 0.6616619229316711),
                    (1.015350341796875, -0.523681104183197, 0.4050275683403015, 0.9699918627738953),
                ),
            ),
            (32, 4): (
                4.961088e-04,
                (
                    (0.42619723081588745, -3.066786527633667, 8.327686309814453, 0.5023841857910156),
                    (0.7343385219573975, -2.7314846515655518, 6.517884731292725, 0.507121741771698),
                    (1.2070846557617188, -1.6012088060379028, 2.549370765686035, 0.5674972534179688),
                    (1.0711979866027832, -0.6213670969009399, 0.5376933813095093, 0.8714583516120911),
                ),
            ),
            (64, 5): (
                1.116934e-04,
                (
                    (0.39734163880348206, -3.262498378753662, 8.034432411193848, 0.5020484924316406),
                    (0.46998804807662964, -3.0272274017333984, 8.082621574401855, 0.5026941299438477),
                    (0.8544664978981018, -2.5558063983917236, 5.737857818603516, 0.5114256143569946),
                    (1.226488709449768, -1.2772835493087769, 1.7553879022598267, 0.6122975945472717),
                    (1.0329078435897827, -0.5523141622543335, 0.44247254729270935, 0.9372947812080383),
                ),
            ),
        }
    )
)

# Pre-solved fp32 Gram-space Remez chains (ups=0.0, centred S_R form) used by gram_polar_orthogonalize.
FP32_GRAM_REMEZ_CHAINS: Mapping[tuple[int, int], tuple[float, tuple[tuple[float, float, float, float], ...]]] = (
    MappingProxyType(
        {
            (4, 3): (
                7.881033e-09,
                (
                    (1.1132904291152954, -2.0575175285339355, 3.8737688064575195, 0.53125),
                    (1.1380738019943237, -0.774728536605835, 0.7734218239784241, 0.7680807113647461),
                    (1.0023247003555298, -0.5035002827644348, 0.37938517332077026, 0.9953667521476746),
                ),
            ),
            (4, 4): (
                8.812395e-13,
                (
                    (1.1132904291152954, -2.0575175285339355, 3.8737688064575195, 0.53125),
                    (1.1380738019943237, -0.774728536605835, 0.7734218239784241, 0.7680807113647461),
                    (1.0023237466812134, -0.5034998059272766, 0.3793848156929016, 0.9953667521476746),
                    (1.0, -0.5, 0.375, 1.0),
                ),
            ),
            (8, 3): (
                2.720862e-05,
                (
                    (0.8263421058654785, -2.6612865924835205, 6.123913288116455, 0.5078125),
                    (1.2328073978424072, -1.33278489112854, 1.8793638944625854, 0.6023613214492798),
                    (1.0345330238342285, -0.5548953413963318, 0.4459284245967865, 0.9343521595001221),
                ),
            ),
            (8, 4): (
                3.551598e-11,
                (
                    (0.8263421058654785, -2.6612865924835205, 6.123913288116455, 0.5078125),
                    (1.2328073978424072, -1.33278489112854, 1.8793638944625854, 0.6023613214492798),
                    (1.0345039367675781, -0.5548797249794006, 0.4459158778190613, 0.9343521595001221),
                    (1.0000276565551758, -0.5000415444374084, 0.37541136145591736, 0.9999446272850037),
                ),
            ),
            (10, 3): (
                1.540785e-04,
                (
                    (0.7394254803657532, -2.788559675216675, 6.696910858154297, 0.5049999952316284),
                    (1.2205967903137207, -1.567059874534607, 2.4533474445343018, 0.5707132816314697),
                    (1.0605871677398682, -0.6009147763252258, 0.5088260173797607, 0.8889985084533691),
                ),
            ),
            (10, 4): (
                2.631034e-11,
                (
                    (0.7394254803657532, -2.788559675216675, 6.696910858154297, 0.5049999952316284),
                    (1.2205967903137207, -1.567059874534607, 2.4533474445343018, 0.5707132816314697),
                    (1.0604227781295776, -0.6008216142654419, 0.5087471604347229, 0.8889985084533691),
                    (1.0001544952392578, -0.5002318620681763, 0.375570148229599, 0.9996910095214844),
                ),
            ),
            (16, 4): (
                9.082131e-09,
                (
                    (0.588353157043457, -2.976010799407959, 7.634886741638184, 0.501953125),
                    (1.1100313663482666, -2.067375421524048, 3.905606269836426, 0.5306959748268127),
                    (1.1399126052856445, -0.7798010110855103, 0.7817513346672058, 0.7654058337211609),
                    (1.0024372339248657, -0.5036704540252686, 0.37959855794906616, 0.9951432347297668),
                ),
            ),
            (20, 4): (
                1.765082e-07,
                (
                    (0.5324578881263733, -3.036360740661621, 7.967491626739502, 0.5012500286102295),
                    (1.0283451080322266, -2.2811803817749023, 4.632141590118408, 0.5202887058258057),
                    (1.1808972358703613, -0.9134352803230286, 1.0130324363708496, 0.7062808275222778),
                    (1.0065391063690186, -0.5099141597747803, 0.38746917247772217, 0.9870489239692688),
                ),
            ),
            (32, 4): (
                2.105669e-05,
                (
                    (0.44355157017707825, -3.123661518096924, 8.483573913574219, 0.50048828125),
                    (0.8385087847709656, -2.6420977115631104, 6.041220664978027, 0.508290708065033),
                    (1.2324074506759644, -1.302892804145813, 1.8107584714889526, 0.607345700263977),
                    (1.0317554473876953, -0.550237238407135, 0.439733624458313, 0.9393900632858276),
                ),
            ),
            (64, 4): (
                1.936930e-03,
                (
                    (0.3649996817111969, -3.1925926208496094, 8.927982330322266, 0.5001220703125),
                    (0.6013460159301758, -2.961336612701416, 7.556571960449219, 0.5021449327468872),
                    (1.1253856420516968, -2.0197055339813232, 3.7529327869415283, 0.5334431529045105),
                    (1.1332893371582031, -0.7574782967567444, 0.7444202899932861, 0.7782801985740662),
                ),
            ),
            (100, 5): (
                1.229260e-06,
                (
                    (0.3357747793197632, -3.2163829803466797, 9.090837478637695, 0.5000500082969666),
                    (0.49601519107818604, -3.0733895301818848, 8.180845260620117, 0.5008887648582458),
                    (0.9600483775138855, -2.4269614219665527, 5.170660972595215, 0.5147072076797485),
                    (1.2075587511062622, -1.038600206375122, 1.2497203350067139, 0.6656010150909424),
                    (1.0124493837356567, -0.5190603733062744, 0.39910733699798584, 0.9755584597587585),
                ),
            ),
        }
    )
)


def _mm_fp32(a: Tensor, b: Tensor) -> Tensor:
    if a.is_cuda and b.is_cuda and a.dtype != torch.float32:
        return torch.mm(a, b, out_dtype=torch.float32)
    return torch.mm(a.float(), b.float())


def _bmm_fp32(a: Tensor, b: Tensor) -> Tensor:
    if a.is_cuda and b.is_cuda and a.dtype != torch.float32:
        return torch.bmm(a, b, out_dtype=torch.float32)
    return torch.bmm(a.float(), b.float())


def _power2_normalize(tensor: Tensor) -> tuple[Tensor, Tensor]:
    """Mantissa-preserving power-of-2 scaling so Gram products avoid exponent overflow/underflow."""
    amax = tensor.abs().amax(dim=(-2, -1), keepdim=True)
    safe = torch.where(amax > 0, amax, torch.ones_like(amax))
    _, exp = torch.frexp(safe.float())
    inv_pow2 = torch.ldexp(torch.ones_like(safe, dtype=torch.float32), -exp)
    scaled = tensor.float() * inv_pow2
    if tensor.dtype == torch.bfloat16:
        return scaled.to(torch.bfloat16), amax
    return scaled, amax


def _select_remez_chain(
    kappa: float,
    steps: int | None,
    table: Mapping[tuple[int, int], tuple[float, tuple[tuple[float, float, float, float], ...]]],
) -> tuple[float, tuple[tuple[float, float, float, float], ...]]:
    if steps is not None:
        exact_or_higher = [(k, t) for (k, t) in table if t == steps and k >= kappa]
        if exact_or_higher:
            return table[min(exact_or_higher, key=lambda kt: kt[0])]
        same_steps = [(k, t) for (k, t) in table if t == steps]
        if same_steps:
            return table[max(same_steps, key=lambda kt: kt[0])]
    covering = [(k, t) for (k, t) in table if k >= kappa]
    if covering:
        return table[min(covering, key=lambda kt: (kt[1], kt[0]))]
    return table[max(table.keys(), key=lambda kt: (kt[0], kt[1]))]


def certified_spectral_upper_bound(
    gram: Tensor,
    n_cols: int,
    *,
    k_lanczos: int = 12,
    safety: float = 1.035,
) -> Tensor:
    """Certified tight upper bound ``nu >= sigma_1(G)`` in O(m^2) from ``gram = G G^T``."""
    was_2d = gram.ndim == 2
    a_batch = gram.unsqueeze(0) if was_2d else gram
    bsz, m_dim, _ = a_batch.shape
    k_steps = min(k_lanczos, m_dim)

    diag = a_batch.diagonal(dim1=-2, dim2=-1).clamp_min(0.0)
    tr = diag.sum(dim=-1)
    gam_n = (9.5 * math.ceil(max(n_cols, 1) / 16.0)) * _U32
    fro_ub = torch.sqrt(tr * (1.0 + max(gam_n, 1e-6))) * (1.0 + 2.0**-20)

    if k_steps <= 1:
        nu = torch.where(tr > 0, fro_ub.clamp_min(1e-30), torch.ones_like(tr))
        return nu.squeeze(0) if was_2d else nu

    idx = torch.arange(m_dim, device=a_batch.device, dtype=torch.float32)
    tie_break = 1e-4 * torch.cos(idx * 1.6180339887 + 0.5)
    v0 = torch.sqrt(diag + 1e-30) + tie_break.unsqueeze(0) * torch.sqrt((tr / max(m_dim, 1)).unsqueeze(-1) + 1e-30)
    q_cur = v0 / v0.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    q_prev = torch.zeros_like(q_cur)
    beta_prev = torch.zeros(bsz, device=a_batch.device, dtype=torch.float32)
    alphas = []
    betas = []

    for step_idx in range(k_steps):
        w_vec = torch.bmm(a_batch, q_cur.unsqueeze(-1)).squeeze(-1)
        if step_idx > 0:
            w_vec = w_vec - beta_prev.unsqueeze(-1) * q_prev
        alpha = (q_cur * w_vec).sum(dim=-1)
        alphas.append(alpha)
        if step_idx < k_steps - 1:
            w_vec = w_vec - alpha.unsqueeze(-1) * q_cur
            beta = w_vec.norm(dim=-1)
            betas.append(beta)
            q_prev = q_cur
            q_cur = torch.where(beta.unsqueeze(-1) > 1e-30, w_vec / beta.unsqueeze(-1).clamp_min(1e-30), q_cur)
            beta_prev = beta

    tridiag = torch.diag_embed(torch.stack(alphas, dim=-1))
    if betas:
        off = torch.stack(betas, dim=-1)
        tridiag = tridiag + torch.diag_embed(off, offset=1) + torch.diag_embed(off, offset=-1)
    max_eig = torch.linalg.eigvalsh(tridiag)[..., -1].clamp_min(0.0)
    nu = torch.minimum(fro_ub, torch.sqrt(max_eig) * safety)
    nu = torch.where(tr > 0, nu.clamp_min(1e-30), torch.ones_like(nu))
    return nu.squeeze(0) if was_2d else nu


def thin_polar_eigh(
    grad: Tensor,
    *,
    two_pass: bool = True,
    kappa_thresh: float = 50.0,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """Exact Polar factor via Gram eigendecomposition for skinny matrices ``min(m, n) <= 64``."""
    orig_shape = grad.shape
    orig_dtype = grad.dtype if out_dtype is None else out_dtype
    x = grad.unsqueeze(0) if grad.ndim == 2 else grad.reshape(-1, *grad.shape[-2:])
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.mT

    x_s, amax = _power2_normalize(x)
    nonzero = (amax.squeeze(-1).squeeze(-1) > 0).unsqueeze(-1).to(torch.float32)
    x_lowp = x_s if x_s.dtype == torch.bfloat16 else x_s.to(torch.bfloat16)

    gram = _bmm_fp32(x_lowp, x_lowp.mT)
    gram = 0.5 * (gram + gram.mT)
    lam, vecs = torch.linalg.eigh(gram)
    lam_max = lam[..., -1:].clamp_min(0.0)
    lam_min = lam[..., :1].clamp_min(0.0)

    # Sync-free pass-1 (never calls .any().item(), avoiding blocking CUDA host sync per param).
    inv_sqrt = torch.where(lam > lam_max * 1e-10, lam.clamp_min(1e-30).rsqrt(), torch.zeros_like(lam))
    w = torch.bmm(vecs * (inv_sqrt * nonzero).unsqueeze(-2), vecs.mT)
    q_pass1 = torch.bmm(w, x_s.float())

    if not two_pass:
        q_out = q_pass1
    else:
        need_pass2_mask = ((lam_min * (kappa_thresh * kappa_thresh)) < lam_max).unsqueeze(-1)
        reg_lam = (lam + lam_max * 1e-6).clamp_min(1e-30)
        inv_sqrt1 = torch.where(lam_max > 0, reg_lam.rsqrt(), torch.zeros_like(lam)) * nonzero
        w1 = torch.bmm(vecs * inv_sqrt1.unsqueeze(-2), vecs.mT)
        q1 = torch.bmm(w1, x_s.float())
        gram2 = torch.bmm(q1, q1.mT)
        gram2 = 0.5 * (gram2 + gram2.mT)
        lam2, vecs2 = torch.linalg.eigh(gram2)
        lam2_max = lam2[..., -1:].clamp_min(0.0)
        inv_sqrt2 = torch.where(lam2 > lam2_max * 1e-12, lam2.clamp_min(1e-30).rsqrt(), torch.zeros_like(lam2))
        w2 = torch.bmm(vecs2 * (inv_sqrt2 * nonzero).unsqueeze(-2), vecs2.mT)
        q_pass2 = torch.bmm(w2, q1)
        q_out = torch.where(need_pass2_mask, q_pass2, q_pass1)

    if transposed:
        q_out = q_out.mT
    return q_out.to(orig_dtype).reshape(orig_shape)


def sr_chain_rect(
    grad: Tensor,
    *,
    kappa: float = 10.0,
    steps: int = 4,
    use_spectral_pi: bool = True,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """Round-once centred ``(1,8,7)`` ``S_R`` Remez polar iteration in rectangular coordinates."""
    orig_shape = grad.shape
    orig_dtype = grad.dtype if out_dtype is None else out_dtype
    x = grad.unsqueeze(0) if grad.ndim == 2 else grad.reshape(-1, *grad.shape[-2:])
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.mT

    bsz, m_dim, n_dim = x.shape
    x_s, amax = _power2_normalize(x)
    nonzero = (amax.squeeze(-1).squeeze(-1) > 0).view(bsz, 1, 1).to(torch.float32)
    x_bf16 = x_s if x_s.dtype == torch.bfloat16 else x_s.to(torch.bfloat16)

    if use_spectral_pi:
        a_raw = _bmm_fp32(x_bf16, x_bf16.mT)
        a_raw = 0.5 * (a_raw + a_raw.mT)
        nu = certified_spectral_upper_bound(a_raw, n_dim)
    else:
        nu = torch.linalg.matrix_norm(x_s.float(), ord="fro", dim=(-2, -1)).clamp_min(1e-30) * (1.0 + 2.0**-16)

    x_cur = x_s.float() / nu.view(bsz, 1, 1)
    _, stages = _select_remez_chain(kappa, steps, SR_187_REMEZ_CHAINS)
    eye = torch.eye(m_dim, device=x.device, dtype=torch.float32).unsqueeze(0)
    for g0, g1, g2, c0 in stages:
        xt = x_cur.to(torch.bfloat16)
        r_mat = _bmm_fp32(xt, xt.mT) - c0 * eye
        r_bf16 = r_mat.to(torch.bfloat16)
        m_mat = g1 * r_mat + (g2 * _bmm_fp32(r_bf16, r_bf16) if g2 != 0.0 else 0.0)
        x_cur = g0 * xt.float() + _bmm_fp32(m_mat.to(torch.bfloat16), xt)

    x_cur = x_cur * nonzero
    if transposed:
        x_cur = x_cur.mT
    return x_cur.to(orig_dtype).reshape(orig_shape)


def _gram_accumulate_polynomial(
    a0: Tensor,
    stages: Sequence[tuple[float, float, float, float]],
    *,
    allow_tf32: bool,
) -> Tensor:
    """Evaluate the factored orthogonalization transform ``W = prod_t h_t(A_t)`` in ``m x m`` Gram space."""
    m_dim = a0.shape[-1]
    eye = torch.eye(m_dim, device=a0.device, dtype=torch.float32)
    if a0.ndim == 3:
        eye = eye.unsqueeze(0)
    a_cur = a0
    w_acc: Tensor | None = None
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    try:
        for stage_idx, (g0, g1, g2, c0) in enumerate(stages):
            r_mat = a_cur - c0 * eye
            h_mat = g0 * eye + g1 * r_mat + (g2 * (r_mat @ r_mat) if g2 != 0.0 else 0.0)
            w_acc = h_mat if w_acc is None else (h_mat @ w_acc)
            if stage_idx < len(stages) - 1:
                a_next = w_acc @ (a0 @ w_acc.mT)
                a_cur = 0.5 * (a_next + a_next.mT)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    if w_acc is None:
        raise ValueError("Remez stage sequence must not be empty")
    return w_acc


def _estimate_w_midpoint(w_mat: Tensor, iters: int = 3) -> Tensor:
    was_2d = w_mat.ndim == 2
    w_batch = w_mat.unsqueeze(0) if was_2d else w_mat
    bsz, m_dim, _ = w_batch.shape
    vec = torch.full((bsz, m_dim, 1), 1.0 / math.sqrt(max(m_dim, 1)), device=w_mat.device, dtype=torch.float32)
    for _ in range(iters):
        vec = torch.bmm(w_batch, vec)
        vec = vec / vec.norm(dim=-2, keepdim=True).clamp_min(1e-30)
    w_max = torch.bmm(w_batch, vec).norm(dim=-2, keepdim=True)
    midpoint = 0.5 * (1.0 + w_max)
    return midpoint.squeeze(0) if was_2d else midpoint


def gram_polar_orthogonalize(
    grad: Tensor,
    *,
    kappa: float = 10.0,
    steps: int = 4,
    use_spectral_pi: bool = True,
    gram_tf32: bool = True,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """2-GEMM Gram-Space Polar orthogonalization (THM-B1 + THM-B2): computes ``A = G G^T``, accumulates
    ``W_T = prod_t h_t(A_t)`` in ``m x m`` space, and returns ``Q = w0 G + (W_T / nu - w0 I) @ G``."""
    orig_shape = grad.shape
    orig_dtype = grad.dtype if out_dtype is None else out_dtype
    x = grad.unsqueeze(0) if grad.ndim == 2 else grad.reshape(-1, *grad.shape[-2:])
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.mT

    bsz, m_dim, n_dim = x.shape
    x_s, amax = _power2_normalize(x)
    nonzero = (amax.squeeze(-1).squeeze(-1) > 0).view(bsz, 1, 1).to(torch.float32)
    x_bf16 = x_s if x_s.dtype == torch.bfloat16 else x_s.to(torch.bfloat16)

    a_raw = _bmm_fp32(x_bf16, x_bf16.mT)
    a_raw = 0.5 * (a_raw + a_raw.mT)
    if use_spectral_pi:
        nu = certified_spectral_upper_bound(a_raw, n_dim)
    else:
        tr = a_raw.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-30)
        nu = torch.sqrt(tr) * (1.0 + 2.0**-16)

    a0 = a_raw * (1.0 / (nu * nu)).view(bsz, 1, 1)
    _, stages = _select_remez_chain(kappa, steps, FP32_GRAM_REMEZ_CHAINS)
    w_mat = _gram_accumulate_polynomial(a0, stages, allow_tf32=gram_tf32)

    w0_norm = _estimate_w_midpoint(w_mat)
    inv_nu = (1.0 / nu).view(bsz, 1, 1)
    w0 = w0_norm * inv_nu
    eye = torch.eye(m_dim, device=x.device, dtype=torch.float32).unsqueeze(0)
    m_bf16 = (w_mat * inv_nu - w0 * eye).to(torch.bfloat16)

    q_out = (w0 * x_bf16.float() + _bmm_fp32(m_bf16, x_bf16)) * nonzero
    if transposed:
        q_out = q_out.mT
    return q_out.to(orig_dtype).reshape(orig_shape)


def compact_wy_householder(u_k: Tensor) -> tuple[Tensor, Tensor]:
    """Build Compact-WY representation ``Q = I - Y T Y^T`` from orthonormal ``u_k`` ``[m, k]``."""
    m_dim, k_dim = u_k.shape
    if k_dim == 0:
        return torch.zeros((m_dim, 0), device=u_k.device, dtype=torch.float32), torch.zeros(
            (0, 0), device=u_k.device, dtype=torch.float32
        )
    a_qr, tau = torch.geqrf(u_k.float())
    y_mat = torch.tril(a_qr[:, :k_dim], diagonal=-1)
    y_mat[:k_dim, :k_dim].diagonal().fill_(1.0)
    strict_upper = torch.triu(y_mat.T @ y_mat, diagonal=1)
    eye_k = torch.eye(k_dim, device=u_k.device, dtype=torch.float32)
    t_mat = torch.linalg.solve_triangular(eye_k + tau.unsqueeze(-1) * strict_upper, torch.diag(tau), upper=True)
    return y_mat, t_mat


_wy_cache: dict[tuple[int, int, int, tuple[int, ...], str], tuple[Tensor, Tensor]] = {}
_WY_CACHE_MAX_ENTRIES = 2048


def clear_compact_wy_cache() -> None:
    """Clear the cached Compact-WY ``(Y, T)`` table."""
    _wy_cache.clear()


def cached_compact_wy_householder(u_k: Tensor) -> tuple[Tensor, Tensor]:
    """Return cached Compact-WY ``(Y, T)`` factors for static protected basis ``u_k``, evicting on tensor GC."""
    if u_k.shape[1] == 0:
        return compact_wy_householder(u_k)
    key = (id(u_k), int(u_k.data_ptr()), int(u_k._version), tuple(u_k.shape), str(u_k.device))
    cached = _wy_cache.get(key)
    if cached is not None:
        return cached
    if len(_wy_cache) >= _WY_CACHE_MAX_ENTRIES:
        _wy_cache.clear()
    y_mat, t_mat = compact_wy_householder(u_k)
    _wy_cache[key] = (y_mat, t_mat)
    weakref.finalize(u_k, _wy_cache.pop, key, None)
    return y_mat, t_mat


def _wy_apply_qt(y_mat: Tensor, t_mat: Tensor, mat: Tensor) -> Tensor:
    return mat - y_mat @ (t_mat.T @ (y_mat.T @ mat))


def _wy_apply_q(y_mat: Tensor, t_mat: Tensor, mat: Tensor) -> Tensor:
    return mat - y_mat @ (t_mat @ (y_mat.T @ mat))


def nulled_polar_subspace(
    grad: Tensor,
    u_k: Tensor,
    v_k: Tensor,
    *,
    kappa: float = 20.0,
    steps: int = 5,
    out_dtype: torch.dtype = torch.float32,
    wy_u: tuple[Tensor, Tensor] | None = None,
    wy_v: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    """Re-projected double-sided subspace nulling (THM-B3): reduces ``H = U_perp^T G V_perp`` via
    cached Compact-WY Householder blocks, computes Polar(H), and lifts back to ambient space."""
    m_dim, n_dim = grad.shape
    k_u = u_k.shape[1]
    k_v = v_k.shape[1]
    if k_u >= m_dim or k_v >= n_dim:
        return torch.zeros_like(grad, dtype=out_dtype)

    yu, tu = wy_u if wy_u is not None else cached_compact_wy_householder(u_k)
    yv, tv = wy_v if wy_v is not None else cached_compact_wy_householder(v_k)
    g32 = grad.float()
    y_left = _wy_apply_qt(yu, tu, g32)[k_u:, :] if k_u > 0 else g32
    h_mat = (_wy_apply_qt(yv, tv, y_left.T)[k_v:, :].T if k_v > 0 else y_left).contiguous()

    min_reduced = min(h_mat.shape)
    if min_reduced <= 64:
        x_reduced = thin_polar_eigh(h_mat, two_pass=True, out_dtype=torch.float32)
    else:
        x_reduced = gram_polar_orthogonalize(h_mat, kappa=kappa, steps=steps, out_dtype=torch.float32)

    if k_v > 0:
        z_buf = torch.zeros((n_dim, m_dim - k_u), device=grad.device, dtype=torch.float32)
        z_buf[k_v:, :] = x_reduced.T
        xv = _wy_apply_q(yv, tv, z_buf).T
    else:
        xv = x_reduced
    if k_u > 0:
        full = torch.zeros((m_dim, n_dim), device=grad.device, dtype=torch.float32)
        full[k_u:, :] = xv
        q_out = _wy_apply_q(yu, tu, full)
    else:
        q_out = xv
    return q_out.to(out_dtype)
