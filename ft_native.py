"""Numerical functions extracted from the historical HARD runs.
I/O and orchestration are in train.py. Training uses geometry and physical constraints.
"""
import os,copy,json,math,random,types,io,base64
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch import autograd as _h_autograd
import torch.optim as optim
from itertools import chain
from geometry import *
from neural import GAPinn
from tqdm import tqdm
_h_math=math
_s0_math=math
_s0_random=random
_h_types=types
_h_log=print


def target_mean_velocity(area):
    """Целевая средняя скорость по сечению area (Murray's law, если
    AREA_SCALED_V_MEAN, иначе фиксированная V_MEAN)."""
    if AREA_SCALED_V_MEAN:
        return V_MEAN * torch.sqrt(area / S_REF)
    return V_MEAN

class SOAP(optim.Optimizer):
    """
    Implements SOAP algorithm (https://arxiv.org/abs/2409.11321).

    Parameters:
        params (`Iterable[nn.parameter.Parameter]`):
            Iterable of parameters to optimize or dictionaries defining parameter groups.
        lr (`float`, *optional*, defaults to 0.003):
            The learning rate to use.
        betas (`Tuple[float,float]`, *optional*, defaults to `(0.95, 0.95)`):
            Adam's betas parameters (b1, b2).
        shampoo_beta (`float`, *optional*, defaults to -1):
            If >= 0, use this beta for the preconditioner (L and R in paper, state['GG'] below) moving average instead of betas[1].
        eps (`float`, *optional*, defaults to 1e-08):
            Adam's epsilon for numerical stability.
        weight_decay (`float`, *optional*, defaults to 0.01): weight decay coefficient.
        precondition_frequency (`int`, *optional*, defaults to 10):
            How often to update the preconditioner.
        max_precond_dim (`int`, *optional*, defaults to 10000):
            Maximum dimension of the preconditioner.
            Set to 10000, so that we exclude most common vocab sizes while including layers.
        merge_dims (`bool`, *optional*, defaults to `False`):
            Whether or not to merge dimensions of the preconditioner.
        precondition_1d (`bool`, *optional*, defaults to `False`):
            Whether or not to precondition 1D gradients.
        normalize_grads (`bool`, *optional*, defaults to `False`):
            Whether or not to normalize gradients per layer. 
            Helps at large precondition_frequency (~100 in our experiments), 
            but hurts performance at small precondition_frequency (~10 in our experiments).
        data_format (`str`, *optional*, defaults to `channels_first`):
            Data format of the input for convolutional layers.
            Should be "channels_last" for data_format of NHWC and "channels_first" for NCHW.
        correct_bias (`bool`, *optional*, defaults to `True`):
            Whether or not to use bias correction in Adam.
    """

    def __init__(
        self,
        params,
        lr: float = 3e-3,
        betas=(0.95, 0.95),
        shampoo_beta: float= -1,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        precondition_frequency: int=10,
        max_precond_dim: int=10000, # 
        merge_dims: bool = False, # Merge dimensions till the product of the dimensions is less than or equal to max_precond_dim.
        precondition_1d: bool = False,
        normalize_grads: bool = False,
        data_format: str = "channels_first",
        correct_bias: bool = True,
    ):
        defaults = {
            "lr": lr,
            "betas": betas,
            "shampoo_beta": shampoo_beta,
            "eps": eps,
            "weight_decay": weight_decay,
            "precondition_frequency": precondition_frequency,
            "max_precond_dim": max_precond_dim,
            "merge_dims": merge_dims,
            "precondition_1d": precondition_1d,
            "normalize_grads": normalize_grads,
            "correct_bias": correct_bias,
        }
        super().__init__(params, defaults)
        self._data_format = data_format
        
    def merge_dims(self, grad, max_precond_dim):
        """
        Merges dimensions of the gradient tensor till the product of the dimensions is less than or equal to max_precond_dim.
        """
        assert self._data_format in ["channels_first", "channels_last"]
        if self._data_format == "channels_last" and grad.dim() == 4:
            grad = grad.permute(0, 3, 1, 2)
        shape = grad.shape
        new_shape = []
        
        curr_shape = 1
        for sh in shape:
            temp_shape = curr_shape * sh
            if temp_shape > max_precond_dim:
                if curr_shape > 1:
                    new_shape.append(curr_shape)
                    curr_shape = sh
                else:
                    new_shape.append(sh)
                    curr_shape = 1
            else:
                curr_shape = temp_shape
        
        if curr_shape > 1 or len(new_shape)==0:
            new_shape.append(curr_shape)
        
        new_grad = grad.reshape(new_shape)
        return new_grad               

    @torch.no_grad()
    def step(self, closure = None):
        """
        Performs a single optimization step.

        Arguments:
            closure (`Callable`, *optional*): A closure that reevaluates the model and returns the loss.
        """
        if closure is None:
            loss = None
        else:
            loss = closure()
        
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad

                state = self.state[p]
                
                if "step" not in state:
                    state["step"] = 0 
                    
                # State initialization
                if "exp_avg" not in state:
                    # Exponential moving average of gradient values
                    state["exp_avg"] = torch.zeros_like(grad)
                    # Exponential moving average of squared gradient values
                    state["exp_avg_sq"] = torch.zeros_like(grad)
                
                if 'Q' not in state:
                    self.init_preconditioner(
                        grad,
                        state,
                        precondition_frequency=group['precondition_frequency'],
                        precondition_1d=group['precondition_1d'],
                        shampoo_beta=(group['shampoo_beta'] if group['shampoo_beta'] >= 0 else group["betas"][1]),
                        max_precond_dim=group['max_precond_dim'],
                        merge_dims=group["merge_dims"],
                    )
                    self.update_preconditioner(grad, state,
                                               max_precond_dim=group['max_precond_dim'],
                                               merge_dims=group["merge_dims"],
                                               precondition_1d=group["precondition_1d"])
                    continue # first step is skipped so that we never use the current gradients in the projection.
                
                # Projecting gradients to the eigenbases of Shampoo's preconditioner 
                # i.e. projecting to the eigenbases of matrices in state['GG']
                grad_projected = self.project(grad, state, merge_dims=group["merge_dims"], 
                                              max_precond_dim=group['max_precond_dim'])

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                beta1, beta2 = group["betas"]

                state["step"] += 1

                # Decay the first and second moment running average coefficient
                # In-place operations to update the averages at the same time
                exp_avg.mul_(beta1).add_(grad_projected, alpha=(1.0 - beta1))
                exp_avg_sq.mul_(beta2).add_(grad_projected.square(), alpha=(1.0 - beta2))

                denom = exp_avg_sq.sqrt().add_(group["eps"])
                
                # Projecting the exponential moving average of gradients to the eigenbases of Shampoo's preconditioner 
                # i.e. projecting to the eigenbases of matrices in state['GG']
                # exp_avg_projected = self.project(exp_avg, state, merge_dims=group["merge_dims"],
                #                                  max_precond_dim=group['max_precond_dim'])
                exp_avg_projected = exp_avg
                
                step_size = group["lr"]
                if group["correct_bias"]:
                    bias_correction1 = 1.0 - beta1 ** (state["step"])
                    bias_correction2 = 1.0 - beta2 ** (state["step"])
                    step_size = step_size * (bias_correction2 ** .5) / bias_correction1

                # Projecting back the preconditioned (by Adam) exponential moving average of gradients
                # to the original space
                norm_grad = self.project_back(exp_avg_projected / denom, state, merge_dims=group["merge_dims"],
                                                 max_precond_dim=group['max_precond_dim'])

                if group["normalize_grads"]:
                    norm_grad = norm_grad / (1e-30+torch.mean(norm_grad**2)**0.5)
                
                p.add_(norm_grad, alpha=-step_size)
                

                # From AdamW code: Just adding the square of the weights to the loss function is *not*
                # the correct way of using L2 regularization/weight decay with Adam,
                # since that will interact with the m and v parameters in strange ways.
                #
                # Instead we want to decay the weights in a manner that doesn't interact
                # with the m/v parameters. This is equivalent to adding the square
                # of the weights to the loss with plain (non-momentum) SGD.
                # Add weight decay at the end (fixed version)
                if group["weight_decay"] > 0.0:
                    p.add_(p, alpha=(-group["lr"] * group["weight_decay"]))
                    
                # Update is done after the gradient step to avoid using current gradients in the projection.
                self.update_preconditioner(grad, state, 
                                               max_precond_dim=group['max_precond_dim'],
                                               merge_dims=group["merge_dims"],
                                               precondition_1d=group["precondition_1d"])
        
        return loss
    
    def init_preconditioner(self, grad, state, precondition_frequency=10, 
                            shampoo_beta=0.95, max_precond_dim=10000, precondition_1d=False,
                            merge_dims=False):
        """
        Initializes the preconditioner matrices (L and R in the paper).
        """
        state['GG'] = [] # Will hold all the preconditioner matrices (L and R in the paper).
        if grad.dim() == 1:
            if not precondition_1d or grad.shape[0] > max_precond_dim:
                state['GG'].append([])
            else:
                state['GG'].append(torch.zeros(grad.shape[0], grad.shape[0], device=grad.device))
        else:
            if merge_dims:
                grad = self.merge_dims(grad, max_precond_dim)

            for sh in grad.shape:
                if sh > max_precond_dim:
                    state['GG'].append([])
                else:
                    state['GG'].append(torch.zeros(sh, sh, device=grad.device))
                    
        state['Q'] = None # Will hold all the eigenbases of the preconditioner.
        state['precondition_frequency'] = precondition_frequency
        state['shampoo_beta'] = shampoo_beta          
        
    def project(self, grad, state, merge_dims=False, max_precond_dim=10000):
        """
        Projects the gradient to the eigenbases of the preconditioner.
        """
        original_shape = grad.shape
        if merge_dims:
            if grad.dim() == 4 and self._data_format == 'channels_last':
                permuted_shape = grad.permute(0, 3, 1, 2).shape
            grad = self.merge_dims(grad, max_precond_dim)

        for mat in state['Q']:
            if len(mat) > 0:
                grad = torch.tensordot(
                        grad,
                        mat,
                        dims=[[0], [0]],
                    )
            else:
                permute_order = list(range(1, len(grad.shape))) + [0]
                grad = grad.permute(permute_order)
        
        if merge_dims:
            if self._data_format == 'channels_last' and len(original_shape) == 4:
                grad = grad.reshape(permuted_shape).permute(0, 2, 3, 1)
            else:
                grad = grad.reshape(original_shape)
        return grad
        
    def update_preconditioner(self, grad, state, 
                              max_precond_dim=10000, merge_dims=False, precondition_1d=False):
        """
        Updates the preconditioner matrices and the eigenbases (L, R, Q_L, Q_R in the paper).
        """
        if state["Q"] is not None:
            state["exp_avg"] = self.project_back(state["exp_avg"], state, merge_dims=merge_dims, max_precond_dim=max_precond_dim)
        if grad.dim() == 1:
            if precondition_1d and grad.shape[0] <= max_precond_dim:
                state['GG'][0].lerp_(grad.unsqueeze(1) @ grad.unsqueeze(0), 1-state['shampoo_beta'])
        else:
            if merge_dims:
                new_grad = self.merge_dims(grad, max_precond_dim)
                for idx, sh in enumerate(new_grad.shape):
                    if sh <= max_precond_dim:
                        outer_product = torch.tensordot(
                                new_grad,
                                new_grad,
                                dims=[[*chain(range(idx), range(idx + 1, len(new_grad.shape)))]] * 2,
                            )
                        state['GG'][idx].lerp_(outer_product, 1-state['shampoo_beta'])
            else:
                for idx, sh in enumerate(grad.shape):
                    if sh <= max_precond_dim:
                        outer_product = torch.tensordot(
                                grad,
                                grad,
                                # Contracts across all dimensions except for k.
                                dims=[[*chain(range(idx), range(idx + 1, len(grad.shape)))]] * 2,
                            )
                        state['GG'][idx].lerp_(outer_product, 1-state['shampoo_beta'])
                     
        if state['Q'] is None:
            state['Q'] = self.get_orthogonal_matrix(state['GG'])
        if state['step'] > 0 and state['step'] % state['precondition_frequency'] == 0:
            state['Q'] = self.get_orthogonal_matrix_QR(state, max_precond_dim, merge_dims)
            # state['Q'] = self.get_fast_QR(state, max_precond_dim, merge_dims)             

        if state["step"] > 0:
            state["exp_avg"] = self.project(state["exp_avg"], state, merge_dims=merge_dims, max_precond_dim=max_precond_dim) 

    def project_back(self, grad, state, merge_dims=False, max_precond_dim=10000):
        """
        Projects the gradient back to the original space.
        """
        original_shape = grad.shape
        if merge_dims:
            if self._data_format == 'channels_last' and grad.dim() == 4:
                permuted_shape = grad.permute(0, 3, 1, 2).shape
            grad = self.merge_dims(grad, max_precond_dim)
        for mat in state['Q']:
            if len(mat) > 0:
                grad = torch.tensordot(
                        grad,
                        mat,
                        dims=[[0], [1]],
                    )
            else:
                permute_order = list(range(1, len(grad.shape))) + [0]
                grad = grad.permute(permute_order)
                
        if merge_dims:
            if self._data_format == 'channels_last' and len(original_shape) == 4:
                grad = grad.reshape(permuted_shape).permute(0, 2, 3, 1)
            else:
                grad = grad.reshape(original_shape)
        return grad
        

    def get_orthogonal_matrix(self, mat):
        """
        Computes the eigenbases of the preconditioner using torch.linalg.eigh decomposition.
        """
        matrix = []
        for m in mat:
            if len(m) == 0:
                matrix.append([])
                continue
            if m.data.dtype != torch.float:
                float_data = False
                original_type = m.data.dtype
                original_device = m.data.device
                matrix.append(m.data.float())
            else:
                float_data = True
                matrix.append(m.data)
        
        final = []
        for m in matrix:
            if len(m) == 0:
                final.append([])
                continue
            try:
                _, Q = torch.linalg.eigh(m+1e-30*torch.eye(m.shape[0], device=m.device))
            except:
                _, Q = torch.linalg.eigh(m.to(torch.float64)+1e-30*torch.eye(m.shape[0], device=m.device))
                Q = Q.to(m.dtype)
            Q = torch.flip(Q, [1])

            if not float_data:
                Q = Q.to(original_device).type(original_type)
            final.append(Q)
        return final
        

    def get_orthogonal_matrix_QR(self, state, max_precond_dim=10000, merge_dims=False):
        """
        Computes the eigenbases of the preconditioner using one round of power iteration 
        followed by torch.linalg.qr decomposition.
        """
        precond_list = state['GG']
        orth_list = state['Q']

        matrix = []
        orth_matrix = []
        for m,o in zip(precond_list, orth_list):
            if len(m) == 0:
                matrix.append([])
                orth_matrix.append([])
                continue
            if m.data.dtype != torch.float:
                float_data = False
                original_type = m.data.dtype
                original_device = m.data.device
                matrix.append(m.data.float())
                orth_matrix.append(o.data.float())
            else:
                float_data = True
                matrix.append(m.data.float())
                orth_matrix.append(o.data.float())
        
        orig_shape = state['exp_avg_sq'].shape
        if self._data_format == 'channels_last' and len(orig_shape) == 4:
            permuted_shape = state['exp_avg_sq'].permute(0, 3, 1, 2).shape
        if merge_dims:
            exp_avg_sq = self.merge_dims(state['exp_avg_sq'], max_precond_dim)
        else:
            exp_avg_sq = state['exp_avg_sq']
            
        final = []
        for ind, (m,o) in enumerate(zip(matrix, orth_matrix)):
            if len(m)==0:
                final.append([])
                continue
            est_eig = torch.diag(o.T @ m @ o)
            sort_idx = torch.argsort(est_eig, descending=True)
            exp_avg_sq = exp_avg_sq.index_select(ind, sort_idx)
            o = o[:,sort_idx]
            power_iter = m @ o
            Q, _ = torch.linalg.qr(power_iter)

            if not float_data:
                Q = Q.to(original_device).type(original_type)
            final.append(Q)
        
        if merge_dims:
            if self._data_format == 'channels_last' and len(orig_shape) == 4:
                exp_avg_sq = exp_avg_sq.reshape(permuted_shape).permute(0, 2, 3, 1)
            else:
                exp_avg_sq = exp_avg_sq.reshape(orig_shape)
                
        state['exp_avg_sq'] = exp_avg_sq
        return final

def _s0_flip_caps(ds, name):
    n_fl, n_tot, fr = 0, 0, []
    for k_g, agg in zip(ds.keys, ds.data):
        intr = agg['x_dict']['interior'][:100000].float().cpu()
        for cap in ('inlet', 'outlet'):
            c = agg['n_dict'][f'{cap}_center'].float().cpu()
            nv = agg['n_dict'][cap]
            nf = nv.float().cpu()
            if len(intr) < 2000 or not bool(torch.isfinite(nf).all()) or abs(float(nf.norm()) - 1) > 1e-3:
                raise RuntimeError(f'S0: нормаль/точки крышки {k_g}/{cap}: точек {len(intr)}, |n|={float(nf.norm()):.4f}')
            near = intr[torch.topk(((intr - c) ** 2).sum(-1), 2000, largest=False).indices]
            proj = ((near - c) * nf).sum(-1)
            if float((proj.abs() < 1e-4).float().mean()) > 0.5:
                raise RuntimeError(f'S0: крышка {k_g}/{cap}: проекции ближних точек почти нулевые')
            frac = float((proj > 0).float().mean())
            fr.append(round(frac, 3))
            if 0.1 < frac < 0.9:
                raise RuntimeError(f'S0: направление нормали крышки {k_g}/{cap} неоднозначно (доля {frac:.2f})')
            n_tot += 1
            if frac < 0.5:
                agg['n_dict'][cap] = -nv
                n_fl += 1
    _h_log(f'S0 цикл 5: {name}: нормали крышек развёрнуты внутрь у {n_fl} из {n_tot} (доли внутренних точек по '
           f'исходной нормали: {fr})')

def _h_xp_g(dev):
    if str(dev) not in _h_xp_gen:
        _h_xp_gen[str(dev)] = torch.Generator(device=dev).manual_seed(20261013)
    return _h_xp_gen[str(dev)]

def _h_heads_at(xe, out, norm_in, norm_out, center_out, l, s, v_mean):
    """v, p в доп. внутренних точках xe (B, K, 3; нормированные координаты, после аугментации) — та же формула,
    что _h_forward_wnet, CLS — от последнего forward батча (trunk заморожен; сами точки в энкодер не идут).
    norm_in, ... — (B, 1, ·) от батча."""
    m = ga_pinn
    K = xe.shape[1]
    xg = xe * 2 * l
    xg.requires_grad_(True)
    cn = xg / (l * 2)
    o = out.unsqueeze(1).expand(-1, K, -1)
    cls = m._h_cls.expand(-1, K, -1)
    phi1 = m.linear_out_phi(torch.cat((cls, cn, o), -1))[..., 0:1]
    h = m.linear_out_flow[:-1](torch.cat((cls, cn, o, _s0_geo(s.expand(-1, K, -1), l.expand(-1, K, -1))), -1))  # S0 geo_in
    pred = m.linear_out_flow[-1](h)
    w = m.f_wnet(h)
    d_plane = -(((xg / l / 2) - out[:, None, :3]) * norm_in).sum(-1, keepdim=True) * 2
    phi2 = phi1 * d_plane
    c = target_mean_velocity(s) / v_mean
    v = ((pred[..., :3] * phi2 + phi1) * norm_in + phi2 * w) * c
    sd = (((xg / l / 2 if FIX_P_DIST else xe) - center_out) * norm_out).sum(-1, keepdim=True)
    p = pred[..., 3:] * sd * (140.0 * target_mean_velocity(s))  # S0 p_scale_v
    return v[..., 0:1], v[..., 1:2], v[..., 2:3], p, xg

def _h_xpts_term(res, x, out, norm_in, norm_out, center_out, l, s, v_mean, T, train, v1b=None, v2b=None, v3b=None, pb=None):
    """Доп. точки невязки (цикл 4, литература H2/H5а): только при обучении. Лосс невязок = среднее по 500 + K
    точкам: + K/(500+K)·(L_доп − L_станд) (баланс с привязкой phi прежний). rad — только неразрывность, точки по
    RAD (p ∝ |div v|/E|div v| + 1 из 4K равномерных кандидатов пула interior); uni — все невязки, равномерно."""
    if not train:
        return 0.
    B = x.shape[0]
    seen = [ix for (oid, ix) in _h_seen if oid == id(dataset_train)][-B:]
    if len(seen) != B:
        raise RuntimeError(f'xpts: индексы батча не восстановлены ({len(seen)} из {B})')
    nd = len(dataset_train.data)
    K = H_XPTS_K
    rad = H_XPTS_MODE == 'rad'
    cont_only = H_XPTS_MODE in ('rad', 'unic')
    C = 4 * K if rad else K
    cand = []
    for ix in seen:
        pool = dataset_train.data[ix % nd]['x_dict']['interior'][:100000]
        cand.append(pool[torch.randint(len(pool), (C,), device=pool.device, generator=_h_xp_g(pool.device))])
    xe = torch.stack(cand).to(x.device, x.dtype)
    if T is not None:
        xe, = apply_orthogonal_transform(T, xe)
    sl = (lambda t: t[:, :1])
    a = (out, sl(norm_in), sl(norm_out), sl(center_out), sl(l), sl(s), sl(v_mean))
    if _h_xp_stats['n'] == 0:   # паритет с forward батча: те же 16 внутренних точек батча
        xq = x[:, :16]
        q1, q2, q3, qp, qg = _h_heads_at(xq, *a)
        qr = calc_res(q1, q2, q3, qp, *calc_grad(q1, q2, q3, qp, qg, div_v_only=False), div_v_only=False)
        ref = torch.cat((v1b[:, :16], v2b[:, :16], v3b[:, :16], pb[:, :16]), -1)
        got = torch.cat((q1, q2, q3, qp), -1)
        dv = float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30))
        dr = max(float((qr[k] - res[k][:, :16]).abs().max() / res[k][:, :16].abs().max().clamp_min(1e-30)) for k in (3,))  # S0: паритет по неразрывности
        _h_log(f'xpts: паритет с forward (16 точек батча): отн. откл. v,p {dv:.2e}; невязки {dr:.2e}')
        if dv > 1e-4 or dr > 1e-3:
            raise RuntimeError(f'xpts: нет паритета с forward ({dv:.2e}, {dr:.2e})')
        del q1, q2, q3, qp, qg, qr
    if rad:
        v1, v2, v3, p, xg = _h_heads_at(xe, *a)
        dv1 = _h_autograd.grad(v1.sum(), xg, retain_graph=True)[0]
        dv2 = _h_autograd.grad(v2.sum(), xg, retain_graph=True)[0]
        dv3 = _h_autograd.grad(v3.sum(), xg)[0]
        div = (dv1[..., 0] + dv2[..., 1] + dv3[..., 2]).detach().abs()
        if not bool(torch.isfinite(div).all()):
            raise RuntimeError('xpts: нечисловая |div v| кандидатов')
        prob = div / div.mean(1, keepdim=True).clamp_min(1e-30) + 1
        idx = torch.multinomial(prob, K, replacement=False, generator=_h_xp_g(prob.device))
        xe = torch.gather(xe, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
        del v1, v2, v3, p, xg, dv1, dv2, dv3
    v1, v2, v3, p, xg = _h_heads_at(xe, *a)
    g = calc_grad(v1, v2, v3, p, xg, div_v_only=cont_only)
    r = calc_res(v1, v2, v3, p, *g, div_v_only=cont_only)
    n = len(res)
    ri = [t[:, :INTERIOR_SIZE] for t in res]        # внутренние точки стандартной выборки
    if cont_only:
        l_ext = H_W_CONT * mse_zero_loss(r[-1]) / n
        l_std = H_W_CONT * mse_zero_loss(ri[3]) / n
    else:
        l_ext = (H_W_MOM * (mse_zero_loss(r[0]) + mse_zero_loss(r[1]) + mse_zero_loss(r[2])) + H_W_CONT * mse_zero_loss(r[3])) / n
        l_std = (H_W_MOM * (mse_zero_loss(ri[0]) + mse_zero_loss(ri[1]) + mse_zero_loss(ri[2])) + H_W_CONT * mse_zero_loss(ri[3])) / n
    # вклад граничных точек — прежний; внутренняя оценка = среднее по 500 + K точкам
    f = INTERIOR_SIZE / res[0].shape[1] * K / (INTERIOR_SIZE + K)
    st = _h_xp_stats
    st['n'] += 1
    if st['n'] in (1, 10) or st['n'] % 6000 == 0:
        _h_log(f"xpts ({H_XPTS_MODE}, K={K}), шаг {st['n']}: L_доп={float(l_ext):.4g} L_станд={float(l_std):.4g} "
               f"div² доп={float(mse_zero_loss(r[-1])):.4g} станд(внутр.)={float(mse_zero_loss(ri[3])):.4g}")
    return f * (l_ext - l_std)

def _h_loss_res(res):
    # = zero_loss(res) при H_W_MOM = 1e-7, H_W_CONT = 2 (modules.py: mse_zero_loss * вес, / len)
    return (H_W_MOM * (mse_zero_loss(res[0]) + mse_zero_loss(res[1]) + mse_zero_loss(res[2]))
            + H_W_CONT * mse_zero_loss(res[3])) / len(res)

def _h_cls(x0, out0, x_label):
    # CLS-токен на новой случайной аугментации тех же точек (та же логика, что в run_batches и forward(pinn=True):
    # вход linear_emb = [x, out], x_grad / l / 2 == x)
    T = torch.eye(3, device=x0.device, dtype=x0.dtype).unsqueeze(0).repeat(x0.shape[0], 1, 1)
    if AUGMENT_ROTATION:
        T = random_rotation_matrices(x0.shape[0], x0.device, x0.dtype) @ T
    if AUGMENT_REFLECT:
        T = random_reflection_matrices(x0.shape[0], x0.device, x0.dtype) @ T
    if AUGMENT_PERMUTE:
        T = random_axis_permutation_matrices(x0.shape[0], x0.device, x0.dtype) @ T
    xa, = apply_orthogonal_transform(T, x0)
    ci, co = apply_orthogonal_transform(T, out0[:, :3], out0[:, 3:])
    outa = torch.cat((ci, co), dim=-1)
    emb = ga_pinn.linear_emb(torch.cat((xa, outa.unsqueeze(1).repeat(1, xa.shape[1], 1)), -1))
    if USE_EMB:
        emb = emb + ga_pinn.embedding(x_label)
    enc = ga_pinn.encoder(torch.cat((ga_pinn.cls_token.expand(xa.shape[0], -1, -1), emb), dim=1))
    return enc[:, 0]

def _h_calibrate(n_batches=10):
    """Нормировки доп. лоссов до первого обновления весов: средние по n_batches аугментированным
    батчам замороженного стартового состояния; нижние пороги — 1% RMS опорного сигнала. ГСЧ обучения сохраняется
    и восстанавливается (как в оценке). Константы фиксируются на весь прогон и пишутся в лог."""
    cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    acc = {'R': [], 'lp': [], 'lw': [], 'li': [], 'gt': [], 'lc': [], 'cs': [], 'bw': [], 'bi': []}
    try:
        torch.manual_seed(H_EVAL_SEED - 1)
        k = 0
        while k < n_batches:
            for batch in loader_train:
                x, phi, out, norm_in, norm_out, center_out, l, s, v_mean, x_label = [t.cuda() for t in batch]
                x0, out0 = x, out
                x, out, norm_in, norm_out, center_out = _h_augment(x, out, norm_in, norm_out, center_out)
                _, phi_pred, v1, v2, v3, p, x_grad = ga_pinn(x, out, norm_in, norm_out, center_out, l, s, v_mean,
                                                             x_label, pinn=True)
                dv1, dv2, dv3, d2v1, d2v2, d2v3, dp = calc_grad(v1, v2, v3, p, x_grad, div_v_only=True)  # S0
                d2v1, d2v2, d2v3 = (_s0_hess_diag(dv1, x_grad), _s0_hess_diag(dv2, x_grad),
                                    _s0_hess_diag(dv3, x_grad))  # S0: калибровка R0 тем же оператором
                res = calc_res(v1, v2, v3, p, dv1[:, :_BND_END], dv2[:, :_BND_END], dv3[:, :_BND_END],
                               d2v1[:, :_BND_END], d2v2[:, :_BND_END], d2v3[:, :_BND_END], dp[:, :_BND_END],
                               div_v_only=False)
                acc['R'].append(_h_loss_res(res).item())
                if H_BC_HINGE > 0 or H_BC_HINGE2 > 0:
                    _bw, _bi = _h_bc_batch(v1, v2, v3, phi, s, v_mean, norm_in)
                    acc['bw'].append(_bw.item())
                    acc['bi'].append(_bi.item())
                if H_PHI_BND > 0 or H_PHI_WALL > 0 or H_PHI_IN > 0:
                    acc['lp'].append(loss_fcn(phi_pred[:, _H_SL_BND, 0:1], phi[:, _H_SL_BND, 0:1]).item())
                    acc['lw'].append(loss_fcn(phi_pred[:, _H_SL_WALL, 0:1], phi[:, _H_SL_WALL, 0:1]).item())
                    acc['li'].append(loss_fcn(phi_pred[:, _H_SL_IN, 0:1], phi[:, _H_SL_IN, 0:1]).item())
                    acc['gt'].append((phi[:, _H_SL_IN, 0:1] ** 2).mean().item())
                if H_CLS_CONS > 0:
                    with torch.no_grad():
                        c1, c2 = _h_cls(x0, out0, x_label), _h_cls(x0, out0, x_label)
                    acc['lc'].append(((c1 - c2) ** 2).mean().item())
                    acc['cs'].append((c1 ** 2).mean().item())
                del res, dv1, dv2, dv3, d2v1, d2v2, d2v3, dp, v1, v2, v3, p, phi_pred, x_grad
                k += 1
                if k >= n_batches:
                    break
    finally:
        torch.set_rng_state(cpu_state)
        torch.cuda.set_rng_state_all(cuda_state)
    mean = lambda a: sum(a) / len(a)  # noqa: E731
    _h_norm['_res0'] = mean(acc['R'])
    if H_PHI_BND > 0:
        _h_norm['phi_bnd'] = max(mean(acc['lp']), 1e-4 * mean(acc['gt']), 1e-12)
    if H_PHI_WALL > 0:
        _h_norm['phi_wall'] = max(mean(acc['lw']), 1e-4 * mean(acc['gt']), 1e-12)
    if H_PHI_IN > 0:
        _h_norm['phi_in'] = max(mean(acc['li']), 1e-4 * mean(acc['gt']), 1e-12)
    if H_CLS_CONS > 0:
        _h_norm['cls'] = max(mean(acc['lc']), 1e-4 * mean(acc['cs']), 1e-12)
    if H_BC_HINGE > 0 or H_BC_HINGE2 > 0:   # шум батча: как часто штраф срабатывает уже на чекпоинте и с каким избытком
        for key, t in (('bw', _H_BC_T['wall']), ('bi', _H_BC_T['inlet'])):
            ex = [max(0.0, b / t - 1) for b in acc[key]]
            _h_log(f'hinge {key}: активен на {sum(e > 0 for e in ex)}/{len(ex)} батчах чекпоинта, '
                   f'средний избыток {mean(ex):.3g}, max {max(ex):.3g}')
    _h_log('калибровка доп. лоссов (10 батчей, старт): ' + ' '.join(f'{k}={mean(v):.4g}' for k, v in acc.items() if v)
           + ' -> нормировки ' + ' '.join(f'{k}={v:.4g}' for k, v in _h_norm.items()))
    if _H_CALIB_FIXED is not None:
        if set(_H_CALIB_FIXED) != set(_h_norm):
            raise RuntimeError(f'нормировки цепочки {sorted(_H_CALIB_FIXED)} != нужных {sorted(_h_norm)}')
        _h_norm.update(_H_CALIB_FIXED)
        _h_log('нормировки заменены на 1-ю итерацию цепочки: ' + ' '.join(f'{k}={v:.6g}' for k, v in _h_norm.items()))
    with open(os.path.join(H_OUT, 'calib.json'), 'w', encoding='utf-8') as _f:   # для следующей итерации цепочки
        json.dump(_h_norm, _f, indent=1)

def _h_bc_batch(v1, v2, v3, phi, s, v_mean, norm_in):
    # BC на батче — как в оценке (eval_block): MSE(v) на стенке; MSE(v - c·phi_w_GT·n_in) на входе
    v = torch.cat((v1, v2, v3), -1)
    bw = (v[:, _H_SL_WALL] ** 2).mean()
    c_in = target_mean_velocity(s[:, _H_SL_IN]) / v_mean[:, _H_SL_IN]
    v_tgt = c_in * phi[:, _H_SL_IN, 0:1] * norm_in[:, _H_SL_IN]
    bi = ((v[:, _H_SL_IN] - v_tgt) ** 2).mean()
    return bw, bi

def _h_extra_loss(loss_res, phi_pred, phi, x0, out0, x_label, train, i, v1=None, v2=None, v3=None, s=None,
                  v_mean=None, norm_in=None):
    """Доп. лоссы гипотез: λ · R · L / D, где R, D — константы калибровки (_h_calibrate): λ — относительный вес к
    невязкам на старте. Только при обучении."""
    if not train:
        return 0.
    extra = 0.
    parts = {'loss_res': loss_res.detach()}
    if H_PHI_BND > 0 or H_PHI_WALL > 0 or H_PHI_IN > 0:
        lp = loss_fcn(phi_pred[:, _H_SL_BND, 0:1], phi[:, _H_SL_BND, 0:1])
        lw = loss_fcn(phi_pred[:, _H_SL_WALL, 0:1], phi[:, _H_SL_WALL, 0:1])
        li = loss_fcn(phi_pred[:, _H_SL_IN, 0:1], phi[:, _H_SL_IN, 0:1])
        if H_PHI_BND > 0:
            if S0_LAM_B_WALL is None:
                extra = extra + H_PHI_BND * _h_norm['_res0'] * lp / _h_norm['phi_bnd']
            else:   # цикл 9: (λ_w·Σ_стенка + λ·Σ_вход)/N_bnd · R0/D (при λ_w = λ — та же MSE)
                _nw, _ni = phi_pred[:, _H_SL_WALL, 0:1].numel(), phi_pred[:, _H_SL_IN, 0:1].numel()
                extra = extra + _h_norm['_res0'] * (S0_LAM_B_WALL * lw * _nw + H_PHI_BND * li * _ni) / (_nw + _ni) / _h_norm['phi_bnd']
        if H_PHI_WALL > 0:
            extra = extra + H_PHI_WALL * _h_norm['_res0'] * lw / _h_norm['phi_wall']
        if H_PHI_IN > 0:
            extra = extra + H_PHI_IN * _h_norm['_res0'] * li / _h_norm['phi_in']
        parts['phi_bnd'] = lp.detach()
        parts['phi_wall'] = lw.detach()
        parts['phi_inlet'] = li.detach()
    if H_BC_HINGE > 0 or H_BC_HINGE2 > 0:
        bw, bi = _h_bc_batch(v1, v2, v3, phi, s, v_mean, norm_in)
        ew, ei = torch.relu(bw / _H_BC_T['wall'] - 1), torch.relu(bi / _H_BC_T['inlet'] - 1)
        hinge = ew + ei
        hinge2 = ew ** 2 + ei ** 2
        if H_BC_HINGE > 0:
            extra = extra + H_BC_HINGE * _h_norm['_res0'] * hinge
        if H_BC_HINGE2 > 0:
            extra = extra + H_BC_HINGE2 * _h_norm['_res0'] * hinge2
        parts['bc_wall'] = bw.detach()
        parts['bc_inlet'] = bi.detach()
        parts['bc_hinge'] = hinge.detach()
        parts['bc_hinge2'] = hinge2.detach()
    if H_CLS_CONS > 0:
        lc = ((_h_cls(x0, out0, x_label) - _h_cls(x0, out0, x_label)) ** 2).mean()
        extra = extra + H_CLS_CONS * _h_norm['_res0'] * lc / _h_norm['cls']
        parts['cls'] = lc.detach()
    if _h_parts['epoch'] != i:                     # средние за прошлую эпоху -> метрики
        if _h_parts['n']:
            for k, v in _h_parts['sums'].items():
                logger.report_scalar(title='Loss components', series=k, value=v / _h_parts['n'],
                                     iteration=_h_parts['epoch'])
        if _h_parts['epoch'] is None:
            _h_log('loss parts (1-й батч): ' + ' '.join(f'{k}={v.item():.4g}' for k, v in parts.items()))
        _h_parts.update(epoch=i, sums={}, n=0)
    for k, v in parts.items():
        _h_parts['sums'][k] = _h_parts['sums'].get(k, 0.) + v.item()
    _h_parts['n'] += 1
    return extra

def _s0_geo(s, l):
    # S0 geo_in: признаки реального размера для flow-головы (общие константы нормировки для всех геометрий)
    return torch.cat((torch.log10(s / S_REF), torch.log10(target_mean_velocity(s) / V_MEAN),
                      torch.log10(2 * l / _S0_L_REF)), -1)

def _h_forward_wnet(self, x, out, norm_in, norm_out, center_out, l, s, v_mean, x_label, pinn=False):
    """= GAPinn.forward репо (ветка USE_CLS_TOKEN, not SOFT_BC, ANALYTIC_PHI2) с одним отличием (патч wnet, цикл 2,
    физическая параметризация): v = c·(phi1·n_in + phi2·(v_net ⊙ n_in + w_net)), w_net = f_wnet(признаки
    последнего скрытого слоя flow-головы), f_wnet — Linear(256, 3) с нулевой инициализацией (старт = чекпоинт).
    На плоскости входа phi2 = phi1·d_plane_in = 0 -> v_k = c·phi1·n_in,k по компонентам (как в репо)."""
    if pinn:
        x_grad = x * 2 * l
        x_grad.requires_grad_(True)
        x_proj_enc = self.linear_emb(torch.cat((x_grad.clone().detach() / l / 2, out.unsqueeze(1).repeat(1, x.shape[1], 1)), -1))
        coord = x_grad
    else:
        x_grad = None
        x_proj_enc = self.linear_emb(torch.cat((x, out.unsqueeze(1).repeat(1, x.shape[1], 1)), -1))
        coord = x
    if USE_EMB:
        x_proj_enc = x_proj_enc + self.embedding(x_label)
    cls_tok = self.cls_token.expand(x_proj_enc.shape[0], -1, -1)
    enc_output = self.encoder(torch.cat((cls_tok, x_proj_enc), dim=1))
    cls_out = enc_output[:, 0:1]
    self._h_cls = cls_out   # CLS для доп. точек
    coord_norm = coord / ((l * 2) if pinn else 1)
    phi_pred = self.linear_out_phi(torch.cat((
        cls_out.expand(-1, coord.shape[1], -1), coord_norm,
        out.unsqueeze(1).repeat(1, coord.shape[1], 1)), -1))
    h_flow = self.linear_out_flow[:-1](torch.cat((
        cls_out.expand(-1, _BND_END, -1), coord_norm[:, :_BND_END],
        out.unsqueeze(1).repeat(1, _BND_END, 1), _s0_geo(s[:, :_BND_END], l[:, :_BND_END])), -1))  # S0 geo_in
    pred = self.linear_out_flow[-1](h_flow)
    w_net = self.f_wnet(h_flow)
    center_in = out[:, :3]
    d_plane_in = -(((x_grad / l / 2) - center_in.unsqueeze(1)) * norm_in).sum(-1, keepdim=True) * 2
    phi_pred = torch.cat((phi_pred, phi_pred[..., 0:1] * d_plane_in), dim=-1)
    v = pred[..., :3]
    p = pred[..., 3:]
    c = target_mean_velocity(s[:, :_BND_END]) / v_mean[:, :_BND_END]
    v = ((v * phi_pred[:, :_BND_END, 1:2] + phi_pred[:, :_BND_END, 0:1]) * norm_in[:, :_BND_END]
         + phi_pred[:, :_BND_END, 1:2] * w_net) * c
    self._h_wnet_calls = getattr(self, '_h_wnet_calls', 0) + 1
    if pinn and self._h_wnet_calls % 2000 == 1:   # контроль профиля входа: утечка c·phi2·w_net и отклонение от c·phi1·n_in
        with torch.no_grad():
            _sl = slice(_H_SL_IN.start, min(_H_SL_IN.stop, _BND_END))
            _leak = (phi_pred[:, _sl, 1:2] * w_net[:, _sl] * c[:, _sl]).abs().amax(dim=(0, 1))
            _dev = (v[:, _sl] - phi_pred[:, _sl, 0:1] * norm_in[:, _sl] * c[:, _sl]).abs().amax(dim=(0, 1))
            _ref = (phi_pred[:, _sl, 0:1] * norm_in[:, _sl] * c[:, _sl]).abs().amax(dim=(0, 1))
            _h_log(f'wnet (вызов {self._h_wnet_calls}): вход max|phi2| = {phi_pred[:, _sl, 1].abs().max().item():.3g}; '
                   f'по компонентам max|c·phi2·w_net| = {[round(t, 6) for t in _leak.tolist()]}, '
                   f'max|v − c·phi1·n_in| = {[round(t, 6) for t in _dev.tolist()]}, max|c·phi1·n_in| = {[round(t, 4) for t in _ref.tolist()]}')
    signed_dist = (((x_grad[:, :_BND_END] / l[:, :_BND_END] / 2 if FIX_P_DIST else x[:, :_BND_END]) - center_out[:, :_BND_END])
                   * norm_out[:, :_BND_END]).sum(-1, keepdim=True)
    p = p * signed_dist * (140.0 * target_mean_velocity(s[:, :_BND_END]))  # S0 p_scale_v
    return None, phi_pred, v[..., 0:1], v[..., 1:2], v[..., 2:3], p, x_grad

def _h_apply_trainable(model):
    # вызывается сразу после freeze_phi_trunk (репо): размораживает выбранные группы
    if hasattr(model, 'f_encoder') and 'trunk' in H_TRAIN:
        raise RuntimeError('ftrunk: исходный trunk должен быть заморожен (H_TRAIN без trunk)')
    groups = {'flow': [model.linear_out_flow], 'phi': [model.linear_out_phi],
              'trunk': [model.linear_emb, model.encoder] + ([model.embedding] if USE_EMB else [])}
    if H_TRAIN != 'last':
        for g in H_TRAIN.split('+'):
            for m in groups[g]:
                for prm in m.parameters():
                    prm.requires_grad_(True)
            if g == 'trunk':
                model.cls_token.requires_grad_(True)
    n_tr = sum(prm.numel() for prm in model.parameters() if prm.requires_grad)
    _h_log(f'H_TRAIN={H_TRAIN}: обучаемых параметров {n_tr}; H_W_MOM={H_W_MOM} H_W_CONT={H_W_CONT} '
           f'H_PHI_BND={H_PHI_BND} H_PHI_WALL={H_PHI_WALL} H_PHI_IN={H_PHI_IN} H_CLS_CONS={H_CLS_CONS} '
           f'H_BC_HINGE={H_BC_HINGE} H_BC_HINGE2={H_BC_HINGE2} budget={_H_BC_T} '
           f'lr={optimizer_all.param_groups[0]["lr"]:.4g}')
    if H_PHI_BND > 0 or H_PHI_WALL > 0 or H_PHI_IN > 0 or H_CLS_CONS > 0 or H_BC_HINGE > 0 or H_BC_HINGE2 > 0:
        _h_calibrate()

def freeze_phi_trunk(model):
    """С этой точки обучается только linear_out_flow — веса phi-ветки (linear_emb,
    embedding, encoder, decoder_phi/cls_token, linear_out_phi) больше не должны
    обучаться. Выключаем им requires_grad, чтобы autograd не сохранял активации,
    нужные только для градиента по этим весам. При END_TO_END optimizer_all.step()
    всё ещё вызывается каждый батч на всех параметрах — Adam сам пропускает те, у
    которых grad=None (что и происходит после requires_grad_(False)), их state
    (exp_avg/exp_avg_sq) остаётся нетронутым. На градиент по x (нужен для
    residual-лосса — calc_grad дифференцирует именно по x_grad) это не влияет:
    d(output)/d(x) не зависит от того, требуют ли веса по пути градиент сами."""
    modules = [model.linear_emb, model.encoder, model.linear_out_phi, ga_pinn.linear_out_flow[3], ga_pinn.linear_out_flow[2], ga_pinn.linear_out_flow[1], ga_pinn.linear_out_flow[0]]
    if USE_EMB:
        modules.append(model.embedding)
    if USE_CLS_TOKEN:
        model.cls_token.requires_grad_(False)
    else:
        modules.append(model.decoder_phi)
    for module in modules:
        for param in module.parameters():
            param.requires_grad_(False)

def _h_augment(x, out, norm_in, norm_out, center_out):
    # Точная копия аугментации из run_batches (rotation -> reflect -> permute).
    T = torch.eye(3, device=x.device, dtype=x.dtype).unsqueeze(0).repeat(x.shape[0], 1, 1)
    if AUGMENT_ROTATION:
        T = random_rotation_matrices(x.shape[0], x.device, x.dtype) @ T
    if AUGMENT_REFLECT:
        T = random_reflection_matrices(x.shape[0], x.device, x.dtype) @ T
    if AUGMENT_PERMUTE:
        T = random_axis_permutation_matrices(x.shape[0], x.device, x.dtype) @ T
    x, norm_in, norm_out, center_out = apply_orthogonal_transform(T, x, norm_in, norm_out, center_out)
    center_in_aug, center_out_aug = apply_orthogonal_transform(T, out[:, :3], out[:, 3:])
    out = torch.cat((center_in_aug, center_out_aug), dim=-1)
    return x, out, norm_in, norm_out, center_out

def _h_outlet_area(ds, idx):
    # площадь крышки, играющей роль выхода у сэмпла idx (Dataset.__getitem__: idx >= len(data) — обратное)
    n = len(ds.data)
    agg = ds.data[idx % n]
    return float(agg['s_out'] if idx < n else agg['s_in'])

def _s0_rl_on():
    return S0_RELO and not res_only_transition_pending

def _s0_rl_w(k, x):
    """Член k (тензор, уже со своим базовым весом): запомнить значение для обновления весов, вернуть λ_k·x.
    λ — рассчитан на прошлом шаге обучения (лаг 1); вне 2-й фазы / без S5 — x без изменений."""
    if not _s0_rl_on() or not torch.is_tensor(x):
        return x
    if x.requires_grad and ga_pinn.training:   # только шаг обучения (оценка/валидация — без записи)
        _s0_rl['cur'][k] = float(x.detach())
    return _s0_rl['lam'].get(k, 1.0) * x

def _s0_rl_update():
    """ReLoBRaLo: λ_bal(t,t') = m·softmax(L_i(t)/(T·L_i(t'))); λ = α(ρλ(t−1) + (1−ρ)λ_bal(t,0)) + (1−α)λ_bal(t,t−1)."""
    cur = _s0_rl['cur']
    _s0_rl['cur'] = {}
    if not cur or any(not _s0_math.isfinite(v) for v in cur.values()):
        return
    ks = sorted(cur)
    if _s0_rl['L0'] is None:   # набор членов фиксируется на первом шаге 2-й фазы
        _s0_rl.update(L0={k: max(cur[k], 1e-30) for k in ks}, Lp={k: max(cur[k], 1e-30) for k in ks}, lam={k: 1.0 for k in ks})
        _h_log(f'S0 S5 ReLoBRaLo: старт, члены {ks}, L0 {cur}')
        return
    if set(ks) != set(_s0_rl['L0']):   # неполное наблюдение — пропуск шага, без сброса
        _s0_rl['skip'] = _s0_rl.get('skip', 0) + 1
        return
    cur = {k: max(cur[k], 1e-30) for k in ks}
    m = len(ks)

    def soft(ref):
        z = [min(cur[k] / (S0_RELO_T * ref[k]), 1e6) for k in ks]
        zm = max(z)
        e = [_s0_math.exp(v - zm) for v in z]
        se = sum(e)
        return {k: m * ei / se for k, ei in zip(ks, e)}
    bal_t, bal_0 = soft(_s0_rl['Lp']), soft(_s0_rl['L0'])
    rho = 1.0 if _s0_rl['rng'].random() < S0_RELO_RHO else 0.0
    lam = _s0_rl['lam']
    _s0_rl['lam'] = {k: S0_RELO_ALPHA * (rho * lam[k] + (1 - rho) * bal_0[k]) + (1 - S0_RELO_ALPHA) * bal_t[k] for k in ks}
    _s0_rl['Lp'] = dict(cur)
    _s0_rl['n'] += 1

def _s0_loss_res(res):
    """Лосс невязок: фаза A и выключенная цель — эталон _h_loss_res; фаза B с mom_tau > 0 — импульс выше цели."""
    if res_only_transition_pending or (S0_MOM_TAU <= 0 and not S0_RELO):
        return _h_loss_res(res)
    mom = 0.
    for k in range(3):
        mk = mse_zero_loss(res[k])
        mom = mom + (S0_MOM_W_LO * mk + H_W_MOM * torch.relu(mk - S0_MOM_TAU) if S0_MOM_TAU > 0 else H_W_MOM * mk)
    cont = H_W_CONT * mse_zero_loss(res[3])
    return (_s0_rl_w('mom', mom) + _s0_rl_w('cont', cont)) / len(res)

def _s0_bal(v1, v2, v3, phi, s, v_mean, norm_in, norm_out, idx=None):
    """Баланс расходов по сэмплам батча — как в оценке (нормали крышек внутрь): Q_in = S_in·<v·n_in>,
    Q_out = −S_out·<v·n_out>, Q_цель = S_in·<c·phi_GT> (константа); L = mean_b ((Q_in − Q_out)/Q_цель)²."""
    B = v1.shape[0]
    seen = idx if idx is not None else [ix for (oid, ix) in _s0_seen if oid == id(dataset_train)][-B:]
    if len(seen) != B:
        raise RuntimeError(f'S0 баланс: индексы батча не восстановлены ({len(seen)} из {B})')
    s_out = torch.tensor([_h_outlet_area(dataset_train, ix) for ix in seen], device=v1.device, dtype=v1.dtype)
    v = torch.cat((v1, v2, v3), -1)
    s_in = s[:, 0, 0]
    q_in = s_in * (v[:, _H_SL_IN] * norm_in[:, _H_SL_IN]).sum(-1).mean(-1)
    q_out = -s_out * (v[:, _S0_SL_OUT] * norm_out[:, _S0_SL_OUT]).sum(-1).mean(-1)
    c_in = target_mean_velocity(s[:, _H_SL_IN]) / v_mean[:, _H_SL_IN]
    gt = phi.unsqueeze(-1) if SOFT_BC else phi[:, _H_SL_IN, 0:1]
    q_t = (s_in * (c_in * gt).flatten(1).mean(-1)).detach()
    if not (bool(torch.isfinite(q_t).all()) and float(q_t.min()) > 1e-8 and float(s_out.min()) > 0
            and float(s_in.min()) > 0):
        raise RuntimeError(f'S0 баланс: недопустимые Q_цель {q_t.tolist()} / площади {s_in.tolist()} {s_out.tolist()}')
    # Q_in — с detach: баланс тянет только выход и течение внутри; вход держит BC_inlet
    # (на плоскости входа phi2 = 0, v = c·phi1·n_in — без detach градиент баланса сдвигал бы phi1 входа к выходу)
    return (((q_in.detach() - q_out) / q_t) ** 2).mean(), q_in.detach(), q_out.detach(), q_t

def _s0_obj_terms(i, train, v1, v2, v3, phi, phi_pred, s, v_mean, norm_in, norm_out, upd=True, idx=None):
    """Новые члены лосса (после сборки лосса фазы): баланс расходов (фаза A / B), ограничения ГУ (фаза B)."""
    if not train or not (S0_BAL or S0_OBJ_B or S0_RELO):
        return 0.
    phase_a = res_only_transition_pending
    o = _s0.get('obj')
    if not phase_a and S0_OBJ_B and o is None:
        raise RuntimeError('S0 цикл 6: нет калибровки целей фазы B')
    extra = 0.
    parts = {}
    if S0_BAL and (S0_BAL_A > 0 if phase_a else S0_BAL_B > 0):
        lb, qi, qo, qt = _s0_bal(v1, v2, v3, phi, s, v_mean, norm_in, norm_out, idx)
        extra = extra + (S0_BAL_A * lb if phase_a else _s0_rl_w('bal', S0_BAL_B * o['n2']['R'] * lb / o['n2']['bal']))
        parts['bal'] = float(lb)
        parts['leak_batch'] = float(1 - qo.sum() / qi.sum()) if float(qi.sum()) != 0 else float('nan')
        # лазейка «ослабить течение»: расходы относительно заданного по сэмплам, не только их разность
        parts['q_in_rel'], parts['q_out_rel'] = float((qi / qt).mean()), float((qo / qt).mean())
        parts['q_in_rel_min'], parts['q_out_rel_min'] = float((qi / qt).min()), float((qo / qt).min())
    if not phase_a and S0_ALM:
        n2 = o['n2']
        lw = loss_fcn(phi_pred[:, _H_SL_WALL, 0:1], phi[:, _H_SL_WALL, 0:1])
        li = loss_fcn(phi_pred[:, _H_SL_IN, 0:1], phi[:, _H_SL_IN, 0:1])
        extra = extra + n2['R'] * (o['mu_w'] * lw / n2['lw'] + o['mu_i'] * li / n2['li'])
        if upd:
            with torch.no_grad():
                bw, bi = _h_bc_batch(v1, v2, v3, phi, s, v_mean, norm_in)
            o['ema_w'] = (1 - S0_ALM_EMA) * o['ema_w'] + S0_ALM_EMA * float(bw)
            o['ema_i'] = (1 - S0_ALM_EMA) * o['ema_i'] + S0_ALM_EMA * float(bi)
            parts['bc_wall_batch'], parts['bc_inlet_batch'] = float(bw), float(bi)
            parts['phi_wall'], parts['phi_inlet'] = float(lw), float(li)
    if torch.is_tensor(extra) and not bool(torch.isfinite(extra)):
        raise RuntimeError(f'S0 цикл 6: нечисловой член лосса в эп. {i}: {parts}')
    if upd and _s0_rl_on():   # S5: веса на следующий шаг; в журнал — текущие λ
        for _k, _v in _s0_rl['lam'].items():
            parts['relo_' + _k] = float(_v)
        _s0_rl_update()
    if upd and parts:
        for k, v in parts.items():
            if k.endswith('_min'):   # минимум за эпоху (худший сэмпл), не среднее минимумов батчей
                _s0_op.setdefault('mins', {})[k] = min(_s0_op.get('mins', {}).get(k, float('inf')), v)
            else:
                _s0_op['sums'][k] = _s0_op['sums'].get(k, 0.) + v
        _s0_op['n'] += 1
    return extra

def _s0_obj_calib(n_batches=10):
    """R_c (эталонная форма _h_loss_res), D_bal, D_w, D_i, уровни BC на батчах — 10 аугментированных батчей
    (seed как у _h_calibrate), ГСЧ обучения сохраняется."""
    cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    acc = {'R': [], 'bal': [], 'lw': [], 'li': [], 'bw': [], 'bi': []}
    try:
        torch.manual_seed(H_EVAL_SEED - 1)
        k = 0
        while k < n_batches:
            for batch in loader_train:
                x, phi, out, norm_in, norm_out, center_out, l, s, v_mean, x_label = [t.cuda() for t in batch]
                x, out, norm_in, norm_out, center_out = _h_augment(x, out, norm_in, norm_out, center_out)
                _, phi_pred, v1, v2, v3, p, x_grad = ga_pinn(x, out, norm_in, norm_out, center_out, l, s, v_mean, x_label,
                                                             pinn=True)
                dv1, dv2, dv3, _, _, _, dp = calc_grad(v1, v2, v3, p, x_grad, div_v_only=True)
                d2 = [_s0_hess_diag(d, x_grad) for d in (dv1, dv2, dv3)] if S0_TRUE_LAP_FLAG else \
                    list(calc_grad(v1, v2, v3, p, x_grad, div_v_only=False)[3:6])
                res = calc_res(v1, v2, v3, p, dv1[:, :_BND_END], dv2[:, :_BND_END], dv3[:, :_BND_END],
                               d2[0][:, :_BND_END], d2[1][:, :_BND_END], d2[2][:, :_BND_END], dp[:, :_BND_END],
                               div_v_only=False)
                acc['R'].append(_h_loss_res(res).item())
                with torch.no_grad():
                    if S0_BAL:
                        acc['bal'].append(_s0_bal(v1, v2, v3, phi, s, v_mean, norm_in, norm_out)[0].item())
                    if phi_pred is not None:
                        acc['lw'].append(loss_fcn(phi_pred[:, _H_SL_WALL, 0:1], phi[:, _H_SL_WALL, 0:1]).item())
                        acc['li'].append(loss_fcn(phi_pred[:, _H_SL_IN, 0:1], phi[:, _H_SL_IN, 0:1]).item())
                        bw, bi = _h_bc_batch(v1, v2, v3, phi, s, v_mean, norm_in)
                        acc['bw'].append(bw.item())
                        acc['bi'].append(bi.item())
                del res, dv1, dv2, dv3, d2, dp, v1, v2, v3, p, phi_pred, x_grad
                k += 1
                if k >= n_batches:
                    break
    finally:
        torch.set_rng_state(cpu_state)
        torch.cuda.set_rng_state_all(cuda_state)
    mean = lambda a: sum(a) / len(a) if a else float('nan')  # noqa: E731
    return {'R': mean(acc['R']), 'bal': max(mean(acc['bal']), 1e-8) if acc['bal'] else None,
            'lw': max(mean(acc['lw']), 1e-12) if acc['lw'] else None, 'li': max(mean(acc['li']), 1e-12) if acc['li'] else None,
            'bw0': mean(acc['bw']) if acc['bw'] else None, 'bi0': mean(acc['bi']) if acc['bi'] else None}

def _s0_hess_diag(dv, x):
    """Диагональ гессиана: (∂²v/∂x_1², ∂²v/∂x_2², ∂²v/∂x_3²) по точкам; calc_res репо суммирует компоненты d2v ->
    истинный лапласиан Σ_j ∂²v/∂x_j² (оператор репо: Σ_i Σ_j ∂²v/∂x_i∂x_j). Точки независимы (вход энкодера отсоединён
    от x_grad), поэтому grad от суммы по точкам даёт поточечные производные; create_graph — для обратного прохода."""
    return torch.cat([torch.autograd.grad(dv[..., j].sum(), x, create_graph=True)[0][..., j:j + 1] for j in range(3)],
                     -1)

def stage11_momentum_score(residuals):
    return torch.sqrt(sum(r.detach().squeeze(-1).square() for r in residuals[:3]))

def stage11_budget_loss(wall, inlet, reference):
    return .05*reference*(torch.relu(wall/1.575e-5-.9).square()+torch.relu(inlet/4.599e-5-.9).square())

def stage11_split_pressure(model, optimizer, scheduler, fresh=False):
    """Copy the complete flow head and its per-parameter SOAP tensors, without aliasing."""
    assert not hasattr(model,'stage11_pressure')
    model.stage11_pressure=copy.deepcopy(model.linear_out_flow)
    source=list(model.linear_out_flow.parameters());target=list(model.stage11_pressure.parameters())
    assert len(source)==len(target)
    index,origin=next((i,g) for i,g in enumerate(optimizer.param_groups) if id(source[0]) in in_ids(g['params']))
    group={k:copy.deepcopy(v) for k,v in origin.items() if k!='params'}
    optimizer.add_param_group(dict(group,params=target))
    for old,new in zip(source,target):
        new.requires_grad_(old.requires_grad)
        assert old.data_ptr()!=new.data_ptr() and torch.equal(old,new)
        if not fresh and old in optimizer.state:
            optimizer.state[new]=copy.deepcopy(optimizer.state[old])
    scheduler.base_lrs.append(scheduler.base_lrs[index])
    if hasattr(scheduler,'lr_lambdas'):
        scheduler.lr_lambdas.append(scheduler.lr_lambdas[index])
    scheduler._last_lr=[g['lr'] for g in optimizer.param_groups]
    return target

def stage11_moments(residuals, velocity_scale, length_scale):
    mom=sum(r.square().mean() for r in residuals[:3])
    div=residuals[3].square().mean()
    nm=sum((r*length_scale/velocity_scale.square()).square().mean() for r in residuals[:3])
    nd=(residuals[3]*length_scale/velocity_scale).square().mean()
    return mom,div,nm,nd

def stage11_augment(g,x,out,ni,no,co):
    """Native augmentation, additionally retaining its matrix for interior queries."""
    T=torch.eye(3,device=x.device,dtype=x.dtype).unsqueeze(0).repeat(x.shape[0],1,1)
    for flag,function in (('AUGMENT_ROTATION','random_rotation_matrices'),
                          ('AUGMENT_REFLECT','random_reflection_matrices'),
                          ('AUGMENT_PERMUTE','random_axis_permutation_matrices')):
        if g[flag]:T=g[function](x.shape[0],x.device,x.dtype)@T
    x,ni,no,co=g['apply_orthogonal_transform'](T,x,ni,no,co)
    a,b=g['apply_orthogonal_transform'](T,out[:,:3],out[:,3:])
    return x,torch.cat((a,b),-1),ni,no,co,T

def early54_gain(m):return torch.exp(math.log(2.)*torch.tanh(m.stage26_log_gain[0]))

def sample_geometry(self, index):
        if index < len(self.data):
            inlet = 'inlet'
            outlet = 'outlet'
        else:
            index = index - len(self.data)
            inlet = 'outlet'
            outlet = 'inlet'

        agg = self.data[index]

        # Обрезка до 100k нужна только чтобы interior оставался согласован с GT phi
        # (см. load_stl/full_phi) — при SOFT_BC=True phi для interior вообще не
        # считается (full_phi=False), поэтому обрезка не нужна и не делается.
        # interior_cap = 100000 if (self.phi_stage and not SOFT_BC) else None
        interior_cap = 100000
        idx_int   = torch.randperm(len(agg['x_dict']['interior'][:interior_cap]))[:INTERIOR_SIZE]
        idx_w     = torch.randperm(len(agg['x_dict']['walls']))[:WALLS_SIZE]
        if '_early22' in globals():idx_w=_early22.wall_indices(self,index,inlet,idx_w)
        idx_in    = torch.randperm(len(agg['x_dict'][inlet]))[:INLET_SIZE]
        idx_out   = torch.randperm(len(agg['x_dict'][outlet]))[:OUTLET_SIZE]
        idx_outer = torch.randperm(len(agg['x_dict']['outerior']))[:OUTERIOR_SIZE]

        x = torch.cat([
            agg['x_dict']['interior'][idx_int],
            agg['x_dict']['walls'][idx_w],
            agg['x_dict'][inlet][idx_in],
            agg['x_dict'][outlet][idx_out],
            agg['x_dict']['outerior'][idx_outer],
        ], dim=0)

        # 0=interior, 1=walls, 2=inlet, 3=outlet, 4=outerior
        x_label = torch.cat([
            torch.zeros(INTERIOR_SIZE,             dtype=torch.long),
            torch.ones(WALLS_SIZE,                 dtype=torch.long),
            torch.full((INLET_SIZE,),    2,        dtype=torch.long),
            torch.full((OUTLET_SIZE,),   3,        dtype=torch.long),
            torch.full((OUTERIOR_SIZE,), 4,        dtype=torch.long),
        ])
        if SOFT_BC:
            # только phi_w на входе (референс для inlet-profile лосса) —
            # остальные поверхности и phi_in/phi_out не считаются вовсе
            # (load_stl вызван с full_phi=False), поэтому просто берём срез.
            phi = agg['phi_w_dict'][inlet][idx_in]
        else:
            phi_w = torch.cat([
                agg['phi_w_dict']['interior'][idx_int] if self.phi_stage else agg['phi_w_dict']['interior'][:INTERIOR_SIZE],
                agg['phi_w_dict']['walls'][idx_w],
                agg['phi_w_dict'][inlet][idx_in],
                agg['phi_w_dict'][outlet][idx_out],
                agg['phi_w_dict']['outerior'][idx_outer],
            ])

            phi_key = "in" if inlet == 'inlet' else 'out'

            phi_in = torch.cat([
                    agg[f'phi_{phi_key}_dict']['interior'][idx_int] if self.phi_stage else agg[f'phi_{phi_key}_dict']['interior'][:INTERIOR_SIZE],
                    agg[f'phi_{phi_key}_dict']['walls'][idx_w],
                    agg[f'phi_{phi_key}_dict']['inlet'][idx_in],
                    agg[f'phi_{phi_key}_dict']['outlet'][idx_out],
                    agg[f'phi_{phi_key}_dict']['outerior'][idx_outer],
                ])
            phi = torch.stack((phi_w, phi_in), 1)

        norm_in    = agg['n_dict'][inlet]
        norm_out   = agg['n_dict'][outlet]
        center_in = agg['n_dict'][f'{inlet}_center']
        center_out = agg['n_dict'][f'{outlet}_center']

        l = agg['l']
        if inlet  == 'inlet':
            s = agg['s_in']
            v_mean = agg['v_mean_in']
        else:
            s = agg['s_out']
            v_mean = agg['v_mean_out']

        return x, phi, torch.cat((center_in, center_out)), norm_in.repeat(len(x), 1), norm_out.repeat(len(x), 1), center_out.repeat(len(x), 1), l.repeat(len(x), 1), s.repeat(len(x), 1), v_mean.repeat(len(x), 1), x_label









class PhaseASOAP(optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 3e-3,
        betas=(0.95, 0.95),
        shampoo_beta: float= -1,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        precondition_frequency: int=10,
        max_precond_dim: int=10000,
        merge_dims: bool = False,
        precondition_1d: bool = False,
        normalize_grads: bool = False,
        data_format: str = "channels_first",
        correct_bias: bool = True,
    ):
        defaults = {
            "lr": lr,
            "betas": betas,
            "shampoo_beta": shampoo_beta,
            "eps": eps,
            "weight_decay": weight_decay,
            "precondition_frequency": precondition_frequency,
            "max_precond_dim": max_precond_dim,
            "merge_dims": merge_dims,
            "precondition_1d": precondition_1d,
            "normalize_grads": normalize_grads,
            "correct_bias": correct_bias,
        }
        super().__init__(params, defaults)
        self._data_format = data_format
    def merge_dims(self, grad, max_precond_dim):
        assert self._data_format in ["channels_first", "channels_last"]
        if self._data_format == "channels_last" and grad.dim() == 4:
            grad = grad.permute(0, 3, 1, 2)
        shape = grad.shape
        new_shape = []
        curr_shape = 1
        for sh in shape:
            temp_shape = curr_shape * sh
            if temp_shape > max_precond_dim:
                if curr_shape > 1:
                    new_shape.append(curr_shape)
                    curr_shape = sh
                else:
                    new_shape.append(sh)
                    curr_shape = 1
            else:
                curr_shape = temp_shape
        if curr_shape > 1 or len(new_shape)==0:
            new_shape.append(curr_shape)
        new_grad = grad.reshape(new_shape)
        return new_grad               
    @torch.no_grad()
    def step(self, closure = None):
        if closure is None:
            loss = None
        else:
            loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0 
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(grad)
                    state["exp_avg_sq"] = torch.zeros_like(grad)
                if 'Q' not in state:
                    self.init_preconditioner(
                        grad,
                        state,
                        precondition_frequency=group['precondition_frequency'],
                        precondition_1d=group['precondition_1d'],
                        shampoo_beta=(group['shampoo_beta'] if group['shampoo_beta'] >= 0 else group["betas"][1]),
                        max_precond_dim=group['max_precond_dim'],
                        merge_dims=group["merge_dims"],
                    )
                    self.update_preconditioner(grad, state,
                                               max_precond_dim=group['max_precond_dim'],
                                               merge_dims=group["merge_dims"],
                                               precondition_1d=group["precondition_1d"])
                    continue
                grad_projected = self.project(grad, state, merge_dims=group["merge_dims"], 
                                              max_precond_dim=group['max_precond_dim'])
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                beta1, beta2 = group["betas"]
                state["step"] += 1
                exp_avg.mul_(beta1).add_(grad_projected, alpha=(1.0 - beta1))
                exp_avg_sq.mul_(beta2).add_(grad_projected.square(), alpha=(1.0 - beta2))
                denom = exp_avg_sq.sqrt().add_(group["eps"])
                exp_avg_projected = exp_avg
                step_size = group["lr"]
                if group["correct_bias"]:
                    bias_correction1 = 1.0 - beta1 ** (state["step"])
                    bias_correction2 = 1.0 - beta2 ** (state["step"])
                    step_size = step_size * (bias_correction2 ** .5) / bias_correction1
                norm_grad = self.project_back(exp_avg_projected / denom, state, merge_dims=group["merge_dims"],
                                                 max_precond_dim=group['max_precond_dim'])
                if group["normalize_grads"]:
                    norm_grad = norm_grad / (1e-30+torch.mean(norm_grad**2)**0.5)
                p.add_(norm_grad, alpha=-step_size)
                if group["weight_decay"] > 0.0:
                    p.add_(p, alpha=(-group["lr"] * group["weight_decay"]))
                self.update_preconditioner(grad, state, 
                                               max_precond_dim=group['max_precond_dim'],
                                               merge_dims=group["merge_dims"],
                                               precondition_1d=group["precondition_1d"])
        return loss
    def init_preconditioner(self, grad, state, precondition_frequency=10, 
                            shampoo_beta=0.95, max_precond_dim=10000, precondition_1d=False,
                            merge_dims=False):
        state['GG'] = []
        if grad.dim() == 1:
            if not precondition_1d or grad.shape[0] > max_precond_dim:
                state['GG'].append([])
            else:
                state['GG'].append(torch.zeros(grad.shape[0], grad.shape[0], device=grad.device))
        else:
            if merge_dims:
                grad = self.merge_dims(grad, max_precond_dim)
            for sh in grad.shape:
                if sh > max_precond_dim:
                    state['GG'].append([])
                else:
                    state['GG'].append(torch.zeros(sh, sh, device=grad.device))
        state['Q'] = None
        state['precondition_frequency'] = precondition_frequency
        state['shampoo_beta'] = shampoo_beta          
    def project(self, grad, state, merge_dims=False, max_precond_dim=10000):
        original_shape = grad.shape
        if merge_dims:
            if grad.dim() == 4 and self._data_format == 'channels_last':
                permuted_shape = grad.permute(0, 3, 1, 2).shape
            grad = self.merge_dims(grad, max_precond_dim)
        for mat in state['Q']:
            if len(mat) > 0:
                grad = torch.tensordot(
                        grad,
                        mat,
                        dims=[[0], [0]],
                    )
            else:
                permute_order = list(range(1, len(grad.shape))) + [0]
                grad = grad.permute(permute_order)
        if merge_dims:
            if self._data_format == 'channels_last' and len(original_shape) == 4:
                grad = grad.reshape(permuted_shape).permute(0, 2, 3, 1)
            else:
                grad = grad.reshape(original_shape)
        return grad
    def update_preconditioner(self, grad, state, 
                              max_precond_dim=10000, merge_dims=False, precondition_1d=False):
        if state["Q"] is not None:
            state["exp_avg"] = self.project_back(state["exp_avg"], state, merge_dims=merge_dims, max_precond_dim=max_precond_dim)
        if grad.dim() == 1:
            if precondition_1d and grad.shape[0] <= max_precond_dim:
                state['GG'][0].lerp_(grad.unsqueeze(1) @ grad.unsqueeze(0), 1-state['shampoo_beta'])
        else:
            if merge_dims:
                new_grad = self.merge_dims(grad, max_precond_dim)
                for idx, sh in enumerate(new_grad.shape):
                    if sh <= max_precond_dim:
                        outer_product = torch.tensordot(
                                new_grad,
                                new_grad,
                                dims=[[*chain(range(idx), range(idx + 1, len(new_grad.shape)))]] * 2,
                            )
                        state['GG'][idx].lerp_(outer_product, 1-state['shampoo_beta'])
            else:
                for idx, sh in enumerate(grad.shape):
                    if sh <= max_precond_dim:
                        outer_product = torch.tensordot(
                                grad,
                                grad,
                                dims=[[*chain(range(idx), range(idx + 1, len(grad.shape)))]] * 2,
                            )
                        state['GG'][idx].lerp_(outer_product, 1-state['shampoo_beta'])
        if state['Q'] is None:
            state['Q'] = self.get_orthogonal_matrix(state['GG'])
        if state['step'] > 0 and state['step'] % state['precondition_frequency'] == 0:
            state['Q'] = self.get_orthogonal_matrix_QR(state, max_precond_dim, merge_dims)
        if state["step"] > 0:
            state["exp_avg"] = self.project(state["exp_avg"], state, merge_dims=merge_dims, max_precond_dim=max_precond_dim) 
    def project_back(self, grad, state, merge_dims=False, max_precond_dim=10000):
        original_shape = grad.shape
        if merge_dims:
            if self._data_format == 'channels_last' and grad.dim() == 4:
                permuted_shape = grad.permute(0, 3, 1, 2).shape
            grad = self.merge_dims(grad, max_precond_dim)
        for mat in state['Q']:
            if len(mat) > 0:
                grad = torch.tensordot(
                        grad,
                        mat,
                        dims=[[0], [1]],
                    )
            else:
                permute_order = list(range(1, len(grad.shape))) + [0]
                grad = grad.permute(permute_order)
        if merge_dims:
            if self._data_format == 'channels_last' and len(original_shape) == 4:
                grad = grad.reshape(permuted_shape).permute(0, 2, 3, 1)
            else:
                grad = grad.reshape(original_shape)
        return grad
    def get_orthogonal_matrix(self, mat):
        matrix = []
        for m in mat:
            if len(m) == 0:
                matrix.append([])
                continue
            if m.data.dtype != torch.float:
                float_data = False
                original_type = m.data.dtype
                original_device = m.data.device
                matrix.append(m.data.float())
            else:
                float_data = True
                matrix.append(m.data)
        final = []
        for m in matrix:
            if len(m) == 0:
                final.append([])
                continue
            try:
                _, Q = torch.linalg.eigh(m+1e-30*torch.eye(m.shape[0], device=m.device))
            except:
                _, Q = torch.linalg.eigh(m.to(torch.float64)+1e-30*torch.eye(m.shape[0], device=m.device))
                Q = Q.to(m.dtype)
            Q = torch.flip(Q, [1])
            if not float_data:
                Q = Q.to(original_device).type(original_type)
            final.append(Q)
        return final
    def get_orthogonal_matrix_QR(self, state, max_precond_dim=10000, merge_dims=False):
        precond_list = state['GG']
        orth_list = state['Q']
        matrix = []
        orth_matrix = []
        for m,o in zip(precond_list, orth_list):
            if len(m) == 0:
                matrix.append([])
                orth_matrix.append([])
                continue
            if m.data.dtype != torch.float:
                float_data = False
                original_type = m.data.dtype
                original_device = m.data.device
                matrix.append(m.data.float())
                orth_matrix.append(o.data.float())
            else:
                float_data = True
                matrix.append(m.data.float())
                orth_matrix.append(o.data.float())
        orig_shape = state['exp_avg_sq'].shape
        if self._data_format == 'channels_last' and len(orig_shape) == 4:
            permuted_shape = state['exp_avg_sq'].permute(0, 3, 1, 2).shape
        if merge_dims:
            exp_avg_sq = self.merge_dims(state['exp_avg_sq'], max_precond_dim)
        else:
            exp_avg_sq = state['exp_avg_sq']
        final = []
        for ind, (m,o) in enumerate(zip(matrix, orth_matrix)):
            if len(m)==0:
                final.append([])
                continue
            est_eig = torch.diag(o.T @ m @ o)
            sort_idx = torch.argsort(est_eig, descending=True)
            exp_avg_sq = exp_avg_sq.index_select(ind, sort_idx)
            o = o[:,sort_idx]
            power_iter = m @ o
            Q, _ = torch.linalg.qr(power_iter)
            if not float_data:
                Q = Q.to(original_device).type(original_type)
            final.append(Q)
        if merge_dims:
            if self._data_format == 'channels_last' and len(orig_shape) == 4:
                exp_avg_sq = exp_avg_sq.reshape(permuted_shape).permute(0, 2, 3, 1)
            else:
                exp_avg_sq = exp_avg_sq.reshape(orig_shape)
        state['exp_avg_sq'] = exp_avg_sq
        return final

def run_phase_a(loader, i, train):
    """Проход по одному loader'у: forward/residuals для каждого батча.

    При train=False веса не обновляются (нет zero_grad/backward/step),
    но autograd-граф по x всё равно нужен calc_grad для residual-лоссов.
    """
    ga_pinn.train() if train else ga_pinn.eval()
    _s0_req = None if train else {_n: _q.requires_grad for _n, _q in ga_pinn.named_parameters()}
    if _s0_req is not None:
        for _q in ga_pinn.parameters():
            _q.requires_grad_(False)

    epoch_sums = {'res_1': 0., 'res_2': 0., 'res_3': 0., 'res_4': 0.,
                  'mse_out': 0., 'mse_phi': 0., 'loss_noslip': 0., 'loss_inlet': 0.}

    is_flow_epoch = END_TO_END or ((not (i % DIV_POR)) and train and (i != 0)) or (i >= PHI_EPOCHS)
    # END_TO_END: раньше одна фаза на весь прогон (res+phi всегда вместе). Теперь
    # две фазы по PHI_EPOCHS: i < PHI_EPOCHS — совместно res+phi (один optimizer_all);
    # i >= PHI_EPOCHS — только res. Вне END_TO_END — как раньше, phi только на
    # отдельной phi-фазе (not is_flow_epoch).
    compute_phi_loss = (not is_flow_epoch) or (END_TO_END and i < PHI_EPOCHS)

    for x, phi, out, norm_in, norm_out, center_out, l, s, v_mean, x_label in tqdm(loader):
        x, phi, out, norm_in, norm_out, center_out, l, s, v_mean, x_label = \
            x.to('cuda'), phi.to('cuda'), out.to('cuda'), norm_in.to('cuda'), norm_out.to('cuda'), center_out.to('cuda'), l.to('cuda'), s.to('cuda'), v_mean.to('cuda'), x_label.to('cuda')

        _h_x0, _h_out0 = x, out
        if train and (AUGMENT_ROTATION or AUGMENT_PERMUTE or AUGMENT_REFLECT):
            T = torch.eye(3, device=x.device, dtype=x.dtype).unsqueeze(0).repeat(x.shape[0], 1, 1)
            if AUGMENT_ROTATION:
                T = random_rotation_matrices(x.shape[0], x.device, x.dtype) @ T
            if AUGMENT_REFLECT:
                T = random_reflection_matrices(x.shape[0], x.device, x.dtype) @ T
            if AUGMENT_PERMUTE:
                T = random_axis_permutation_matrices(x.shape[0], x.device, x.dtype) @ T

            x, norm_in, norm_out, center_out = apply_orthogonal_transform(T, x, norm_in, norm_out, center_out)
            center_in_aug, center_out_aug = apply_orthogonal_transform(T, out[:, :3], out[:, 3:])
            out = torch.cat((center_in_aug, center_out_aug), dim=-1)

        if train:
            if END_TO_END:
                optimizer_all.zero_grad()
            elif is_flow_epoch:
                optimizer_flow.zero_grad()
            else:
                optimizer_phi.zero_grad()

        out_pred, phi_pred, v1, v2, v3, p, x_grad = ga_pinn(x, out, norm_in, norm_out, center_out, l, s, v_mean, x_label, pinn=bool(is_flow_epoch))

        # loss накапливается по частям вместо перезаписи — иначе END_TO_END
        # phase 2 (is_flow_epoch=True, compute_phi_loss=False, не SOFT_BC) не
        # попадал ни в одну ветку и loss оставался 0 (веса вообще не обучались бы).
        loss = 0
        if is_flow_epoch:
            dv1, dv2, dv3, d2v1, d2v2, d2v3, dp = calc_grad(v1, v2, v3, p, x_grad, div_v_only=True)
            d2v1, d2v2, d2v3 = (_s0_hess_diag(dv1, x_grad), _s0_hess_diag(dv2, x_grad),
                                _s0_hess_diag(dv3, x_grad))

            res = calc_res(v1, v2, v3, p, dv1[:, :_BND_END], dv2[:, :_BND_END], dv3[:, :_BND_END], d2v1[:, :_BND_END], d2v2[:, :_BND_END], d2v3[:, :_BND_END], dp[:, :_BND_END], div_v_only=i < PHI_EPOCHS * 0)

            loss_res = _s0_loss_res(res)
            loss = loss + loss_res
            loss = loss + _s0_rl_w('phi', _h_extra_loss(loss_res, phi_pred, phi, _h_x0, _h_out0, x_label, train, i,
                                        v1, v2, v3, s, v_mean, norm_in))
            if not res_only_transition_pending:
                loss = loss + _h_xpts_term(res, x, out, norm_in, norm_out, center_out, l, s, v_mean,
                                           T if (train and (AUGMENT_ROTATION or AUGMENT_PERMUTE or AUGMENT_REFLECT)) else None,
                                           train, v1, v2, v3, p)

        if SOFT_BC:
            # Мягкие Г.У. вместо жёсткой фиксации через phi: прилипание (v=0 на
            # стенках) и профиль скорости на входе (референс = GT phi_w на
            # входе — сеть phi в этом режиме не предсказывает вовсе).
            wall_slice = slice(_BND_START, _BND_START + WALLS_SIZE)
            inlet_slice = slice(_BND_START + WALLS_SIZE, _BND_START + WALLS_SIZE + INLET_SIZE)

            loss_noslip = zero_loss([v1[:, wall_slice] / (
                target_mean_velocity(s[:, wall_slice]) / v_mean[:, wall_slice]), v2[:, wall_slice] / (
                target_mean_velocity(s[:, wall_slice]) / v_mean[:, wall_slice]), v3[:, wall_slice] / (
                target_mean_velocity(s[:, wall_slice]) / v_mean[:, wall_slice])])

            ref_v = phi.unsqueeze(-1) * norm_in[:, inlet_slice]
            v_inlet = torch.cat((v1[:, inlet_slice], v2[:, inlet_slice], v3[:, inlet_slice]), -1) / (
                target_mean_velocity(s[:, inlet_slice]) / v_mean[:, inlet_slice])
            loss_inlet = loss_fcn(v_inlet, ref_v)

            loss = loss * W_RES + loss_noslip * W_BC + loss_inlet * W_BC
        elif compute_phi_loss:
            # ANALYTIC_PHI2: phi_pred[...,1] аналитически выведен из phi_pred[...,0],
            # а не выучен — сравнивать его с GT phi2 незачем, супервизия только phi1.
            loss_phi = loss_fcn(phi_pred[..., 0:1], phi[..., 0:1]) if ANALYTIC_PHI2 else loss_fcn(phi_pred, phi)

            loss = loss * S0_W_RES_A + S0_PHI_ALL * loss_phi
            if train:
                loss = loss + S0_LAM_A * loss_fcn(phi_pred[:, _H_SL_BND, 0:1], phi[:, _H_SL_BND, 0:1])
                loss = loss + S0_LAM_A_WALL * loss_fcn(phi_pred[:, _H_SL_WALL, 0:1], phi[:, _H_SL_WALL, 0:1])
        # else: END_TO_END phase 2 (i >= PHI_EPOCHS) — loss остаётся только res*W_RES.

        loss = loss + _s0_obj_terms(i, train, v1, v2, v3, phi, phi_pred, s, v_mean, norm_in, norm_out)
        if train:
            if SEP_LOS and not SOFT_BC and is_flow_epoch and compute_phi_loss:
                loss_res.backward(inputs=list(ga_pinn.linear_out_flow.parameters()), retain_graph=True)
                loss_phi.backward(inputs=list(ga_pinn.linear_out_phi.parameters()))
            else:
                loss.backward()

        if is_flow_epoch:
            # calc_res возвращает [res1, res2, res3, res4] (x/y/z-импульс, несжимаемость)
            # при div_v_only=False, и [res4] при div_v_only=True — несжимаемость всегда
            # последняя, поэтому res[-1], а не res[0].
            epoch_sums['res_4'] += mse_zero_loss(res[-1].detach().cpu()).item()
            if i >= PHI_EPOCHS * 0:
                epoch_sums['res_1'] += mse_zero_loss(res[0].detach().cpu()).item()
                epoch_sums['res_2'] += mse_zero_loss(res[1].detach().cpu()).item()
                epoch_sums['res_3'] += mse_zero_loss(res[2].detach().cpu()).item()
        if SOFT_BC:
            epoch_sums['loss_noslip'] += loss_noslip.detach().cpu().item()
            epoch_sums['loss_inlet'] += loss_inlet.detach().cpu().item()
        elif compute_phi_loss:
            epoch_sums['mse_phi'] += loss_phi.detach().cpu().item()

        if train:
            if END_TO_END:
                if _s0_lb['on']:
                    _s0_lbfgs_step(i)
                else:
                    optimizer_all.step()
            elif is_flow_epoch:
                optimizer_flow.step()
            else:
                optimizer_phi.step()
        if not train:
            out_pred = phi_pred = v1 = v2 = v3 = p = x_grad = loss = res = loss_res = loss_phi = None
            dv1 = dv2 = dv3 = d2v1 = d2v2 = d2v3 = dp = loss_noslip = loss_inlet = None

    if _s0_req is not None:
        for _n, _q in ga_pinn.named_parameters():
            _q.requires_grad_(_s0_req[_n])
    return epoch_sums, is_flow_epoch, compute_phi_loss

def run_phase_b(loader, i, train):
    """Проход по одному loader'у: forward/residuals для каждого батча.

    При train=False веса не обновляются (нет zero_grad/backward/step),
    но autograd-граф по x всё равно нужен calc_grad для residual-лоссов.
    """
    ga_pinn.train() if train else ga_pinn.eval()
    _s0_req = None if train else {_n: _q.requires_grad for _n, _q in ga_pinn.named_parameters()}  # S0 mem_opt
    if _s0_req is not None:
        for _q in ga_pinn.parameters():
            _q.requires_grad_(False)

    epoch_sums = {'res_1': 0., 'res_2': 0., 'res_3': 0., 'res_4': 0.,
                  'mse_out': 0., 'mse_phi': 0., 'loss_noslip': 0., 'loss_inlet': 0.}

    is_flow_epoch = END_TO_END or ((not (i % DIV_POR)) and train and (i != 0)) or (i >= PHI_EPOCHS)
    # END_TO_END: раньше одна фаза на весь прогон (res+phi всегда вместе). Теперь
    # две фазы по PHI_EPOCHS: i < PHI_EPOCHS — совместно res+phi (один optimizer_all);
    # i >= PHI_EPOCHS — только res. Вне END_TO_END — как раньше, phi только на
    # отдельной phi-фазе (not is_flow_epoch).
    compute_phi_loss = (not is_flow_epoch) or (END_TO_END and i < PHI_EPOCHS)

    _c12_accum = 1
    if train:
        assert END_TO_END and not SEP_LOS and not _s0_lb["on"]
        assert len(loader) % _c12_accum == 0
    _c12_loss_total = 0.0
    for _c12_micro, (x, phi, out, norm_in, norm_out, center_out, l, s, v_mean, x_label) in enumerate(tqdm(loader)):
        if train:
            assert 0 < x.shape[0] <= B, "Invalid FT batch"
        x, phi, out, norm_in, norm_out, center_out, l, s, v_mean, x_label = \
            x.to('cuda'), phi.to('cuda'), out.to('cuda'), norm_in.to('cuda'), norm_out.to('cuda'), center_out.to('cuda'), l.to('cuda'), s.to('cuda'), v_mean.to('cuda'), x_label.to('cuda')

        _h_x0, _h_out0 = x, out  # точки до аугментации (CLS-лосс)
        if train and (AUGMENT_ROTATION or AUGMENT_PERMUTE or AUGMENT_REFLECT):
            T = torch.eye(3, device=x.device, dtype=x.dtype).unsqueeze(0).repeat(x.shape[0], 1, 1)
            if AUGMENT_ROTATION:
                T = random_rotation_matrices(x.shape[0], x.device, x.dtype) @ T
            if AUGMENT_REFLECT:
                T = random_reflection_matrices(x.shape[0], x.device, x.dtype) @ T
            if AUGMENT_PERMUTE:
                T = random_axis_permutation_matrices(x.shape[0], x.device, x.dtype) @ T

            x, norm_in, norm_out, center_out = apply_orthogonal_transform(T, x, norm_in, norm_out, center_out)
            center_in_aug, center_out_aug = apply_orthogonal_transform(T, out[:, :3], out[:, 3:])
            out = torch.cat((center_in_aug, center_out_aug), dim=-1)

        if train:
            if END_TO_END:
                if _c12_micro % _c12_accum == 0:
                    optimizer_all.zero_grad()
            elif is_flow_epoch:
                optimizer_flow.zero_grad()
            else:
                optimizer_phi.zero_grad()

        _s11.begin_batch((x,phi,out,norm_in,norm_out,center_out,l,s,v_mean,x_label),
                         T if train and (AUGMENT_ROTATION or AUGMENT_PERMUTE or AUGMENT_REFLECT) else None, train)
        out_pred, phi_pred, v1, v2, v3, p, x_grad = ga_pinn(x, out, norm_in, norm_out, center_out, l, s, v_mean, x_label, pinn=bool(is_flow_epoch))

        # loss накапливается по частям вместо перезаписи — иначе END_TO_END
        # phase 2 (is_flow_epoch=True, compute_phi_loss=False, не SOFT_BC) не
        # попадал ни в одну ветку и loss оставался 0 (веса вообще не обучались бы).
        loss = 0
        if is_flow_epoch:
            dv1, dv2, dv3, d2v1, d2v2, d2v3, dp = calc_grad(v1, v2, v3, p, x_grad, div_v_only=True)  # S0: d2v — ниже
            d2v1, d2v2, d2v3 = (_s0_hess_diag(dv1, x_grad), _s0_hess_diag(dv2, x_grad),
                                _s0_hess_diag(dv3, x_grad))  # S0: истинный лапласиан в обучении

            res = calc_res(v1, v2, v3, p, dv1[:, :_BND_END], dv2[:, :_BND_END], dv3[:, :_BND_END], d2v1[:, :_BND_END], d2v2[:, :_BND_END], d2v3[:, :_BND_END], dp[:, :_BND_END], div_v_only=i < PHI_EPOCHS * 0)

            loss_res = _s11.residual_loss(res)  # веса невязок (S0 цикл 6: цель по импульсу в фазе B)
            loss = loss + loss_res
            loss = loss + _s0_rl_w('phi', _h_extra_loss(loss_res, phi_pred, phi, _h_x0, _h_out0, x_label, train, i,
                                        v1, v2, v3, s, v_mean, norm_in))  # S0 цикл 7 S5: λ_phi (без S5 — 1)
            if not res_only_transition_pending:  # S0: доп. точки — только в фазе B
                loss = loss + _h_xpts_term(res, x, out, norm_in, norm_out, center_out, l, s, v_mean,
                                           T if (train and (AUGMENT_ROTATION or AUGMENT_PERMUTE or AUGMENT_REFLECT)) else None,
                                           train, v1, v2, v3, p)
                loss = loss + _s11.extra_physics(res)
                if train:
                    _s58.flux=_early22.loss(res,v1,v2,v3,p,x_grad,dv1,dv2,dv3,dp,i)
                    loss=loss+_s58.flux

        if SOFT_BC:
            # Мягкие Г.У. вместо жёсткой фиксации через phi: прилипание (v=0 на
            # стенках) и профиль скорости на входе (референс = GT phi_w на
            # входе — сеть phi в этом режиме не предсказывает вовсе).
            wall_slice = slice(_BND_START, _BND_START + WALLS_SIZE)
            inlet_slice = slice(_BND_START + WALLS_SIZE, _BND_START + WALLS_SIZE + INLET_SIZE)

            loss_noslip = zero_loss([v1[:, wall_slice] / (
                target_mean_velocity(s[:, wall_slice]) / v_mean[:, wall_slice]), v2[:, wall_slice] / (
                target_mean_velocity(s[:, wall_slice]) / v_mean[:, wall_slice]), v3[:, wall_slice] / (
                target_mean_velocity(s[:, wall_slice]) / v_mean[:, wall_slice])])

            ref_v = phi.unsqueeze(-1) * norm_in[:, inlet_slice]
            v_inlet = torch.cat((v1[:, inlet_slice], v2[:, inlet_slice], v3[:, inlet_slice]), -1) / (
                target_mean_velocity(s[:, inlet_slice]) / v_mean[:, inlet_slice])
            loss_inlet = loss_fcn(v_inlet, ref_v)

            loss = loss * W_RES + loss_noslip * W_BC + loss_inlet * W_BC
        elif compute_phi_loss:
            # ANALYTIC_PHI2: phi_pred[...,1] аналитически выведен из phi_pred[...,0],
            # а не выучен — сравнивать его с GT phi2 незачем, супервизия только phi1.
            loss_phi = loss_fcn(phi_pred[..., 0:1], phi[..., 0:1]) if ANALYTIC_PHI2 else loss_fcn(phi_pred, phi)

            loss = loss * S0_W_RES_A + S0_PHI_ALL * loss_phi  # S0 фаза A: вес невязок (репо: W_RES); phi по всем точкам
            if train:  # S0 фаза A: + λ_A·MSE(phi1, GT) на стенке и входе (упор на ГУ)
                loss = loss + S0_LAM_A * loss_fcn(phi_pred[:, _H_SL_BND, 0:1], phi[:, _H_SL_BND, 0:1])
                loss = loss + S0_LAM_A_WALL * loss_fcn(phi_pred[:, _H_SL_WALL, 0:1], phi[:, _H_SL_WALL, 0:1])  # S0: доп. вес стенки
        # else: END_TO_END phase 2 (i >= PHI_EPOCHS) — loss остаётся только res*W_RES.

        loss = loss + _s0_obj_terms(i, train, v1, v2, v3, phi, phi_pred, s, v_mean, norm_in, norm_out)  # S0 цикл 6
        if train:loss=_s58.compose(loss,res,phi_pred,phi,v1,v2,v3,s,v_mean,norm_in)
        if train:
            if SEP_LOS and not SOFT_BC and is_flow_epoch and compute_phi_loss:
                loss_res.backward(inputs=list(ga_pinn.linear_out_flow.parameters()), retain_graph=True)
                loss_phi.backward(inputs=list(ga_pinn.linear_out_phi.parameters()))
            else:
                _s11.check_loss(loss)
                _c12_loss_total = _c12_loss_total + loss.detach() / _c12_accum
                (loss / _c12_accum).backward()
                assert _c12_accum==1
                _s11.backward_selected_momentum()
                if (_c12_micro + 1) % _c12_accum == 0:
                    _s11.check_gradient(_c12_loss_total)
                    _c12_loss_total = 0.0

        if is_flow_epoch:
            # calc_res возвращает [res1, res2, res3, res4] (x/y/z-импульс, несжимаемость)
            # при div_v_only=False, и [res4] при div_v_only=True — несжимаемость всегда
            # последняя, поэтому res[-1], а не res[0].
            epoch_sums['res_4'] += mse_zero_loss(res[-1].detach().cpu()).item()
            if i >= PHI_EPOCHS * 0:
                epoch_sums['res_1'] += mse_zero_loss(res[0].detach().cpu()).item()
                epoch_sums['res_2'] += mse_zero_loss(res[1].detach().cpu()).item()
                epoch_sums['res_3'] += mse_zero_loss(res[2].detach().cpu()).item()
        if SOFT_BC:
            epoch_sums['loss_noslip'] += loss_noslip.detach().cpu().item()
            epoch_sums['loss_inlet'] += loss_inlet.detach().cpu().item()
        elif compute_phi_loss:
            epoch_sums['mse_phi'] += loss_phi.detach().cpu().item()

        if train:
            if END_TO_END:
                if _s0_lb['on']:   # S0 цикл 6: L-BFGS-финиш — шаг раз в эпоху по фиксированному набору
                    _s0_lbfgs_step(i)
                else:
                    if (_c12_micro + 1) % _c12_accum == 0:
                        optimizer_all.step()
            elif is_flow_epoch:
                optimizer_flow.step()
            else:
                optimizer_phi.step()
        if not train:  # S0 FT: граф батча валидации освобождается до следующего батча (метрики те же)
            out_pred = phi_pred = v1 = v2 = v3 = p = x_grad = loss = res = loss_res = loss_phi = None
            dv1 = dv2 = dv3 = d2v1 = d2v2 = d2v3 = dp = loss_noslip = loss_inlet = None

    if _s0_req is not None:   # S0 mem_opt: флаги обучения восстанавливаются
        for _n, _q in ga_pinn.named_parameters():
            _q.requires_grad_(_s0_req[_n])
    return epoch_sums, is_flow_epoch, compute_phi_loss

def run_phase_b_noh22(loader, i, train):
    """Проход по одному loader'у: forward/residuals для каждого батча.

    При train=False веса не обновляются (нет zero_grad/backward/step),
    но autograd-граф по x всё равно нужен calc_grad для residual-лоссов.
    """
    ga_pinn.train() if train else ga_pinn.eval()
    _s0_req = None if train else {_n: _q.requires_grad for _n, _q in ga_pinn.named_parameters()}  # S0 mem_opt
    if _s0_req is not None:
        for _q in ga_pinn.parameters():
            _q.requires_grad_(False)

    epoch_sums = {'res_1': 0., 'res_2': 0., 'res_3': 0., 'res_4': 0.,
                  'mse_out': 0., 'mse_phi': 0., 'loss_noslip': 0., 'loss_inlet': 0.}

    is_flow_epoch = END_TO_END or ((not (i % DIV_POR)) and train and (i != 0)) or (i >= PHI_EPOCHS)
    # END_TO_END: раньше одна фаза на весь прогон (res+phi всегда вместе). Теперь
    # две фазы по PHI_EPOCHS: i < PHI_EPOCHS — совместно res+phi (один optimizer_all);
    # i >= PHI_EPOCHS — только res. Вне END_TO_END — как раньше, phi только на
    # отдельной phi-фазе (not is_flow_epoch).
    compute_phi_loss = (not is_flow_epoch) or (END_TO_END and i < PHI_EPOCHS)

    _c12_accum = 1
    if train:
        assert END_TO_END and not SEP_LOS and not _s0_lb["on"]
        assert len(loader) % _c12_accum == 0
    _c12_loss_total = 0.0
    for _c12_micro, (x, phi, out, norm_in, norm_out, center_out, l, s, v_mean, x_label) in enumerate(tqdm(loader)):
        if train:
            assert 0 < x.shape[0] <= B, "Invalid FT batch"
        x, phi, out, norm_in, norm_out, center_out, l, s, v_mean, x_label = \
            x.to('cuda'), phi.to('cuda'), out.to('cuda'), norm_in.to('cuda'), norm_out.to('cuda'), center_out.to('cuda'), l.to('cuda'), s.to('cuda'), v_mean.to('cuda'), x_label.to('cuda')

        _h_x0, _h_out0 = x, out  # точки до аугментации (CLS-лосс)
        if train and (AUGMENT_ROTATION or AUGMENT_PERMUTE or AUGMENT_REFLECT):
            T = torch.eye(3, device=x.device, dtype=x.dtype).unsqueeze(0).repeat(x.shape[0], 1, 1)
            if AUGMENT_ROTATION:
                T = random_rotation_matrices(x.shape[0], x.device, x.dtype) @ T
            if AUGMENT_REFLECT:
                T = random_reflection_matrices(x.shape[0], x.device, x.dtype) @ T
            if AUGMENT_PERMUTE:
                T = random_axis_permutation_matrices(x.shape[0], x.device, x.dtype) @ T

            x, norm_in, norm_out, center_out = apply_orthogonal_transform(T, x, norm_in, norm_out, center_out)
            center_in_aug, center_out_aug = apply_orthogonal_transform(T, out[:, :3], out[:, 3:])
            out = torch.cat((center_in_aug, center_out_aug), dim=-1)

        if train:
            if END_TO_END:
                if _c12_micro % _c12_accum == 0:
                    optimizer_all.zero_grad()
            elif is_flow_epoch:
                optimizer_flow.zero_grad()
            else:
                optimizer_phi.zero_grad()

        _s11.begin_batch((x,phi,out,norm_in,norm_out,center_out,l,s,v_mean,x_label),
                         T if train and (AUGMENT_ROTATION or AUGMENT_PERMUTE or AUGMENT_REFLECT) else None, train)
        out_pred, phi_pred, v1, v2, v3, p, x_grad = ga_pinn(x, out, norm_in, norm_out, center_out, l, s, v_mean, x_label, pinn=bool(is_flow_epoch))

        # loss накапливается по частям вместо перезаписи — иначе END_TO_END
        # phase 2 (is_flow_epoch=True, compute_phi_loss=False, не SOFT_BC) не
        # попадал ни в одну ветку и loss оставался 0 (веса вообще не обучались бы).
        loss = 0
        if is_flow_epoch:
            dv1, dv2, dv3, d2v1, d2v2, d2v3, dp = calc_grad(v1, v2, v3, p, x_grad, div_v_only=True)  # S0: d2v — ниже
            d2v1, d2v2, d2v3 = (_s0_hess_diag(dv1, x_grad), _s0_hess_diag(dv2, x_grad),
                                _s0_hess_diag(dv3, x_grad))  # S0: истинный лапласиан в обучении

            res = calc_res(v1, v2, v3, p, dv1[:, :_BND_END], dv2[:, :_BND_END], dv3[:, :_BND_END], d2v1[:, :_BND_END], d2v2[:, :_BND_END], d2v3[:, :_BND_END], dp[:, :_BND_END], div_v_only=i < PHI_EPOCHS * 0)

            loss_res = _s11.residual_loss(res)  # веса невязок (S0 цикл 6: цель по импульсу в фазе B)
            loss = loss + loss_res
            loss = loss + _s0_rl_w('phi', _h_extra_loss(loss_res, phi_pred, phi, _h_x0, _h_out0, x_label, train, i,
                                        v1, v2, v3, s, v_mean, norm_in))  # S0 цикл 7 S5: λ_phi (без S5 — 1)
            if not res_only_transition_pending:  # S0: доп. точки — только в фазе B
                loss = loss + _h_xpts_term(res, x, out, norm_in, norm_out, center_out, l, s, v_mean,
                                           T if (train and (AUGMENT_ROTATION or AUGMENT_PERMUTE or AUGMENT_REFLECT)) else None,
                                           train, v1, v2, v3, p)
                loss = loss + _s11.extra_physics(res)
                if train:
                    _s58.flux=loss.new_zeros(())  # H22 disabled
                    loss=loss+_s58.flux

        if SOFT_BC:
            # Мягкие Г.У. вместо жёсткой фиксации через phi: прилипание (v=0 на
            # стенках) и профиль скорости на входе (референс = GT phi_w на
            # входе — сеть phi в этом режиме не предсказывает вовсе).
            wall_slice = slice(_BND_START, _BND_START + WALLS_SIZE)
            inlet_slice = slice(_BND_START + WALLS_SIZE, _BND_START + WALLS_SIZE + INLET_SIZE)

            loss_noslip = zero_loss([v1[:, wall_slice] / (
                target_mean_velocity(s[:, wall_slice]) / v_mean[:, wall_slice]), v2[:, wall_slice] / (
                target_mean_velocity(s[:, wall_slice]) / v_mean[:, wall_slice]), v3[:, wall_slice] / (
                target_mean_velocity(s[:, wall_slice]) / v_mean[:, wall_slice])])

            ref_v = phi.unsqueeze(-1) * norm_in[:, inlet_slice]
            v_inlet = torch.cat((v1[:, inlet_slice], v2[:, inlet_slice], v3[:, inlet_slice]), -1) / (
                target_mean_velocity(s[:, inlet_slice]) / v_mean[:, inlet_slice])
            loss_inlet = loss_fcn(v_inlet, ref_v)

            loss = loss * W_RES + loss_noslip * W_BC + loss_inlet * W_BC
        elif compute_phi_loss:
            # ANALYTIC_PHI2: phi_pred[...,1] аналитически выведен из phi_pred[...,0],
            # а не выучен — сравнивать его с GT phi2 незачем, супервизия только phi1.
            loss_phi = loss_fcn(phi_pred[..., 0:1], phi[..., 0:1]) if ANALYTIC_PHI2 else loss_fcn(phi_pred, phi)

            loss = loss * S0_W_RES_A + S0_PHI_ALL * loss_phi  # S0 фаза A: вес невязок (репо: W_RES); phi по всем точкам
            if train:  # S0 фаза A: + λ_A·MSE(phi1, GT) на стенке и входе (упор на ГУ)
                loss = loss + S0_LAM_A * loss_fcn(phi_pred[:, _H_SL_BND, 0:1], phi[:, _H_SL_BND, 0:1])
                loss = loss + S0_LAM_A_WALL * loss_fcn(phi_pred[:, _H_SL_WALL, 0:1], phi[:, _H_SL_WALL, 0:1])  # S0: доп. вес стенки
        # else: END_TO_END phase 2 (i >= PHI_EPOCHS) — loss остаётся только res*W_RES.

        loss = loss + _s0_obj_terms(i, train, v1, v2, v3, phi, phi_pred, s, v_mean, norm_in, norm_out)  # S0 цикл 6
        if train:loss=_s58.compose(loss,res,phi_pred,phi,v1,v2,v3,s,v_mean,norm_in)
        if train:
            if SEP_LOS and not SOFT_BC and is_flow_epoch and compute_phi_loss:
                loss_res.backward(inputs=list(ga_pinn.linear_out_flow.parameters()), retain_graph=True)
                loss_phi.backward(inputs=list(ga_pinn.linear_out_phi.parameters()))
            else:
                _s11.check_loss(loss)
                _c12_loss_total = _c12_loss_total + loss.detach() / _c12_accum
                (loss / _c12_accum).backward()
                assert _c12_accum==1
                _s11.backward_selected_momentum()
                if (_c12_micro + 1) % _c12_accum == 0:
                    _s11.check_gradient(_c12_loss_total)
                    _c12_loss_total = 0.0

        if is_flow_epoch:
            # calc_res возвращает [res1, res2, res3, res4] (x/y/z-импульс, несжимаемость)
            # при div_v_only=False, и [res4] при div_v_only=True — несжимаемость всегда
            # последняя, поэтому res[-1], а не res[0].
            epoch_sums['res_4'] += mse_zero_loss(res[-1].detach().cpu()).item()
            if i >= PHI_EPOCHS * 0:
                epoch_sums['res_1'] += mse_zero_loss(res[0].detach().cpu()).item()
                epoch_sums['res_2'] += mse_zero_loss(res[1].detach().cpu()).item()
                epoch_sums['res_3'] += mse_zero_loss(res[2].detach().cpu()).item()
        if SOFT_BC:
            epoch_sums['loss_noslip'] += loss_noslip.detach().cpu().item()
            epoch_sums['loss_inlet'] += loss_inlet.detach().cpu().item()
        elif compute_phi_loss:
            epoch_sums['mse_phi'] += loss_phi.detach().cpu().item()

        if train:
            if END_TO_END:
                if _s0_lb['on']:   # S0 цикл 6: L-BFGS-финиш — шаг раз в эпоху по фиксированному набору
                    _s0_lbfgs_step(i)
                else:
                    if (_c12_micro + 1) % _c12_accum == 0:
                        optimizer_all.step()
            elif is_flow_epoch:
                optimizer_flow.step()
            else:
                optimizer_phi.step()
        if not train:  # S0 FT: граф батча валидации освобождается до следующего батча (метрики те же)
            out_pred = phi_pred = v1 = v2 = v3 = p = x_grad = loss = res = loss_res = loss_phi = None
            dv1 = dv2 = dv3 = d2v1 = d2v2 = d2v3 = dp = loss_noslip = loss_inlet = None

    if _s0_req is not None:   # S0 mem_opt: флаги обучения восстанавливаются
        for _n, _q in ga_pinn.named_parameters():
            _q.requires_grad_(_s0_req[_n])
    return epoch_sums, is_flow_epoch, compute_phi_loss

class Stage11Runtime:
    def generator(self,device,purpose):
            key=(str(device),purpose)
            if key not in self.generators:
                seed={'momentum':20261102,'momentum_choice':20261103,'symmetry':20261107}[purpose]
                self.generators[key]=torch.Generator(device=device).manual_seed(seed)
            return self.generators[key]
    def begin_batch(self,batch,T,train):
            self.batch=batch;self.T=T;self.training=train
    def pressure(self,xg,out,ni,no,co,l,s,vm):
            n=xg.shape[1];cn=xg/(2*l)
            inp=torch.cat((self.model._h_cls.expand(-1,n,-1),cn,out[:,None].expand(-1,n,-1),
                           self.g['_s0_geo'](s.expand(-1,n,-1),l.expand(-1,n,-1))),-1)
            raw=self.model.stage11_pressure(inp)[...,3:4]
            return raw*((cn-co)*no).sum(-1,keepdim=True)*(140*self.g['target_mean_velocity'](s))
    def forward(self,x,out,ni,no,co,l,s,vm,xl,pinn=False):
            # The shared technical fix keeps the actual physical forward path for both flags.
            result=self.original_forward(x,out,ni,no,co,l,s,vm,xl,pinn=True)
            if hasattr(self.model,'stage11_pressure'):
                a,b,v1,v2,v3,p,xg=result;n=v1.shape[1]
                p=self.pressure(xg[:,:n],out,ni[:,:n],no[:,:n],co[:,:n],l[:,:n],s[:,:n],vm[:,:n])
                return a,b,v1,v2,v3,p,xg
            return result
    def heads(self,xe,out,ni,no,co,l,s,vm):
            v1,v2,v3,p,xg=self.original_heads(xe,out,ni,no,co,l,s,vm)
            if hasattr(self.model,'stage11_pressure'):p=self.pressure(xg,out,ni,no,co,l,s,vm)
            return v1,v2,v3,p,xg
    def arguments(self):
            x,phi,out,ni,no,co,l,s,vm,xl=self.batch
            return out,ni[:,:1],no[:,:1],co[:,:1],l[:,:1],s[:,:1],vm[:,:1]
    def residuals_at(self,points,score=False,div_only=False):
            # Scores are detached: partition candidate points, retain one selection over all2000.
            if score and points.shape[1]>128:
                rows=[self.residuals_at(points[:,j:j+128],score=True,div_only=div_only) for j in range(0,points.shape[1],128)]
                return torch.cat(rows,dim=1) if div_only else [torch.cat([r[k] for r in rows],dim=1) for k in range(4)]
            v1,v2,v3,p,xg=self.heads(points,*self.arguments())
            dv=[torch.autograd.grad(v.sum(),xg,create_graph=not(score and div_only),retain_graph=True)[0] for v in (v1,v2,v3)]
            if div_only:
                div=sum(d[...,j:j+1] for j,d in enumerate(dv))
                return div.detach() if score else div
            dp=torch.autograd.grad(p.sum(),xg,create_graph=not score,retain_graph=True)[0]
            d2=[torch.stack([torch.autograd.grad(d[...,j].sum(),xg,create_graph=not score,retain_graph=True)[0][...,j]
                             for j in range(3)],-1) for d in dv]
            res=self.g['calc_res'](v1,v2,v3,p,*dv,*d2,dp,div_v_only=False)
            return [r.detach() for r in res] if score else res
    def interior(self,count,purpose='momentum',generator_override=None):
            ds=self.g['dataset_train'];B=self.batch[0].shape[0]
            ids=[ix for oid,ix in self.g['_h_seen'] if oid==id(ds)][-B:]
            assert len(ids)==B
            points=[]
            for ix in ids:
                pool=ds.data[ix%len(ds.data)]['x_dict']['interior'][:100000]
                generator=generator_override(pool.device) if generator_override else self.generator(pool.device,purpose)
                indices=(torch.randint(len(pool),(count,),device=pool.device,generator=generator) if generator_override else
                         torch.randperm(len(pool),device=pool.device,generator=generator)[:count])
                assert len(indices)==count
                points.append(pool[indices])
            xe=torch.stack(points).to(self.batch[0])
            if self.T is not None:xe=xe@self.T.transpose(-1,-2)
            return xe
    def momentum_extra(self,res):
            if not self.training or self.mode not in ('MOM_U500','MOM_RAD500','RAD_VBC'):return 0.
            K=500;adaptive=self.mode!='MOM_U500'
            points=self.interior(2000 if adaptive else K)
            if adaptive:
                if not getattr(self,'ft63_chunk_verified',False):
                    reference=self.residuals_at(points[:,:16],score=True)
                    pieces=[self.residuals_at(points[:,j:j+8],score=True) for j in (0,8)]
                    for k in range(4):
                        got=torch.cat([r[k] for r in pieces],dim=1);ref=reference[k]
                        error=(got-ref).double();rms=ref.double().square().mean().sqrt().clamp_min(1e-12)
                        rel_l2=float(error.square().mean().sqrt()/rms)
                        max_rel=float(error.abs().max()/ref.double().abs().max().clamp_min(1e-12))
                        print('FT67_RAD_SCORE_PARITY',k,rel_l2,max_rel,flush=True)
                        assert torch.isfinite(got).all() and rel_l2<1e-4 and max_rel<3e-4,('RAD score chunk parity',k,rel_l2,max_rel)
                    self.ft63_chunk_verified=True
                    print('FT63_RAD_SCORE_CHUNK_PARITY_OK chunk128 candidates2000 selected500 batch32',flush=True)
                score=stage11_momentum_score(self.residuals_at(points,score=True)).square()
                if not torch.isfinite(score).all():raise RuntimeError('Non-finite momentum RAD score')
                probability=score/score.mean(1,keepdim=True).clamp_min(1e-30)+1
                indices=torch.multinomial(probability,K,replacement=False,generator=self.generator(points.device,'momentum_choice'))
                points=points.gather(1,indices[...,None].expand(-1,-1,3))
            extra=self.residuals_at(points,score=True)
            n=self.g['INTERIOR_SIZE'];factor=n/res[0].shape[1]*K/(n+K)
            self.ft63_pending_momentum=(points,factor*self.g['H_W_MOM']/4,sum(q.square().mean() for q in extra[:3]).detach())
            return factor*self.g['H_W_MOM']/4*sum(extra[j].square().mean()-res[j][:,:n].square().mean() for j in range(3))
    def backward_selected_momentum(self):
            assert self.g['_s58'].kind=='COMBINED' and not self.model._h_cls.requires_grad
            points,factor,expected=self.ft63_pending_momentum
            total=points.new_zeros(())
            for part in points.split(64,dim=1):
                extra=self.residuals_at(part)
                value=factor*(part.shape[1]/points.shape[1])*sum(q.square().mean() for q in extra[:3])
                assert torch.isfinite(value)
                (value*self.ft67_momentum_multiplier).backward()
                total=total+value.detach()
                del extra,value
            assert torch.allclose(total,factor*expected,rtol=1e-4,atol=1e-5), 'Selected RAD score/backward value mismatch'
            self.ft63_pending_momentum=None
            self.memory_witness=dict(batch=int(points.shape[0]),candidates=2000,selected=500,score_chunk=128,backward_chunk=64,single_optimizer_step=True,pressure_gradient_active=True,combined_chain_rule=True,momentum_multiplier=self.ft67_momentum_multiplier)
    def selected_momentum_grads(self,params):
            assert not self.model._h_cls.requires_grad
            points,factor,expected=self.ft63_pending_momentum
            sums=[None]*len(params)
            for part in points.split(64,dim=1):
                residuals=self.residuals_at(part)
                value=factor*(part.shape[1]/points.shape[1])*sum(q.square().mean() for q in residuals[:3])
                grads=torch.autograd.grad(value,params,allow_unused=True)
                for j,g in enumerate(grads):
                    if g is not None:sums[j]=g.detach() if sums[j] is None else sums[j]+g.detach()
                del residuals,value,grads
            return sums
    def residual_loss(self,res):
            if self.mode!='GEO_ND' or not self.training:return self.original_residual(res)
            U=self.g['target_mean_velocity'](self.batch[7][:,:1]);L=2*self.batch[6][:,:1]
            _,_,m,d=stage11_moments(res,U,L)
            return (self.g['H_W_MOM']*self.calibration['Cm']*m+self.g['H_W_CONT']*self.calibration['Cd']*d)/4
    def extra_physics(self,res):
            if not self.training:return 0.
            extra=self.momentum_extra(res)
            if self.mode=='FIELD_SYM':extra=extra+self.calibration['lambda_sym']*self.symmetry()
            return extra
    def calibrate(self):
            """Ten physics batches; no updates; restore sampling, caches, modes and RNG afterwards."""
            g=self.g;saved=self.rng_state();oldbatch=self.batch;oldT=getattr(self,'T',None);oldtraining=self.training
            oldcls=getattr(self.model,'_h_cls',None);oldmode=self.model.training
            seen={k:list(g[k]) for k in ('_h_seen','_s0_seen') if k in g}
            parts={k:copy.deepcopy(g[k]) for k in ('_h_parts','_s0_op') if k in g}
            acc={'m':[],'d':[],'nm':[],'nd':[],'sym':[],'pde':[],'loss':[],'grad':[]}
            try:
                torch.manual_seed(20261108 if self.mode=='GEO_ND' else 20261107)
                self.model.train();device=next(self.model.parameters()).device
                while len(acc['m'])<10:
                    for raw in g['loader_train']:
                        x,phi,out,ni,no,co,l,s,vm,xl=[t.to(device) for t in raw]
                        T=None
                        if self.mode=='FIELD_SYM':x,out,ni,no,co,T=stage11_augment(g,x,out,ni,no,co)
                        else:x,out,ni,no,co=g['_h_augment'](x,out,ni,no,co)
                        self.begin_batch((x,phi,out,ni,no,co,l,s,vm,xl),T,False)
                        _,ph,v1,v2,v3,p,xg=self.model(x,out,ni,no,co,l,s,vm,xl,pinn=True)
                        res=self.residuals_at(x[:,:g['_BND_END']])
                        U=g['target_mean_velocity'](s[:,:1]);L=2*l[:,:1]
                        m,d,nm,nd=stage11_moments(res,U,L)
                        for key,value in zip(('m','d','nm','nd'),(m,d,nm,nd)):acc[key].append(float(value.detach()))
                        pde=self.original_residual(res);acc['pde'].append(float(pde.detach()))
                        anchor=self.original_extra(pde,ph,phi,x,out,xl,True,35000,v1,v2,v3,s,vm,ni)
                        objective=g['_s0_obj_terms'](35000,True,v1,v2,v3,phi,ph,s,vm,ni,no,upd=False)
                        total=pde+anchor+objective
                        params=[q for q in self.model.parameters() if q.requires_grad]
                        gradients=torch.autograd.grad(total,params,allow_unused=True,retain_graph=self.mode=='FIELD_SYM')
                        acc['loss'].append(float(total.detach()));acc['grad'].append(float(torch.sqrt(sum(q.detach().square().sum() for q in gradients if q is not None))))
                        if self.mode=='FIELD_SYM':acc['sym'].append(float(self.symmetry().detach()))
                        if len(acc['m'])==10:break
                mean=lambda key:sum(acc[key])/len(acc[key])
                self.calibration={'Cm':mean('m')/max(mean('nm'),1e-30),'Cd':mean('d')/max(mean('nd'),1e-30),
                                  'loss_P99':float(np.quantile(acc['loss'],.99)),'grad_P99':float(np.quantile(acc['grad'],.99))}
                if self.mode=='FIELD_SYM':
                    if mean('sym')<=1e-12:raise RuntimeError('Symmetry calibration is nearly zero')
                    self.calibration['lambda_sym']=.05*mean('pde')/mean('sym')
                assert all(math.isfinite(v) and v>0 for v in self.calibration.values())
                Path(g['H_OUT'],'stage11_calibration.json').write_text(json.dumps(self.calibration,indent=2),encoding='utf-8')
            finally:
                self.restore_rng(saved);self.batch=oldbatch;self.T=oldT;self.training=oldtraining
                self.model.train(oldmode)
                if oldcls is not None:self.model._h_cls=oldcls
                for key,value in seen.items():g[key][:]=value
                for key,value in parts.items():g[key].clear();g[key].update(value)
    def check_loss(self,loss):
            if not torch.isfinite(loss):raise RuntimeError('Non-finite stage11 loss before backward')
    def check_gradient(self,loss):
            squares=[]
            for group in self.g['optimizer_all'].param_groups:
                for param in group['params']:
                    if param.grad is not None:
                        if not torch.isfinite(param.grad).all():raise RuntimeError('Non-finite gradient before optimizer.step')
                        squares.append(param.grad.detach().square().sum())
            if not squares:raise RuntimeError('No trainable gradients before optimizer.step')
            norm=float(torch.sqrt(sum(squares)))
            exploded=float(loss.detach())>10000*self.calibration['loss_P99'] and norm>1000*self.calibration['grad_P99']
            self.explosions=self.explosions+1 if exploded else 0
            if self.explosions>=3:raise RuntimeError('Three consecutive physical loss/gradient explosions')
            self.step_count+=1
    def rng_state(self):
            auxiliary={}
            for key,value in self.g.items():
                if isinstance(value,dict) and value and all(isinstance(v,torch.Generator) for v in value.values()):
                    auxiliary[key]={k:v.get_state() for k,v in value.items()}
            return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if next(self.model.parameters()).device.type=='cuda' else [],
                        python=random.getstate(),numpy=np.random.get_state(),
                        own={k:v.get_state() for k,v in self.generators.items()},auxiliary=auxiliary)
    def restore_rng(self,state):
            torch.set_rng_state(state['cpu'])
            if state['cuda']:torch.cuda.set_rng_state_all(state['cuda'])
            random.setstate(state['python']);np.random.set_state(state['numpy'])
            self.generators.clear()
            for (device,purpose),value in state['own'].items():self.generator(device,purpose).set_state(value)
            for key,values in state['auxiliary'].items():
                for device,value in values.items():
                    self.g[key][device]=torch.Generator(device=device).set_state(value)


def backward_base(self):
        assert self.g['_s58'].kind=='BASE' and not self.model._h_cls.requires_grad
        points,factor,expected=self.ft63_pending_momentum
        total=points.new_zeros(())
        for part in points.split(64,dim=1):
            extra=self.residuals_at(part)
            value=factor*(part.shape[1]/points.shape[1])*sum(q.square().mean() for q in extra[:3])
            assert torch.isfinite(value)
            value.backward()
            total=total+value.detach()
            del extra,value
        assert torch.allclose(total,factor*expected,rtol=1e-4,atol=1e-5), 'Selected RAD score/backward value mismatch'
        self.ft63_pending_momentum=None
        self.memory_witness=dict(batch=int(points.shape[0]),candidates=2000,selected=500,score_chunk=128,backward_chunk=64,single_optimizer_step=True,pressure_gradient_active=True)

class SixTermObjective:
    names=('momentum','div','phi_wall','phi_inlet','balance','wall_flux')
    def __init__(self,g,rt,h22,kind):
        assert kind in ('BASE','GRAD','CAPU','COMBINED')
        self.g,self.rt,self.h22,self.kind=g,rt,h22,kind
        self.epoch=9200;self.mult=np.ones(6);self.grad_ema=None
        self.lam=np.ones(6);self.mu=np.zeros(6);self.v=np.zeros(6);self.previous=None
        self.records=[];self.norm_records=[];self.momrad=0.;self.divrad=0.;self.balance=0.;self.flux=0.
        self.params=[p for n,p in rt.model.named_parameters() if p.requires_grad and not n.startswith(('stage11_pressure.','stage26_log_gain'))]
        self.state=dict(kind=kind,source_epoch=9200,target_epoch=g['H_END'],H22_alpha=10000.,momentum=21.,div=2.5,direct_BC=False,div_SHARP=True,
                        terms=list(self.names),gradient_update_every=50,gradient_EMA=.9,CAPU_zeta=.99,CAPU_omega=.999,CAPU_eta=.01,
                        CAPU_reference='https://arxiv.org/abs/2508.15695',CAPU_constraint='weighted mean squared errors / fixed source R0; target zero',
                        CAPU_implementation='six BASE terms; lambda=1, mu=0 initially; conditional CAPU updates; same SOAP',CAPU_neutral_initialization=True,combination='sum w_i * R0 * (lambda_i*c_i + 0.5*mu_i*c_i^2); c_i=L_i/R0; GRAD norms of raw weighted L_i; CAPU trigger excludes w_i',gradient_updates=0,pressure_gradient_active=True,CFD_training=False,updates=0)
        g['_s0']['stage58']=self.state
        for obj,name,key in [(rt,'momentum_extra','momrad'),(g,'_h_xpts_term','divrad'),(g,'_s0_obj_terms','balance')]:
            native=obj[name] if isinstance(obj,dict) else getattr(obj,name)
            def wrap(*args,_native=native,_key=key,**kwargs):
                val=_native(*args,**kwargs);setattr(self,_key,val);return val
            if isinstance(obj,dict):obj[name]=wrap
            else:setattr(obj,name,wrap)
        original=g['do_train']
        def train(epoch):
            self.epoch=epoch;self.records=[];self.norm_records=[]
            result=original(epoch);self.finish();return result
        g['do_train']=train
        self.persist()

    def persist(self):
        self.state.update(epoch=self.epoch+1,multipliers=self.mult.tolist(),gradient_ema=None if self.grad_ema is None else self.grad_ema.tolist(),
                          lambdas=self.lam.tolist(),penalties=self.mu.tolist(),constraint_square_ema=self.v.tolist(),previous_augmented_loss=self.previous)

    def compose(self,total,res,pp,phi,v1,v2,v3,s,vm,ni):
        g=self.g
        mom=21./4*sum(q.square().mean() for q in res[:3])+self.momrad
        div=2.5/4*res[3].square().mean()+self.divrad
        sw,si=g['_H_SL_WALL'],g['_H_SL_IN'];nw=pp[:,sw,0:1].numel();nn=pp[:,si,0:1].numel()
        R=float(g['_h_norm']['_res0']);D=float(g['_h_norm']['phi_bnd'])
        pw=R*.2*nw/(nw+nn)*(pp[:,sw,0:1]-phi[:,sw,0:1]).square().mean()/D
        pi=R*.125*nn/(nw+nn)*(pp[:,si,0:1]-phi[:,si,0:1]).square().mean()/D
        vals=[mom,div,pw,pi,self.balance,self.flux]
        terms=torch.stack([q if torch.is_tensor(q) else total.new_tensor(q) for q in vals])
        assert bool(torch.isfinite(terms).all()) and bool((terms>=-1e-5).all()),terms.detach()
        assert torch.allclose(terms.sum().detach(),total.detach(),rtol=3e-5,atol=1e-5),(terms.detach(),total.detach())
        if self.kind in ('GRAD','COMBINED') and (self.epoch-9200)%50==0:
            norms=[]
            for index,val in enumerate(terms):
                grads=list(torch.autograd.grad(val,self.params,allow_unused=True,retain_graph=True)) if val.requires_grad else [None]*len(self.params)
                if index==0 and hasattr(self.rt,'selected_momentum_grads'):
                    deferred=self.rt.selected_momentum_grads(self.params)
                    grads=[b if a is None else a if b is None else a+b for a,b in zip(grads,deferred)]
                norms.append(math.sqrt(sum(float(a.detach().double().square().sum()) for a in grads if a is not None)))
            self.norm_records.append(norms)
        if self.kind=='BASE':out=total
        elif self.kind=='GRAD':out=(terms*terms.new_tensor(self.mult)).sum()
        else:
            # Exactly the six BASE terms; neutral initialization preserves BASE gradients.
            constraints=terms/R
            assert len(self.lam)==len(self.mu)==len(self.v)==6
            contributions=R*(constraints*constraints.new_tensor(self.lam)+.5*constraints.square()*constraints.new_tensor(self.mu))
            unbalanced=contributions.sum()
            out=(contributions*constraints.new_tensor(self.mult)).sum() if self.kind=='COMBINED' else unbalanced
            self.rt.ft67_momentum_multiplier=float((constraints.new_tensor(self.mult[0])*(self.lam[0]+self.mu[0]*constraints[0])).detach()) if self.kind=='COMBINED' else 1.
            self.records.append((constraints.detach().cpu().numpy(),float(unbalanced.detach())))
        if not bool(torch.isfinite(out)):raise RuntimeError('C58 nonfinite objective')
        self.state['last_raw_terms']={k:float(v.detach()) for k,v in zip(self.names,terms)}
        self.state['last_objective']=float(out.detach());return out

    def finish(self):
        if self.kind in ('GRAD','COMBINED') and self.norm_records:
            norms=np.mean(self.norm_records,axis=0)
            if not np.isfinite(norms).all():raise RuntimeError('Nonfinite gradient norms')
            self.grad_ema=norms if self.grad_ema is None else .9*self.grad_ema+.1*norms
            target=np.exp(np.log(np.maximum(self.grad_ema,1e-12)).mean())
            ratios=target/np.maximum(self.grad_ema,1e-12);ratios[norms<1e-12]=1.
            self.mult=np.clip(ratios,[.75,.75,1.,1.,.75,1.],[1.5,1.5,2.,2.,1.5,2.]);self.state['gradient_updates']=self.state.get('gradient_updates',0)+1
        if self.kind in ('CAPU','COMBINED') and self.records:
            c=np.mean([r[0] for r in self.records],axis=0);loss=float(np.mean([r[1] for r in self.records]))
            self.v=.99*self.v+.01*c*c
            if self.previous is not None and loss>=.999*self.previous:
                self.lam=self.lam+self.mu*c
                self.mu=np.maximum(self.mu,.01/np.sqrt(self.v+1e-16));self.state['updates']+=1
            self.previous=loss;self.state['last_constraints']=c.tolist()
            if not all(np.isfinite(a).all() for a in (self.lam,self.mu,self.v)):raise RuntimeError('Nonfinite CAPU state')
        self.persist()
        if (self.epoch+1)%50==0 or self.epoch<9202:
            for k,v in self.state['last_raw_terms'].items():self.g['logger'].report_scalar('C58 raw weighted terms',k,v,iteration=self.epoch+1)
            a=self.mult if self.kind in ('GRAD','COMBINED') else self.lam
            for j,v in enumerate(a):self.g['logger'].report_scalar('C58 adaptive',str(j),float(v),iteration=self.epoch+1)
        self.records=[];self.norm_records=[]

class FiveTermObjective:
    names=('momentum','div','phi_wall','phi_inlet','balance')
    def __init__(self,g,rt,h22,kind):
        assert kind in ('BASE','GRAD','CAPU','COMBINED')
        self.g,self.rt,self.h22,self.kind=g,rt,h22,kind
        self.epoch=9200;self.mult=np.ones(5);self.grad_ema=None
        self.lam=np.ones(5);self.mu=np.zeros(5);self.v=np.zeros(5);self.previous=None
        self.records=[];self.norm_records=[];self.momrad=0.;self.divrad=0.;self.balance=0.;self.flux=0.
        self.params=[p for n,p in rt.model.named_parameters() if p.requires_grad and not n.startswith(('stage11_pressure.','stage26_log_gain'))]
        self.state=dict(kind=kind,source_epoch=9200,target_epoch=g['H_END'],H22_alpha=0.,momentum=21.,div=2.5,direct_BC=False,div_SHARP=True,
                        terms=list(self.names),gradient_update_every=50,gradient_EMA=.9,CAPU_zeta=.99,CAPU_omega=.999,CAPU_eta=.01,
                        CAPU_reference='https://arxiv.org/abs/2508.15695',CAPU_constraint='weighted mean squared errors / fixed source R0; target zero',
                        CAPU_implementation='five BASE terms (H22 removed); lambda=1, mu=0 initially; conditional CAPU updates; same SOAP',CAPU_neutral_initialization=True,combination='sum w_i * R0 * (lambda_i*c_i + 0.5*mu_i*c_i^2); c_i=L_i/R0; GRAD norms of raw weighted L_i; CAPU trigger excludes w_i',gradient_updates=0,pressure_gradient_active=True,CFD_training=False,updates=0)
        g['_s0']['stage58']=self.state
        for obj,name,key in [(rt,'momentum_extra','momrad'),(g,'_h_xpts_term','divrad'),(g,'_s0_obj_terms','balance')]:
            native=obj[name] if isinstance(obj,dict) else getattr(obj,name)
            def wrap(*args,_native=native,_key=key,**kwargs):
                val=_native(*args,**kwargs);setattr(self,_key,val);return val
            if isinstance(obj,dict):obj[name]=wrap
            else:setattr(obj,name,wrap)
        original=g['do_train']
        def train(epoch):
            self.epoch=epoch;self.records=[];self.norm_records=[]
            result=original(epoch);self.finish();return result
        g['do_train']=train
        self.persist()

    def persist(self):
        self.state.update(epoch=self.epoch+1,multipliers=self.mult.tolist(),gradient_ema=None if self.grad_ema is None else self.grad_ema.tolist(),
                          lambdas=self.lam.tolist(),penalties=self.mu.tolist(),constraint_square_ema=self.v.tolist(),previous_augmented_loss=self.previous)

    def compose(self,total,res,pp,phi,v1,v2,v3,s,vm,ni):
        g=self.g
        mom=21./4*sum(q.square().mean() for q in res[:3])+self.momrad
        div=2.5/4*res[3].square().mean()+self.divrad
        sw,si=g['_H_SL_WALL'],g['_H_SL_IN'];nw=pp[:,sw,0:1].numel();nn=pp[:,si,0:1].numel()
        R=float(g['_h_norm']['_res0']);D=float(g['_h_norm']['phi_bnd'])
        pw=R*.2*nw/(nw+nn)*(pp[:,sw,0:1]-phi[:,sw,0:1]).square().mean()/D
        pi=R*.125*nn/(nw+nn)*(pp[:,si,0:1]-phi[:,si,0:1]).square().mean()/D
        vals=[mom,div,pw,pi,self.balance]
        terms=torch.stack([q if torch.is_tensor(q) else total.new_tensor(q) for q in vals])
        assert bool(torch.isfinite(terms).all()) and bool((terms>=-1e-5).all()),terms.detach()
        assert torch.allclose(terms.sum().detach(),total.detach(),rtol=3e-5,atol=1e-5),(terms.detach(),total.detach())
        if self.kind in ('GRAD','COMBINED') and (self.epoch-9200)%50==0:
            norms=[]
            for index,val in enumerate(terms):
                grads=list(torch.autograd.grad(val,self.params,allow_unused=True,retain_graph=True)) if val.requires_grad else [None]*len(self.params)
                if index==0 and hasattr(self.rt,'selected_momentum_grads'):
                    deferred=self.rt.selected_momentum_grads(self.params)
                    grads=[b if a is None else a if b is None else a+b for a,b in zip(grads,deferred)]
                norms.append(math.sqrt(sum(float(a.detach().double().square().sum()) for a in grads if a is not None)))
            self.norm_records.append(norms)
        if self.kind=='BASE':out=total
        elif self.kind=='GRAD':out=(terms*terms.new_tensor(self.mult)).sum()
        else:
            # Exactly the five BASE terms (H22 removed); neutral initialization preserves BASE gradients.
            constraints=terms/R
            assert len(self.lam)==len(self.mu)==len(self.v)==5
            contributions=R*(constraints*constraints.new_tensor(self.lam)+.5*constraints.square()*constraints.new_tensor(self.mu))
            unbalanced=contributions.sum()
            out=(contributions*constraints.new_tensor(self.mult)).sum() if self.kind=='COMBINED' else unbalanced
            self.rt.ft67_momentum_multiplier=float((constraints.new_tensor(self.mult[0])*(self.lam[0]+self.mu[0]*constraints[0])).detach()) if self.kind=='COMBINED' else 1.
            self.records.append((constraints.detach().cpu().numpy(),float(unbalanced.detach())))
        if not bool(torch.isfinite(out)):raise RuntimeError('C58 nonfinite objective')
        self.state['last_raw_terms']={k:float(v.detach()) for k,v in zip(self.names,terms)}
        self.state['last_objective']=float(out.detach());return out

    def finish(self):
        if self.kind in ('GRAD','COMBINED') and self.norm_records:
            norms=np.mean(self.norm_records,axis=0)
            if not np.isfinite(norms).all():raise RuntimeError('Nonfinite gradient norms')
            self.grad_ema=norms if self.grad_ema is None else .9*self.grad_ema+.1*norms
            target=np.exp(np.log(np.maximum(self.grad_ema,1e-12)).mean())
            ratios=target/np.maximum(self.grad_ema,1e-12);ratios[norms<1e-12]=1.
            self.mult=np.clip(ratios,[.75,.75,1.,1.,.75],[1.5,1.5,2.,2.,1.5]);self.state['gradient_updates']=self.state.get('gradient_updates',0)+1
        if self.kind in ('CAPU','COMBINED') and self.records:
            c=np.mean([r[0] for r in self.records],axis=0);loss=float(np.mean([r[1] for r in self.records]))
            self.v=.99*self.v+.01*c*c
            if self.previous is not None and loss>=.999*self.previous:
                self.lam=self.lam+self.mu*c
                self.mu=np.maximum(self.mu,.01/np.sqrt(self.v+1e-16));self.state['updates']+=1
            self.previous=loss;self.state['last_constraints']=c.tolist()
            if not all(np.isfinite(a).all() for a in (self.lam,self.mu,self.v)):raise RuntimeError('Nonfinite CAPU state')
        self.persist()
        if (self.epoch+1)%50==0 or self.epoch<9202:
            for k,v in self.state['last_raw_terms'].items():self.g['logger'].report_scalar('C58 raw weighted terms',k,v,iteration=self.epoch+1)
            a=self.mult if self.kind in ('GRAD','COMBINED') else self.lam
            for j,v in enumerate(a):self.g['logger'].report_scalar('C58 adaptive',str(j),float(v),iteration=self.epoch+1)
        self.records=[];self.norm_records=[]

def _ftA_target_mean_velocity(area):
    """Целевая средняя скорость по сечению area (Murray's law, если
    AREA_SCALED_V_MEAN, иначе фиксированная V_MEAN)."""
    if AREA_SCALED_V_MEAN:
        return V_MEAN * torch.sqrt(area / S_REF)
    return V_MEAN

def _ftA__s0_flip_caps(ds, name):
    n_fl, n_tot, fr = 0, 0, []
    for k_g, agg in zip(ds.keys, ds.data):
        intr = agg['x_dict']['interior'][:100000].float().cpu()
        for cap in ('inlet', 'outlet'):
            c = agg['n_dict'][f'{cap}_center'].float().cpu()
            nv = agg['n_dict'][cap]
            nf = nv.float().cpu()
            if len(intr) < 2000 or not bool(torch.isfinite(nf).all()) or abs(float(nf.norm()) - 1) > 1e-3:
                raise RuntimeError(f'S0: нормаль/точки крышки {k_g}/{cap}: точек {len(intr)}, |n|={float(nf.norm()):.4f}')
            near = intr[torch.topk(((intr - c) ** 2).sum(-1), 2000, largest=False).indices]
            proj = ((near - c) * nf).sum(-1)
            if float((proj.abs() < 1e-4).float().mean()) > 0.5:
                raise RuntimeError(f'S0: крышка {k_g}/{cap}: проекции ближних точек почти нулевые')
            frac = float((proj > 0).float().mean())
            fr.append(round(frac, 3))
            if 0.1 < frac < 0.9:
                raise RuntimeError(f'S0: направление нормали крышки {k_g}/{cap} неоднозначно (доля {frac:.2f})')
            n_tot += 1
            if frac < 0.5:
                agg['n_dict'][cap] = -nv
                n_fl += 1
    _h_log(f'S0 цикл 5: {name}: нормали крышек развёрнуты внутрь у {n_fl} из {n_tot} (доли внутренних точек по '
           f'исходной нормали: {fr})')

def _ftA__h_heads_at(xe, out, norm_in, norm_out, center_out, l, s, v_mean):
    m = ga_pinn
    K = xe.shape[1]
    xg = xe * 2 * l
    xg.requires_grad_(True)
    cn = xg / (l * 2)
    o = out.unsqueeze(1).expand(-1, K, -1)
    cls = m._h_cls.expand(-1, K, -1)
    phi1 = m.linear_out_phi(torch.cat((cls, cn, o), -1))[..., 0:1]
    h = m.linear_out_flow[:-1](torch.cat((cls, cn, o, _s0_geo(s.expand(-1, K, -1), l.expand(-1, K, -1))), -1))
    pred = m.linear_out_flow[-1](h)
    w = m.f_wnet(h)
    d_plane = -(((xg / l / 2) - out[:, None, :3]) * norm_in).sum(-1, keepdim=True) * 2
    phi2 = phi1 * d_plane
    c = target_mean_velocity(s) / v_mean
    v = ((pred[..., :3] * phi2 + phi1) * norm_in + phi2 * w) * c
    sd = (((xg / l / 2 if FIX_P_DIST else xe) - center_out) * norm_out).sum(-1, keepdim=True)
    p = pred[..., 3:] * sd * (140.0 * target_mean_velocity(s))
    return v[..., 0:1], v[..., 1:2], v[..., 2:3], p, xg

def _ftA__h_xpts_term(res, x, out, norm_in, norm_out, center_out, l, s, v_mean, T, train, v1b=None, v2b=None, v3b=None, pb=None):
    if not train:
        return 0.
    B = x.shape[0]
    seen = [ix for (oid, ix) in _h_seen if oid == id(dataset_train)][-B:]
    if len(seen) != B:
        raise RuntimeError(f'xpts: индексы батча не восстановлены ({len(seen)} из {B})')
    nd = len(dataset_train.data)
    K = H_XPTS_K
    rad = H_XPTS_MODE == 'rad'
    cont_only = H_XPTS_MODE in ('rad', 'unic')
    C = 4 * K if rad else K
    cand = []
    for ix in seen:
        pool = dataset_train.data[ix % nd]['x_dict']['interior'][:100000]
        cand.append(pool[torch.randint(len(pool), (C,), device=pool.device, generator=_h_xp_g(pool.device))])
    xe = torch.stack(cand).to(x.device, x.dtype)
    if T is not None:
        xe, = apply_orthogonal_transform(T, xe)
    sl = (lambda t: t[:, :1])
    a = (out, sl(norm_in), sl(norm_out), sl(center_out), sl(l), sl(s), sl(v_mean))
    if _h_xp_stats['n'] == 0:
        xq = x[:, :16]
        q1, q2, q3, qp, qg = _h_heads_at(xq, *a)
        qr = calc_res(q1, q2, q3, qp, *calc_grad(q1, q2, q3, qp, qg, div_v_only=False), div_v_only=False)
        ref = torch.cat((v1b[:, :16], v2b[:, :16], v3b[:, :16], pb[:, :16]), -1)
        got = torch.cat((q1, q2, q3, qp), -1)
        dv = float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30))
        dr = max(float((qr[k] - res[k][:, :16]).abs().max() / res[k][:, :16].abs().max().clamp_min(1e-30)) for k in (3,))
        _h_log(f'xpts: паритет с forward (16 точек батча): отн. откл. v,p {dv:.2e}; невязки {dr:.2e}')
        if dv > 1e-4 or dr > 1e-3:
            raise RuntimeError(f'xpts: нет паритета с forward ({dv:.2e}, {dr:.2e})')
        del q1, q2, q3, qp, qg, qr
    if rad:
        v1, v2, v3, p, xg = _h_heads_at(xe, *a)
        dv1 = _h_autograd.grad(v1.sum(), xg, retain_graph=True)[0]
        dv2 = _h_autograd.grad(v2.sum(), xg, retain_graph=True)[0]
        dv3 = _h_autograd.grad(v3.sum(), xg)[0]
        div = (dv1[..., 0] + dv2[..., 1] + dv3[..., 2]).detach().abs()
        if not bool(torch.isfinite(div).all()):
            raise RuntimeError('xpts: нечисловая |div v| кандидатов')
        prob = div / div.mean(1, keepdim=True).clamp_min(1e-30) + 1
        idx = torch.multinomial(prob, K, replacement=False, generator=_h_xp_g(prob.device))
        xe = torch.gather(xe, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
        del v1, v2, v3, p, xg, dv1, dv2, dv3
    v1, v2, v3, p, xg = _h_heads_at(xe, *a)
    g = calc_grad(v1, v2, v3, p, xg, div_v_only=cont_only)
    r = calc_res(v1, v2, v3, p, *g, div_v_only=cont_only)
    n = len(res)
    ri = [t[:, :INTERIOR_SIZE] for t in res]
    if cont_only:
        l_ext = H_W_CONT * mse_zero_loss(r[-1]) / n
        l_std = H_W_CONT * mse_zero_loss(ri[3]) / n
    else:
        l_ext = (H_W_MOM * (mse_zero_loss(r[0]) + mse_zero_loss(r[1]) + mse_zero_loss(r[2])) + H_W_CONT * mse_zero_loss(r[3])) / n
        l_std = (H_W_MOM * (mse_zero_loss(ri[0]) + mse_zero_loss(ri[1]) + mse_zero_loss(ri[2])) + H_W_CONT * mse_zero_loss(ri[3])) / n
    f = INTERIOR_SIZE / res[0].shape[1] * K / (INTERIOR_SIZE + K)
    st = _h_xp_stats
    st['n'] += 1
    if st['n'] in (1, 10) or st['n'] % 6000 == 0:
        _h_log(f"xpts ({H_XPTS_MODE}, K={K}), шаг {st['n']}: L_доп={float(l_ext):.4g} L_станд={float(l_std):.4g} "
               f"div² доп={float(mse_zero_loss(r[-1])):.4g} станд(внутр.)={float(mse_zero_loss(ri[3])):.4g}")
    return f * (l_ext - l_std)

def _ftA__h_calibrate(n_batches=10):
    cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    acc = {'R': [], 'lp': [], 'lw': [], 'li': [], 'gt': [], 'lc': [], 'cs': [], 'bw': [], 'bi': []}
    try:
        torch.manual_seed(H_EVAL_SEED - 1)
        k = 0
        while k < n_batches:
            for batch in loader_train:
                x, phi, out, norm_in, norm_out, center_out, l, s, v_mean, x_label = [t.cuda() for t in batch]
                x0, out0 = x, out
                x, out, norm_in, norm_out, center_out = _h_augment(x, out, norm_in, norm_out, center_out)
                _, phi_pred, v1, v2, v3, p, x_grad = ga_pinn(x, out, norm_in, norm_out, center_out, l, s, v_mean,
                                                             x_label, pinn=True)
                dv1, dv2, dv3, d2v1, d2v2, d2v3, dp = calc_grad(v1, v2, v3, p, x_grad, div_v_only=True)
                d2v1, d2v2, d2v3 = (_s0_hess_diag(dv1, x_grad), _s0_hess_diag(dv2, x_grad),
                                    _s0_hess_diag(dv3, x_grad))
                res = calc_res(v1, v2, v3, p, dv1[:, :_BND_END], dv2[:, :_BND_END], dv3[:, :_BND_END],
                               d2v1[:, :_BND_END], d2v2[:, :_BND_END], d2v3[:, :_BND_END], dp[:, :_BND_END],
                               div_v_only=False)
                acc['R'].append(_h_loss_res(res).item())
                if H_BC_HINGE > 0 or H_BC_HINGE2 > 0:
                    _bw, _bi = _h_bc_batch(v1, v2, v3, phi, s, v_mean, norm_in)
                    acc['bw'].append(_bw.item())
                    acc['bi'].append(_bi.item())
                if H_PHI_BND > 0 or H_PHI_WALL > 0 or H_PHI_IN > 0:
                    acc['lp'].append(loss_fcn(phi_pred[:, _H_SL_BND, 0:1], phi[:, _H_SL_BND, 0:1]).item())
                    acc['lw'].append(loss_fcn(phi_pred[:, _H_SL_WALL, 0:1], phi[:, _H_SL_WALL, 0:1]).item())
                    acc['li'].append(loss_fcn(phi_pred[:, _H_SL_IN, 0:1], phi[:, _H_SL_IN, 0:1]).item())
                    acc['gt'].append((phi[:, _H_SL_IN, 0:1] ** 2).mean().item())
                if H_CLS_CONS > 0:
                    with torch.no_grad():
                        c1, c2 = _h_cls(x0, out0, x_label), _h_cls(x0, out0, x_label)
                    acc['lc'].append(((c1 - c2) ** 2).mean().item())
                    acc['cs'].append((c1 ** 2).mean().item())
                del res, dv1, dv2, dv3, d2v1, d2v2, d2v3, dp, v1, v2, v3, p, phi_pred, x_grad
                k += 1
                if k >= n_batches:
                    break
    finally:
        torch.set_rng_state(cpu_state)
        torch.cuda.set_rng_state_all(cuda_state)
    mean = lambda a: sum(a) / len(a)
    _h_norm['_res0'] = mean(acc['R'])
    if H_PHI_BND > 0:
        _h_norm['phi_bnd'] = max(mean(acc['lp']), 1e-4 * mean(acc['gt']), 1e-12)
    if H_PHI_WALL > 0:
        _h_norm['phi_wall'] = max(mean(acc['lw']), 1e-4 * mean(acc['gt']), 1e-12)
    if H_PHI_IN > 0:
        _h_norm['phi_in'] = max(mean(acc['li']), 1e-4 * mean(acc['gt']), 1e-12)
    if H_CLS_CONS > 0:
        _h_norm['cls'] = max(mean(acc['lc']), 1e-4 * mean(acc['cs']), 1e-12)
    if H_BC_HINGE > 0 or H_BC_HINGE2 > 0:
        for key, t in (('bw', _H_BC_T['wall']), ('bi', _H_BC_T['inlet'])):
            ex = [max(0.0, b / t - 1) for b in acc[key]]
            _h_log(f'hinge {key}: активен на {sum(e > 0 for e in ex)}/{len(ex)} батчах чекпоинта, '
                   f'средний избыток {mean(ex):.3g}, max {max(ex):.3g}')
    _h_log('калибровка доп. лоссов (10 батчей, старт): ' + ' '.join(f'{k}={mean(v):.4g}' for k, v in acc.items() if v)
           + ' -> нормировки ' + ' '.join(f'{k}={v:.4g}' for k, v in _h_norm.items()))
    if _H_CALIB_FIXED is not None:
        if set(_H_CALIB_FIXED) != set(_h_norm):
            raise RuntimeError(f'нормировки цепочки {sorted(_H_CALIB_FIXED)} != нужных {sorted(_h_norm)}')
        _h_norm.update(_H_CALIB_FIXED)
        _h_log('нормировки заменены на 1-ю итерацию цепочки: ' + ' '.join(f'{k}={v:.6g}' for k, v in _h_norm.items()))
    with open(os.path.join(H_OUT, 'calib.json'), 'w', encoding='utf-8') as _f:
        json.dump(_h_norm, _f, indent=1)

def _ftA__h_extra_loss(loss_res, phi_pred, phi, x0, out0, x_label, train, i, v1=None, v2=None, v3=None, s=None,
                  v_mean=None, norm_in=None):
    if not train:
        return 0.
    extra = 0.
    parts = {'loss_res': loss_res.detach()}
    if H_PHI_BND > 0 or H_PHI_WALL > 0 or H_PHI_IN > 0:
        lp = loss_fcn(phi_pred[:, _H_SL_BND, 0:1], phi[:, _H_SL_BND, 0:1])
        lw = loss_fcn(phi_pred[:, _H_SL_WALL, 0:1], phi[:, _H_SL_WALL, 0:1])
        li = loss_fcn(phi_pred[:, _H_SL_IN, 0:1], phi[:, _H_SL_IN, 0:1])
        if H_PHI_BND > 0:
            extra = extra + H_PHI_BND * _h_norm['_res0'] * lp / _h_norm['phi_bnd']
        if H_PHI_WALL > 0:
            extra = extra + H_PHI_WALL * _h_norm['_res0'] * lw / _h_norm['phi_wall']
        if H_PHI_IN > 0:
            extra = extra + H_PHI_IN * _h_norm['_res0'] * li / _h_norm['phi_in']
        parts['phi_bnd'] = lp.detach()
        parts['phi_wall'] = lw.detach()
        parts['phi_inlet'] = li.detach()
    if H_BC_HINGE > 0 or H_BC_HINGE2 > 0:
        bw, bi = _h_bc_batch(v1, v2, v3, phi, s, v_mean, norm_in)
        ew, ei = torch.relu(bw / _H_BC_T['wall'] - 1), torch.relu(bi / _H_BC_T['inlet'] - 1)
        hinge = ew + ei
        hinge2 = ew ** 2 + ei ** 2
        if H_BC_HINGE > 0:
            extra = extra + H_BC_HINGE * _h_norm['_res0'] * hinge
        if H_BC_HINGE2 > 0:
            extra = extra + H_BC_HINGE2 * _h_norm['_res0'] * hinge2
        parts['bc_wall'] = bw.detach()
        parts['bc_inlet'] = bi.detach()
        parts['bc_hinge'] = hinge.detach()
        parts['bc_hinge2'] = hinge2.detach()
    if H_CLS_CONS > 0:
        lc = ((_h_cls(x0, out0, x_label) - _h_cls(x0, out0, x_label)) ** 2).mean()
        extra = extra + H_CLS_CONS * _h_norm['_res0'] * lc / _h_norm['cls']
        parts['cls'] = lc.detach()
    if _h_parts['epoch'] != i:
        if _h_parts['n']:
            for k, v in _h_parts['sums'].items():
                logger.report_scalar(title='Loss components', series=k, value=v / _h_parts['n'],
                                     iteration=_h_parts['epoch'])
        if _h_parts['epoch'] is None:
            _h_log('loss parts (1-й батч): ' + ' '.join(f'{k}={v.item():.4g}' for k, v in parts.items()))
        _h_parts.update(epoch=i, sums={}, n=0)
    for k, v in parts.items():
        _h_parts['sums'][k] = _h_parts['sums'].get(k, 0.) + v.item()
    _h_parts['n'] += 1
    return extra

def _ftA__h_forward_wnet(self, x, out, norm_in, norm_out, center_out, l, s, v_mean, x_label, pinn=False):
    if pinn:
        x_grad = x * 2 * l
        x_grad.requires_grad_(True)
        x_proj_enc = self.linear_emb(torch.cat((x_grad.clone().detach() / l / 2, out.unsqueeze(1).repeat(1, x.shape[1], 1)), -1))
        coord = x_grad
    else:
        x_grad = None
        x_proj_enc = self.linear_emb(torch.cat((x, out.unsqueeze(1).repeat(1, x.shape[1], 1)), -1))
        coord = x
    if USE_EMB:
        x_proj_enc = x_proj_enc + self.embedding(x_label)
    cls_tok = self.cls_token.expand(x_proj_enc.shape[0], -1, -1)
    enc_output = self.encoder(torch.cat((cls_tok, x_proj_enc), dim=1))
    cls_out = enc_output[:, 0:1]
    self._h_cls = cls_out
    coord_norm = coord / ((l * 2) if pinn else 1)
    phi_pred = self.linear_out_phi(torch.cat((
        cls_out.expand(-1, coord.shape[1], -1), coord_norm,
        out.unsqueeze(1).repeat(1, coord.shape[1], 1)), -1))
    h_flow = self.linear_out_flow[:-1](torch.cat((
        cls_out.expand(-1, _BND_END, -1), coord_norm[:, :_BND_END],
        out.unsqueeze(1).repeat(1, _BND_END, 1), _s0_geo(s[:, :_BND_END], l[:, :_BND_END])), -1))
    pred = self.linear_out_flow[-1](h_flow)
    w_net = self.f_wnet(h_flow)
    center_in = out[:, :3]
    d_plane_in = -(((x_grad / l / 2) - center_in.unsqueeze(1)) * norm_in).sum(-1, keepdim=True) * 2
    phi_pred = torch.cat((phi_pred, phi_pred[..., 0:1] * d_plane_in), dim=-1)
    v = pred[..., :3]
    p = pred[..., 3:]
    c = target_mean_velocity(s[:, :_BND_END]) / v_mean[:, :_BND_END]
    v = ((v * phi_pred[:, :_BND_END, 1:2] + phi_pred[:, :_BND_END, 0:1]) * norm_in[:, :_BND_END]
         + phi_pred[:, :_BND_END, 1:2] * w_net) * c
    self._h_wnet_calls = getattr(self, '_h_wnet_calls', 0) + 1
    if pinn and self._h_wnet_calls % 2000 == 1:
        with torch.no_grad():
            _sl = slice(_H_SL_IN.start, min(_H_SL_IN.stop, _BND_END))
            _leak = (phi_pred[:, _sl, 1:2] * w_net[:, _sl] * c[:, _sl]).abs().amax(dim=(0, 1))
            _dev = (v[:, _sl] - phi_pred[:, _sl, 0:1] * norm_in[:, _sl] * c[:, _sl]).abs().amax(dim=(0, 1))
            _ref = (phi_pred[:, _sl, 0:1] * norm_in[:, _sl] * c[:, _sl]).abs().amax(dim=(0, 1))
            _h_log(f'wnet (вызов {self._h_wnet_calls}): вход max|phi2| = {phi_pred[:, _sl, 1].abs().max().item():.3g}; '
                   f'по компонентам max|c·phi2·w_net| = {[round(t, 6) for t in _leak.tolist()]}, '
                   f'max|v − c·phi1·n_in| = {[round(t, 6) for t in _dev.tolist()]}, max|c·phi1·n_in| = {[round(t, 4) for t in _ref.tolist()]}')
    signed_dist = (((x_grad[:, :_BND_END] / l[:, :_BND_END] / 2 if FIX_P_DIST else x[:, :_BND_END]) - center_out[:, :_BND_END])
                   * norm_out[:, :_BND_END]).sum(-1, keepdim=True)
    p = p * signed_dist * (140.0 * target_mean_velocity(s[:, :_BND_END]))
    return None, phi_pred, v[..., 0:1], v[..., 1:2], v[..., 2:3], p, x_grad

def _ftA__h_apply_trainable(model):
    if hasattr(model, 'f_encoder') and 'trunk' in H_TRAIN:
        raise RuntimeError('ftrunk: исходный trunk должен быть заморожен (H_TRAIN без trunk)')
    groups = {'flow': [model.linear_out_flow], 'phi': [model.linear_out_phi],
              'trunk': [model.linear_emb, model.encoder] + ([model.embedding] if USE_EMB else [])}
    if H_TRAIN != 'last':
        for g in H_TRAIN.split('+'):
            for m in groups[g]:
                for prm in m.parameters():
                    prm.requires_grad_(True)
            if g == 'trunk':
                model.cls_token.requires_grad_(True)
    n_tr = sum(prm.numel() for prm in model.parameters() if prm.requires_grad)
    _h_log(f'H_TRAIN={H_TRAIN}: обучаемых параметров {n_tr}; H_W_MOM={H_W_MOM} H_W_CONT={H_W_CONT} '
           f'H_PHI_BND={H_PHI_BND} H_PHI_WALL={H_PHI_WALL} H_PHI_IN={H_PHI_IN} H_CLS_CONS={H_CLS_CONS} '
           f'H_BC_HINGE={H_BC_HINGE} H_BC_HINGE2={H_BC_HINGE2} budget={_H_BC_T} '
           f'lr={optimizer_all.param_groups[0]["lr"]:.4g}')
    if H_PHI_BND > 0 or H_PHI_WALL > 0 or H_PHI_IN > 0 or H_CLS_CONS > 0 or H_BC_HINGE > 0 or H_BC_HINGE2 > 0:
        _h_calibrate()

def _ftA_freeze_phi_trunk(model):
    """С этой точки обучается только linear_out_flow — веса phi-ветки (linear_emb,
    embedding, encoder, decoder_phi/cls_token, linear_out_phi) больше не должны
    обучаться. Выключаем им requires_grad, чтобы autograd не сохранял активации,
    нужные только для градиента по этим весам. При END_TO_END optimizer_all.step()
    всё ещё вызывается каждый батч на всех параметрах — Adam сам пропускает те, у
    которых grad=None (что и происходит после requires_grad_(False)), их state
    (exp_avg/exp_avg_sq) остаётся нетронутым. На градиент по x (нужен для
    residual-лосса — calc_grad дифференцирует именно по x_grad) это не влияет:
    d(output)/d(x) не зависит от того, требуют ли веса по пути градиент сами."""
    modules = [model.linear_emb, model.encoder, model.linear_out_phi, ga_pinn.linear_out_flow[3], ga_pinn.linear_out_flow[2], ga_pinn.linear_out_flow[1], ga_pinn.linear_out_flow[0]]
    if USE_EMB:
        modules.append(model.embedding)
    if USE_CLS_TOKEN:
        model.cls_token.requires_grad_(False)
    else:
        modules.append(model.decoder_phi)
    for module in modules:
        for param in module.parameters():
            param.requires_grad_(False)

def _ftA__s0_rl_w(k, x):
    if not _s0_rl_on() or not torch.is_tensor(x):
        return x
    if x.requires_grad and ga_pinn.training:
        _s0_rl['cur'][k] = float(x.detach())
    return _s0_rl['lam'].get(k, 1.0) * x

def _ftA__s0_rl_update():
    cur = _s0_rl['cur']
    _s0_rl['cur'] = {}
    if not cur or any(not _s0_math.isfinite(v) for v in cur.values()):
        return
    ks = sorted(cur)
    if _s0_rl['L0'] is None:
        _s0_rl.update(L0={k: max(cur[k], 1e-30) for k in ks}, Lp={k: max(cur[k], 1e-30) for k in ks}, lam={k: 1.0 for k in ks})
        _h_log(f'S0 S5 ReLoBRaLo: старт, члены {ks}, L0 {cur}')
        return
    if set(ks) != set(_s0_rl['L0']):
        _s0_rl['skip'] = _s0_rl.get('skip', 0) + 1
        return
    cur = {k: max(cur[k], 1e-30) for k in ks}
    m = len(ks)
    def soft(ref):
        z = [min(cur[k] / (S0_RELO_T * ref[k]), 1e6) for k in ks]
        zm = max(z)
        e = [_s0_math.exp(v - zm) for v in z]
        se = sum(e)
        return {k: m * ei / se for k, ei in zip(ks, e)}
    bal_t, bal_0 = soft(_s0_rl['Lp']), soft(_s0_rl['L0'])
    rho = 1.0 if _s0_rl['rng'].random() < S0_RELO_RHO else 0.0
    lam = _s0_rl['lam']
    _s0_rl['lam'] = {k: S0_RELO_ALPHA * (rho * lam[k] + (1 - rho) * bal_0[k]) + (1 - S0_RELO_ALPHA) * bal_t[k] for k in ks}
    _s0_rl['Lp'] = dict(cur)
    _s0_rl['n'] += 1

def _ftA__s0_loss_res(res):
    if res_only_transition_pending or (S0_MOM_TAU <= 0 and not S0_RELO):
        return _h_loss_res(res)
    mom = 0.
    for k in range(3):
        mk = mse_zero_loss(res[k])
        mom = mom + (S0_MOM_W_LO * mk + H_W_MOM * torch.relu(mk - S0_MOM_TAU) if S0_MOM_TAU > 0 else H_W_MOM * mk)
    cont = H_W_CONT * mse_zero_loss(res[3])
    return (_s0_rl_w('mom', mom) + _s0_rl_w('cont', cont)) / len(res)

def _ftA__s0_bal(v1, v2, v3, phi, s, v_mean, norm_in, norm_out, idx=None):
    B = v1.shape[0]
    seen = idx if idx is not None else [ix for (oid, ix) in _s0_seen if oid == id(dataset_train)][-B:]
    if len(seen) != B:
        raise RuntimeError(f'S0 баланс: индексы батча не восстановлены ({len(seen)} из {B})')
    s_out = torch.tensor([_h_outlet_area(dataset_train, ix) for ix in seen], device=v1.device, dtype=v1.dtype)
    v = torch.cat((v1, v2, v3), -1)
    s_in = s[:, 0, 0]
    q_in = s_in * (v[:, _H_SL_IN] * norm_in[:, _H_SL_IN]).sum(-1).mean(-1)
    q_out = -s_out * (v[:, _S0_SL_OUT] * norm_out[:, _S0_SL_OUT]).sum(-1).mean(-1)
    c_in = target_mean_velocity(s[:, _H_SL_IN]) / v_mean[:, _H_SL_IN]
    gt = phi.unsqueeze(-1) if SOFT_BC else phi[:, _H_SL_IN, 0:1]
    q_t = (s_in * (c_in * gt).flatten(1).mean(-1)).detach()
    if not (bool(torch.isfinite(q_t).all()) and float(q_t.min()) > 1e-8 and float(s_out.min()) > 0
            and float(s_in.min()) > 0):
        raise RuntimeError(f'S0 баланс: недопустимые Q_цель {q_t.tolist()} / площади {s_in.tolist()} {s_out.tolist()}')
    return (((q_in.detach() - q_out) / q_t) ** 2).mean(), q_in.detach(), q_out.detach(), q_t

def _ftA__s0_obj_terms(i, train, v1, v2, v3, phi, phi_pred, s, v_mean, norm_in, norm_out, upd=True, idx=None):
    if not train or not (S0_BAL or S0_OBJ_B or S0_RELO):
        return 0.
    phase_a = res_only_transition_pending
    o = _s0.get('obj')
    if not phase_a and S0_OBJ_B and o is None:
        raise RuntimeError('S0 цикл 6: нет калибровки целей фазы B')
    extra = 0.
    parts = {}
    if S0_BAL and (S0_BAL_A > 0 if phase_a else S0_BAL_B > 0):
        lb, qi, qo, qt = _s0_bal(v1, v2, v3, phi, s, v_mean, norm_in, norm_out, idx)
        extra = extra + (S0_BAL_A * lb if phase_a else _s0_rl_w('bal', S0_BAL_B * o['n2']['R'] * lb / o['n2']['bal']))
        parts['bal'] = float(lb)
        parts['leak_batch'] = float(1 - qo.sum() / qi.sum()) if float(qi.sum()) != 0 else float('nan')
        parts['q_in_rel'], parts['q_out_rel'] = float((qi / qt).mean()), float((qo / qt).mean())
        parts['q_in_rel_min'], parts['q_out_rel_min'] = float((qi / qt).min()), float((qo / qt).min())
    if not phase_a and S0_ALM:
        n2 = o['n2']
        lw = loss_fcn(phi_pred[:, _H_SL_WALL, 0:1], phi[:, _H_SL_WALL, 0:1])
        li = loss_fcn(phi_pred[:, _H_SL_IN, 0:1], phi[:, _H_SL_IN, 0:1])
        extra = extra + n2['R'] * (o['mu_w'] * lw / n2['lw'] + o['mu_i'] * li / n2['li'])
        if upd:
            with torch.no_grad():
                bw, bi = _h_bc_batch(v1, v2, v3, phi, s, v_mean, norm_in)
            o['ema_w'] = (1 - S0_ALM_EMA) * o['ema_w'] + S0_ALM_EMA * float(bw)
            o['ema_i'] = (1 - S0_ALM_EMA) * o['ema_i'] + S0_ALM_EMA * float(bi)
            parts['bc_wall_batch'], parts['bc_inlet_batch'] = float(bw), float(bi)
            parts['phi_wall'], parts['phi_inlet'] = float(lw), float(li)
    if torch.is_tensor(extra) and not bool(torch.isfinite(extra)):
        raise RuntimeError(f'S0 цикл 6: нечисловой член лосса в эп. {i}: {parts}')
    if upd and _s0_rl_on():
        for _k, _v in _s0_rl['lam'].items():
            parts['relo_' + _k] = float(_v)
        _s0_rl_update()
    if upd and parts:
        for k, v in parts.items():
            if k.endswith('_min'):
                _s0_op.setdefault('mins', {})[k] = min(_s0_op.get('mins', {}).get(k, float('inf')), v)
            else:
                _s0_op['sums'][k] = _s0_op['sums'].get(k, 0.) + v
        _s0_op['n'] += 1
    return extra

def _ftA__s0_obj_calib(n_batches=10):
    cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    acc = {'R': [], 'bal': [], 'lw': [], 'li': [], 'bw': [], 'bi': []}
    try:
        torch.manual_seed(H_EVAL_SEED - 1)
        k = 0
        while k < n_batches:
            for batch in loader_train:
                x, phi, out, norm_in, norm_out, center_out, l, s, v_mean, x_label = [t.cuda() for t in batch]
                x, out, norm_in, norm_out, center_out = _h_augment(x, out, norm_in, norm_out, center_out)
                _, phi_pred, v1, v2, v3, p, x_grad = ga_pinn(x, out, norm_in, norm_out, center_out, l, s, v_mean, x_label,
                                                             pinn=True)
                dv1, dv2, dv3, _, _, _, dp = calc_grad(v1, v2, v3, p, x_grad, div_v_only=True)
                d2 = [_s0_hess_diag(d, x_grad) for d in (dv1, dv2, dv3)] if S0_TRUE_LAP_FLAG else \
                    list(calc_grad(v1, v2, v3, p, x_grad, div_v_only=False)[3:6])
                res = calc_res(v1, v2, v3, p, dv1[:, :_BND_END], dv2[:, :_BND_END], dv3[:, :_BND_END],
                               d2[0][:, :_BND_END], d2[1][:, :_BND_END], d2[2][:, :_BND_END], dp[:, :_BND_END],
                               div_v_only=False)
                acc['R'].append(_h_loss_res(res).item())
                with torch.no_grad():
                    if S0_BAL:
                        acc['bal'].append(_s0_bal(v1, v2, v3, phi, s, v_mean, norm_in, norm_out)[0].item())
                    if phi_pred is not None:
                        acc['lw'].append(loss_fcn(phi_pred[:, _H_SL_WALL, 0:1], phi[:, _H_SL_WALL, 0:1]).item())
                        acc['li'].append(loss_fcn(phi_pred[:, _H_SL_IN, 0:1], phi[:, _H_SL_IN, 0:1]).item())
                        bw, bi = _h_bc_batch(v1, v2, v3, phi, s, v_mean, norm_in)
                        acc['bw'].append(bw.item())
                        acc['bi'].append(bi.item())
                del res, dv1, dv2, dv3, d2, dp, v1, v2, v3, p, phi_pred, x_grad
                k += 1
                if k >= n_batches:
                    break
    finally:
        torch.set_rng_state(cpu_state)
        torch.cuda.set_rng_state_all(cuda_state)
    mean = lambda a: sum(a) / len(a) if a else float('nan')
    return {'R': mean(acc['R']), 'bal': max(mean(acc['bal']), 1e-8) if acc['bal'] else None,
            'lw': max(mean(acc['lw']), 1e-12) if acc['lw'] else None, 'li': max(mean(acc['li']), 1e-12) if acc['li'] else None,
            'bw0': mean(acc['bw']) if acc['bw'] else None, 'bi0': mean(acc['bi']) if acc['bi'] else None}

def _ftA__s0_hess_diag(dv, x):
    return torch.cat([torch.autograd.grad(dv[..., j].sum(), x, create_graph=True)[0][..., j:j + 1] for j in range(3)],
                     -1)

PHASE_A_HELPERS={'target_mean_velocity':_ftA_target_mean_velocity,'_s0_flip_caps':_ftA__s0_flip_caps,'_h_heads_at':_ftA__h_heads_at,'_h_xpts_term':_ftA__h_xpts_term,'_h_calibrate':_ftA__h_calibrate,'_h_extra_loss':_ftA__h_extra_loss,'_h_forward_wnet':_ftA__h_forward_wnet,'_h_apply_trainable':_ftA__h_apply_trainable,'freeze_phi_trunk':_ftA_freeze_phi_trunk,'_s0_rl_w':_ftA__s0_rl_w,'_s0_rl_update':_ftA__s0_rl_update,'_s0_loss_res':_ftA__s0_loss_res,'_s0_bal':_ftA__s0_bal,'_s0_obj_terms':_ftA__s0_obj_terms,'_s0_obj_calib':_ftA__s0_obj_calib,'_s0_hess_diag':_ftA__s0_hess_diag}

def _ftB_target_mean_velocity(area):
    """Целевая средняя скорость по сечению area (Murray's law, если
    AREA_SCALED_V_MEAN, иначе фиксированная V_MEAN)."""
    if AREA_SCALED_V_MEAN:
        return V_MEAN * torch.sqrt(area / S_REF)
    return V_MEAN

def _ftB__s0_flip_caps(ds, name):
    n_fl, n_tot, fr = 0, 0, []
    for k_g, agg in zip(ds.keys, ds.data):
        intr = agg['x_dict']['interior'][:100000].float().cpu()
        for cap in ('inlet', 'outlet'):
            c = agg['n_dict'][f'{cap}_center'].float().cpu()
            nv = agg['n_dict'][cap]
            nf = nv.float().cpu()
            if len(intr) < 2000 or not bool(torch.isfinite(nf).all()) or abs(float(nf.norm()) - 1) > 1e-3:
                raise RuntimeError(f'S0: нормаль/точки крышки {k_g}/{cap}: точек {len(intr)}, |n|={float(nf.norm()):.4f}')
            near = intr[torch.topk(((intr - c) ** 2).sum(-1), 2000, largest=False).indices]
            proj = ((near - c) * nf).sum(-1)
            if float((proj.abs() < 1e-4).float().mean()) > 0.5:
                raise RuntimeError(f'S0: крышка {k_g}/{cap}: проекции ближних точек почти нулевые')
            frac = float((proj > 0).float().mean())
            fr.append(round(frac, 3))
            if 0.1 < frac < 0.9:
                raise RuntimeError(f'S0: направление нормали крышки {k_g}/{cap} неоднозначно (доля {frac:.2f})')
            n_tot += 1
            if frac < 0.5:
                agg['n_dict'][cap] = -nv
                n_fl += 1
    _h_log(f'S0 цикл 5: {name}: нормали крышек развёрнуты внутрь у {n_fl} из {n_tot} (доли внутренних точек по '
           f'исходной нормали: {fr})')

def _ftB__h_heads_at(xe, out, norm_in, norm_out, center_out, l, s, v_mean):
    """v, p в доп. внутренних точках xe (B, K, 3; нормированные координаты, после аугментации) — та же формула,
    что _h_forward_wnet, CLS — от последнего forward батча (trunk заморожен; сами точки в энкодер не идут).
    norm_in, ... — (B, 1, ·) от батча."""
    m = ga_pinn
    K = xe.shape[1]
    xg = xe * 2 * l
    xg.requires_grad_(True)
    cn = xg / (l * 2)
    o = out.unsqueeze(1).expand(-1, K, -1)
    cls = m._h_cls.expand(-1, K, -1)
    phi1 = m.linear_out_phi(torch.cat((cls, cn, o), -1))[..., 0:1]
    h = m.linear_out_flow[:-1](torch.cat((cls, cn, o, _s0_geo(s.expand(-1, K, -1), l.expand(-1, K, -1))), -1))  # S0 geo_in
    pred = m.linear_out_flow[-1](h)
    w = m.f_wnet(h)
    d_plane = -(((xg / l / 2) - out[:, None, :3]) * norm_in).sum(-1, keepdim=True) * 2
    phi2 = phi1 * d_plane
    c = target_mean_velocity(s) / v_mean
    v = ((pred[..., :3] * phi2 + phi1) * norm_in + phi2 * w) * c
    sd = (((xg / l / 2 if FIX_P_DIST else xe) - center_out) * norm_out).sum(-1, keepdim=True)
    p = pred[..., 3:] * sd * (140.0 * target_mean_velocity(s))  # S0 p_scale_v
    return v[..., 0:1], v[..., 1:2], v[..., 2:3], p, xg

def _ftB__h_xpts_term(res, x, out, norm_in, norm_out, center_out, l, s, v_mean, T, train, v1b=None, v2b=None, v3b=None, pb=None):
    """Доп. точки невязки (цикл 4, литература H2/H5а): только при обучении. Лосс невязок = среднее по 500 + K
    точкам: + K/(500+K)·(L_доп − L_станд) (баланс с привязкой phi прежний). rad — только неразрывность, точки по
    RAD (p ∝ |div v|/E|div v| + 1 из 4K равномерных кандидатов пула interior); uni — все невязки, равномерно."""
    if not train:
        return 0.
    B = x.shape[0]
    seen = [ix for (oid, ix) in _h_seen if oid == id(dataset_train)][-B:]
    if len(seen) != B:
        raise RuntimeError(f'xpts: индексы батча не восстановлены ({len(seen)} из {B})')
    nd = len(dataset_train.data)
    K = H_XPTS_K
    rad = H_XPTS_MODE == 'rad'
    cont_only = H_XPTS_MODE in ('rad', 'unic')
    C = 4 * K if rad else K
    cand = []
    for ix in seen:
        pool = dataset_train.data[ix % nd]['x_dict']['interior'][:100000]
        cand.append(pool[torch.randint(len(pool), (C,), device=pool.device, generator=_h_xp_g(pool.device))])
    xe = torch.stack(cand).to(x.device, x.dtype)
    if T is not None:
        xe, = apply_orthogonal_transform(T, xe)
    sl = (lambda t: t[:, :1])
    a = (out, sl(norm_in), sl(norm_out), sl(center_out), sl(l), sl(s), sl(v_mean))
    if _h_xp_stats['n'] == 0:   # паритет с forward батча: те же 16 внутренних точек батча
        xq = x[:, :16]
        q1, q2, q3, qp, qg = _h_heads_at(xq, *a)
        qr = calc_res(q1, q2, q3, qp, *calc_grad(q1, q2, q3, qp, qg, div_v_only=False), div_v_only=False)
        ref = torch.cat((v1b[:, :16], v2b[:, :16], v3b[:, :16], pb[:, :16]), -1)
        got = torch.cat((q1, q2, q3, qp), -1)
        dv = float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30))
        dr = max(float((qr[k] - res[k][:, :16]).abs().max() / res[k][:, :16].abs().max().clamp_min(1e-30)) for k in (3,))  # S0: паритет по неразрывности
        _h_log(f'xpts: паритет с forward (16 точек батча): отн. откл. v,p {dv:.2e}; невязки {dr:.2e}')
        if dv > 1e-4 or dr > 1e-3:
            raise RuntimeError(f'xpts: нет паритета с forward ({dv:.2e}, {dr:.2e})')
        del q1, q2, q3, qp, qg, qr
    if rad:
        v1, v2, v3, p, xg = _h_heads_at(xe, *a)
        dv1 = _h_autograd.grad(v1.sum(), xg, retain_graph=True)[0]
        dv2 = _h_autograd.grad(v2.sum(), xg, retain_graph=True)[0]
        dv3 = _h_autograd.grad(v3.sum(), xg)[0]
        div = (dv1[..., 0] + dv2[..., 1] + dv3[..., 2]).detach().abs()
        if not bool(torch.isfinite(div).all()):
            raise RuntimeError('xpts: нечисловая |div v| кандидатов')
        prob = div / div.mean(1, keepdim=True).clamp_min(1e-30) + 1
        idx = torch.multinomial(prob, K, replacement=False, generator=_h_xp_g(prob.device))
        xe = torch.gather(xe, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
        del v1, v2, v3, p, xg, dv1, dv2, dv3
    v1, v2, v3, p, xg = _h_heads_at(xe, *a)
    g = calc_grad(v1, v2, v3, p, xg, div_v_only=cont_only)
    r = calc_res(v1, v2, v3, p, *g, div_v_only=cont_only)
    n = len(res)
    ri = [t[:, :INTERIOR_SIZE] for t in res]        # внутренние точки стандартной выборки
    if cont_only:
        l_ext = H_W_CONT * mse_zero_loss(r[-1]) / n
        l_std = H_W_CONT * mse_zero_loss(ri[3]) / n
    else:
        l_ext = (H_W_MOM * (mse_zero_loss(r[0]) + mse_zero_loss(r[1]) + mse_zero_loss(r[2])) + H_W_CONT * mse_zero_loss(r[3])) / n
        l_std = (H_W_MOM * (mse_zero_loss(ri[0]) + mse_zero_loss(ri[1]) + mse_zero_loss(ri[2])) + H_W_CONT * mse_zero_loss(ri[3])) / n
    # вклад граничных точек — прежний; внутренняя оценка = среднее по 500 + K точкам
    f = INTERIOR_SIZE / res[0].shape[1] * K / (INTERIOR_SIZE + K)
    st = _h_xp_stats
    st['n'] += 1
    if st['n'] in (1, 10) or st['n'] % 8000 == 0:
        _h_log(f"xpts ({H_XPTS_MODE}, K={K}), шаг {st['n']}: L_доп={float(l_ext):.4g} L_станд={float(l_std):.4g} "
               f"div² доп={float(mse_zero_loss(r[-1])):.4g} станд(внутр.)={float(mse_zero_loss(ri[3])):.4g}")
    return f * (l_ext - l_std)

def _ftB__h_calibrate(n_batches=10):
    """Нормировки доп. лоссов до первого обновления весов: средние по n_batches аугментированным
    батчам замороженного стартового состояния; нижние пороги — 1% RMS опорного сигнала. ГСЧ обучения сохраняется
    и восстанавливается (как в оценке). Константы фиксируются на весь прогон и пишутся в лог."""
    cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    acc = {'R': [], 'lp': [], 'lw': [], 'li': [], 'gt': [], 'lc': [], 'cs': [], 'bw': [], 'bi': []}
    try:
        torch.manual_seed(H_EVAL_SEED - 1)
        k = 0
        while k < n_batches:
            for batch in loader_train:
                x, phi, out, norm_in, norm_out, center_out, l, s, v_mean, x_label = [t.cuda() for t in batch]
                x0, out0 = x, out
                x, out, norm_in, norm_out, center_out = _h_augment(x, out, norm_in, norm_out, center_out)
                _, phi_pred, v1, v2, v3, p, x_grad = ga_pinn(x, out, norm_in, norm_out, center_out, l, s, v_mean,
                                                             x_label, pinn=True)
                dv1, dv2, dv3, d2v1, d2v2, d2v3, dp = calc_grad(v1, v2, v3, p, x_grad, div_v_only=True)  # S0
                d2v1, d2v2, d2v3 = (_s0_hess_diag(dv1, x_grad), _s0_hess_diag(dv2, x_grad),
                                    _s0_hess_diag(dv3, x_grad))  # S0: калибровка R0 тем же оператором
                res = calc_res(v1, v2, v3, p, dv1[:, :_BND_END], dv2[:, :_BND_END], dv3[:, :_BND_END],
                               d2v1[:, :_BND_END], d2v2[:, :_BND_END], d2v3[:, :_BND_END], dp[:, :_BND_END],
                               div_v_only=False)
                acc['R'].append(_h_loss_res(res).item())
                if H_BC_HINGE > 0 or H_BC_HINGE2 > 0:
                    _bw, _bi = _h_bc_batch(v1, v2, v3, phi, s, v_mean, norm_in)
                    acc['bw'].append(_bw.item())
                    acc['bi'].append(_bi.item())
                if H_PHI_BND > 0 or H_PHI_WALL > 0 or H_PHI_IN > 0:
                    acc['lp'].append(loss_fcn(phi_pred[:, _H_SL_BND, 0:1], phi[:, _H_SL_BND, 0:1]).item())
                    acc['lw'].append(loss_fcn(phi_pred[:, _H_SL_WALL, 0:1], phi[:, _H_SL_WALL, 0:1]).item())
                    acc['li'].append(loss_fcn(phi_pred[:, _H_SL_IN, 0:1], phi[:, _H_SL_IN, 0:1]).item())
                    acc['gt'].append((phi[:, _H_SL_IN, 0:1] ** 2).mean().item())
                if H_CLS_CONS > 0:
                    with torch.no_grad():
                        c1, c2 = _h_cls(x0, out0, x_label), _h_cls(x0, out0, x_label)
                    acc['lc'].append(((c1 - c2) ** 2).mean().item())
                    acc['cs'].append((c1 ** 2).mean().item())
                del res, dv1, dv2, dv3, d2v1, d2v2, d2v3, dp, v1, v2, v3, p, phi_pred, x_grad
                k += 1
                if k >= n_batches:
                    break
    finally:
        torch.set_rng_state(cpu_state)
        torch.cuda.set_rng_state_all(cuda_state)
    mean = lambda a: sum(a) / len(a)  # noqa: E731
    _h_norm['_res0'] = mean(acc['R'])
    if H_PHI_BND > 0:
        _h_norm['phi_bnd'] = max(mean(acc['lp']), 1e-4 * mean(acc['gt']), 1e-12)
    if H_PHI_WALL > 0:
        _h_norm['phi_wall'] = max(mean(acc['lw']), 1e-4 * mean(acc['gt']), 1e-12)
    if H_PHI_IN > 0:
        _h_norm['phi_in'] = max(mean(acc['li']), 1e-4 * mean(acc['gt']), 1e-12)
    if H_CLS_CONS > 0:
        _h_norm['cls'] = max(mean(acc['lc']), 1e-4 * mean(acc['cs']), 1e-12)
    if H_BC_HINGE > 0 or H_BC_HINGE2 > 0:   # шум батча: как часто штраф срабатывает уже на чекпоинте и с каким избытком
        for key, t in (('bw', _H_BC_T['wall']), ('bi', _H_BC_T['inlet'])):
            ex = [max(0.0, b / t - 1) for b in acc[key]]
            _h_log(f'hinge {key}: активен на {sum(e > 0 for e in ex)}/{len(ex)} батчах чекпоинта, '
                   f'средний избыток {mean(ex):.3g}, max {max(ex):.3g}')
    _h_log('калибровка доп. лоссов (10 батчей, старт): ' + ' '.join(f'{k}={mean(v):.4g}' for k, v in acc.items() if v)
           + ' -> нормировки ' + ' '.join(f'{k}={v:.4g}' for k, v in _h_norm.items()))
    if _H_CALIB_FIXED is not None:
        if set(_H_CALIB_FIXED) != set(_h_norm):
            raise RuntimeError(f'нормировки цепочки {sorted(_H_CALIB_FIXED)} != нужных {sorted(_h_norm)}')
        _h_norm.update(_H_CALIB_FIXED)
        _h_log('нормировки заменены на 1-ю итерацию цепочки: ' + ' '.join(f'{k}={v:.6g}' for k, v in _h_norm.items()))
    with open(os.path.join(H_OUT, 'calib.json'), 'w', encoding='utf-8') as _f:   # для следующей итерации цепочки
        json.dump(_h_norm, _f, indent=1)

def _ftB__h_extra_loss(loss_res, phi_pred, phi, x0, out0, x_label, train, i, v1=None, v2=None, v3=None, s=None,
                  v_mean=None, norm_in=None):
    """Доп. лоссы гипотез: λ · R · L / D, где R, D — константы калибровки (_h_calibrate): λ — относительный вес к
    невязкам на старте. Только при обучении."""
    if not train:
        return 0.
    extra = 0.
    parts = {'loss_res': loss_res.detach()}
    if H_PHI_BND > 0 or H_PHI_WALL > 0 or H_PHI_IN > 0:
        lp = loss_fcn(phi_pred[:, _H_SL_BND, 0:1], phi[:, _H_SL_BND, 0:1])
        lw = loss_fcn(phi_pred[:, _H_SL_WALL, 0:1], phi[:, _H_SL_WALL, 0:1])
        li = loss_fcn(phi_pred[:, _H_SL_IN, 0:1], phi[:, _H_SL_IN, 0:1])
        if H_PHI_BND > 0:
            if S0_LAM_B_WALL is None:
                extra = extra + H_PHI_BND * _h_norm['_res0'] * lp / _h_norm['phi_bnd']
            else:   # цикл 9: (λ_w·Σ_стенка + λ·Σ_вход)/N_bnd · R0/D (при λ_w = λ — та же MSE)
                _nw, _ni = phi_pred[:, _H_SL_WALL, 0:1].numel(), phi_pred[:, _H_SL_IN, 0:1].numel()
                extra = extra + _h_norm['_res0'] * (S0_LAM_B_WALL * lw * _nw + H_PHI_BND * li * _ni) / (_nw + _ni) / _h_norm['phi_bnd']
        if H_PHI_WALL > 0:
            extra = extra + H_PHI_WALL * _h_norm['_res0'] * lw / _h_norm['phi_wall']
        if H_PHI_IN > 0:
            extra = extra + H_PHI_IN * _h_norm['_res0'] * li / _h_norm['phi_in']
        parts['phi_bnd'] = lp.detach()
        parts['phi_wall'] = lw.detach()
        parts['phi_inlet'] = li.detach()
    if H_BC_HINGE > 0 or H_BC_HINGE2 > 0:
        bw, bi = _h_bc_batch(v1, v2, v3, phi, s, v_mean, norm_in)
        ew, ei = torch.relu(bw / _H_BC_T['wall'] - 1), torch.relu(bi / _H_BC_T['inlet'] - 1)
        hinge = ew + ei
        hinge2 = ew ** 2 + ei ** 2
        if H_BC_HINGE > 0:
            extra = extra + H_BC_HINGE * _h_norm['_res0'] * hinge
        if H_BC_HINGE2 > 0:
            extra = extra + H_BC_HINGE2 * _h_norm['_res0'] * hinge2
        parts['bc_wall'] = bw.detach()
        parts['bc_inlet'] = bi.detach()
        parts['bc_hinge'] = hinge.detach()
        parts['bc_hinge2'] = hinge2.detach()
    if H_CLS_CONS > 0:
        lc = ((_h_cls(x0, out0, x_label) - _h_cls(x0, out0, x_label)) ** 2).mean()
        extra = extra + H_CLS_CONS * _h_norm['_res0'] * lc / _h_norm['cls']
        parts['cls'] = lc.detach()
    if _h_parts['epoch'] != i:                     # средние за прошлую эпоху -> скаляры metrics
        if _h_parts['n']:
            for k, v in _h_parts['sums'].items():
                logger.report_scalar(title='Loss components', series=k, value=v / _h_parts['n'],
                                     iteration=_h_parts['epoch'])
        if _h_parts['epoch'] is None:
            _h_log('loss parts (1-й батч): ' + ' '.join(f'{k}={v.item():.4g}' for k, v in parts.items()))
        _h_parts.update(epoch=i, sums={}, n=0)
    for k, v in parts.items():
        _h_parts['sums'][k] = _h_parts['sums'].get(k, 0.) + v.item()
    _h_parts['n'] += 1
    return extra

def _ftB__h_forward_wnet(self, x, out, norm_in, norm_out, center_out, l, s, v_mean, x_label, pinn=False):
    """= GAPinn.forward репо (ветка USE_CLS_TOKEN, not SOFT_BC, ANALYTIC_PHI2) с одним отличием (патч wnet, цикл 2,
    согласие постановщика 2026-10-12): v = c·(phi1·n_in + phi2·(v_net ⊙ n_in + w_net)), w_net = f_wnet(признаки
    последнего скрытого слоя flow-головы), f_wnet — Linear(256, 3) с нулевой инициализацией (старт = чекпоинт).
    На плоскости входа phi2 = phi1·d_plane_in = 0 -> v_k = c·phi1·n_in,k по компонентам (как в репо)."""
    if pinn:
        x_grad = x * 2 * l
        x_grad.requires_grad_(True)
        x_proj_enc = self.linear_emb(torch.cat((x_grad.clone().detach() / l / 2, out.unsqueeze(1).repeat(1, x.shape[1], 1)), -1))
        coord = x_grad
    else:
        x_grad = None
        x_proj_enc = self.linear_emb(torch.cat((x, out.unsqueeze(1).repeat(1, x.shape[1], 1)), -1))
        coord = x
    if USE_EMB:
        x_proj_enc = x_proj_enc + self.embedding(x_label)
    cls_tok = self.cls_token.expand(x_proj_enc.shape[0], -1, -1)
    enc_output = self.encoder(torch.cat((cls_tok, x_proj_enc), dim=1))
    cls_out = enc_output[:, 0:1]
    self._h_cls = cls_out   # CLS для доп. точек
    coord_norm = coord / ((l * 2) if pinn else 1)
    phi_pred = self.linear_out_phi(torch.cat((
        cls_out.expand(-1, coord.shape[1], -1), coord_norm,
        out.unsqueeze(1).repeat(1, coord.shape[1], 1)), -1))
    h_flow = self.linear_out_flow[:-1](torch.cat((
        cls_out.expand(-1, _BND_END, -1), coord_norm[:, :_BND_END],
        out.unsqueeze(1).repeat(1, _BND_END, 1), _s0_geo(s[:, :_BND_END], l[:, :_BND_END])), -1))  # S0 geo_in
    pred = self.linear_out_flow[-1](h_flow)
    w_net = self.f_wnet(h_flow)
    center_in = out[:, :3]
    d_plane_in = -(((x_grad / l / 2) - center_in.unsqueeze(1)) * norm_in).sum(-1, keepdim=True) * 2
    phi_pred = torch.cat((phi_pred, phi_pred[..., 0:1] * d_plane_in), dim=-1)
    v = pred[..., :3]
    p = pred[..., 3:]
    c = target_mean_velocity(s[:, :_BND_END]) / v_mean[:, :_BND_END]
    v = ((v * phi_pred[:, :_BND_END, 1:2] + phi_pred[:, :_BND_END, 0:1]) * norm_in[:, :_BND_END]
         + phi_pred[:, :_BND_END, 1:2] * w_net) * c
    self._h_wnet_calls = getattr(self, '_h_wnet_calls', 0) + 1
    if pinn and self._h_wnet_calls % 2000 == 1:   # контроль профиля входа: утечка c·phi2·w_net и отклонение от c·phi1·n_in
        with torch.no_grad():
            _sl = slice(_H_SL_IN.start, min(_H_SL_IN.stop, _BND_END))
            _leak = (phi_pred[:, _sl, 1:2] * w_net[:, _sl] * c[:, _sl]).abs().amax(dim=(0, 1))
            _dev = (v[:, _sl] - phi_pred[:, _sl, 0:1] * norm_in[:, _sl] * c[:, _sl]).abs().amax(dim=(0, 1))
            _ref = (phi_pred[:, _sl, 0:1] * norm_in[:, _sl] * c[:, _sl]).abs().amax(dim=(0, 1))
            _h_log(f'wnet (вызов {self._h_wnet_calls}): вход max|phi2| = {phi_pred[:, _sl, 1].abs().max().item():.3g}; '
                   f'по компонентам max|c·phi2·w_net| = {[round(t, 6) for t in _leak.tolist()]}, '
                   f'max|v − c·phi1·n_in| = {[round(t, 6) for t in _dev.tolist()]}, max|c·phi1·n_in| = {[round(t, 4) for t in _ref.tolist()]}')
    signed_dist = (((x_grad[:, :_BND_END] / l[:, :_BND_END] / 2 if FIX_P_DIST else x[:, :_BND_END]) - center_out[:, :_BND_END])
                   * norm_out[:, :_BND_END]).sum(-1, keepdim=True)
    p = p * signed_dist * (140.0 * target_mean_velocity(s[:, :_BND_END]))  # S0 p_scale_v
    return None, phi_pred, v[..., 0:1], v[..., 1:2], v[..., 2:3], p, x_grad

def _ftB__h_apply_trainable(model):
    # вызывается сразу после freeze_phi_trunk (репо): размораживает выбранные группы
    if hasattr(model, 'f_encoder') and 'trunk' in H_TRAIN:
        raise RuntimeError('ftrunk: исходный trunk должен быть заморожен (H_TRAIN без trunk)')
    groups = {'flow': [model.linear_out_flow], 'phi': [model.linear_out_phi],
              'trunk': [model.linear_emb, model.encoder] + ([model.embedding] if USE_EMB else [])}
    if H_TRAIN != 'last':
        for g in H_TRAIN.split('+'):
            for m in groups[g]:
                for prm in m.parameters():
                    prm.requires_grad_(True)
            if g == 'trunk':
                model.cls_token.requires_grad_(True)
    n_tr = sum(prm.numel() for prm in model.parameters() if prm.requires_grad)
    _h_log(f'H_TRAIN={H_TRAIN}: обучаемых параметров {n_tr}; H_W_MOM={H_W_MOM} H_W_CONT={H_W_CONT} '
           f'H_PHI_BND={H_PHI_BND} H_PHI_WALL={H_PHI_WALL} H_PHI_IN={H_PHI_IN} H_CLS_CONS={H_CLS_CONS} '
           f'H_BC_HINGE={H_BC_HINGE} H_BC_HINGE2={H_BC_HINGE2} budget={_H_BC_T} '
           f'lr={optimizer_all.param_groups[0]["lr"]:.4g}')
    if H_PHI_BND > 0 or H_PHI_WALL > 0 or H_PHI_IN > 0 or H_CLS_CONS > 0 or H_BC_HINGE > 0 or H_BC_HINGE2 > 0:
        _h_calibrate()

def _ftB_freeze_phi_trunk(model):
    """С этой точки обучается только linear_out_flow — веса phi-ветки (linear_emb,
    embedding, encoder, decoder_phi/cls_token, linear_out_phi) больше не должны
    обучаться. Выключаем им requires_grad, чтобы autograd не сохранял активации,
    нужные только для градиента по этим весам. При END_TO_END optimizer_all.step()
    всё ещё вызывается каждый батч на всех параметрах — Adam сам пропускает те, у
    которых grad=None (что и происходит после requires_grad_(False)), их state
    (exp_avg/exp_avg_sq) остаётся нетронутым. На градиент по x (нужен для
    residual-лосса — calc_grad дифференцирует именно по x_grad) это не влияет:
    d(output)/d(x) не зависит от того, требуют ли веса по пути градиент сами."""
    modules = [model.linear_emb, model.encoder, model.linear_out_phi, ga_pinn.linear_out_flow[3], ga_pinn.linear_out_flow[2], ga_pinn.linear_out_flow[1], ga_pinn.linear_out_flow[0]]
    if USE_EMB:
        modules.append(model.embedding)
    if USE_CLS_TOKEN:
        model.cls_token.requires_grad_(False)
    else:
        modules.append(model.decoder_phi)
    for module in modules:
        for param in module.parameters():
            param.requires_grad_(False)

def _ftB__s0_rl_w(k, x):
    """Член k (тензор, уже со своим базовым весом): запомнить значение для обновления весов, вернуть λ_k·x.
    λ — рассчитан на прошлом шаге обучения (лаг 1); вне 2-й фазы / без S5 — x без изменений."""
    if not _s0_rl_on() or not torch.is_tensor(x):
        return x
    if x.requires_grad and ga_pinn.training:   # только шаг обучения (оценка/валидация — без записи)
        _s0_rl['cur'][k] = float(x.detach())
    return _s0_rl['lam'].get(k, 1.0) * x

def _ftB__s0_rl_update():
    """ReLoBRaLo: λ_bal(t,t') = m·softmax(L_i(t)/(T·L_i(t'))); λ = α(ρλ(t−1) + (1−ρ)λ_bal(t,0)) + (1−α)λ_bal(t,t−1)."""
    cur = _s0_rl['cur']
    _s0_rl['cur'] = {}
    if not cur or any(not _s0_math.isfinite(v) for v in cur.values()):
        return
    ks = sorted(cur)
    if _s0_rl['L0'] is None:   # набор членов фиксируется на первом шаге 2-й фазы
        _s0_rl.update(L0={k: max(cur[k], 1e-30) for k in ks}, Lp={k: max(cur[k], 1e-30) for k in ks}, lam={k: 1.0 for k in ks})
        _h_log(f'S0 S5 ReLoBRaLo: старт, члены {ks}, L0 {cur}')
        return
    if set(ks) != set(_s0_rl['L0']):   # неполное наблюдение — пропуск шага, без сброса
        _s0_rl['skip'] = _s0_rl.get('skip', 0) + 1
        return
    cur = {k: max(cur[k], 1e-30) for k in ks}
    m = len(ks)

    def soft(ref):
        z = [min(cur[k] / (S0_RELO_T * ref[k]), 1e6) for k in ks]
        zm = max(z)
        e = [_s0_math.exp(v - zm) for v in z]
        se = sum(e)
        return {k: m * ei / se for k, ei in zip(ks, e)}
    bal_t, bal_0 = soft(_s0_rl['Lp']), soft(_s0_rl['L0'])
    rho = 1.0 if _s0_rl['rng'].random() < S0_RELO_RHO else 0.0
    lam = _s0_rl['lam']
    _s0_rl['lam'] = {k: S0_RELO_ALPHA * (rho * lam[k] + (1 - rho) * bal_0[k]) + (1 - S0_RELO_ALPHA) * bal_t[k] for k in ks}
    _s0_rl['Lp'] = dict(cur)
    _s0_rl['n'] += 1

def _ftB__s0_loss_res(res):
    """Лосс невязок: фаза A и выключенная цель — эталон _h_loss_res; фаза B с mom_tau > 0 — импульс выше цели."""
    if res_only_transition_pending or (S0_MOM_TAU <= 0 and not S0_RELO):
        return _h_loss_res(res)
    mom = 0.
    for k in range(3):
        mk = mse_zero_loss(res[k])
        mom = mom + (S0_MOM_W_LO * mk + H_W_MOM * torch.relu(mk - S0_MOM_TAU) if S0_MOM_TAU > 0 else H_W_MOM * mk)
    cont = H_W_CONT * mse_zero_loss(res[3])
    return (_s0_rl_w('mom', mom) + _s0_rl_w('cont', cont)) / len(res)

def _ftB__s0_bal(v1, v2, v3, phi, s, v_mean, norm_in, norm_out, idx=None):
    """Баланс расходов по сэмплам батча — как в оценке (нормали крышек внутрь): Q_in = S_in·<v·n_in>,
    Q_out = −S_out·<v·n_out>, Q_цель = S_in·<c·phi_GT> (константа); L = mean_b ((Q_in − Q_out)/Q_цель)²."""
    B = v1.shape[0]
    seen = idx if idx is not None else [ix for (oid, ix) in _s0_seen if oid == id(dataset_train)][-B:]
    if len(seen) != B:
        raise RuntimeError(f'S0 баланс: индексы батча не восстановлены ({len(seen)} из {B})')
    s_out = torch.tensor([_h_outlet_area(dataset_train, ix) for ix in seen], device=v1.device, dtype=v1.dtype)
    v = torch.cat((v1, v2, v3), -1)
    s_in = s[:, 0, 0]
    q_in = s_in * (v[:, _H_SL_IN] * norm_in[:, _H_SL_IN]).sum(-1).mean(-1)
    q_out = -s_out * (v[:, _S0_SL_OUT] * norm_out[:, _S0_SL_OUT]).sum(-1).mean(-1)
    c_in = target_mean_velocity(s[:, _H_SL_IN]) / v_mean[:, _H_SL_IN]
    gt = phi.unsqueeze(-1) if SOFT_BC else phi[:, _H_SL_IN, 0:1]
    q_t = (s_in * (c_in * gt).flatten(1).mean(-1)).detach()
    if not (bool(torch.isfinite(q_t).all()) and float(q_t.min()) > 1e-8 and float(s_out.min()) > 0
            and float(s_in.min()) > 0):
        raise RuntimeError(f'S0 баланс: недопустимые Q_цель {q_t.tolist()} / площади {s_in.tolist()} {s_out.tolist()}')
    # Q_in — с detach (постановщик 2026-10-19): баланс тянет только выход и течение внутри; вход держит BC_inlet
    # (на плоскости входа phi2 = 0, v = c·phi1·n_in — без detach градиент баланса сдвигал бы phi1 входа к выходу)
    return (((q_in.detach() - q_out) / q_t) ** 2).mean(), q_in.detach(), q_out.detach(), q_t

def _ftB__s0_obj_terms(i, train, v1, v2, v3, phi, phi_pred, s, v_mean, norm_in, norm_out, upd=True, idx=None):
    """Новые члены лосса (после сборки лосса фазы): баланс расходов (фаза A / B), ограничения ГУ (фаза B)."""
    if not train or not (S0_BAL or S0_OBJ_B or S0_RELO):
        return 0.
    phase_a = res_only_transition_pending
    o = _s0.get('obj')
    if not phase_a and S0_OBJ_B and o is None:
        raise RuntimeError('S0 цикл 6: нет калибровки целей фазы B')
    extra = 0.
    parts = {}
    if S0_BAL and (S0_BAL_A > 0 if phase_a else S0_BAL_B > 0):
        lb, qi, qo, qt = _s0_bal(v1, v2, v3, phi, s, v_mean, norm_in, norm_out, idx)
        extra = extra + (S0_BAL_A * lb if phase_a else _s0_rl_w('bal', S0_BAL_B * o['n2']['R'] * lb / o['n2']['bal']))
        parts['bal'] = float(lb)
        parts['leak_batch'] = float(1 - qo.sum() / qi.sum()) if float(qi.sum()) != 0 else float('nan')
        # лазейка «ослабить течение»: расходы относительно заданного по сэмплам, не только их разность
        parts['q_in_rel'], parts['q_out_rel'] = float((qi / qt).mean()), float((qo / qt).mean())
        parts['q_in_rel_min'], parts['q_out_rel_min'] = float((qi / qt).min()), float((qo / qt).min())
    if not phase_a and S0_ALM:
        n2 = o['n2']
        lw = loss_fcn(phi_pred[:, _H_SL_WALL, 0:1], phi[:, _H_SL_WALL, 0:1])
        li = loss_fcn(phi_pred[:, _H_SL_IN, 0:1], phi[:, _H_SL_IN, 0:1])
        extra = extra + n2['R'] * (o['mu_w'] * lw / n2['lw'] + o['mu_i'] * li / n2['li'])
        if upd:
            with torch.no_grad():
                bw, bi = _h_bc_batch(v1, v2, v3, phi, s, v_mean, norm_in)
            o['ema_w'] = (1 - S0_ALM_EMA) * o['ema_w'] + S0_ALM_EMA * float(bw)
            o['ema_i'] = (1 - S0_ALM_EMA) * o['ema_i'] + S0_ALM_EMA * float(bi)
            parts['bc_wall_batch'], parts['bc_inlet_batch'] = float(bw), float(bi)
            parts['phi_wall'], parts['phi_inlet'] = float(lw), float(li)
    if torch.is_tensor(extra) and not bool(torch.isfinite(extra)):
        raise RuntimeError(f'S0 цикл 6: нечисловой член лосса в эп. {i}: {parts}')
    if upd and _s0_rl_on():   # S5: веса на следующий шаг; в журнал — текущие λ
        for _k, _v in _s0_rl['lam'].items():
            parts['relo_' + _k] = float(_v)
        _s0_rl_update()
    if upd and parts:
        for k, v in parts.items():
            if k.endswith('_min'):   # минимум за эпоху (худший сэмпл), не среднее минимумов батчей
                _s0_op.setdefault('mins', {})[k] = min(_s0_op.get('mins', {}).get(k, float('inf')), v)
            else:
                _s0_op['sums'][k] = _s0_op['sums'].get(k, 0.) + v
        _s0_op['n'] += 1
    return extra

def _ftB__s0_obj_calib(n_batches=10):
    """R_c (эталонная форма _h_loss_res), D_bal, D_w, D_i, уровни BC на батчах — 10 аугментированных батчей
    (seed как у _h_calibrate), ГСЧ обучения сохраняется."""
    cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    acc = {'R': [], 'bal': [], 'lw': [], 'li': [], 'bw': [], 'bi': []}
    try:
        torch.manual_seed(H_EVAL_SEED - 1)
        k = 0
        while k < n_batches:
            for batch in loader_train:
                x, phi, out, norm_in, norm_out, center_out, l, s, v_mean, x_label = [t.cuda() for t in batch]
                x, out, norm_in, norm_out, center_out = _h_augment(x, out, norm_in, norm_out, center_out)
                _, phi_pred, v1, v2, v3, p, x_grad = ga_pinn(x, out, norm_in, norm_out, center_out, l, s, v_mean, x_label,
                                                             pinn=True)
                dv1, dv2, dv3, _, _, _, dp = calc_grad(v1, v2, v3, p, x_grad, div_v_only=True)
                d2 = [_s0_hess_diag(d, x_grad) for d in (dv1, dv2, dv3)] if S0_TRUE_LAP_FLAG else \
                    list(calc_grad(v1, v2, v3, p, x_grad, div_v_only=False)[3:6])
                res = calc_res(v1, v2, v3, p, dv1[:, :_BND_END], dv2[:, :_BND_END], dv3[:, :_BND_END],
                               d2[0][:, :_BND_END], d2[1][:, :_BND_END], d2[2][:, :_BND_END], dp[:, :_BND_END],
                               div_v_only=False)
                acc['R'].append(_h_loss_res(res).item())
                with torch.no_grad():
                    if S0_BAL:
                        acc['bal'].append(_s0_bal(v1, v2, v3, phi, s, v_mean, norm_in, norm_out)[0].item())
                    if phi_pred is not None:
                        acc['lw'].append(loss_fcn(phi_pred[:, _H_SL_WALL, 0:1], phi[:, _H_SL_WALL, 0:1]).item())
                        acc['li'].append(loss_fcn(phi_pred[:, _H_SL_IN, 0:1], phi[:, _H_SL_IN, 0:1]).item())
                        bw, bi = _h_bc_batch(v1, v2, v3, phi, s, v_mean, norm_in)
                        acc['bw'].append(bw.item())
                        acc['bi'].append(bi.item())
                del res, dv1, dv2, dv3, d2, dp, v1, v2, v3, p, phi_pred, x_grad
                k += 1
                if k >= n_batches:
                    break
    finally:
        torch.set_rng_state(cpu_state)
        torch.cuda.set_rng_state_all(cuda_state)
    mean = lambda a: sum(a) / len(a) if a else float('nan')  # noqa: E731
    return {'R': mean(acc['R']), 'bal': max(mean(acc['bal']), 1e-8) if acc['bal'] else None,
            'lw': max(mean(acc['lw']), 1e-12) if acc['lw'] else None, 'li': max(mean(acc['li']), 1e-12) if acc['li'] else None,
            'bw0': mean(acc['bw']) if acc['bw'] else None, 'bi0': mean(acc['bi']) if acc['bi'] else None}

def _ftB__s0_hess_diag(dv, x):
    """Диагональ гессиана: (∂²v/∂x_1², ∂²v/∂x_2², ∂²v/∂x_3²) по точкам; calc_res репо суммирует компоненты d2v ->
    истинный лапласиан Σ_j ∂²v/∂x_j² (оператор репо: Σ_i Σ_j ∂²v/∂x_i∂x_j). Точки независимы (вход энкодера отсоединён
    от x_grad), поэтому grad от суммы по точкам даёт поточечные производные; create_graph — для обратного прохода."""
    return torch.cat([torch.autograd.grad(dv[..., j].sum(), x, create_graph=True)[0][..., j:j + 1] for j in range(3)],
                     -1)

PHASE_B_HELPERS={'target_mean_velocity':_ftB_target_mean_velocity,'_s0_flip_caps':_ftB__s0_flip_caps,'_h_heads_at':_ftB__h_heads_at,'_h_xpts_term':_ftB__h_xpts_term,'_h_calibrate':_ftB__h_calibrate,'_h_extra_loss':_ftB__h_extra_loss,'_h_forward_wnet':_ftB__h_forward_wnet,'_h_apply_trainable':_ftB__h_apply_trainable,'freeze_phi_trunk':_ftB_freeze_phi_trunk,'_s0_rl_w':_ftB__s0_rl_w,'_s0_rl_update':_ftB__s0_rl_update,'_s0_loss_res':_ftB__s0_loss_res,'_s0_bal':_ftB__s0_bal,'_s0_obj_terms':_ftB__s0_obj_terms,'_s0_obj_calib':_ftB__s0_obj_calib,'_s0_hess_diag':_ftB__s0_hess_diag}