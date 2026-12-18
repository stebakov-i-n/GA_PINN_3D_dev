"""Original BC-PINN numerical operations, without service dependencies."""
import math,copy,hashlib,random,io,base64,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.optim as optim
from tqdm import tqdm
from itertools import chain
from geometry import *
from neural import Encoder,Decoder,ResBlock
from training_core import Stage11Runtime,_s0_flip_caps,_h_outlet_area,_s0_hess_diag
from wall_flux import pool_features
_h_math=math
_s0_math=math
_h_log=print


USE_EMB = True
ACT_TF = 'relu'
ACT_DEC = 'wave'
USE_CLS_TOKEN = True
ANALYTIC_PHI2 = True
FIX_P_DIST = True
SOFT_BC = True
SEP_LOS = False
INTERIOR_SIZE = 500
WALLS_SIZE    = 250
INLET_SIZE    = 100
OUTLET_SIZE   = 100
OUTERIOR_SIZE = 250
W_RES = 0.001
W_BC = 1
AREA_SCALED_V_MEAN = True
S_REF = 2e-5
_Q_CARDIAC_OUTPUT = 8.33e-5
_A_AORTA_ROOT = 3e-4
_V_AORTA_ROOT = _Q_CARDIAC_OUTPUT / _A_AORTA_ROOT
V_MEAN = (
    _V_AORTA_ROOT * (S_REF / _A_AORTA_ROOT) ** 0.5  # ≈ 0.072 м/с при S_REF=2e-5
    if AREA_SCALED_V_MEAN else
    0.75  # m/s, фиксированный вариант (исторический Q/S=0.75)
)
_BND_START = INTERIOR_SIZE
_BND_END   = INTERIOR_SIZE + WALLS_SIZE + INLET_SIZE + OUTLET_SIZE
PHI_EPOCHS = 1000000000
DIV_POR = 5
END_TO_END = True
AUGMENT_ROTATION = True
AUGMENT_PERMUTE = True
AUGMENT_REFLECT = True
_H_BC_T = {'wall': 1.5000002698917846e-05, 'inlet': 4.379856990600982e-05}
_H_SL_BND = slice(_BND_START, _BND_START + WALLS_SIZE + INLET_SIZE)
_H_SL_WALL = slice(_BND_START, _BND_START + WALLS_SIZE)
_H_SL_IN = slice(_BND_START + WALLS_SIZE, _BND_START + WALLS_SIZE + INLET_SIZE)
H_EVAL_SEED = 20261010
_S0_SL_OUT = slice(_BND_START + WALLS_SIZE + INLET_SIZE, _BND_END)

def target_mean_velocity(area):
    """Целевая средняя скорость по сечению area (Murray's law, если
    AREA_SCALED_V_MEAN, иначе фиксированная V_MEAN)."""
    if AREA_SCALED_V_MEAN:
        return V_MEAN * torch.sqrt(area / S_REF)
    return V_MEAN

def _sb_geo(s,l):
    return torch.cat((torch.log10(s/S_REF),torch.log10(target_mean_velocity(s)/V_MEAN),torch.log10(2*l/.028)),-1)

def soft68_gain(m):return torch.exp(__import__('math').log(2.)*torch.tanh(m.stage26_log_gain[0]))

def soft68_lr_factor(e):
    assert 0<=e<=15000
    if e<200:return min(1.,(e+1)/200.)
    return .3+.7*(1+__import__('math').cos(__import__('math').pi*(e-200)/14800))/2

class SOAP(optim.Optimizer):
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

class GAPinn(nn.Module):
    def __init__(self, d_hidden_phi=256, d_hidden_v=256, d_model=256, N=4, heads=8):
        super(GAPinn, self).__init__()

        if USE_EMB:
            self.embedding = nn.Embedding(5, d_model)

        self.linear_emb = nn.Linear(9, d_model)

        self.encoder = Encoder(d_model, N, heads)

        if not SOFT_BC:
            # SOFT_BC: phi вообще не предсказывается — Г.У. обеспечиваются
            # soft-лоссами (прилипание/профиль на входе) в run_batches, а не
            # жёсткой фиксацией через phi_pred.
            self.linear_out_phi = nn.Sequential(*[
                            nn.Linear(d_model + (9 if USE_CLS_TOKEN else 0), d_hidden_phi),
                            ResBlock(d_hidden_phi, ACT_DEC),
                            ResBlock(d_hidden_phi, ACT_DEC),
                            ResBlock(d_hidden_phi, ACT_DEC),
                            nn.Linear(d_hidden_phi, 1 if ANALYTIC_PHI2 else 2)
                        ])

        self.linear_out_flow = nn.Sequential(*[
            nn.Linear(d_model + (9 if USE_CLS_TOKEN else 0) + 3, d_hidden_v),
            ResBlock(d_hidden_v, ACT_DEC),
            ResBlock(d_hidden_v, ACT_DEC),
            ResBlock(d_hidden_v, ACT_DEC),
            nn.Linear(d_hidden_v, 4)
        ])

        if USE_CLS_TOKEN:
            # обучаемый CLS-токен: добавляется к последовательности точек перед
            # энкодером, его выход после self-attention — общий вектор геометрии,
            # который вместе с координатами точки напрямую подаётся в MLP phi/flow
            # (без decoder_phi/cross-attention).
            self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)       
        else:
            self.decoder_phi = Decoder(d_model, N, heads)
            # self.decoder_flow = Decoder(d_model, N, heads)


    def forward(self, x, out, norm_in, norm_out, center_out, l, s, v_mean, x_label, pinn=False):
        if pinn:
            x_grad = x * 2 * l
            # x_grad = x
            x_grad.requires_grad_(True)
            x_proj_enc = self.linear_emb(torch.cat((x_grad.clone().detach() / l / 2, out.unsqueeze(1).repeat(1, x.shape[1], 1)), -1))                 # (B, N, d_model)
            if USE_EMB:
                label_emb = self.embedding(x_label)        # (B, N, d_model)
                x_proj_enc = x_proj_enc + label_emb

            if not USE_CLS_TOKEN:
                x_proj_dec = self.linear_emb(torch.cat((x_grad / l / 2, out.unsqueeze(1).repeat(1, x.shape[1], 1)), -1))                 # (B, N, d_model)
            coord = x_grad
        else:
            x_grad = None
            x_proj_enc = self.linear_emb(torch.cat((x, out.unsqueeze(1).repeat(1, x.shape[1], 1)), -1))
            if USE_EMB:
                label_emb = self.embedding(x_label)        # (B, N, d_model)
                x_proj_enc = x_proj_enc + label_emb
            if not USE_CLS_TOKEN:
                x_proj_dec = x_proj_enc
            coord = x

        if USE_CLS_TOKEN:
            cls_tok = self.cls_token.expand(x_proj_enc.shape[0], -1, -1)                        # (B, 1, d_model)
            enc_output = self.encoder(torch.cat((cls_tok, x_proj_enc), dim=1))
            cls_out = enc_output[:, 0:1]                                                        # (B, 1, d_model)
            self._h_cls = cls_out

            coord_norm = coord / ((l * 2) if pinn else 1)

            if not SOFT_BC:
                phi_pred = self.linear_out_phi(torch.cat((
                    cls_out.expand(-1, coord.shape[1], -1), coord_norm,
                    out.unsqueeze(1).repeat(1, coord.shape[1], 1)), -1))

            flow_input = torch.cat((
                cls_out.expand(-1, _BND_END, -1), coord_norm[:, :_BND_END],
                out.unsqueeze(1).repeat(1, _BND_END, 1), _sb_geo(s[:, :_BND_END], l[:, :_BND_END])), -1)
            pred = self.linear_out_flow(flow_input)
            pressure_raw = self.stage11_pressure(flow_input)[...,3:4]*soft68_gain(self)
        else:
            e_outputs = self.encoder(x_proj_enc)

            if not SOFT_BC:
                d_output_phi = self.decoder_phi(x_proj_dec, e_outputs)
                phi_pred = self.linear_out_phi(d_output_phi)
            d_output_flow = self.decoder_phi(x_proj_dec[:, :_BND_END], e_outputs[:, :_BND_END])
            pred = self.linear_out_flow(d_output_flow)

        if not SOFT_BC and ANALYTIC_PHI2:
            # phi2 = phi1 * d_plane_in: аналитический сигнед-дистанс до плоскости
            # входа (center_in, norm_in) вместо второй выучиваемой функции — тот же
            # приём, что и signed_dist для p ниже, поэтому берём "x", а не coord/x_grad.
            center_in = out[:, :3]
            d_plane_in = -(((x_grad / l / 2) - center_in.unsqueeze(1)) * norm_in).sum(-1, keepdim=True) * 2
            phi_pred = torch.cat((phi_pred, phi_pred[..., 0:1] * d_plane_in), dim=-1)

        v = pred[..., :3]
        p = pressure_raw

        if not SOFT_BC:
            v = (v * phi_pred[:, :_BND_END, 1:2]
                      + phi_pred[:, :_BND_END, 0:1]) * norm_in[:, :_BND_END] * (target_mean_velocity(s[:, :_BND_END]) / v_mean[:, :_BND_END])     # (B, _BND_END, 3) 
        else:
            v = v * (target_mean_velocity(s[:, :_BND_END]) / v_mean[:, :_BND_END])
        # SOFT_BC: v остаётся "сырым" выходом сети — Г.У. (прилипание, профиль
        # на входе) обеспечиваются отдельными soft-лоссами в run_batches, а не
        # жёстким умножением на phi здесь. Давление ниже фиксируется как раньше.

        signed_dist = (((x_grad[:, :_BND_END] / l[:, :_BND_END] / 2 if FIX_P_DIST else x[:, :_BND_END]) - center_out[:, :_BND_END])
                       * norm_out[:, :_BND_END]).sum(-1, keepdim=True)

        p = p * signed_dist * (140.0 * target_mean_velocity(s[:, :_BND_END]))                       # (B, _BND_END, 1)

        return None, (None if SOFT_BC else phi_pred), v[..., 0:1], v[..., 1:2], v[..., 2:3], p, x_grad

def _h_heads_at(xe, out, norm_in, norm_out, center_out, l, s, v_mean):
    m = ga_pinn
    K = xe.shape[1]
    xg = xe * 2 * l
    xg.requires_grad_(True)
    cn = xg / (l * 2)
    o = out.unsqueeze(1).expand(-1, K, -1)
    cls = m._h_cls.expand(-1, K, -1)
    inputs=torch.cat((cls, cn, o, _sb_geo(s.expand(-1,K,-1), l.expand(-1,K,-1))), -1)
    pred = m.linear_out_flow(inputs)
    c = target_mean_velocity(s) / v_mean
    v = pred[..., :3] * c
    sd = (((xg / l / 2 if FIX_P_DIST else xe) - center_out) * norm_out).sum(-1, keepdim=True)
    p = m.stage11_pressure(inputs)[...,3:4]*soft68_gain(m) * sd * (140.0 * target_mean_velocity(s))
    return v[..., 0:1], v[..., 1:2], v[..., 2:3], p, xg

def soft_curr_weights(epoch,config):
    t=min(1.,max(0.,epoch/15000.));blend=t*t*(3.-2.*t)
    return .1+(1.25-.1)*blend,.01+(1.5-.01)*blend

def soft_curr_terms(res,velocity,target,U,L,s_in,s_out,ni,no,wall,inlet,outlet):
    # U,L have shape [batch,1,1]; fluxes are positive into/out of the domain.
    assert bool((U>0).all()) and bool((L>0).all())
    qi=s_in*(velocity[:,inlet]*ni[:,inlet]).sum(-1).mean(-1)
    qo=-s_out*(velocity[:,outlet]*no[:,outlet]).sum(-1).mean(-1)
    qt=(s_in*(target*ni[:,inlet]).sum(-1).mean(-1)).detach()
    assert bool(torch.isfinite(qt).all()) and bool((qt>1e-12).all())
    nu=3e-3/1050.
    accel=U.square()/L+nu*U/L.square()
    terms=dict(wall=(velocity[:,wall]/U).square().mean(),
               inlet=((velocity[:,inlet]-target)/U).square().mean(),
               flow=(((qi-qt)/qt).square()+((qo-qi)/qt).square()).mean(),
               div=(res[3]/(U/L)).square().mean(),
               mom=sum((r/accel).square().mean() for r in res[:3])/3.)
    return terms,(qi,qo,qt)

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
        _soft71_wall_records.append((id(self),index+(len(self.data) if inlet=='outlet' else 0),idx_w.clone()))
        if len(_soft71_wall_records)>4096:del _soft71_wall_records[:-512]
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

def run_curriculum(loader, i, train):
    """Проход по одному loader'у: forward/residuals для каждого батча.

    При train=False веса не обновляются (нет zero_grad/backward/step),
    но autograd-граф по x всё равно нужен calc_grad для residual-лоссов.
    """
    if train:assert END_TO_END and SOFT_BC and not SEP_LOS and len(loader)%2==0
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

    for _soft68_b,(x, phi, out, norm_in, norm_out, center_out, l, s, v_mean, x_label) in enumerate(tqdm(loader)):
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
                if _soft68_b%2==0:optimizer_all.zero_grad(set_to_none=True)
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
            loss = _sc.loss(res,v1,v2,v3,phi,l,s,v_mean,norm_in,norm_out,i,train)

        if SOFT_BC:
            loss_noslip,loss_inlet = _sc.boundary(v1,v2,v3,phi,s,v_mean,norm_in)
        elif compute_phi_loss:
            # ANALYTIC_PHI2: phi_pred[...,1] аналитически выведен из phi_pred[...,0],
            # а не выучен — сравнивать его с GT phi2 незачем, супервизия только phi1.
            loss_phi = loss_fcn(phi_pred[..., 0:1], phi[..., 0:1]) if ANALYTIC_PHI2 else loss_fcn(phi_pred, phi)

            loss = loss * S0_W_RES_A + S0_PHI_ALL * loss_phi
            if train:
                loss = loss + S0_LAM_A * loss_fcn(phi_pred[:, _H_SL_BND, 0:1], phi[:, _H_SL_BND, 0:1])
                loss = loss + S0_LAM_A_WALL * loss_fcn(phi_pred[:, _H_SL_WALL, 0:1], phi[:, _H_SL_WALL, 0:1])
        # else: END_TO_END phase 2 (i >= PHI_EPOCHS) — loss остаётся только res*W_RES.

        if train:
            if SEP_LOS and not SOFT_BC and is_flow_epoch and compute_phi_loss:
                loss_res.backward(inputs=list(ga_pinn.linear_out_flow.parameters()), retain_graph=True)
                loss_phi.backward(inputs=list(ga_pinn.linear_out_phi.parameters()))
            else:
                (loss/2).backward()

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
                    if (_soft68_b+1)%2==0:optimizer_all.step()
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

def run_main(loader, i, train):
    """Проход по одному loader'у: forward/residuals для каждого батча.

    При train=False веса не обновляются (нет zero_grad/backward/step),
    но autograd-граф по x всё равно нужен calc_grad для residual-лоссов.
    """
    if train:assert END_TO_END and SOFT_BC and not SEP_LOS and len(loader)%2==0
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

    for _soft68_b,(x, phi, out, norm_in, norm_out, center_out, l, s, v_mean, x_label) in enumerate(tqdm(loader)):
        x, phi, out, norm_in, norm_out, center_out, l, s, v_mean, x_label = \
            x.to('cuda'), phi.to('cuda'), out.to('cuda'), norm_in.to('cuda'), norm_out.to('cuda'), center_out.to('cuda'), l.to('cuda'), s.to('cuda'), v_mean.to('cuda'), x_label.to('cuda')

        _h_x0, _h_out0 = x, out
        T=None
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
                if _soft68_b%2==0:optimizer_all.zero_grad(set_to_none=True)
            elif is_flow_epoch:
                optimizer_flow.zero_grad()
            else:
                optimizer_phi.zero_grad()

        _sc.batch=(x,phi,out,norm_in,norm_out,center_out,l,s,v_mean,x_label);_sc.T=T
        _sc.bc_batch=(out,norm_in,norm_out,center_out,l,s,v_mean,T)
        _sc.microbatch_index=_soft68_b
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
            loss = _sc.loss(res,v1,v2,v3,phi,l,s,v_mean,norm_in,norm_out,i,train)

        if SOFT_BC:
            loss_noslip,loss_inlet = _sc.boundary(v1,v2,v3,phi,s,v_mean,norm_in)
        elif compute_phi_loss:
            # ANALYTIC_PHI2: phi_pred[...,1] аналитически выведен из phi_pred[...,0],
            # а не выучен — сравнивать его с GT phi2 незачем, супервизия только phi1.
            loss_phi = loss_fcn(phi_pred[..., 0:1], phi[..., 0:1]) if ANALYTIC_PHI2 else loss_fcn(phi_pred, phi)

            loss = loss * S0_W_RES_A + S0_PHI_ALL * loss_phi
            if train:
                loss = loss + S0_LAM_A * loss_fcn(phi_pred[:, _H_SL_BND, 0:1], phi[:, _H_SL_BND, 0:1])
                loss = loss + S0_LAM_A_WALL * loss_fcn(phi_pred[:, _H_SL_WALL, 0:1], phi[:, _H_SL_WALL, 0:1])
        # else: END_TO_END phase 2 (i >= PHI_EPOCHS) — loss остаётся только res*W_RES.

        if train:
            if SEP_LOS and not SOFT_BC and is_flow_epoch and compute_phi_loss:
                loss_res.backward(inputs=list(ga_pinn.linear_out_flow.parameters()), retain_graph=True)
                loss_phi.backward(inputs=list(ga_pinn.linear_out_phi.parameters()))
            else:
                (loss/2).backward()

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
                    if (_soft68_b+1)%2==0:optimizer_all.step()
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

class _SoftCurrState(Stage11Runtime):
    def arguments(self,velocity,phi,l,s,vm,ni,no,ds):
            g=self.g;B=velocity.shape[0]
            seen=[ix for oid,ix in g['_s0_seen'] if oid==id(ds)][-B:]
            assert len(seen)==B,'SOFT flux: missing dataset indices'
            so=velocity.new_tensor([g['_h_outlet_area'](ds,ix) for ix in seen])
            U=g['target_mean_velocity'](s[:,:1]);L=2*l[:,:1]
            inlet=g['_H_SL_IN'];target=g['target_mean_velocity'](s[:,inlet])/vm[:,inlet]*phi.unsqueeze(-1)*ni[:,inlet]
            return (target,U,L,s[:,0,0],so,ni,no,g['_H_SL_WALL'],inlet,g['_S0_SL_OUT']),seen
    def boundary(self,v1,v2,v3,phi,s,vm,ni):
            g=self.g;velocity=torch.cat((v1,v2,v3),-1);U=g['target_mean_velocity'](s[:,:1])
            inlet=g['_H_SL_IN'];target=g['target_mean_velocity'](s[:,inlet])/vm[:,inlet]*phi.unsqueeze(-1)*ni[:,inlet]
            return (velocity[:,g['_H_SL_WALL']]/U).square().mean(),((velocity[:,inlet]-target)/U).square().mean()
    def loss(self,res,v1,v2,v3,phi,l,s,vm,ni,no,epoch,train):
            g=self.g;velocity=torch.cat((v1,v2,v3),-1)
            args,_=self.arguments(velocity,phi,l,s,vm,ni,no,g['dataset_train'] if train else g['dataset_val'])
            terms,(qi,qo,qt)=soft_curr_terms(res,velocity,*args)
            ad,am=soft_curr_weights(epoch,self.cfg)
            weighted=dict(terms,wall=3.*terms['wall'],inlet=1.5*terms['inlet'],div=ad*terms['div'],mom=am*terms['mom'])
            total=sum(weighted.values())
            if not bool(torch.isfinite(total)):raise RuntimeError('SOFT curriculum: non-finite loss')
            if train:
                if epoch%1000==0 and self.diagnostic_epoch!=epoch:
                    self.gradient_probe(weighted,epoch);self.diagnostic_epoch=epoch
                values={k:float(v.detach()) for k,v in terms.items()}
                values.update(total=float(total.detach()),a_div=ad,a_mom=am,
                              q_in_rel=float((qi/qt).mean().detach()),q_out_rel=float((qo/qt).mean().detach()),
                              mass_error=float(((qo-qi)/qt).square().mean().detach()))
                for k,v in values.items():self.sums[k]=self.sums.get(k,0.)+v
                self.batches+=1
            return total
    def gradient_probe(self,terms,epoch):
            parameters=[q for group in self.groups.values() for q in group]
            assert all(q.requires_grad for q in parameters),'Encoder unexpectedly frozen'
            gradients={key:torch.autograd.grad(value,parameters,retain_graph=True,allow_unused=True)
                       for key,value in terms.items()}
            logger=self.g['logger'];split=len(self.groups['encoder'])
            result={}
            for group,indices in [('encoder',range(split)),('flow',range(split,len(parameters)))]:
                norms={}
                for key,values in gradients.items():
                    squares=[values[j].detach().square().sum() for j in indices if values[j] is not None]
                    norm=float(torch.sqrt(sum(squares))) if squares else 0.
                    assert math.isfinite(norm)
                    logger.report_scalar(title='SOFT gradients '+group,series=key,value=norm,iteration=epoch)
                    norms[key]=norm
                data=[];physics=[]
                for j in indices:
                    zero=torch.zeros_like(parameters[j])
                    data.append(sum((gradients[k][j].detach() for k in ('wall','inlet','flow') if gradients[k][j] is not None),zero))
                    physics.append(sum((gradients[k][j].detach() for k in ('div','mom') if gradients[k][j] is not None),torch.zeros_like(zero)))
                dot=sum((a*b).sum() for a,b in zip(data,physics))
                denominator=torch.sqrt(sum(a.square().sum() for a in data)*sum(b.square().sum() for b in physics)).clamp_min(1e-30)
                cosine=float(dot/denominator)
                logger.report_scalar(title='SOFT gradients '+group,series='BC_flow_vs_PDE_cosine',value=cosine,iteration=epoch)
                result[group]=dict(norms,BC_flow_vs_PDE_cosine=cosine)
            self.g['_h_log']('SOFT gradient probe @'+str(epoch)+': '+json.dumps(result))
            self.g['_s0']['soft_curriculum_gradient_probe']=dict(epoch=epoch,groups=result)


class Early58():
    def persist(self):
            self.state.update(epoch=self.epoch+1,multipliers=self.mult.tolist(),gradient_ema=None if self.grad_ema is None else self.grad_ema.tolist(),
                              lambdas=self.lam.tolist(),penalties=self.mu.tolist(),constraint_square_ema=self.v.tolist(),previous_augmented_loss=self.previous)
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


def soft_bc_progress(epoch,config):
    p=config['boundary_package'];t=min(1.,max(0.,(epoch-p['source_epoch'])/p['ramp_epochs']))
    return t*t*(3.-2.*t)

def soft_bc_mix(uniform,adaptive,count,extra,progress):
    return uniform+progress*extra/(count+extra)*(adaptive-uniform)

def soft_bc_choose(score,k,generator):
    assert score.ndim==2 and score.shape[1]>=k and bool(torch.isfinite(score).all()) and bool((score>=0).all())
    score=score.detach();probability=score/score.mean(1,keepdim=True).clamp_min(1e-30)+1.
    return torch.multinomial(probability,k,replacement=False,generator=generator)

def soft_bc_adaptive(self,terms,epoch):
    g=self.g;p=self.cfg['boundary_package'];ds=g['dataset_train']
    out,ni,no,co,l,s,vm,T=self.bc_batch;B=out.shape[0]
    ids=[ix for oid,ix in g['_s0_seen'] if oid==id(ds)][-B:];assert len(ids)==B
    args=(out,ni[:,:1],no[:,:1],co[:,:1],l[:,:1],s[:,:1],vm[:,:1])
    U=g['target_mean_velocity'](s[:,:1]);progress=soft_bc_progress(epoch,self.cfg)
    result=dict(terms);stats={};cls=self.model._h_cls
    for side,native in (('wall',g['WALLS_SIZE']),('inlet',g['INLET_SIZE'])):
        k=p['extra_points'][side];count=p['candidate_multiplier']*k
        points=[];profiles=[]
        for index in ids:
            agg=ds.data[index%len(ds.data)]
            surface='walls' if side=='wall' else ('inlet' if index<len(ds.data) else 'outlet')
            pool=agg['x_dict'][surface];assert len(pool)>=count,(surface,len(pool),count)
            indices=torch.randperm(len(pool),device=pool.device,generator=self.generator(pool.device,'bc_'+side+'_pool'))[:count]
            points.append(pool[indices])
            if side=='inlet':profiles.append(agg['phi_w_dict'][surface][indices])
        points=torch.stack(points).to(out)
        if T is not None:points=points@T.transpose(-1,-2)
        if side=='wall':target=torch.zeros_like(points)
        else:
            phi=torch.stack(profiles).to(out)
            assert phi.shape==(B,count)
            target=g['target_mean_velocity'](s[:,:1])/vm[:,:1]*phi[...,None]*ni[:,:1]
        with torch.no_grad():
            a,b,c,_,_=g['_h_heads_at'](points,*args)
            score=((torch.cat((a,b,c),-1)-target)/U).norm(dim=-1)
            choice=soft_bc_choose(score,k,self.generator(points.device,'bc_'+side+'_choice'))
        selected=points.gather(1,choice[...,None].expand(-1,-1,3))
        target=target.gather(1,choice[...,None].expand(-1,-1,3))
        a,b,c,_,_=g['_h_heads_at'](selected,*args)
        adaptive=((torch.cat((a,b,c),-1)-target)/U).square().mean()
        result[side]=soft_bc_mix(terms[side],adaptive,native,k,progress)
        stats.update({side+'_uniform':float(terms[side].detach()),side+'_adaptive':float(adaptive.detach()),
            side+'_candidate_score':float(score.mean()),side+'_selected_score':float(score.gather(1,choice).mean()),
            side+'_extra_points':k,side+'_candidates':count})
    assert self.model._h_cls is cls,'Boundary head calls changed the native CLS graph'
    self.bc_batches+=1;self.bc_stats=stats
    return result,stats

def soft71_lr(e):
    t=e-15000;assert t>=0
    if t<=10000:return 2e-4*(.2+1.3*(1+math.cos(math.pi*t/10000))/2)
    cycle,pos=divmod(t,10000);scale=1.-.05*cycle;assert scale>0
    previous=.2*(scale+.05)
    if pos<=200:return 2e-4*(previous+(1.5*scale-previous)*pos/200)
    return 2e-4*scale*(.2+1.3*(1+math.cos(math.pi*(pos-200)/9800))/2)

def soft71_choose(score,k,generator):
    score=score.detach();assert score.ndim==2 and score.shape[1]>=k and torch.isfinite(score).all() and (score>=0).all()
    return torch.multinomial(score/score.mean(1,keepdim=True).clamp_min(1e-30)+1,k,replacement=False,generator=generator)

def soft71_mix(native,extra,n,k):return (n*native+k*extra)/(n+k)

def soft71_flux(velocity,normal,area,qt):
    assert (qt>0).all()
    vn=(velocity*normal).sum(-1)
    outward=vn.clamp_min(0).mean(1)*area/qt
    inward=(-vn).clamp_min(0).mean(1)*area/qt
    return (outward.square()+inward.square()).mean(),outward,inward

class Soft71Adaptive(Early58):
    names=('momentum','div','wall','inlet','Q','wall_flux')
    def __init__(self,g,rt,reference):
        self.g,self.rt,self.kind=g,rt,'COMBINED';self.epoch=14999;self.reference=float(reference)
        self.mult=np.ones(6);self.grad_ema=None;self.lam=np.ones(6);self.mu=np.zeros(6);self.v=np.zeros(6);self.previous=None
        self.records=[];self.norm_records=[]
        self.params=rt.shared
        self.state=dict(kind='COMBINED',source_epoch=15000,target_epoch=g['H_END'],reference=self.reference,terms=list(self.names),updates=0,gradient_updates=0,pressure_gradient_active=True,CFD_training=False,direct_BC_native=True,extra_direct_BC=False)
        g['_s0']['soft71_adaptive']=self.state;self.persist()
    def restore(self,saved):
        assert saved['kind']=='COMBINED' and saved['terms']==list(self.names)
        self.reference=float(saved['reference']);assert math.isfinite(self.reference) and self.reference>0
        self.mult=np.array(saved['multipliers']);self.grad_ema=None if saved['gradient_ema'] is None else np.array(saved['gradient_ema'])
        self.lam=np.array(saved['lambdas']);self.mu=np.array(saved['penalties']);self.v=np.array(saved['constraint_square_ema']);self.previous=saved['previous_augmented_loss']
        self.epoch=int(saved['epoch'])-1;self.state.clear();self.state.update(copy.deepcopy(saved));self.state['target_epoch']=self.g['H_END'];self.persist()
    def compose_terms(self,terms,epoch,pde_active=True):
        self.epoch=epoch
        assert torch.isfinite(terms).all() and (terms>=-1e-7).all()
        if (epoch-15000)%50==0:
            norms=[]
            for val in terms:
                grads=torch.autograd.grad(val,self.params,allow_unused=True,retain_graph=True)
                norms.append(math.sqrt(sum(float(a.detach().double().square().sum()) for a in grads if a is not None)))
            self.norm_records.append(norms)
        c=terms/self.reference
        contribution=self.reference*(c*c.new_tensor(self.lam)+.5*c.square()*c.new_tensor(self.mu))
        # Adaptation observes real full-point losses on every batch; no synthetic zero constraints.
        weighted=contribution*c.new_tensor(self.mult)
        out=(weighted if pde_active else weighted[2:]).sum()
        self.state['PDE_active_in_objective']=bool(pde_active)
        assert torch.isfinite(out)
        self.records.append((c.detach().cpu().numpy(),float(contribution.sum().detach())))
        self.state['last_raw_terms']={k:float(v.detach()) for k,v in zip(self.names,terms)};self.state['last_objective']=float(out.detach())
        return out

def soft103_pde_enabled(step):
    return step%10==0

class Soft71Main(_SoftCurrState):
    interior=Stage11Runtime.interior
    def generator(self,device,purpose):
            key=(str(device),purpose)
            if key not in self.generators:
                seed=int.from_bytes(hashlib.sha256(('soft71_'+purpose).encode()).digest()[:4],'little')
                self.generators[key]=torch.Generator(device=device).manual_seed(seed)
            return self.generators[key]
    def head_arguments(self):
            x,phi,out,ni,no,co,l,s,vm,xl=self.batch
            return out,ni[:,:1],no[:,:1],co[:,:1],l[:,:1],s[:,:1],vm[:,:1]
    def residuals_at(self,points,score=False,div_only=False):
            v1,v2,v3,p,xg=self.heads(points,*self.head_arguments())
            dv=[torch.autograd.grad(v.sum(),xg,create_graph=not(score and div_only),retain_graph=True)[0] for v in (v1,v2,v3)]
            if div_only:
                div=sum(d[...,j:j+1] for j,d in enumerate(dv));return div.detach() if score else div
            dp=torch.autograd.grad(p.sum(),xg,create_graph=not score,retain_graph=True)[0]
            d2=[torch.stack([torch.autograd.grad(d[...,j].sum(),xg,create_graph=not score,retain_graph=True)[0][...,j] for j in range(3)],-1) for d in dv]
            res=self.g['calc_res'](v1,v2,v3,p,*dv,*d2,dp,div_v_only=False)
            return [r.detach() for r in res] if score else res
    def pde_rad(self,terms,res,U,L):
            result=dict(terms);n=self.g['INTERIOR_SIZE'];N=res[0].shape[1];k=500
            accel=U.square()/L+(3e-3/1050)*U/L.square()
            for mode in ('mom','div'):
                points=self.interior(2000,purpose=mode+'_pool');cls=self.model._h_cls
                try:
                    self.model._h_cls=cls.detach()
                    rr=self.residuals_at(points,score=True,div_only=mode=='div')
                    score=sum(r.squeeze(-1).square() for r in rr[:3]) if mode=='mom' else rr.squeeze(-1).square()
                    chosen=soft71_choose(score,k,self.generator(points.device,mode+'_choice'))
                finally:self.model._h_cls=cls
                selected=points.gather(1,chosen[...,None].expand(-1,-1,3))
                rr=self.residuals_at(selected,div_only=mode=='div')
                if mode=='mom':
                    extra=sum((r/accel).square().mean() for r in rr[:3])/3
                    uniform=sum((r[:,:n]/accel).square().mean() for r in res[:3])/3
                else:extra=(rr/(U/L)).square().mean();uniform=(res[3][:,:n]/(U/L)).square().mean()
                result[mode]=terms[mode]+n/N*k/(n+k)*(extra-uniform)
            return result
    def flux(self,velocity,qt):
            ds=self.g['dataset_train'];b=velocity.shape[0];ids=[ix for oid,ix in self.g['_s0_seen'] if oid==id(ds)][-b:]
            records=[v for v in self.g['_soft71_wall_records'] if v[0]==id(ds)][-b:]
            assert [r[1] for r in records]==ids
            normals=torch.stack([self.normal_cache[ix%len(ds.data)][rec[2]] for ix,rec in zip(ids,records)]).to(velocity)
            if self.T is not None:normals=normals@self.T.transpose(-1,-2)
            area=velocity.new_tensor([self.area_cache[ix%len(ds.data)] for ix in ids])
            return soft71_flux(velocity[:,self.g['_H_SL_WALL']],normals,area,qt)
    def raw(self,res,v1,v2,v3,phi,l,s,vm,ni,no,train,sampling):
            velocity=torch.cat((v1,v2,v3),-1);ds=self.g['dataset_train'] if train else self.g['dataset_val']
            args,_=self.arguments(velocity,phi,l,s,vm,ni,no,ds)
            pde_res=res
            if train:
                assert all(r.shape[1]==950 for r in res)
                self.pde103_witness=dict(full_points=950,loss_points=950,stride=1,momentum_RAD=False,div_RAD=False,BC_RAD=True,schedule='every_tenth_optimizer_step')
            terms,flows=soft_curr_terms(pde_res,velocity,*args)
            if sampling:
                terms,_=soft_bc_adaptive(self,terms,15001)
            flux=self.flux(velocity,flows[2])[0] if train else terms['wall']*0
            return torch.stack((1.5*terms['mom'],1.25*terms['div'],3*terms['wall'],1.5*terms['inlet'],terms['flow'],flux)),flows
    def loss(self,res,v1,v2,v3,phi,l,s,vm,ni,no,epoch,train):
            raw,flows=self.raw(res,v1,v2,v3,phi,l,s,vm,ni,no,train,train)
            terms=raw*raw.new_tensor([1,1,1,1,1,self.alpha])
            # Both accumulated microbatches use the same gate. Absolute step clock survives resume.
            optimizer_step=self.step_count+self.microbatch_index//2
            pde_active=soft103_pde_enabled(optimizer_step) if train else True
            total=self.adapt.compose_terms(terms,epoch,pde_active=pde_active) if train else terms.sum()
            if train:
                self.pde103_counts[0 if pde_active else 1]+=1
                if len(self.pde103_first_batches)<20:self.pde103_first_batches.append(dict(step=optimizer_step,microbatch=self.microbatch_index,PDE_active=pde_active,points=950))
            if train:
                for k,v in zip(self.adapt.names,terms):self.sums[k]=self.sums.get(k,0)+float(v.detach())
                self.batches+=1
            return total
    def calibrate_main(self):
            g=self.g;saved=self.rng_state();mode=self.model.training;seen={k:list(g[k]) for k in ('_h_seen','_s0_seen','_soft71_wall_records')};cls=getattr(self.model,'_h_cls',None)
            rows=[]
            assert len(g['loader_train'])==4, 'Calibration requires four uniform batches'
            try:
                torch.manual_seed(20261130);self.model.train()
                for raw in g['loader_train']:
                    batch=tuple(t.to('cuda') for t in raw);self.batch=batch;self.T=None
                    x,phi,out,ni,no,co,l,s,vm,xl=batch
                    _,_,a,b,c,p,xg=self.model(x,out,ni,no,co,l,s,vm,xl,pinn=True)
                    res=self.residuals_at(x[:,:g['_BND_END']]);terms,_=self.raw(res,a,b,c,phi,l,s,vm,ni,no,True,False)
                    def norm(v):return math.sqrt(sum(float(q.detach().double().square().sum()) for q in torch.autograd.grad(v,self.shared,allow_unused=True,retain_graph=True) if q is not None))
                    rows.append(dict(pde_grad=norm(terms[:2].sum()),flux_grad=norm(terms[5]),terms=terms.detach().cpu().tolist()))
                assert len(rows)==4 and all(math.isfinite(x) for r in rows for x in [r['pde_grad'],r['flux_grad']]+r['terms'])
                pde=float(np.mean([r['pde_grad'] for r in rows]));flux=float(np.mean([r['flux_grad'] for r in rows]));assert pde>0 and flux>1e-15
                self.alpha=.05*pde/flux;values=np.array([r['terms'] for r in rows]);values[:,5]*=self.alpha;reference=float(values.sum(1).mean());assert math.isfinite(self.alpha) and self.alpha>0 and math.isfinite(reference) and reference>0
                self.calibration=dict(source_epoch=15000,uniform_batches=len(rows),H22_alpha=self.alpha,pde_grad=pde,flux_grad=flux,ratio=.05,reference=reference,rows=rows)
                Path(g['H_OUT'],'soft71_calibration.json').write_text(json.dumps(self.calibration,indent=2),encoding='utf8')
                self.adapt=Soft71Adaptive(g,self,reference)
            finally:
                self.restore_rng(saved);self.model.train(mode);self.model._h_cls=cls
                for k,v in seen.items():g[k][:]=v
            print('SOFT71_CALIBRATED',self.alpha,reference,flush=True)


def raw_full_rad(self,res,v1,v2,v3,phi,l,s,vm,ni,no,train,sampling):
        velocity=torch.cat((v1,v2,v3),-1);ds=self.g['dataset_train'] if train else self.g['dataset_val']
        args,_=self.arguments(velocity,phi,l,s,vm,ni,no,ds)
        terms,flows=soft_curr_terms(res,velocity,*args)
        if sampling:
            terms=self.pde_rad(terms,res,args[1],args[2]);terms,_=soft_bc_adaptive(self,terms,15001)
        flux=self.flux(velocity,flows[2])[0] if train else terms['wall']*0
        return torch.stack((1.5*terms['mom'],1.25*terms['div'],3*terms['wall'],1.5*terms['inlet'],terms['flow'],flux)),flows

def raw_half(self,res,v1,v2,v3,phi,l,s,vm,ni,no,train,sampling):
        velocity=torch.cat((v1,v2,v3),-1);ds=self.g['dataset_train'] if train else self.g['dataset_val']
        args,_=self.arguments(velocity,phi,l,s,vm,ni,no,ds)
        if train:
            assert all(r.shape[1]==res[0].shape[1] and r.shape[1]%2==0 for r in res)
            pde_res=[r[:,::2] for r in res]
            self.pde84_witness=dict(full_points=res[0].shape[1],loss_points=pde_res[0].shape[1],stride=2,momentum_RAD=False,div_RAD=False,BC_RAD=True)
        else:pde_res=res
        terms,flows=soft_curr_terms(pde_res,velocity,*args)
        if sampling:
            terms,_=soft_bc_adaptive(self,terms,15001)
        flux=self.flux(velocity,flows[2])[0] if train else terms['wall']*0
        return torch.stack((1.5*terms['mom'],1.25*terms['div'],3*terms['wall'],1.5*terms['inlet'],terms['flow'],flux)),flows

def raw_full(self,res,v1,v2,v3,phi,l,s,vm,ni,no,train,sampling):
        velocity=torch.cat((v1,v2,v3),-1);ds=self.g['dataset_train'] if train else self.g['dataset_val']
        args,_=self.arguments(velocity,phi,l,s,vm,ni,no,ds)
        pde_res=res
        if train:
            assert all(r.shape[1]==950 for r in res)
            self.pde103_witness=dict(full_points=950,loss_points=950,stride=1,momentum_RAD=False,div_RAD=False,BC_RAD=True,schedule='every_tenth_optimizer_step')
        terms,flows=soft_curr_terms(pde_res,velocity,*args)
        if sampling:
            terms,_=soft_bc_adaptive(self,terms,15001)
        flux=self.flux(velocity,flows[2])[0] if train else terms['wall']*0
        return torch.stack((1.5*terms['mom'],1.25*terms['div'],3*terms['wall'],1.5*terms['inlet'],terms['flow'],flux)),flows
