"""Original article model definitions, extracted without numerical rewrites."""
import copy
import torch
from torch import nn
USE_CLS_TOKEN=True
USE_EMB=True
ACT_TF="relu"
ACT_DEC="wave"
SOFT_BC=False
ANALYTIC_PHI2=True
FIX_P_DIST=False
def get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

def get_act(act):
    if act == 'wave':
        return WaveAct()
    elif act == 'tanh':
        return torch.nn.Tanh()
    elif act == 'silu':
        return nn.SiLU(inplace=USE_CLS_TOKEN)
    elif act == 'relu':
            # inplace=False: при USE_CLS_TOKEN=False decoder_phi вызывается дважды
            # за один forward (на полном x_proj_dec и на его срезе [:, :_BND_END] —
            # это ВЬЮ той же памяти). in-place ReLU внутри первого вызова мутирует
            # эту память, второй вызов мутирует её ЕЩЁ раз через вью — autograd
            # находит несовпадение версии тензора у уже сохранённых для backward
            # активаций ("modified by an inplace operation... version 2; expected
            # version 1") и падает в calc_grad. USE_CLS_TOKEN=True не задействует
            # этот путь (там нет двойного вызова с пересекающейся памятью), поэтому
            # раньше не проявлялось.
            return nn.ReLU(inplace=USE_CLS_TOKEN)

class WaveAct(nn.Module):
    def __init__(self):
        super(WaveAct, self).__init__() 
        self.w1 = nn.Parameter(torch.ones(1), requires_grad=True)
        self.w2 = nn.Parameter(torch.ones(1), requires_grad=True)

    def forward(self, x):
        return self.w1 * torch.sin(x) + self.w2 * torch.cos(x)

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=256):
        super(FeedForward, self).__init__() 
        self.linear = nn.Sequential(*[
            nn.Linear(d_model, d_ff),
            get_act(ACT_TF),
            nn.Linear(d_ff, d_ff),
            get_act(ACT_TF),
            nn.Linear(d_ff, d_model)
        ])

    def forward(self, x):
        return self.linear(x)

class EncoderLayer(nn.Module):
    def __init__(self, d_model, heads):
        super(EncoderLayer, self).__init__()

        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=heads, batch_first=True)
        self.ff = FeedForward(d_model)
        self.act1 = get_act(ACT_TF)
        self.act2 = get_act(ACT_TF)
        
    def forward(self, x):
        x2 = self.act1(x)
        x = x + self.attn(x2,x2,x2)[0]
        x2 = self.act2(x)
        x = x + self.ff(x2)
        return x

class DecoderLayer(nn.Module):
    def __init__(self, d_model, heads):
        super(DecoderLayer, self).__init__()

        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=heads, batch_first=True)
        self.ff = FeedForward(d_model)
        self.act1 = get_act(ACT_TF)
        self.act2 = get_act(ACT_TF)

    def forward(self, x, e_outputs): 
        x2 = self.act1(x)
        x = x + self.attn(x2, e_outputs, e_outputs)[0]
        x2 = self.act2(x)
        x = x + self.ff(x2)
        return x

class Encoder(nn.Module):
    def __init__(self, d_model, N, heads):
        super(Encoder, self).__init__()
        self.N = N
        self.layers = get_clones(EncoderLayer(d_model, heads), N)
        self.act = get_act(ACT_TF)

    def forward(self, x):
        for i in range(self.N):
            x = self.layers[i](x)
        return self.act(x)

class Decoder(nn.Module):
    def __init__(self, d_model, N, heads):
        super(Decoder, self).__init__()
        self.N = N
        self.layers = get_clones(DecoderLayer(d_model, heads), N)
        self.act = get_act(ACT_TF)
        
    def forward(self, x, e_outputs):
        for i in range(self.N):
            x = self.layers[i](x, e_outputs)
        return self.act(x)

class ResBlock(nn.Module):
    def __init__(self, d, act):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), get_act(act), nn.Linear(d, d))
        self.act = get_act(act)
    def forward(self, x):
        return self.act(x + self.net(x))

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
            nn.Linear(d_model + (9 if USE_CLS_TOKEN else 0) + 3, d_hidden_v),  # S0 geo_in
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

            coord_norm = coord / ((l * 2) if pinn else 1)

            if not SOFT_BC:
                phi_pred = self.linear_out_phi(torch.cat((
                    cls_out.expand(-1, coord.shape[1], -1), coord_norm,
                    out.unsqueeze(1).repeat(1, coord.shape[1], 1)), -1))

            pred = self.linear_out_flow(torch.cat((
                cls_out.expand(-1, _BND_END, -1), coord_norm[:, :_BND_END],
                out.unsqueeze(1).repeat(1, _BND_END, 1)), -1))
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
        p = pred[..., 3:]

        if not SOFT_BC:
            v = (v * phi_pred[:, :_BND_END, 1:2]
                      + phi_pred[:, :_BND_END, 0:1]) * norm_in[:, :_BND_END] * (target_mean_velocity(s[:, :_BND_END]) / v_mean[:, :_BND_END])     # (B, _BND_END, 3) 
        else:
            v = v * norm_in[:, :_BND_END] * (target_mean_velocity(s[:, :_BND_END]) / v_mean[:, :_BND_END])     # (B, _BND_END, 3) 
        # SOFT_BC: v остаётся "сырым" выходом сети — Г.У. (прилипание, профиль
        # на входе) обеспечиваются отдельными soft-лоссами в run_batches, а не
        # жёстким умножением на phi здесь. Давление ниже фиксируется как раньше.

        signed_dist = (((x_grad[:, :_BND_END] / l[:, :_BND_END] / 2 if FIX_P_DIST else x[:, :_BND_END]) - center_out[:, :_BND_END])
                       * norm_out[:, :_BND_END]).sum(-1, keepdim=True)

        p = p * signed_dist * 10                       # (B, _BND_END, 1)

        return None, (None if SOFT_BC else phi_pred), v[..., 0:1], v[..., 1:2], v[..., 2:3], p, x_grad
