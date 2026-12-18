"""Original fixed-CLS forward path for single-geometry adaptation."""
import types
import torch
import numpy as np

def single105_match(out,reference):
    return torch.eq(out,reference.expand_as(out)).all(dim=1)

def _h_forward_wnet(self, x, out, norm_in, norm_out, center_out, l, s, v_mean, x_label, pinn=False):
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
    fixed_mask=single105_match(out,self._single_fixed_out) if hasattr(self,'_single_fixed_cls') else torch.zeros(out.shape[0],device=out.device,dtype=torch.bool)
    self._single_fixed_mask=fixed_mask
    if bool(fixed_mask.all()):
        cls_out=self._single_fixed_cls.expand(out.shape[0],-1,-1)
    else:
        cls_tok = self.cls_token.expand(x_proj_enc.shape[0], -1, -1)
        enc_output = self.encoder(torch.cat((cls_tok, x_proj_enc), dim=1))
        cls_out = enc_output[:, 0:1]
        if bool(fixed_mask.any()):cls_out=torch.where(fixed_mask[:,None,None],self._single_fixed_cls.expand_as(cls_out),cls_out)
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

def install(core,model,token,out):
    core.single105_match=single105_match
    model._single_fixed_cls=token.detach().clone()
    model._single_fixed_out=out.detach().clone()
    model._single_fixed_mask=out.new_zeros(out.shape[0],dtype=core.torch.bool)
    function=types.FunctionType(_h_forward_wnet.__code__,vars(core),_h_forward_wnet.__name__,_h_forward_wnet.__defaults__)
    core._s11.original_forward=types.MethodType(function,model)


def finish_adaptation(self):
        if self.kind in ('GRAD','COMBINED') and self.norm_records:
            norms=np.mean(self.norm_records,axis=0)
            if not np.isfinite(norms).all():raise RuntimeError('Nonfinite gradient norms')
            if self.grad_ema is not None and self.state.get('H22_gradient_ema_fresh',False):
                self.grad_ema[-1]=norms[-1];self.state['H22_gradient_ema_fresh']=False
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
            for k,v in self.state['last_raw_terms'].items():self.g['logger'].report_scalar('Loss terms',k,v,iteration=self.epoch+1)
            a=self.mult if self.kind in ('GRAD','COMBINED') else self.lam
            for j,v in enumerate(a):self.g['logger'].report_scalar('Adaptive weights',str(j),float(v),iteration=self.epoch+1)
        self.records=[];self.norm_records=[]
