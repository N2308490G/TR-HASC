"""TR-HASC model definitions and the paper's matched controls."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from official_stid.stid_arch import STID

TAU = 1.0
ETA = 1.0
BAND = 0.75
EPSILON = 0.05


def initialize(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ResidualIdentityMLP(nn.Module):
    """Nodewise identity-conditioned residual MLP and history anchor."""
    def __init__(self, nodes, channels, dim=32, dropout=0.05, scale_decoder=False):
        super().__init__()
        self.history = nn.Linear(12*channels, dim)
        self.node = nn.Parameter(torch.empty(nodes,dim))
        self.time = nn.Embedding(288,dim)
        self.week = nn.Embedding(7,dim)
        for value in (self.node,self.time.weight,self.week.weight):
            nn.init.xavier_uniform_(value)
        self.scale_decoder = scale_decoder
        if scale_decoder:
            self.register_buffer('flow_mean',torch.tensor(0.))
            self.register_buffer('flow_std',torch.tensor(1.))
        width = 4*dim
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(width,width),nn.ReLU(),
                                                  nn.Dropout(dropout),nn.Linear(width,width)) for _ in range(3)])
        self.head = nn.Linear(width,12)
        self.temporal_skip = nn.Parameter(torch.zeros(12,12))
        self.apply(initialize)
        with torch.no_grad():
            if scale_decoder:
                self.temporal_skip.fill_(-4.)
                self.temporal_skip[:,-1] = 4.
            else:
                self.temporal_skip[:,-1] = 1.
            self.head.weight.zero_()
            self.head.bias.zero_()

    def forward(self,x,t):
        b,_,n,_ = x.shape
        local = self.history(x.transpose(1,2).reshape(b,n,-1))
        features = torch.cat((local,self.node[None].expand(b,-1,-1),
                              self.time(t[:,-1,1])[:,None].expand(-1,n,-1),
                              self.week(t[:,-1,0])[:,None].expand(-1,n,-1)),-1)
        for block in self.blocks:
            features = features + block(features)
        correction = self.head(features).transpose(1,2)
        if self.scale_decoder:
            # A convex history anchor and a learned relative change in original
            # flow units. The +1 offset permits recovery from zero observations.
            # Softplus enforces nonnegative forecasts; label masks stay unchanged.
            history = (x[...,0]*self.flow_std+self.flow_mean).clamp_min(0.)
            anchor = F.linear(history.transpose(1,2),self.temporal_skip.softmax(-1)).transpose(1,2)
            physical = F.softplus((anchor+1.)*torch.exp(correction)-1.)
            return (physical-self.flow_mean)/self.flow_std
        shortcut = F.linear(x[...,0].transpose(1,2),self.temporal_skip).transpose(1,2)
        return shortcut + correction


def loss_func(prediction, target, beta):
    mask = target != 0
    # A zero-valid-label batch contributes zero, as in the reference.
    # Keeping the denominator on-device also permits CUDA stream capture.
    count = mask.sum().clamp_min(1)
    error = (prediction-target).abs()
    return ((error + beta*100*error/(target+1))*mask).sum()/count


class ControlledAdditive(ResidualIdentityMLP):
    """Same learnable convex anchor and softplus as HASC; additive correction."""

    def __init__(self, nodes, channels, dim=32, dropout=.05):
        super().__init__(nodes, channels, dim=dim, dropout=dropout, scale_decoder=True)

    def forward(self, x, t):
        b, _, n, _ = x.shape
        local = self.history(x.transpose(1, 2).reshape(b, n, -1))
        features = torch.cat((local, self.node[None].expand(b, -1, -1),
                              self.time(t[:, -1, 1])[:, None].expand(-1, n, -1),
                              self.week(t[:, -1, 0])[:, None].expand(-1, n, -1)), -1)
        for block in self.blocks:
            features = features + block(features)
        correction = self.head(features).transpose(1, 2)
        history = (x[..., 0] * self.flow_std + self.flow_mean).clamp_min(0.)
        anchor = F.linear(history.transpose(1, 2), self.temporal_skip.softmax(-1)).transpose(1, 2)
        physical = F.softplus(anchor + self.flow_std * correction)
        return (physical - self.flow_mean) / self.flow_std


class STIDCommon(STID):
    """Official STID layers; separate temporal metadata from measured channels.

Official forward assumes metadata at channels 1/2. D4/D8 use those channels
for speed/occupancy, so metadata is supplied separately without overwriting
measurements. Integer indices also avoid float-to-index rounding. Module order,
residual blocks and Conv2d initializers are retained. Dropout is set to the
common-protocol value rather than the upstream default 0.15.
"""

    def __init__(self, nodes, channels, dim=32, dropout=.05):
        super().__init__(num_nodes=nodes, node_dim=dim, input_len=12,
                         input_dim=channels, embed_dim=dim, output_len=12,
                         num_layer=3, temp_dim_tid=dim, temp_dim_diw=dim,
                         time_of_day_size=288, day_of_week_size=7,
                         if_T_i_D=True, if_D_i_W=True, if_node=True)
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.p = dropout

    def forward(self, x, t):
        b, _, n, _ = x.shape
        input_data = x.transpose(1, 2).contiguous().view(b, n, -1).transpose(1, 2).unsqueeze(-1)
        local = self.time_series_emb_layer(input_data)
        node = self.node_emb[None].expand(b, -1, -1).transpose(1, 2).unsqueeze(-1)
        slot = self.time_in_day_emb[t[:, -1, 1]][:, :, None, None].expand(-1, -1, n, -1)
        cycle = self.day_in_week_emb[t[:, -1, 0]][:, :, None, None].expand(-1, -1, n, -1)
        hidden = self.encoder(torch.cat((local, node, slot, cycle), dim=1))
        return self.regression_layer(hidden).squeeze(-1)


def multiplier(r, decoder):
    if decoder == "exp":
        return r.exp()
    if decoder == "AS":
        return 1.0+r
    if decoder == "H1":
        # Native tanh backward uses 1-tanh(x)^2, exactly zero if
        # the FP32 value rounded to +/-1. Keep the exp(-2|x|) path
        # in the derivative; select +x at zero for the unit slope.
        x = r / TAU
        positive = x >= 0
        magnitude = torch.where(positive, x, -x)
        e = (-2.0 * magnitude).exp()
        tanh_magnitude = (1.0 - e) / (1.0 + e)
        signed_tanh = torch.where(positive, tanh_magnitude, -tanh_magnitude)
        return (TAU * signed_tanh).exp()
    if decoder == "H2":
        # hypot avoids overflow in the squared denominator at large |r|.
        return 1.0 + BAND * (r / torch.hypot(r, torch.full_like(r, BAND)))
    raise ValueError(f"Unknown decoder: {decoder}")


def relative_history(q):
    """q is nonnegative and in physical units, shape [B,12,N].

    For mean>=ETA, q and k*q have identical encodings if k*mean>=ETA
    and k>0. The unit floor avoids a singular derivative near a zero window.
    Entries are in [-1, 11] because each entry is at most 12 times its mean.
    """
    mean = q.mean(dim=1, keepdim=True)
    return (q - mean) / mean.clamp_min(ETA)


def bounded_log_factor(r, tau):
    """exp(tau*tanh(r/tau)), preserving the derivative path in finite-precision tails."""
    v = r / tau
    pos = v >= 0
    u = torch.where(pos, v, -v)
    e = (-2*u).exp()
    t = (1-e)/(1+e)
    return (tau*torch.where(pos,t,-t)).exp()


def room_multiplier(r, tag):
    if tag=="log_enc_tr2":
        return bounded_log_factor(r,2.)
    if tag=="log_enc_asym":
        return torch.where(r<0,bounded_log_factor(r,1.5),1+r)
    raise ValueError(f"Unknown Room507 decoder: {tag}")


def expand_features(x, q, log_mean, log_std):
    """Channels: local target shape, original nontarget measurements, target log-level."""
    level = q.mean(dim=1,keepdim=True)
    relative = (q-level)/(level+1.)
    log_value = (q.log1p()-log_mean)/log_std
    return torch.cat((relative[...,None], x[...,1:], log_value[...,None]), dim=-1)


class LogLevelHASC(ResidualIdentityMLP):
    def __init__(self, tag, nodes, channels, mean, std, log_mean, log_std):
        super().__init__(nodes, channels, dim=32, dropout=.05, scale_decoder=True)
        self.tag = tag
        self.flow_mean.fill_(float(mean))
        self.flow_std.fill_(float(std))
        self.register_buffer("log_mean", torch.tensor(float(log_mean)))
        self.register_buffer("log_std", torch.tensor(float(log_std)))
        # Preserve the exact seeded parameters shared with original HASC, including
        # each existing temporal weight. Only the 12 new log inputs need fresh weights.
        old = self.history
        expanded = nn.Linear(12*(channels+1),old.out_features)
        initialize(expanded)
        with torch.no_grad():
            weights = expanded.weight.reshape(old.out_features,12,channels+1)
            weights[:,:,:channels].copy_(old.weight.reshape(old.out_features,12,channels))
            expanded.bias.copy_(old.bias)
        self.history = expanded

    def forward(self,x,t):
        b, _, n, _ = x.shape
        q = (x[...,0]*self.flow_std+self.flow_mean).clamp_min(0.)
        encoder = expand_features(x,q,self.log_mean,self.log_std)
        local = self.history(encoder.transpose(1,2).reshape(b,n,-1))
        features = torch.cat((local,self.node[None].expand(b,-1,-1),
                              self.time(t[:,-1,1])[:,None].expand(-1,n,-1),
                              self.week(t[:,-1,0])[:,None].expand(-1,n,-1)),dim=-1)
        for block in self.blocks:
            features = features+block(features)
        r = self.head(features).transpose(1,2)
        anchor = F.linear(q.transpose(1,2),self.temporal_skip.softmax(-1)).transpose(1,2)
        physical = F.softplus((anchor+1.)*room_multiplier(r,self.tag)-1.)
        return (physical-self.flow_mean)/self.flow_std


def shape_features(model, encoder, calendar):
    batch, _, nodes, _ = encoder.shape
    local = model.history(encoder.transpose(1, 2).reshape(batch, nodes, -1))
    features = torch.cat((local, model.node[None].expand(batch, -1, -1),
                          model.time(calendar[:, -1, 1])[:, None].expand(-1, nodes, -1),
                          model.week(calendar[:, -1, 0])[:, None].expand(-1, nodes, -1)), dim=-1)
    for block in model.blocks:
        features = features + block(features)
    return features


def convex_history(history, weights):
    return F.linear(history.transpose(1, 2), weights).transpose(1, 2)


def power_log_modulation(level, anchor, ratio, positive, damping, s0, s1):
    """S1 = s1 + 1/k makes the damping elasticity at most the anchor elasticity.

    The zero-anchored logistic includes its lower endpoint so finite zero
    logits initialize the entire modulation to one. clamp_min has derivative
    one at zero in PyTorch. alpha is bounded by 2 and b by 1-epsilon.
    """
    alpha = 2. * torch.tanh(positive * .5).clamp_min(0.)
    b = (1. - EPSILON) * (2. * damping.sigmoid() - 1.).clamp_min(0.)
    damping_coordinate = torch.log1p(anchor / (1. + ratio * s1))
    return alpha * torch.tanh(level.log1p() / s0) - b * damping_coordinate


def slopegate_log_modulation(level, ratio, low, high, switch_probability):
    """Analytic integral from 0 to log1p(level) of a smooth two-slope gate.

    With t=log1p(TRAIN flow mean), the mixing weight at log magnitude s is
    sigmoid(s-t). Its exact integral from 0 to s is log1p(level*sigmoid(-t)).
    On each ray d log(1+a)/ds >= min(1,k), k=a/level.
    """
    budget = (1. - EPSILON) * ratio.clamp(max=1.)
    high_basis = torch.log1p(level * switch_probability)
    low_basis = level.log1p() - high_basis
    return budget * (low.tanh() * low_basis + high.tanh() * high_basis)


class MonoLogHASC(ResidualIdentityMLP):
    def __init__(self, tag, nodes, channels, mean, std):
        super().__init__(nodes, channels, dim=32, dropout=.05, scale_decoder=True)
        self.tag = tag
        self.flow_mean.fill_(mean)
        self.flow_std.fill_(std)
        if tag == "enc_asym":
            return
        self.mono_head = nn.Linear(self.head.in_features, 2 * self.head.out_features)
        nn.init.zeros_(self.mono_head.weight)
        nn.init.zeros_(self.mono_head.bias)
        if tag == "mono_power_asym":
            self.scale_logits = nn.Parameter(torch.zeros(2))
            self.register_buffer("scale_references", torch.tensor([math.log1p(mean), mean]))
        elif tag == "mono_slopegate_asym":
            self.register_buffer("switch_probability", torch.tensor(1. / (2. + mean)))
        else:
            raise ValueError(f"Unknown MonoLogE variant: {tag}")

    def forward(self, x, t):
        q = (x[..., 0] * self.flow_std + self.flow_mean).clamp_min(0.)
        level = q.mean(dim=1, keepdim=True)
        weights = self.temporal_skip.softmax(dim=-1)
        anchor = convex_history(q, weights)
        if self.tag == "enc_asym":
            shape = relative_history(q)
        else:
            # E on a positive window is unchanged above mean 1. Below mean 1,
            # apply E to its unit-mean representative so the branch is constant
            # along every positive ray. The zero history maps to zero.
            safe_level = torch.where(level > 0., level, torch.ones_like(level))
            shape = (q - level) / safe_level
        encoder = torch.cat((shape.unsqueeze(-1), x[..., 1:]), dim=-1)
        features = shape_features(self, encoder, t)
        r = self.head(features).transpose(1, 2)
        factor = room_multiplier(r, "log_enc_asym")
        if self.tag != "enc_asym":
            ratio = convex_history(q / safe_level, weights)
            first, second = self.mono_head(features).transpose(1, 2).chunk(2, dim=1)
            if self.tag == "mono_power_asym":
                # Positive learnable scales, initialized at train reference values.
                scales = self.scale_references * ((F.softplus(self.scale_logits) + 1.e-4)
                                                  / (math.log(2.) + 1.e-4))
                log_phi = power_log_modulation(level, anchor, ratio, first, second, scales[0], scales[1])
            else:
                log_phi = slopegate_log_modulation(level, ratio, first, second, self.switch_probability)
            factor = factor * log_phi.exp()
        output = F.softplus((anchor + 1.) * factor - 1.)
        return (output - self.flow_mean) / self.flow_std


class LogEWithH1(LogLevelHASC):
    def forward(self, x, t):
        q = (x[..., 0] * self.flow_std + self.flow_mean).clamp_min(0.)
        encoder = expand_features(x, q, self.log_mean, self.log_std)
        features = shape_features(self, encoder, t)
        r = self.head(features).transpose(1, 2)
        anchor = convex_history(q, self.temporal_skip.softmax(dim=-1))
        output = F.softplus((anchor + 1.) * multiplier(r, "H1") - 1.)
        return (output - self.flow_mean) / self.flow_std


def build(variant, nodes, channels, mean, std, log_mean, log_std):
    """Construct the exact module layout expected by a published checkpoint."""
    if variant == "stid":
        return STIDCommon(nodes, channels)
    if variant == "ac":
        model = ControlledAdditive(nodes, channels)
    elif variant == "hasc":
        model = ResidualIdentityMLP(nodes, channels, scale_decoder=True)
    elif variant == "log_enc_asym":
        return LogLevelHASC(variant, nodes, channels, mean, std, log_mean, log_std)
    elif variant == "log_enc_h1":
        return LogEWithH1(variant, nodes, channels, mean, std, log_mean, log_std)
    elif variant in ("enc_asym", "mono_slopegate_asym"):
        return MonoLogHASC(variant, nodes, channels, mean, std)
    else:
        raise ValueError(f"Unknown published variant: {variant}")
    model.flow_mean.fill_(float(mean))
    model.flow_std.fill_(float(std))
    return model
