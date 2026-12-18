"""Absolute epoch clock, independent of the requested training endpoint."""
import math

def lr_at(completed_epochs, cfg):
    """LR used throughout the next epoch; checkpoints store completed epochs."""
    e = int(completed_epochs)
    assert e == completed_epochs and e >= 0
    boundary = cfg['initial_cosine_epochs']
    if e < boundary:
        warm = min(1., (e + 1) / cfg['warmup_epochs'])
        floor = cfg['initial_min_factor']
        return cfg['lr'] * warm * (floor + (1-floor)*(1+math.cos(math.pi*e/boundary))/2)
    cycle, pos = divmod(e-boundary, cfg['cycle_epochs'])
    scale = 1. - cfg['cycle_scale_decrement']*cycle
    if scale <= 0:
        raise ValueError('Cycle scale is nonpositive; a new LR decision is required')
    base = cfg['cycle_base_lr']
    start = cfg['lr']*cfg['initial_min_factor'] if cycle == 0 else base*cfg['cycle_min_factor']*(scale+cfg['cycle_scale_decrement'])
    peak = base*cfg['cycle_peak_factor']*scale
    warm = cfg['cycle_warmup_epochs']
    if pos <= warm:
        return start+(peak-start)*pos/warm
    low = base*cfg['cycle_min_factor']*scale
    return low+(peak-low)*(1+math.cos(math.pi*(pos-warm)/(cfg['cycle_epochs']-warm)))/2

def epoch_batches(size, cfg, rng):
    """Each directed case exactly once, including the final partial batch."""
    order = rng.permutation(size)
    effective = cfg['micro_batch']*cfg['accumulate']
    assert effective > 0 and size > 0
    return [order[i:i+effective] for i in range(0,size,effective)]
