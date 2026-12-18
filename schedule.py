"""Historical learning-rate schedule, indexed by completed epochs."""
import math

def phase_a(step):
    return min(1.,(step+1)/200.)*(.01+.99*.5*(1+math.cos(math.pi*min(step,14000)/14000)))

def phase_b(step):
    # step is the PHASE-B clock: total_epoch - 9200 (12000 for FT).
    # HARD/adaptation end at step=140000, the terminal point of cycle 13.
    # No later cycle is authorized by these training entry points.
    if not 0 <= step <= 140000:raise ValueError("Phase-B step outside the released recipe.")
    # The first update of a continuation keeps the preceding cycle's terminal LR.
    cycle=min(step//10000,13)
    local=step-10000*cycle
    scale=1.-.05*cycle
    initial=.2 if cycle==0 else .2*(scale+.05)
    if local<=200:return initial+(1.5*scale-initial)*local/200.
    return scale*(.2+1.3*(1+math.cos(math.pi*(local-200)/9800.))/2)

def recipe(epoch):
    if epoch<9200:return 'A'
    if epoch<49200:return 'BASE'
    if epoch<59200:return 'CAPU'
    if epoch<79200:return 'COMBINED'
    return 'COMBINED_NOH22'
