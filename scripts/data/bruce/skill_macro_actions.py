"""Known analytic-skill parameters, not guessed future low-level commands."""
import numpy as np
NAMES=['cross','bypass','time_since_prepare','height','depth','near','width','center_y',
       'clearance','landing_margin','final_width','capture_margin','bias_x','bias_y','shared_late_transfer']


def encode(config,strategy,times,decision_clock):
    if strategy not in ('cross','bypass'):raise ValueError('Unknown skill')
    t=np.asarray(times,dtype=float);x=np.zeros((len(t),len(NAMES)),dtype='f4')
    x[:,2]=np.maximum(0.,t-2.)
    known=t>=2.-1e-8;active=t>=decision_clock-1e-8
    x[active,0 if strategy=='cross' else 1]=1.
    ymin=config.get('obstacle_y_min');ymax=config.get('obstacle_y_max')
    if ymin is None or ymax is None:raise ValueError('Observed Y edges required; never substitute true shape placement')
    values=[config['height'],config['depth'],config['near'],config['obstacle_width'],(ymin+ymax)/2,
        config['clearance'],config['margin'],config.get('final_width',.13),config.get('final_capture_lateral_margin',0.),
        config.get('constant_task_bias_x',0.),config.get('constant_task_bias_y',0.),float(decision_clock>2.8)]
    x[known,3:]=np.asarray(values,dtype='f4')
    return x
