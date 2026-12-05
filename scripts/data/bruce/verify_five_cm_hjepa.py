"""Check visual crossing data with the repository's real hierarchical loader.

Optional model check encodes actual RGB/action/proprio clips with a randomly
initialized H-JEPA. It checks interfaces only, not learned prediction quality.
"""
import argparse,json,sys
from pathlib import Path
import h5py
import numpy as np
import torch

PROJECT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(PROJECT))
from stable_worldmodel.data.dataset import HDF5Dataset


def verify(path,out,model_check=False):
    with h5py.File(path) as h:action_dim=int(h['action'].shape[1])
    dataset=HDF5Dataset(name=path.stem,cache_dir=path.parent,
        keys_to_load=['pixels','action','proprio'],keys_to_cache=['action'],
        level1=dict(frameskip=1,num_steps=4),
        level2=dict(frameskip=2,num_steps=4,window_size=1),
        level3=dict(frameskip=2,num_steps=4,window_size=1))
    boundaries={}
    for index,(episode,start) in enumerate(dataset.clip_indices):
        boundaries.setdefault(episode,[index,index])[1]=index
    checked=0;span=dataset.last_level['span']
    for episode,indices in boundaries.items():
        for index in set(indices):
            sample=dataset[index];ep,start=dataset.clip_indices[index]
            assert sample['pixels_level1'].shape==(span,3,224,224)
            assert sample['proprio_level1'].shape==(span,32)
            assert sample['action_level1'].shape==(span,action_dim)
            assert start+span<=dataset.lengths[ep]
            offset=dataset.offsets[ep]+start
            np.testing.assert_array_equal(sample['action_level1'],dataset._cache['action'][offset:offset+span])
            checked+=1
    with h5py.File(path) as h:
        outcomes=h['ep_success'][:]
        assert outcomes.any() and (~outcomes).any(),'Require successes and failures'
        assert np.abs(h['root_control_force'][:]).max()<1e-7
        assert h['pixels'].dtype==np.uint8
    report=dict(dataset=str(path.resolve()),episodes=len(dataset.lengths),
        success_episodes=int(outcomes.sum()),failure_episodes=int((~outcomes).sum()),
        frames=int(dataset.lengths.sum()),hierarchy_levels=3,span=span,clips=len(dataset),
        boundary_clips_checked=checked,episodes_checked=len(boundaries),
        keys_to_load=dataset.column_names,action_dim=action_dim,proprio_dim=32,
        shapes={k:list(v.shape) for k,v in sample.items()},
        physical_robot_data=False,model_training_performed=False)
    if model_check:
        from hydra import compose,initialize_config_dir
        from omegaconf import OmegaConf,open_dict
        sys.path.insert(0,str(PROJECT/'h_jepa'))
        from hjepa_utils import create_world_model
        if not OmegaConf.has_resolver('eval'):OmegaConf.register_new_resolver('eval',eval)
        with initialize_config_dir(config_dir=str(PROJECT/'h_jepa/config/train'),version_base=None):
            cfg=compose(config_name='ant_hjepa_l3')
        with open_dict(cfg):
            cfg.level1.wm.action_dim=action_dim;cfg.level1.wm.proprio_dim=32
            cfg.data.dataset.level1.frameskip=1
        torch.set_num_threads(1);torch.manual_seed(27)
        model,_=create_world_model(cfg);model.eval()
        batch={k:v.unsqueeze(0) for k,v in dataset[0].items()}
        pixels=batch['pixels_level1'].float()/255.
        pixels=torch.nn.functional.interpolate(pixels.flatten(0,1),size=(cfg.img_size,cfg.img_size),mode='bilinear',align_corners=False)
        mean=torch.tensor([.485,.456,.406])[None,:,None,None]
        std=torch.tensor([.229,.224,.225])[None,:,None,None]
        batch['pixels_level1']=((pixels-mean)/std).reshape(1,span,3,cfg.img_size,cfg.img_size)
        with torch.no_grad():encoded=model.encode_hierarchical(batch)
        report['model_encoding_shapes']={k:list(v.shape) for k,v in encoded.items() if torch.is_tensor(v) and k.startswith(('embed_','action_'))}
        assert all(torch.isfinite(v).all() for v in encoded.values() if torch.is_tensor(v))
        report['actual_RGB_hierarchical_encoding_passed']=True
    dataset.h5_file.close()
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dataset',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--model-check',action='store_true')
    a=p.parse_args();verify(a.dataset,a.out,a.model_check)
