"""Explicit fixed obstacle geometry shared by physics setup and evaluation.

Shape specifications belong to simulator construction/ground-truth evaluation.
They must not be handed to the depth-perception planner as observations.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

FAMILIES=('box','round','triangular','double','skew','trapezoid','stair_pair','round_triangle',
    'roof_offset','triple','chamfered','split_bar','staggered_bar','pyramid_beam')


def shape_spec(family,height=.04,depth=.05,near=.08,width=.5):
    if family not in FAMILIES:raise ValueError(f'Unknown shape {family}')
    if not .005<=height<=.12 or not .01<=depth<=.15 or near<=0 or not .1<=width<=.6:
        raise ValueError('Obstacle outside declared experiment envelope')
    parts=[]
    if family=='box':
        parts=[dict(kind='box',position=[near+depth/2,0,height/2],size=[depth,width,height])]
    elif family=='split_bar':
        gap=.04
        for sign in (-1,1):
            span=(width-gap)/2;center=sign*(gap/2+span/2)
            parts.append(dict(kind='box',position=[near+depth/2,center,height/2],size=[depth,span,height]))
    elif family=='staggered_bar':
        # Distinct X faces for the two feet; both lanes contain material.
        for sign in (-1,1):
            length=depth*.65;start=near if sign<0 else near+depth*.35
            parts.append(dict(kind='box',position=[start+length/2,sign*width/4,height/2],size=[length,width/2,height]))
    elif family=='pyramid_beam':
        vertices=[[x,y,0.] for x in (near,near+depth) for y in (-width/2,width/2)]
        vertices.append([near+depth/2,0.,height])
        parts=[dict(kind='convex',vertices=vertices)]
    elif family=='triple':
        for center in (near+depth/10,near+depth/2,near+depth*9/10):
            parts.append(dict(kind='box',position=[center,0,height/2],size=[depth/5,width,height]))
    elif family in ('double','stair_pair'):
        for i,center in enumerate((near+depth/6,near+5*depth/6)):
            h=height*(.55 if family=='stair_pair' and i==0 else 1.)
            parts.append(dict(kind='box',position=[center,0,h/2],size=[depth/3,width,h]))
    elif family=='round_triangle':
        round_part=shape_spec('round',height*.7,depth*.35,near,width)['parts'][0]
        triangle=shape_spec('triangular',height,depth*.35,near+depth*.65,width)['parts'][0]
        parts=[round_part,triangle]
    elif family=='skew':
        # Diagonal in XY, genuinely different near/far faces at each foot.
        angle=np.radians(10.);c,s=np.cos(angle),np.sin(angle)
        cross=np.array([[-depth/2,-width/2],[depth/2,-width/2],[depth/2,width/2],[-depth/2,width/2]])
        cross=cross@np.array([[c,-s],[s,c]]).T
        cross[:,0]+=near-cross[:,0].min()
        vertices=np.vstack([np.c_[cross,np.zeros(4)],np.c_[cross,np.full(4,height)]])
        parts=[dict(kind='convex',vertices=vertices.tolist())]
    else:
        if family=='roof_offset':
            xz=np.array([[near,0],[near+depth,0],[near+depth*.3,height]])
        elif family=='chamfered':
            xz=np.array([[near,0],[near+depth,0],[near+depth,height*.6],
                [near+depth*.8,height],[near+depth*.2,height],[near,height*.6]])
        elif family=='trapezoid':
            xz=np.array([[near,0],[near+depth,0],[near+depth*.8,height],[near+depth*.2,height]])
        elif family=='triangular':
            xz=np.array([[near,0],[near+depth,0],[near+depth/2,height]])
        else:
            theta=np.linspace(0,2*np.pi,40,endpoint=False)
            xz=np.c_[near+depth/2+depth/2*np.cos(theta),height/2+height/2*np.sin(theta)]
        vertices=np.vstack([np.c_[xz[:,0],np.full(len(xz),y),xz[:,1]] for y in (-width/2,width/2)])
        parts=[dict(kind='convex',vertices=vertices.tolist())]
    vertices=[]
    for p in parts:
        if p['kind']=='box':
            from itertools import product
            vertices.extend(np.asarray(p['position'])+np.asarray(list(product((-1,1),repeat=3)))*np.asarray(p['size'])/2)
        else:vertices.extend(p['vertices'])
    vertices=np.asarray(vertices)
    return dict(family=family,parts=parts,envelope=dict(near=float(vertices[:,0].min()),
        far=float(vertices[:,0].max()),height=float(vertices[:,2].max()),width=float(np.ptp(vertices[:,1]))),
        schema='fixed_obstacle_parts_v1',source='physics setup only; not a perception input')


def add_obstacles(scene,spec,friction,asset_dir):
    import genesis as gs
    import trimesh
    entities=[];asset_dir=Path(asset_dir);asset_dir.mkdir(parents=True,exist_ok=True)
    for p in spec['parts']:
        if p['kind']=='box':
            morph=gs.morphs.Box(pos=tuple(p['position']),size=tuple(p['size']),fixed=True)
        elif p['kind']=='convex':
            vertices=np.asarray(p['vertices'],dtype=float)
            identity=hashlib.sha256(vertices.tobytes()).hexdigest()[:16]
            path=asset_dir/f'convex_{identity}.stl'
            if not path.exists():
                trimesh.convex.convex_hull(vertices).export(path)
            morph=gs.morphs.Mesh(file=str(path.resolve()),fixed=True)
        else:raise ValueError('Unsupported obstacle part')
        entities.append(scene.add_entity(morph=morph,material=gs.materials.Rigid(friction=friction),
            surface=gs.surfaces.Default(color=(.85,.18,.12))))
    if not entities:raise ValueError('Empty obstacle')
    return entities


def validate_envelope(spec,near,depth,height):
    e=spec['envelope']
    np.testing.assert_allclose([e['near'],e['far']-e['near'],e['height']],[near,depth,height],atol=1e-7)
    return spec
