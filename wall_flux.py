import math,hashlib
from pathlib import Path
import numpy as np
import torch
from stl import mesh
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def geometry(key):
    path=DATA/key;tri=mesh.Mesh.from_file(str(path)).vectors.astype(np.float64)
    vertices,idx=np.unique(tri.reshape(-1,3),axis=0,return_inverse=True);faces=idx.reshape(-1,3)
    edges=np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
    _,inv,counts=np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
    assert (counts==2).all(),'Mesh is not closed'
    signs=np.where(edges[:,0]<edges[:,1],1,-1)
    assert (np.bincount(inv,weights=signs)==0).all(),'Inconsistent winding'
    center=(vertices.min(0)+vertices.max(0))/2;length=np.abs(vertices-center).max()
    cr=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(cr,axis=1)/2*1e-4
    assert (area>0).all()
    volume=np.einsum('ij,ij->i',tri[:,0]-center,np.cross(tri[:,1]-center,tri[:,2]-center)).sum()/6*1e-6
    normal=cr/np.linalg.norm(cr,axis=1)[:,None]*np.sign(volume);volume=abs(volume)
    closure=np.linalg.norm((area[:,None]*normal).sum(0))/area.sum();assert closure<1e-10
    linear_flux=np.sum(area*np.einsum('ij,ij->i',(tri.mean(1)-center)/100,normal))
    assert math.isclose(linear_flux,3*volume,rel_tol=1e-9)
    def tri_key(t):return tuple(sorted(tuple(v) for v in t))
    lookup={tri_key(t):normal[i] for i,t in enumerate(tri)};assert len(lookup)==len(tri)
    parts=[];labs=[];part_counts={};part_hash={};unmatched_parts={}
    for side in (1,2,3):
        p=path.with_name(path.stem+'_'+str(side)+'.stl');part=mesh.Mesh.from_file(str(p)).vectors.astype(float)
        cross=np.cross(part[:,1]-part[:,0],part[:,2]-part[:,0])
        pn=cross/np.linalg.norm(cross,axis=1)[:,None]
        matches=[i for i,t in enumerate(part) if tri_key(t) in lookup]
        assert matches and all(np.dot(pn[i],lookup[tri_key(part[i])])>.999999 for i in matches),'Wrong part normal orientation'
        parts.append(part);labs.extend([side]*len(part))
        part_counts[str(side)]=len(part);part_hash[str(side)]=sha(p);unmatched_parts[str(side)]=len(part)-len(matches)
    # Integrate the actual labelled training surfaces. Do not silently replace or repair them.
    tri=np.concatenate(parts);labels=np.asarray(labs)
    cr=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(cr,axis=1)/2*1e-4
    normal=cr/np.linalg.norm(cr,axis=1)[:,None]
    partclosure=np.linalg.norm((area[:,None]*normal).sum(0))/area.sum()
    _,ix=np.unique(tri.reshape(-1,3),axis=0,return_inverse=True);f=ix.reshape(-1,3)
    edges=np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
    _,iv,c=np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
    assert (c<=2).all()
    winding=np.bincount(iv,weights=np.where(edges[:,0]<edges[:,1],1,-1))
    assert (winding[c==2]==0).all(),'Inconsistent part winding'
    openedges=int((c==1).sum())
    assert (openedges==0 and partclosure<1e-10) or (key=='0047_H_ABAO_AIOD/1_8.stl' and partclosure<.0002)
    return dict(tri=tri,area=area,normal=normal,labels=labels,center=center,length=length,
        audit=dict(stl_sha256=sha(path),parts_sha256=part_hash,faces=len(tri),part_faces=part_counts,
            unmatched_part_triangles=unmatched_parts,closed_mesh_closure_relative=closure,volume_m3=volume,
            full_mesh_closed_consistent_outward=True,parts_open_edges=openedges,parts_closure_relative=partclosure,
            linear_flux_over_3V=linear_flux/(3*volume),
            areas_m2={str(k):float(area[labels==k].sum()) for k in (1,2,3)}))

def closest_triangles(points,triangles):
    """Pairwise closest points for broadcast-compatible (...,3) and (...,3,3)."""
    p=np.asarray(points);t=np.asarray(triangles);a,b,c=t[...,0,:],t[...,1,:],t[...,2,:]
    ab,ac=b-a,c-a;n=np.cross(ab,ac);n2=(n*n).sum(-1).clip(1e-30)
    projection=p-(((p-a)*n).sum(-1)/n2)[...,None]*n
    ap=projection-a;d00=(ab*ab).sum(-1);d01=(ab*ac).sum(-1);d11=(ac*ac).sum(-1);d20=(ap*ab).sum(-1);d21=(ap*ac).sum(-1);den=(d00*d11-d01*d01).clip(1e-30)
    u=(d11*d20-d01*d21)/den;v=(d00*d21-d01*d20)/den;inside=(u>=0)&(v>=0)&(u+v<=1)
    candidates=[]
    for x,y in [(a,b),(b,c),(c,a)]:
        edge=y-x;tau=(((p-x)*edge).sum(-1)/(edge*edge).sum(-1).clip(1e-30)).clip(0,1)
        candidates.append(x+tau[...,None]*edge)
    edge_points=np.stack(candidates,-2);ds=((edge_points-p[...,None,:])**2).sum(-1);j=ds.argmin(-1)
    edge=np.take_along_axis(edge_points,j[...,None,None],axis=-2)[...,0,:]
    return np.where(inside[...,None],projection,edge)

def pool_features(points,triangles,normals,vertex_distances,widths):
    from scipy.spatial import cKDTree
    tree=cKDTree(triangles.mean(1));chunks=[];regions=[]
    for start in range(0,len(points),512):
        x=np.asarray(points[start:start+512]);k=min(32,len(triangles))
        while True:
            _,ids=tree.query(x,k=k);ids=np.asarray(ids).reshape(len(x),k)
            close=closest_triangles(x[:,None,:],triangles[ids]);dist=((close-x[:,None,:])**2).sum(-1);j=dist.argmin(1);best=dist[np.arange(len(x)),j]
            if best.max()<1e-10 or k==len(triangles):break
            k=min(k*4,len(triangles))
        assert best.max()<1e-8,('wall point off surface',best.max())
        face=ids[np.arange(len(x)),j];chunks.append(normals[face])
        # Shortest mesh-graph distance via any of the containing triangle's vertices.
        length=np.linalg.norm(x[:,None,:]-triangles[face],axis=-1)
        d=(vertex_distances[face]+length[...,None]).min(1)
        near=d<=np.asarray(widths)[None,:];r=np.full(len(x),2,dtype=np.int64)
        r[near[:,0]]=0;r[near[:,1]&(~near[:,0]|(d[:,1]<d[:,0]))]=1;regions.append(r)
    return np.concatenate(chunks),np.concatenate(regions)

PHYSICAL={'H22_WALL_FLUX'}
class WallFlux:
    def __init__(self,g,rt,dataset_root):
        global DATA
        DATA=Path(dataset_root)
        self.g,self.rt=g,rt
        self.kind='H22_WALL_FLUX';self.active=False;self.calibrating=False
        self.alpha=10000.;self.records=[];self.latest={};self.cache={};self.geo={}
        device=next(rt.model.parameters()).device
        for index,(key,agg) in enumerate(zip(g['dataset_train'].keys,g['dataset_train'].data)):
            item=geometry(key.replace('\\','/'));mask=item['labels']==3
            triangles=((item['tri'][mask]-item['center'])/(2*item['length'])).astype(np.float32)
            normals=item['normal'][mask].astype(np.float32)
            normal,_=pool_features(agg['x_dict']['walls'].cpu().numpy(),triangles,normals,np.zeros((len(triangles),3,2)),np.zeros(2))
            prefix='g'+str(index)+'_'
            self.cache[index]={'prefix':prefix,'normal':torch.as_tensor(normal,device=device,dtype=torch.float32)}
            self.geo[prefix+'wall_area']=item['area'][mask].sum()
    def ids(self):
        ds = self.g['dataset_train']
        b = len(self.rt.batch[0])
        ids = [ix for oid, ix in self.g['_h_seen'] if oid == id(ds)][-b:]
        assert len(ids) == b
        return ids

    def wall_indices(self, ds, index, inlet, indices):
        if not self.active or ds is not self.g['dataset_train']:
            return indices
        gid = index + (len(ds.data) if inlet == 'outlet' else 0)
        weights = np.ones(len(indices))
        chosen = indices
        self.records.append((gid, chosen.detach().cpu().numpy(), weights))
        self.records = self.records[-48:]
        return chosen

    def physical(self, res, v1, v2, v3, p, xg, dv, dp):
        g = self.g
        rt = self.rt
        kind = self.kind
        x, phi, out, ni, no, co, l, s, vm, xl = rt.batch
        v = torch.cat((v1, v2, v3), -1)
        if kind == 'H22_WALL_FLUX':
            ids = self.ids()
            records = self.records[-len(ids):]
            assert [r[0] for r in records] == ids
            normals = torch.stack([self.cache[ix % len(g['dataset_train'].data)]['normal'][rec[1]] for ix, rec in zip(ids, records)]).to(v)
            if rt.T is not None:
                normals = normals @ rt.T.transpose(-1, -2)
            area = v.new_tensor([float(self.geo[self.cache[ix % len(g['dataset_train'].data)]['prefix'] + 'wall_area']) for ix in ids])
            qt = (g['target_mean_velocity'](s[:, :1]) * s[:, :1]).reshape(-1)
            assert bool((qt > 0).all())
            vn = (v[:, g['_H_SL_WALL']] * normals).sum(-1)
            qp = vn.clamp_min(0).mean(1) * area / qt
            qm = (-vn).clamp_min(0).mean(1) * area / qt
            self.latest.update(q_plus=float(qp.detach().mean()), q_minus=float(qm.detach().mean()))
            return (qp.square() + qm.square()).mean()

    def loss(self, res, v1, v2, v3, p, xg, dv1, dv2, dv3, dp, epoch):
        if not self.active:
            return 0.0
        if self.kind in PHYSICAL:
            raw = self.physical(res, v1, v2, v3, p, xg, [dv1, dv2, dv3], dp)
            self.latest['new_loss_raw'] = float(raw.detach())
            return raw if self.calibrating else self.alpha * raw
        return 0.0

