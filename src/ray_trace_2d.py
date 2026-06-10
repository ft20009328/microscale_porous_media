"""
ray_trace_2d.py
---------------
2D MCMC voxel-based ray tracer with Fresnel/Snell physics.

Convention : 0=pore/void  1=solid
Walls      : 1=left(−x)  2=right(+x)  3=bottom(−y)  4=top(+y)

Usage
-----
    from src.ray_trace_2d import run_mcmc_2d
    path_total, records = run_mcmc_2d(medium, grad_field, ...)
"""

import numpy as np
import math


def _norm2(v):
    m=math.sqrt(v[0]**2+v[1]**2)
    if m<1e-12: raise ValueError("zero vector")
    return np.array([v[0]/m,v[1]/m])

def _oob(coord,N):
    return coord[0]<0 or coord[0]>=N or coord[1]<0 or coord[1]>=N

def _wall(coord,N,tol=2):
    i,j=int(round(coord[0])),int(round(coord[1])); d={}
    if i<=tol:       d[1]=tol-i
    if i>=N-1-tol:   d[2]=i-(N-1-tol)
    if j<=tol:       d[3]=tol-j
    if j>=N-1-tol:   d[4]=j-(N-1-tol)
    return min(d,key=d.get) if d else None

def _fd_normal(medium,idx):
    N=medium.shape[0]; i,j=idx
    gx=(medium[min(i+1,N-1),j]-medium[max(i-1,0),j])/2.0
    gy=(medium[i,min(j+1,N-1)]-medium[i,max(j-1,0)])/2.0
    n=np.array([gx,gy]); mag=math.sqrt(float(n@n))+1e-12
    return n/mag


def single_ray_2d(medium,grad_field,coord0,dir0,
                  n_void,n_matter,k_matter,wvlen,voxel_size,
                  max_itr=30000,power_tol=1e-8):
    """
    Simulate one ray. Returns:
      path, penetration, route, final_coord, final_dir,
      final_power, entry_wall, exit_wall
    """
    N=medium.shape[0]
    beta_vox=(4*math.pi*k_matter/wvlen)*voxel_size
    coord=np.array(coord0,dtype=float)
    direction=_norm2(np.array(dir0,dtype=float))
    power=1.0; path=np.zeros((N,N),dtype=np.float32)
    route=[coord.copy()]; penetration=[coord.copy()]
    ic=np.round(coord).astype(int)
    path[ic[0],ic[1]]+=power
    entry_wall=_wall(coord,N); exit_wall=None

    for _ in range(max_itr):
        if power<power_tol: break
        nc=coord+direction; ni=np.round(nc).astype(int)
        if _oob(ni,N): exit_wall=_wall(coord,N); break
        ci=np.round(coord).astype(int)
        m_now=medium[ci[0],ci[1]]; m_next=medium[ni[0],ni[1]]

        if m_next==m_now:
            coord=nc.copy(); ic=ni
            path[ic[0],ic[1]]+=power; route.append(coord.copy())
            if m_now==1: power*=math.exp(-beta_vox)
        else:
            penetration.append(coord.copy())
            sn=grad_field[ni[0],ni[1]].astype(float)
            snm=math.sqrt(float(sn@sn))
            sn=sn/snm if snm>=1e-9 else _fd_normal(medium,ni)
            cos_i=-float(direction@sn)
            if cos_i<0: sn=-sn; cos_i=-cos_i
            n_inc=n_void if m_now==0 else n_matter
            n_tra=n_matter if m_now==0 else n_void
            ratio=n_inc/n_tra; sin2t=ratio**2*(1-cos_i**2)
            if sin2t>1.0:
                direction=_norm2(direction+2*cos_i*sn); coord=coord+direction
            else:
                cos_t=math.sqrt(1-sin2t)
                rs=(n_inc*cos_i-n_tra*cos_t)/(n_inc*cos_i+n_tra*cos_t+1e-12)
                rp=(n_tra*cos_i-n_inc*cos_t)/(n_tra*cos_i+n_inc*cos_t+1e-12)
                rho=min(0.5*(rs**2+rp**2),1.0)
                if np.random.rand()<rho:
                    direction=_norm2(direction+2*cos_i*sn); coord=coord+direction
                else:
                    direction=_norm2(ratio*direction+(ratio*cos_i-cos_t)*sn)
                    coord=nc.copy()
            ic=np.round(coord).astype(int)
            if not _oob(ic,N):
                path[ic[0],ic[1]]+=power; route.append(coord.copy())
            else:
                exit_wall=_wall(coord-direction,N); break

    if exit_wall is None: exit_wall=_wall(coord,N)
    return path,penetration,np.array(route),coord,direction,power,entry_wall,exit_wall


def _random_emission_2d(face,N):
    mg=2
    if face==1:   i,j,di,dj=mg,np.random.randint(mg,N-mg),0.1,np.random.uniform(-1,1)
    elif face==2: i,j,di,dj=N-1-mg,np.random.randint(mg,N-mg),-0.1,np.random.uniform(-1,1)
    elif face==3: i,j,di,dj=np.random.randint(mg,N-mg),mg,np.random.uniform(-1,1),0.1
    else:         i,j,di,dj=np.random.randint(mg,N-mg),N-1-mg,np.random.uniform(-1,1),-0.1
    return np.array([i,j],dtype=float),_norm2(np.array([di,dj]))


def run_mcmc_2d(medium,grad_field,n_void,n_matter,k_matter,
                wvlen,voxel_size,num_rays=500,entry_faces=None,
                max_itr=30000,power_tol=1e-8,seed=None):
    """
    MCMC ensemble. Returns path_total (NxN) and records list.
    Each record: reflected, n_interfaces, path_length_um, final_power,
                 entry_wall, exit_wall.
    """
    if seed is not None: np.random.seed(seed)
    if entry_faces is None: entry_faces=[1,2,3,4]
    N=medium.shape[0]; path_total=np.zeros((N,N),dtype=np.float64); records=[]

    for idx in range(num_rays):
        face=entry_faces[idx%len(entry_faces)]
        coord0,dir0=_random_emission_2d(face,N)
        path,pen,route,fc,fd,fp,ew,xw=single_ray_2d(
            medium,grad_field,coord0,dir0,
            n_void,n_matter,k_matter,wvlen,voxel_size,max_itr,power_tol)
        path_total+=path
        plen=(float(np.sqrt(((np.diff(route,axis=0))**2).sum(axis=1)).sum())
              *voxel_size) if len(route)>1 else 0.0
        records.append({'reflected':(ew==xw),'n_interfaces':len(pen)-1,
                        'path_length_um':plen,'final_power':fp,
                        'entry_wall':ew,'exit_wall':xw})

    path_total/=num_rays
    return path_total,records
