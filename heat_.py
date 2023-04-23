#!/env/bin python3

import os
from py4vasp import Calculation
import numpy as np
import matplotlib.pyplot as plt
from phonopy.file_IO import parse_FORCE_CONSTANTS, read_force_constants_hdf5
from phonopy.interface.vasp import read_vasp
from phonopy.structure.cells import get_smallest_vectors

calc = Calculation.from_path("./")
f = calc.force[:].read()['forces']
print(f.shape)

#v=calc.velocity[:].read()['velocities']
#print(v.shape)

nstep=f.shape[0]
natom=f.shape[1]
print(nstep, natom)

#kij=parse_FORCE_CONSTANTS('FORCE_CONSTANTS')
kij=read_force_constants_hdf5('./fc_2nd.h5')

#R=calc.structure[:].cartesian_positions()
R=calc.structure[:].read()['positions']
cell=calc.structure[:].read()['lattice_vectors']
for istep in range(1,nstep):
    dR=np.rint(R[istep,:,:]-R[istep-1,:,:])
    R[istep:,:,:] -= dR

u = (R[:,:,:] - R[0,:,:])@cell

#plt.plot(u[:,0,2])
#plt.plot(u[:,1,2])
#plt.plot(e_O+offset_O)
#plt.show()

v=np.gradient(u,1.,axis=0)
#v1=np.gradient(u,0.001,axis=0)
#plt.plot(v[:,0,0])
#plt.plot(v1[:,0,0]/1000,label="1000*gradient")
#plt.show()


ierr = os.system("grep Mg ./ML_EATOM > ./ML_EATOM_mg")
ierr = os.system("grep O ./ML_EATOM > ./ML_EATOM_o")
e_Mg=np.loadtxt('ML_EATOM_mg',usecols=(5,)).reshape(nstep,natom//2)
#print(e_Mg[1,:])
e_O=np.loadtxt('ML_EATOM_o',usecols=(5,)).reshape(nstep,natom//2)
#print(e_O[0,:])
#print(e_O)

J=np.loadtxt('ML_HEAT',usecols=(3,4,5))
print(J.shape)
Jh=np.zeros((nstep,3))
Jh_fast=np.zeros((nstep,3))
Jh_byneib=np.zeros((nstep,3))

weight = np.array([0.54,0.46])

rijR=np.zeros((natom,natom,27,3)) # Cartesian coordinates in A
rijN=np.zeros((natom,natom))

def get_neighbors():
    structure = read_vasp('./POSCAR')
    cell = structure.get_cell()
    frac_pos = structure.get_scaled_positions()
#   print(cell)
#   print(frac_pos)
    smallest_vec, multi = get_smallest_vectors(cell,frac_pos.copy(),frac_pos.copy())
#   print(multi[0,1])
#   print(cell)
    return smallest_vec@cell, multi

def get_e():
    e=np.zeros((nstep,natom))
    for istep in range(nstep):
        eh_tot = 0.0
        for iatom in [0,512]:
            for jatom in range(natom):
                for i in range(3):
                    for j in range(3):
                        e[istep,iatom]+=0.5*kij[iatom,jatom,i,j]*u[istep,iatom,i]*u[istep,jatom,j]
#                        e[istep,iatom]+=weight[iatom%511]*kij[iatom,jatom,i,j]*u[istep,iatom,i]*u[istep,jatom,j]
#                        eh_tot+=0.5*kij[iatom,jatom,i,j]*u[istep,iatom,i]*u[istep,jatom,j]
#        e[istep,:]=eh_tot*weight[:]

    offset_Mg=e[0,0]-e_Mg[0,0]
    offset_O =e[0,512]-e_O[0,0]
    
    plt.plot(e[:,0],color='tab:blue')
    plt.plot(e_Mg[:,0]+offset_Mg,color='tab:blue',ls=':')
#   plt.plot(e[:,1],color='tab:orange')
#   plt.plot(e_O+offset_O,color='tab:orange',ls=':')
#   plt.show()
#   plt.plot(e_Mg+e_O+offset_Mg+offset_O, color='tab:red')
#   plt.plot(e[:,0]+e[:,1], color='tab:blue')
    plt.show()

def get_fh():
    fh=np.zeros((nstep,natom,3))
    for istep in range(nstep):
        for iatom in [0,512]:
            for jatom in range(natom):
                for i in range(3):
                    for j in range(3):
                        fh[istep,iatom,i]-=kij[iatom,jatom,i,j]*u[istep,jatom,j]
    plt.plot(f[:,0,2])
    plt.plot(fh[:,0,2])
    plt.show()
    plt.plot(f[:,512,2])
    plt.plot(fh[:,512,2])
    plt.show()

#Jh=np.zeros((nstep,3))
def get_Jh():
    #Jh=np.zeros((nstep,3))
    for istep in range(nstep):
        for iatom in range(natom): # privide weight(iatom)
            for jatom in range(natom): # \partial e_i / \partial u_j
                for image in range(rijN[iatom,jatom]):
                    r = rijR[iatom,jatom,image,:]
                    if(np.linalg.norm(r)>5.0):
                        pass
                    else:
#                       print(iatom, jatom, image, r)
                        for i in range(3):
                            for j in range(3):
                                Jh[istep,:]+=0.5*kij[iatom,jatom,i,j]*u[istep,iatom,i]*v[istep,jatom,j]*r[:]
#       print(Jh[istep,:])
#           for jatom in range(0,iatom-1):
#               r = R[0,iatom,:] - R[0,jatom,:]
#               print(iatom,jatom,r)
#               for i in range(3):
#                   for j in range(3):
#                           Jh[istep,:]+=0.5*kij[iatom,jatom,i,j]*u[istep,iatom,i]*v[istep,jatom,j]*r[:]
#       print(Jh[istep,:])
 
    plt.plot(Jh[:,0],color='tab:red')
    plt.plot(J[:,0],color='tab:red',ls=':')
    plt.show()
    #plt.plot(Jh[:,1],color='tab:red')
    #plt.plot(J[:,1],color='tab:red',ls=':')
    #plt.show()
    #plt.plot(Jh[:,2],color='tab:red')
    #plt.plot(J[:,2],color='tab:red',ls=':')
    #plt.show()

#Jh_fast=np.zeros((nstep,3))
def get_Jh_fast():
    rijR_cutoff5 = rijR.copy()
    rijR_norm = np.sqrt(np.sum(rijR**2,axis=3))
    rijR_cutoff5[np.where(rijR_norm>5.)] = 0.
    #for iatom in range(rijR.shape[0]):
    #    for jatom in range(rijR.shape[0]):
    #        for image in range(27):
    #            r = rijR[iatom,jatom,image,:]
    #            if np.linalg.norm(r)>5.0:
    #                rijR_cutoff5[iatom,jatom,image,:]=0.0
    
    # (istep,iatom,jatom,i,j,image,flux_alpha)
    # (    n,    i,    j,a,b,    m,         c)

    Jh_fast[:] = np.einsum('ijab,nia,njb,ijmc->nc',kij,u,v,rijR_cutoff5)*0.5

    plt.plot(Jh[:,0],color='tab:red')
    plt.plot(Jh_fast[:,0],color='tab:blue',ls=':')
    #plt.plot(J[:,0],color='tab:red',ls=':')
    plt.show()

#Jh_byneib=np.zeros((nstep,3))
def get_Jh_byNeighbourlist():
    rijR_norm = np.sqrt(np.sum(rijR**2,axis=3))
    neiblist = np.where((rijR_norm<=5.)&(rijR_norm>1e-6))
    #print(neiblist[0].shape)
    rijR_neib = rijR.copy()[neiblist[:3]]  # (iatom,jatom,image)
    #print(rijR_neib.shape)
    kij_neib = kij.copy()[neiblist[:2]] # (iatom,jatom,i,j)
    #print(kij_neib.shape)
    u_neib = u.copy()[:,neiblist[0]] # (nstep,iatom,i)
    #print(u_neib.shape)
    v_neib = v.copy()[:,neiblist[1]] # (nstep,jatom,j)
    #print(v_neib.shape)

    # K for K-th (iatom,jatom,image)-pair style neighbour
    Jh_byneib[:] = np.einsum('Kab,nKa,nKb,Kc->nc',kij_neib,u_neib,v_neib,rijR_neib)*0.5

    #plt.plot(Jh[:,0],color='tab:red')
    plt.plot(Jh_byneib[:,0],color='tab:blue',ls=':')
    plt.plot(J[:,0],color='tab:red',ls=':')
    plt.show()


def runMP(func,para,res_shape,res_type,nproc=4):
    import os
    import numpy as np
    try:
        import multiprocessing as mp
    except:
        print("multiprocessing is not installed")
        import sys; sys.exit(1)
    if not(res_shape is None):
        res = np.zeros(res_shape,dtype=res_type)
    else:
        res = []
    pool = mp.Pool(processes=min(mp.cpu_count(),nproc))
    result = []
    for ii in range(len(para)):
        result.append(pool.apply_async(func, args=para[ii]))
    pool.close()
    pool.join()
    for ii,ires in enumerate(result):
        if not(res_shape is None):
            res[ii] = ires.get()
        else:
            res.append(ires.get())
    return res


def get_Jh_byNeiblist_part(step_start=0, step_end=-1, neiblist=None):
    if (neiblist is None):
        rijR_norm = np.sqrt(np.sum(rijR**2,axis=3))
        neiblist = np.where((rijR_norm<=5.)&(rijR_norm>1e-6))
    rijR_neib = rijR.copy()[neiblist[:3]]  # (iatom,jatom,image)
    kij_neib = kij.copy()[neiblist[:2]] # (iatom,jatom,i,j)
    u_neib = u.copy()[step_start:step_end,neiblist[0]] # (nstep,iatom,i)
    v_neib = v.copy()[step_start:step_end,neiblist[1]] # (nstep,jatom,j)

    # K for K-th (iatom,jatom,image)-pair style neighbour
    Jh_byneib_part = np.einsum('Kab,nKa,nKb,Kc->nc',kij_neib,u_neib,v_neib,rijR_neib)*0.5
    #print(Jh_byneib_part.shape)

    return Jh_byneib_part.copy()

def get_Jh_byNeiblist_MP(Kstep_each=5):
    rijR_norm = np.sqrt(np.sum(rijR**2,axis=3))
    neiblist = np.where((rijR_norm<=5.)&(rijR_norm>1e-6))
    print("length of neighbour list (iatom,jatom,image):",neiblist[0].shape)
    Ncore = nstep//Kstep_each
    para = []
    for icore in range(Ncore):
        para.append((icore*Kstep_each,(icore+1)*Kstep_each,neiblist))
    for ibatch in range(int(np.ceil(Ncore/os.cpu_count()))):
        ibatch_start = ibatch*os.cpu_count()
        ibatch_end   = min( (ibatch+1)*os.cpu_count(), Ncore)
        ibatch_size  = ibatch_end - ibatch_start
        res_batch = runMP(func = get_Jh_byNeiblist_part,
                para = para[ibatch_start:ibatch_end],
                      res_shape = (ibatch_size,Kstep_each,3),
                      res_type = 'float64',
                      nproc = os.cpu_count())
        #print(len(res_batch),res_batch[0].shape)
        Jh_byneib[para[ibatch_start][0]:para[ibatch_end-1][1]] = \
                np.concatenate(res_batch, axis=0)
    #print(Jh_byneib.shape)

    #plt.plot(Jh[:,0],color='tab:red')
    plt.plot(Jh_byneib[:,0],color='tab:blue')
    plt.plot(J[:,0],color='tab:red',ls=':')
    plt.show()


rijR,rijN=get_neighbors()
#get_e()
#get_fh()
#get_Jh()
#get_Jh_fast()
#get_Jh_byNeighbourlist()
get_Jh_byNeiblist_MP(Kstep_each=100)

with open('ML_HEAT_Jh','w') as f:
    for ii in range(Jh_byneib.shape[0]):
        f.write("step=%9d QXYZ=%16.8e%16.8e%16.8e\n"%(ii+1,Jh_byneib[ii,0],Jh_byneib[ii,1],Jh_byneib[ii,2]))


#offset_O=e[1,0]-e_O[0]
#plt.plot(e[1])
#plt.plot(e_O+offset_O)

#offset=offset_Mg + offset_O
#plt.plot(e[0]+e[1])
#plt.plot(e_Mg+e_O+offset)
#plt.show()
