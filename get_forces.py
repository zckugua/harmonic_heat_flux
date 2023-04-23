import numpy as np
import matplotlib.pyplot as plt
from phonopy.interface.vasp import read_vasp
from phonopy.file_IO import parse_FORCE_CONSTANTS, read_force_constants_hdf5
from phonopy.structure.cells import get_smallest_vectors
#from fit_quasiparticles import create_h5_tables, get_velocity_lst_part, runMP
#from fit_quasiparticles import get_xdatcar_batch_size, get_trajectory_nvt
import tables
import copy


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


def create_h5_tables(h5_file, data_name='data',
        data_type='float64', data_shape=(0,100), data_rows=2000000):
    import tables
    h5_tables = tables.open_file(h5_file, mode='w')
    filters = tables.Filters(complevel=5, complib='blosc')
    earray = h5_tables.create_earray(
        h5_tables.root,
        data_name,
        tables.Atom.from_dtype(np.dtype(data_type)),
        shape=data_shape,
        filters=filters,
        expectedrows=data_rows) # expected rows, not real rows
    h5_tables.close()
    return


def get_xdatcar_batch_size(xdatcar_handler,nheadlines,nbatchlines):
    """
    find file pointer to help location latter
    """
    batch_size=0; head_size=0
    xdatcar_handler.seek(0,0)
    for ii in range(nheadlines):
        head_size += len(xdatcar_handler.readline())
    for ii in range(nbatchlines):
        batch_size += len(xdatcar_handler.readline())
    xdatcar_handler.seek(0,0)
    return batch_size, head_size


def pyread_xdatcar_nvt_part(total_steps, num_atoms, xdatcar_file="XDATCAR",
        part=None):
    """
    read XDATCAR, and get frac position from single MD run
    """
    if (part is None):
        print("read the whole XDATCAR, use `part`=(0,total_steps)")
        part = (0,total_steps)
    elif not(len(part)==2):
        print("`part` parameter should be 2 integer number")
        print("   `part`=[0,100] for range(0,100) ")
        import sys; sys.exit(1)
    part_start=max(0,part[0]); part_end=min(total_steps,part[1])
    pos_len = part_end - part_start
    pos_frac_py = np.zeros((pos_len,num_atoms,3),dtype='float64')
    with open(xdatcar_file,'r') as f:
        bs,hs = get_xdatcar_batch_size(f,nheadlines=7,nbatchlines=num_atoms+1)
        #xdatcar_lines = f.readlines()
        #start_line = 8
        for istep in range(pos_len):
            f.seek(hs+bs*(istep+part_start),0)
            f.readline() # drop the head line of the frac position
            for iatom in range(num_atoms):
                xdatcar_line = f.readline()
                pos_frac_py[istep,iatom,:]=np.array(xdatcar_line.split(),dtype='float64')
        f.flush() # drop cache to disk
    return pos_frac_py


def get_trajectory_nvt(total_steps, num_atoms, super_cell, xdatcar_file='XDATCAR',
        part=None):
    """
    read XDATCAR, return link-up trajectory(in Angstrom)
    """
    if (part is None):
        pos_len = total_steps
        part = (0,total_steps)
    elif not(len(part)==2):
        print("`part` parameter should be 2 integer number")
        print("   `part`=[0,100] for range(0,100) ")
        import sys; sys.exit(1)
    else:
        pos_len = min(total_steps,part[1]) - max(0,part[0])
    if (part[0]==0): print("start reading XDATCAR...")
    pos_frac_py = pyread_xdatcar_nvt_part(total_steps,num_atoms,
                        xdatcar_file=xdatcar_file,part=part)
    if (part[1]==total_steps): print("finish reading XDATCAR.")
    # link up trajectory
    delta_pos = -np.rint(pos_frac_py[1:pos_len,:,:]-pos_frac_py[0:(pos_len-1),:,:])
    delta_pos_cumsum = np.cumsum(delta_pos,axis=0)
    pos_frac_py[1:pos_len,:,:] +=delta_pos_cumsum
    # Convert to Cartesian coordinates
    trajectory = np.einsum('tsa,ab->tsb',pos_frac_py,super_cell) # Angstrom
    return trajectory


def get_trajectory_lst_h5_MP(total_steps, num_atoms, super_cell,
        xdatcar_file='XDATCAR', save_h5=None):
    # shape=(steps,super_atoms,directions), save in h5 file
    import tables
    if save_h5 is None:
        print("hdf5 file name to save v_ls_time should provided.")
        import sys; sys.exit(1)
    create_h5_tables(save_h5,'data','float64',(0,num_atoms,3),total_steps)
    h5_tables = tables.open_file(save_h5, mode='a')
    h5_data   = h5_tables.root.data
    parts = [(ii*100,(ii+1)*100) for ii in range(total_steps//100)] #divide into 1ps
    if (total_steps%100 !=0): parts.append((total_steps//100*100,total_steps))
    para = []
    for ipart in parts:
        para.append((total_steps,num_atoms,super_cell,xdatcar_file,ipart))
    import os; n_mp = os.cpu_count()
    num_parts = len(parts)
    groups = [(ii*n_mp,(ii+1)*n_mp) for ii in range(num_parts//n_mp)] #divide into groups
    if (num_parts%n_mp !=0): groups.append((num_parts//n_mp*n_mp,num_parts))
    for ii,igroup in enumerate(groups):
        print("reading XDATCAR %d of %d"%(ii+1,len(groups)))
        res_shape = (igroup[1]-igroup[0],100,num_atoms,3)
        trajectory_lst_batch = runMP(get_trajectory_nvt,para[igroup[0]:igroup[1]],
                                 res_shape,res_type='float64',nproc=n_mp) #Ang
        for jj in range(len(trajectory_lst_batch)):
            # link up trajectory pieces between processors
            if ii+jj>0:
                delta_traj = trajectory_lst_batch[jj][0] - h5_data[ii*n_mp*100+jj*100-1]
            else:
                delta_traj = trajectory_lst_batch[jj][0] - trajectory_lst_batch[jj][0]
            delta_frac = -np.rint(np.dot(delta_traj, np.linalg.inv(super_cell)))
            trajectory_lst_batch[jj] += np.dot(delta_frac, super_cell)
            h5_data.append(trajectory_lst_batch[jj])
    h5_tables.close()
    return


def get_velocity_lst_part(total_steps, num_atoms, super_cell, xdatcar_file='XDATCAR',
        time_step=0.001, part=None):
    # get velocity (Angstrom/ps) from the gradient of link-up trajectory
    part_start = max(0,part[0]-1)
    part_end   = min(total_steps,part[1]+1) # safeguard
    part_warp = (part_start,part_end)
    trajectory = get_trajectory_nvt(total_steps, num_atoms, super_cell, xdatcar_file,
            part=part_warp)
    v_ls_time = np.gradient(trajectory,time_step,axis=0) # Ang/ps
    t0 = part[0] - part_start;  t1 = part[1] -part_start
    return v_ls_time[t0:t1]


def get_velocity_lst_h5_MP(total_steps, num_atoms, super_cell, masses,
        xdatcar_file='XDATCAR', time_step=0.001, save_h5=None):
    # shape=(steps,super_atoms,directions), save in h5 file
    import tables
    if save_h5 is None:
        print("hdf5 file name to save v_ls_time should provided.")
        import sys; sys.exit(1)
    create_h5_tables(save_h5,'data','float64',(0,num_atoms,3),total_steps)
    h5_tables = tables.open_file(save_h5, mode='a')
    h5_data   = h5_tables.root.data
    parts = [(ii*100,(ii+1)*100) for ii in range(total_steps//100)] #divide into 1ps
    if (total_steps%100 !=0): parts.append((total_steps//100*100,total_steps))
    para = []
    for ipart in parts:
        para.append((total_steps,num_atoms,super_cell,xdatcar_file,time_step,ipart))
    import os; n_mp = os.cpu_count()
    num_parts = len(parts)
    groups = [(ii*n_mp,(ii+1)*n_mp) for ii in range(num_parts//n_mp)] #divide into groups
    if (num_parts%n_mp !=0): groups.append((num_parts//n_mp*n_mp,num_parts))
    for ii,igroup in enumerate(groups):
        print("reading XDATCAR %d of %d"%(ii+1,len(groups)))
        res_shape = (igroup[1]-igroup[0],100,num_atoms,3)
        v_ls_time_batch = runMP(get_velocity_lst_part,para[igroup[0]:igroup[1]],
                                 res_shape,res_type='float64',nproc=n_mp) #Ang/ps
        for jj in range(len(v_ls_time_batch)):
            h5_data.append(v_ls_time_batch[jj])
    h5_tables.close()
    return


def get_forces_lst_part(total_steps,num_atoms,forces_file,time_step,part):
    # reform forces to hdf5 file
    # the input file `forces.dat` is extracted from OUTCAR
    import subprocess
    start = part[0]; end = part[1]
    forces = np.zeros((end-start,num_atoms,3),dtype='float64')
    with open(forces_file,'r') as f:
        bs,hs = get_xdatcar_batch_size(f,nheadlines=1,nbatchlines=num_atoms)
        for istep in range(start,end):
            f.seek(hs+bs*istep,0)
            for iatom in range(num_atoms):
                forces_line = f.readline()
                forces[istep-start,iatom,:] = np.array(forces_line.split()[1:],dtype='float64')
    return forces


def get_forces_lst_h5_MP(total_steps, num_atoms,
        forces_file='forces.dat', time_step=0.001, save_h5=None):
    # reform forces to hdf5 file
    # the input file `forces.dat` is extracted from OUTCAR
    # shape=(steps,super_atoms,directions), save in h5 file
    import tables
    if save_h5 is None:
        print("hdf5 file name to save v_ls_time should provided.")
        import sys; sys.exit(1)
    create_h5_tables(save_h5,'data','float64',(0,num_atoms,3),total_steps)
    h5_tables = tables.open_file(save_h5, mode='a')
    h5_data   = h5_tables.root.data
    parts = [(ii*100,(ii+1)*100) for ii in range(total_steps//100)] #divide into 1ps
    if (total_steps%100 !=0): parts.append((total_steps//100*100,total_steps))
    para = []
    for ipart in parts:
        para.append((total_steps,num_atoms,forces_file,time_step,ipart))
    import os; n_mp = os.cpu_count()
    num_parts = len(parts)
    groups = [(ii*n_mp,(ii+1)*n_mp) for ii in range(num_parts//n_mp)] #divide into groups
    if (num_parts%n_mp !=0): groups.append((num_parts//n_mp*n_mp,num_parts))
    for ii,igroup in enumerate(groups):
        print("reading forces %d of %d"%(ii+1,len(groups)))
        res_shape = (igroup[1]-igroup[0],100,num_atoms,3)
        forces_ls_time_batch = runMP(get_forces_lst_part,para[igroup[0]:igroup[1]],
                                 res_shape,res_type='float64',nproc=n_mp) #eV/Ang
        for jj in range(len(forces_ls_time_batch)):
            h5_data.append(forces_ls_time_batch[jj])
    h5_tables.close()
    return


def calc_forces_lst_part(total_steps,num_atoms,traj_lst_h5,force_constants,part):
    # calculate 2nd-order forces from displacements
    r_data = np.zeros((part[1]-part[0],num_atoms,3),dtype='float64')
    r_tables = tables.open_file(traj_lst_h5, mode='r')
    r_data   = r_tables.root.data[part[0]:part[1]]
    r0 = r_tables.root.data[0]
    r_tables.close()

    forces_ = np.zeros((part[1]-part[0],num_atoms,3),dtype='float64')
    for iip in range(part[0],part[1]):
        ii = iip - part[0]
        forces_[ii] = np.einsum("ijab,jb->ia",
                             force_constants,
                             r0 - r_data[ii])
    return forces_


def calc_forces_lst_h5_MP(total_steps, num_atoms,
        traj_lst_h5, force_constants, save_h5=None):
    # calculate 2nd-order forces from displacements
    # shape=(steps,super_atoms,directions), save in h5 file
    import tables
    if save_h5 is None:
        print("hdf5 file name to save forces_ls_time should provided.")
        import sys; sys.exit(1)
    create_h5_tables(save_h5,'data','float64',(0,num_atoms,3),total_steps)
    h5_tables = tables.open_file(save_h5, mode='a')
    h5_data   = h5_tables.root.data
    parts = [(ii*100,(ii+1)*100) for ii in range(total_steps//100)] #divide into 1ps
    if (total_steps%100 !=0): parts.append((total_steps//100*100,total_steps))
    para = []
    for ipart in parts:
        para.append((total_steps,num_atoms,traj_lst_h5,force_constants,ipart))
    import os; n_mp = os.cpu_count()
    num_parts = len(parts)
    groups = [(ii*n_mp,(ii+1)*n_mp) for ii in range(num_parts//n_mp)] #divide into groups
    if (num_parts%n_mp !=0): groups.append((num_parts//n_mp*n_mp,num_parts))
    for ii,igroup in enumerate(groups):
        print("calc forces %d of %d"%(ii+1,len(groups)))
        res_shape = (igroup[1]-igroup[0],100,num_atoms,3)
        forces_ls_time_batch = runMP(calc_forces_lst_part,para[igroup[0]:igroup[1]],
                                 res_shape,res_type='float64',nproc=n_mp) #eV/Ang
        for jj in range(len(forces_ls_time_batch)):
            h5_data.append(forces_ls_time_batch[jj])
    h5_tables.close()
    return


def heat_flux_part(total_steps,num_atoms,traj_lst_h5,v_lst_h5,force_constants,part=None,R0ij=None, supe_cell=None):
    # j2 = -0.5*(Fij*vi)*R0ij   where R0ij=R0i-R0j
    # see Phys. Chem. Chem. Phys., 2012, 14, 16209–16222
    # Lattice thermal conductivity of semiconducting bulk materials: atomistic simulations
    # also see PHYSICAL REVIEW B 82, 224305 􏰏2010􏰐
    # Lattice thermal conductivity: Computations and theory of the high-temperature breakdown of the phonon-gas model

    r_data = np.zeros((part[1]-part[0],num_atoms,3),dtype='float64')
    v_data = np.zeros((part[1]-part[0],num_atoms,3),dtype='float64')
    r_tables = tables.open_file(traj_lst_h5, mode='r')
    r_data   = r_tables.root.data[part[0]:part[1]]
    r0 = r_tables.root.data[0]
    v_tables = tables.open_file(v_lst_h5, mode='r')
    v_data   = v_tables.root.data[part[0]:part[1]]
    r_tables.close()
    v_tables.close()

    j2_ = np.zeros((part[1]-part[0],3),dtype='float64')
    #for iip in range(part[0],part[1]):
    #    ii = iip - part[0]
    #    for i in range(num_atoms):
    #        for j in range(num_atoms):
    #            for c in range(3):
    #                for d in range(3):
    #                    j2_[ii] += 0.5*R0ij[i,j]\
    #                            *force_constants[i,j,c,d]\
    #                            *(r_data[ii,i,c]-r0[i,c])\
    #                            *v_data[ii,j,d]
    for iip in range(part[0],part[1]):
        ii = iip - part[0]
        j2_[ii]  = np.einsum("ija,ijcd,ic,jd->a",
                             R0ij,
                             force_constants,
                             r_data[ii]-r0,
                             v_data[ii])*(0.5)
    return j2_


def get_j2_MP(total_steps, num_atoms, traj_lst_h5, v_lst_h5, force_constants, R0ij=None, super_cell=None):
    # calculate harmonic heat flux
    # shape=(steps,directions)
    j2 = np.zeros((total_steps,3),dtype='float64')
    n0 = 100
    parts = [(ii*n0,(ii+1)*n0) for ii in range(total_steps//n0)] #divide into 1ps
    if (total_steps%n0 !=0): parts.append((total_steps//n0*n0,total_steps))
    para = []
    for ipart in parts:
        para.append((total_steps,num_atoms,traj_lst_h5,v_lst_h5,force_constants,ipart,R0ij, super_cell))
    import os; n_mp = os.cpu_count()
    num_parts = len(parts)
    groups = [(ii*n_mp,(ii+1)*n_mp) for ii in range(num_parts//n_mp)] #divide into groups
    if (num_parts%n_mp !=0): groups.append((num_parts//n_mp*n_mp,num_parts))
    for ii,igroup in enumerate(groups):
        print("running heat flux %d of %d"%(ii+1,len(groups)))
        res_shape = (igroup[1]-igroup[0],n0,3)
        j2_batch = runMP(heat_flux_part,para[igroup[0]:igroup[1]],
                        res_shape,res_type='float64',nproc=n_mp) #Ang*eV/ps
        for ibatch in range(j2_batch.shape[0]):
            t_start = parts[igroup[0]+ibatch][0]
            t_end   = parts[igroup[0]+ibatch][1]
            j2[t_start:t_end] = j2_batch[ibatch]
    return j2


def heat_flux_byNeighbourList_part(total_steps,num_atoms,traj_lst_h5,v_lst_h5,force_constants,part=None,R0ij=None, supe_cell=None, neiblist=None):
    # j2 = -0.5*(Fij*vi)*R0ij   where R0ij=R0i-R0j
    # see PHYSICAL REVIEW B 82, 224305 􏰏2010􏰐
    # Lattice thermal conductivity: Computations and theory of the high-temperature breakdown of the phonon-gas model

    r_data = np.zeros((part[1]-part[0],num_atoms,3),dtype='float64')
    v_data = np.zeros((part[1]-part[0],num_atoms,3),dtype='float64')
    r_tables = tables.open_file(traj_lst_h5, mode='r')
    r_data   = r_tables.root.data[part[0]:part[1]]
    r0 = r_tables.root.data[0]
    v_tables = tables.open_file(v_lst_h5, mode='r')
    v_data   = v_tables.root.data[part[0]:part[1]]
    r_tables.close()
    v_tables.close()

    rijR_neib = R0ij.copy()[neiblist[:2]]  # (iatom,jatom,c),  sum over all equal images here
    kij_neib = force_constants.copy()[neiblist[:2]] # (iatom,jatom,a,b)
    u_neib = (r_data-r0)[:,neiblist[0]] # (nstep,iatom,a)
    v_neib = v_data[:,neiblist[1]] # (nstep,jatom,b)

    # K for K-th (iatom,jatom,image)-pair style neighbour
    j2_byneib = np.einsum('Kab,nKa,nKb,Kc->nc',kij_neib,u_neib,v_neib,rijR_neib)*0.5

    return j2_byneib


def get_j2_byNeighbourList_MP(total_steps, num_atoms, traj_lst_h5, v_lst_h5, force_constants, R0ij=None, super_cell=None, neiblist=None):
    # calculate harmonic heat flux in a VASP-style neighbour-list way
    # shape=(steps,directions)
    j2 = np.zeros((total_steps,3),dtype='float64')
    n0 = 100
    parts = [(ii*n0,(ii+1)*n0) for ii in range(total_steps//n0)] #divide into 1ps
    if (total_steps%n0 !=0): parts.append((total_steps//n0*n0,total_steps))
    para = []
    for ipart in parts:
        para.append((total_steps,num_atoms,traj_lst_h5,v_lst_h5,force_constants,ipart,R0ij, super_cell, neiblist))
    import os; n_mp = os.cpu_count()
    num_parts = len(parts)
    groups = [(ii*n_mp,(ii+1)*n_mp) for ii in range(num_parts//n_mp)] #divide into groups
    if (num_parts%n_mp !=0): groups.append((num_parts//n_mp*n_mp,num_parts))
    for ii,igroup in enumerate(groups):
        print("running heat flux %d of %d"%(ii+1,len(groups)))
        res_shape = (igroup[1]-igroup[0],n0,3)
        j2_batch = runMP(heat_flux_byNeighbourList_part,para[igroup[0]:igroup[1]],
                        res_shape,res_type='float64',nproc=n_mp) #Ang*eV/ps
        for ibatch in range(j2_batch.shape[0]):
            t_start = parts[igroup[0]+ibatch][0]
            t_end   = parts[igroup[0]+ibatch][1]
            j2[t_start:t_end] = j2_batch[ibatch]
    return j2


def get_RIJR(super_cell, r, cutoff=1e8, is_neiblist=True):
    pos_frac = np.dot(r.copy(), np.linalg.inv(super_cell))
    #pos_frac = r.copy() #structure.get_scaled_positions()
    smallest_vec, multi = get_smallest_vectors(super_cell, pos_frac.copy(), pos_frac.copy())
    R0ij_smallest= np.dot(smallest_vec, super_cell)
    R0ij_norm    = np.sqrt(np.sum(R0ij_smallest**2,axis=3))
    R0ij_smallest[np.where(R0ij_norm>cutoff)] = 0.
    neiblist_ = None
    if (is_neiblist):
        neiblist = np.where((R0ij_norm[:,:,0]<=cutoff)&(R0ij_norm[:,:,0]>1e-6))
        R0ij_smallest = np.sum(R0ij_smallest,axis=2)  # sum Rij of all images
    return R0ij_smallest, neiblist



if __name__=="__main__":
    structure = read_vasp('./POSCAR')
    #force_constants_2nd = parse_FORCE_CONSTANTS('FORCE_CONSTANTS')
    force_constants_2nd = read_force_constants_hdf5('./fc_2nd.h5')
    R0ij_smallest, neiblist = get_RIJR(structure.get_cell(), structure.get_positions(), cutoff=5.)

    total_steps = 200
    num_atoms = 1024
    super_cell = structure.get_cell()
    masses = None

    traj_lst_h5='traj_lst.h5'
    v_lst_h5='v_ls_time.h5'
    forces_lst_h5='forces_lst.h5'; forces_2nd_lst_h5='forces_2nd_lst.h5'

    get_trajectory_lst_h5_MP(total_steps, num_atoms, super_cell,
        xdatcar_file='./XDATCAR', save_h5=traj_lst_h5)
    get_velocity_lst_h5_MP(total_steps, num_atoms, super_cell, masses,
        xdatcar_file='./XDATCAR', time_step=0.001, save_h5=v_lst_h5)
    import os; ierr = os.system(f"./fetch_forces.sh {num_atoms}")
    #get_forces_lst_h5_MP(total_steps, num_atoms,
    #    forces_file='./forces.dat', time_step=0.001, save_h5=forces_lst_h5)
    #calc_forces_lst_h5_MP(total_steps, num_atoms,
    #    traj_lst_h5, force_constants_2nd, save_h5=forces_2nd_lst_h5)

    #traj_lst_tables = tables.open_file(traj_lst_h5, mode='r')
    #traj_lst_data   = traj_lst_tables.root.data
    #v_lst_tables = tables.open_file(v_lst_h5, mode='r')
    #v_lst_data   = v_lst_tables.root.data
    #forces_lst_tables = tables.open_file(forces_lst_h5, mode='r')
    #forces_lst_data   = forces_lst_tables.root.data


    j2 = np.zeros((total_steps,3),dtype='float64')
    #j2 = get_j2_MP(total_steps, num_atoms, traj_lst_h5, v_lst_h5, force_constants_2nd, R0ij_smallest,
    #        super_cell)/1000.
    j2 = get_j2_byNeighbourList_MP(total_steps, num_atoms, traj_lst_h5, v_lst_h5, force_constants_2nd,
            R0ij_smallest, super_cell, neiblist)/1000.
    with open('ML_HEAT_harmonic','w') as f:
        for ii in range(j2.shape[0]):
            f.write("step=%9d QXYZ=%16.8e%16.8e%16.8e\n"%(ii+1,j2[ii,0],j2[ii,1],j2[ii,2]))

    j2 = np.loadtxt('./ML_HEAT_harmonic',usecols=(3,4,5))
    J  = np.loadtxt('./ML_HEAT',usecols=(3,4,5))
    #Jh = np.loadtxt('./ML_HEAT_Jh',usecols=(3,4,5))
    plt.ylabel("heat flux")
    plt.xlabel("time step (dt=1fs)")
    #plt.plot(Jh[:,0],color='tab:red')
    plt.plot(j2[:,0],color='tab:blue')
    plt.plot(J[:,0],color='tab:red',ls=":")
    plt.show()


    #traj_lst_tables.close()
    #v_lst_tables.close()
    #forces_lst_tables.close()

