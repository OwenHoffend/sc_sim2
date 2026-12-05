import numpy as np
from COOPT.branch_and_bound_multi_output import branch_and_bound_opt_multi_output
from COOPT.branch_and_bound_multi_output_v2 import branch_and_bound_opt_multi_output_v2
from COOPT.branch_and_bound_multi_output_v2_parallel import branch_and_bound_opt_multi_output_v2_multithread
from COOPT.branch_and_bound_multi_output_v3 import branch_and_bound_opt_multi_output_v3
from COOPT.branch_and_bound_single_output_v4 import branch_and_bound_opt_multi_output_v4
from sim.Util import int_array
from sim.circs.circs import Circ, PTM_Circ
from CAP.sat import *
from CAP.PTM import *
from CAP.PTV import *

#Basic COOPT algorithm without area optimization
def COOPT(
    circ: Circ, 
    Cout, 
    rounding_strategy="increase",

    #specific to rounding strategy "increase"
    approx_higher_order_marginals=True,
    highest_marginal_to_keep = 2,

    #specific to the rounding strategy "force"
    num_consts_to_use=None, #uses circ.nc if None

    area_strategy="SEM", #SEM, branch
    return_required_consts=False,
    return_only_row_DVs=False, 
    return_only_Ks=False, 
):
    #-- STEP 1: Check if the matrix is satisfiable --
    m, _ = Cout.shape
    assert circ.m == m

    sat_result = sat_via_PSD(Cout)
    if sat_result is None:
        print("Desired correlation matrix is not satisfiable")
        return

    #-- STEP 2: Get the correlation-optimal PTM --
    #TODO: use the get_SEMs_from_ptm functions instead, at some point
    ptm = circ.get_PTM(lsb='right')
    TT = ptm @ B_mat(circ.m, lsb='right') # 2**n x m
    W = np.zeros((2**circ.nv, circ.m), dtype=np.int32)
    for i in range(circ.m):
        W[:, i] = np.sum(TT[:, i].reshape(2**circ.nv, 2**circ.nc), axis=1)

    Pw = W / 2 ** circ.nc #<--- This is the weight matrix

    Q = get_Q(m, lsb='right')
    Q_inv = np.linalg.inv(Q)
    row_mvs = np.empty((2 ** circ.nv, 2 ** m))
    for i in range(2 ** circ.nv):
        #row_mvs[i, :] = get_PTV(Cout, Pw[i, :], lsb='right', mv_only=True)
        row_mvs[i, :] = np.round(np.clip(Q @ get_DV_via_copula(Cout, Pw[i, :]), 0, 1), 15)

    #-- STEP 3: Determine the number of required constant inputs -- 
    num_required_consts = 0
    row_dvs = np.zeros_like(row_mvs)
    if rounding_strategy == "increase":
        #FIXME: This method is currently broken when using get_DV_via_copula because 
        #the MVs produced by the solver always use many bits of the precision range

        row_mvs_masked = row_mvs.copy() #Masked is used just to determine the number of constants required

        #we only care about having exact precision on MV entries representing 1st and 2nd order marginals 
        if approx_higher_order_marginals:
            for k, Dk, in enumerate(get_D(m)):
                #maximum marginal size to consider, 
                # higher marginals are rounded to the precision of the lower ones
                if len(Dk) > highest_marginal_to_keep: 
                    row_mvs_masked[:, k] = 0

        row_mvs_int = row_mvs_masked * (2 ** num_required_consts)
        err_thresh = 1e-3
        while not np.allclose(np.round(row_mvs_int), row_mvs_int, atol=err_thresh):
            num_required_consts += 1
            row_mvs_int = row_mvs_masked * 2 ** num_required_consts
    elif rounding_strategy == "force":
        #In this rounding strategy, the number of constant inputs is forced to be a specified value
        if num_consts_to_use is None:
            num_consts_to_use = circ.nc
        num_required_consts = num_consts_to_use
    else:
        raise ValueError("Invalid rounding strategy")

    #Approximate the other marginal probabilities at the reduced precision
    increase_consts = False
    while True:
        row_mvs_rounded = round_prec(row_mvs, num_required_consts)
        for i in range(2 ** circ.nv):
            row_dvs[i, :] = Q_inv @ row_mvs_rounded[i, :]

            #ensure stochastic equivalence
            if not np.all(get_Px_from_v(row_dvs[i, :]) == Pw[i, :]):
                raise ValueError("DV is not SE")
            if not np.sum(row_dvs[i, :]) == 1:
                increase_consts = True
                #raise ValueError("DV does not sum to 1")
            if not np.all(0 <= row_dvs[i, :]) and np.all(row_dvs[i, :] <= 1):
                increase_consts = True
                #raise ValueError("Invalid value in DV")
        if increase_consts:
            increase_consts = False
            num_required_consts += 1
        else:
            break

    print("Number of constant inputs required: ", num_required_consts)
    if return_required_consts:
        return num_required_consts

    row_dv_ints = (row_dvs * 2 ** num_required_consts).astype(np.int32)

    if return_only_row_DVs:
        #dividing this by 2 ** num_required_consts will give the fully reduced circuit PTM
        return row_dv_ints

    #-- STEP 4: Synthesize the circuit from the rounded correlation-optimal PTM --
    if area_strategy == "SEM":
        #Generate a DV for each row based on the weight probabilities
        #from this, sample the exact bit sequences required for each row
        #TODO: This implementation will likely benefit from caching
        SEMs = np.empty((circ.m, 2 ** circ.nv, 2 ** num_required_consts), dtype=np.bool_)
        Bm = B_mat(m, lsb='right')
        for i in range(2 ** circ.nv):
            row_dv_int = row_dv_ints[i, :]
            row_idx = 0
            for j in range(2 ** m):
                num = row_dv_int[j]
                if num == 0:
                    continue
                seq = Bm[j]
                tiled = np.tile(seq, (num, 1))
                SEMs[:, i, row_idx:row_idx+num] = tiled.T
                row_idx += num
    elif area_strategy == "branch":
        #SEMs = branch_and_bound_opt_multi_output_v2_multithread(row_dv_ints)
        SEMs = branch_and_bound_opt_multi_output_v4(row_dv_ints)
    else:
        raise ValueError("Invalid area strategy")

    if return_only_Ks:
        return SEMs

    Mf_opt = Ks_to_Mf(SEMs)
    circ_opt = PTM_Circ(Mf_opt, num_required_consts)
    circ_opt.nc = num_required_consts
    
    return circ_opt

#Legacy implementation of COMAX
def opt_K_max(K):
    _, tlen = K.shape
    K_sum = np.sum(K, axis=1).astype(np.int32)
    return np.stack([np.pad(np.ones(t, dtype=np.bool_), (0, tlen-t), 'constant') for t in K_sum])

def A_to_Mf(A, n, k):
    Mf = np.zeros((2**n, 2**k), dtype=np.bool_)
    for i in range(2**n):
        x = int_array(A[i, :].reshape(1, k), lsb='right')[0]
        Mf[i, x] = True
    return Mf

def Ks_to_Mf(Ks):
    nc, nv = np.log2(Ks[0].shape)
    n = int(nv + nc)
    k = len(Ks) #Ks is a list of K matrices
    A = Ks_to_A(Ks)
    return A_to_Mf(A, n, k)

def Ks_to_A(Ks):
    nc, nv = np.log2(Ks[0].shape)
    n = int(nv + nc)
    k = len(Ks) #Ks is a list of K matrices
    A = np.zeros((2**n, k), dtype=np.bool_)
    for i, K in enumerate(Ks):
        A[:, i] = K.reshape(2**n)
    return A