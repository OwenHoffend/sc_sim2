from sim.sim import *
from sim.SNG import *
from sim.PCC import *
from sim.SCC import *
from sim.RNS import *
from sim.datasets import *
from sim.circs.circs import *
from CAP.PTV import *
from CAP.PTM import *
import matplotlib.pyplot as plt
from experiments.example_circuits_for_proposal import *

def scc_norm(pxy, x, y):
    if(pxy > x*y):
        return min(x, y) - x*y
    else:
        return x*y - max(x+y-1, 0)

def xor_and_example_sccfunc_case1(x1, x2, x3):
    y1y2 = xor_and_example_model_prediction_case1(x1, x2, x3)
    y1 = abs(x1 - x2)
    y2 = x3
    return (y1y2 - y1*y2) / scc_norm(y1y2, y1, y2)

def xor_and_example_model_prediction_case1(x1, x2, x3):
    return abs(x1 - x2) * x3

#Derived via PTM-based correlation analysis
def xor_and_example_sccfunc_case2(x1, x2, x3):
    y1y2 = xor_and_example_model_prediction_case2(x1, x2, x3)
    y1 = abs(x1 - x2)
    y2 = x3
    return (y1y2 - y1*y2) / scc_norm(y1y2, y1, y2)

#Derived via PTM-based correlation analysis
def xor_and_example_model_prediction_case2(x1, x2, x3):
    return max(0, min(x2, x3) - x1) + max(0, min(x1, x3) - x2)

def xor_and_example_dissertation():
    #Fig 2 on the TCAD paper

    w = 8

    x1 = 0.75
    x2 = 0.25

    Cin = np.ones((3, 3))
    circ = XOR_with_AND(Cin=Cin)
    ds = dataset_all_same(1000, 1, 0.75)
    ds = ds.merge(dataset_all_same(ds.num, 1, 0.25))
    ds = ds.merge(dataset_sweep_1d(ds.num)) #x1, x2, x3 = [0.75, 0.25, x3]
    sng = LFSR_SNG(w, Cin, nc=circ.nc)
    result = sim_circ(sng, circ, ds)
    sccs_corr = [scc for scc in circ.internal_sccs]
    result_shorter_SNs = sim_circ(sng, circ, ds, Nset=64)
    result_short_SNs = sim_circ(sng, circ, ds, Nset=128)

    xvals = dataset_sweep_1d(ds.num).ds
    sccs_correct_case1 = np.zeros_like(xvals)
    vals_correct_case1 = np.zeros_like(xvals)
    sccs_correct_case2 = np.zeros_like(xvals)
    vals_correct_case2 = np.zeros_like(xvals)
    for i, xval in enumerate(xvals):
        sccs_correct_case1[i] = xor_and_example_sccfunc_case1(x1, x2, xvals[i])
        vals_correct_case1[i] = xor_and_example_model_prediction_case1(x1, x2, xvals[i])
        sccs_correct_case2[i] = xor_and_example_sccfunc_case2(x1, x2, xvals[i])
        vals_correct_case2[i] = xor_and_example_model_prediction_case2(x1, x2, xvals[i])

    # Create one figure with four subplots (1x2 grid)
    fig, ((ax1, ax2)) = plt.subplots(1, 2, figsize=(8, 3))

    # First subplot - SCCs for correlated version
    ax1.plot(xvals[5:], sccs_corr[5:], label="Actual SCC")
    #ax1.plot(xvals[5:], sccs_correct_case2[5:], 'r--', label="CAP prediction")
    ax1.set_xlabel(r"$P_{X_3}$", fontsize=12)
    ax1.set_ylabel(r"$SCC(Y_1, Y_2)$", fontsize=12)
    ax1.set_title(r"$(a)$ $SCC(Y_1, Y_2)$ vs. $P_{X_3}$", fontsize=12)
    ax1.legend()

    # Second subplot - Output values
    ax2.plot(xvals, result_shorter_SNs.out, label="Simulated Function (N=128)") #case where AND gate implements MIN
    ax2.plot(xvals, result_short_SNs.out, label="Simulated Function (N=256)") #case where AND gate implements MIN
    ax2.plot(xvals, result.correct, label=r"$min(|P_{X_1}-P_{X_2}|, P_{X_3})$")
    ax2.plot(xvals, vals_correct_case1, label=r"$|P_{X_1}-P_{X_2}|P_{X_3}$") #case where AND gate implements MUL
    ax2.plot(xvals, vals_correct_case2, label="CAP Analysis")
    ax2.set_xlabel(r"$P_{X_3}$", fontsize=12)
    ax2.set_ylabel(r"$P_{Z}$", fontsize=12)
    ax2.set_title(r"$(b)$ $P_{Z}$ vs. $P_{X_3}$", fontsize=12)
    ax2.legend()

    plt.tight_layout(pad=0.5)
    plt.show()

def xor_and_example_dissertation_large_font():
    #Fig 2 on the TCAD paper

    w = 8

    x1 = 0.75
    x2 = 0.25

    Cin = np.ones((3, 3))
    circ = XOR_with_AND(Cin=Cin)
    ds = dataset_all_same(1000, 1, 0.75)
    ds = ds.merge(dataset_all_same(ds.num, 1, 0.25))
    ds = ds.merge(dataset_sweep_1d(ds.num)) #x1, x2, x3 = [0.75, 0.25, x3]
    sng = LFSR_SNG(w, Cin, nc=circ.nc)
    result = sim_circ(sng, circ, ds)
    circ.internal_sccs = []
    result_short_SNs = sim_circ(sng, circ, ds, Nset=128)
    sccs_corr = [scc for scc in circ.internal_sccs]

    xvals = dataset_sweep_1d(ds.num).ds
    sccs_correct_case1 = np.zeros_like(xvals)
    vals_correct_case1 = np.zeros_like(xvals)
    sccs_correct_case2 = np.zeros_like(xvals)
    vals_correct_case2 = np.zeros_like(xvals)
    for i, xval in enumerate(xvals):
        sccs_correct_case1[i] = xor_and_example_sccfunc_case1(x1, x2, xvals[i])
        vals_correct_case1[i] = xor_and_example_model_prediction_case1(x1, x2, xvals[i])
        sccs_correct_case2[i] = xor_and_example_sccfunc_case2(x1, x2, xvals[i])
        vals_correct_case2[i] = xor_and_example_model_prediction_case2(x1, x2, xvals[i])

    # Create one figure with four subplots (1x2 grid)
    fig, ((ax1, ax2)) = plt.subplots(1, 2, figsize=(13.0, 6.2))
    label_fs = 22
    tick_fs = 18
    legend_fs = 17
    pz_legend_fs = 17

    data_trim_idx = 50

    # First subplot - SCCs for correlated version
    ax1.plot(xvals[data_trim_idx:], sccs_corr[data_trim_idx:], label="Simulation (N=128)", color="Orange", linewidth=2)
    ax1.plot(xvals[data_trim_idx:], sccs_correct_case2[data_trim_idx:], label="CAP Analysis", color="Blue", linewidth=2)
    ax1.set_xlabel(r"$P_{X_3}$", fontsize=label_fs)
    ax1.set_ylabel(r"$SCC(Y_1, Y_2)$", fontsize=label_fs)
    ax1.set_title(r"$SCC(Y_1, Y_2)$ vs. $P_{X_3}$", fontsize=label_fs)
    ax1.tick_params(axis="both", labelsize=tick_fs)
    ax1.legend(
        fontsize=legend_fs,
        loc="lower right",
        borderpad=0.25,
        labelspacing=0.25,
        handlelength=1.4,
        handletextpad=0.4,
    )

    # Second subplot - Output values
    ax2.plot(xvals, result_short_SNs.out, label="Simulation (N=128)", color="Orange", linewidth=2) #case where AND gate implements MIN
    ax2.plot(xvals, result.correct, label=r"$min(|P_{X_1}-P_{X_2}|, P_{X_3})$", color="Red", linewidth=2)
    ax2.plot(xvals, vals_correct_case1, label=r"$|P_{X_1}-P_{X_2}|P_{X_3}$", color="Green", linewidth=2) #case where AND gate implements MUL
    ax2.plot(xvals, vals_correct_case2, label="CAP Analysis", color="Blue", linewidth=2)
    ax2.set_xlabel(r"$P_{X_3}$", fontsize=label_fs)
    ax2.set_ylabel(r"$P_{Z}$", fontsize=label_fs)
    ax2.set_title(r"$P_{Z}$ vs. $P_{X_3}$", fontsize=label_fs)
    ax2.tick_params(axis="both", labelsize=tick_fs)
    ax2.legend(
        fontsize=pz_legend_fs,
        loc="lower right",
        borderpad=0.25,
        labelspacing=0.25,
        handlelength=1.4,
        handletextpad=0.4,
    )

    plt.tight_layout(pad=0.6)
    plt.show()