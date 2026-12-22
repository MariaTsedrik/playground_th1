"""
Nautilus Sampler with cloelike using synthetic spectro data
==========================================================
This script demonstrates how to:
1. Set up a likelihood function from cloelike
2. Define a prior distribution with nautilus
3. Connect them through a wrapper function
4. Run Bayesian inference with the Nautilus sampler
"""

# ============================================================================
# IMPORTS
# ============================================================================

# General imports
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from itertools import product
from copy import deepcopy
from dataclasses import replace
import time
from nautilus import Prior, Sampler
from scipy.stats import norm
import euclidlib
import multiprocessing
from scipy.integrate import quad
# cloelib imports
from cloelib.cosmology.camb_cosmology import CAMBBackground
from cloelib.cosmology.HMcode2020Emu_cosmology import HMemuLinearPerturbations

# cloelike imports
from cloelike.EuclidLikelihood_GCspectro_Pls import EuclidLikelihood_GCspectro_Pls


from cloelib.observables.spectro.PBJ_spectro_darkenergy import PBJSpectroPowerDarkEnergy
from cloelib.cosmology.binned_wz_cosmology import DEBinnedEoSBackground, DEBinnedEoSLinearPerturbations


# Avoid warnings for cleaner output 
np.seterr(divide='ignore', over='ignore', invalid='ignore') # Ignore divide by zero and overflow errors in numpy operations, which can occur in loglike calculation, it is annoying otherwise


# ============================================================================
# 1. LOAD AND PREPARE DATA
# ============================================================================
redshifts = np.array([0.97, 1.27, 1.63])
labels_file = ['085-110','110-145','145-185']

folder_path = '../../tutorials/th1-kp4/GC_TR1_2ndit/'

fits_NZ={}
z_mean={}

datavec={}
covariance={}
mixing={}

# This uses the functionality of euclidlib of reading multiple files at the same time
filename = 'mps_pk_{}_synth.fits'
datavec = euclidlib.le3.pk_gc.power_spectrum_multipoles(folder_path+filename, *labels_file)

filename = 'Analytical_Cov_EWS_DR1_rescaled_TR1_iter2_{}_Tot_rebinned_wNP0.fits'
covariance = euclidlib.le3.pk_gc.power_spectrum_multipole_covariance(folder_path+filename, *labels_file)

filename = 'mixing_matrix_EWS_TR1_iter2_{}_Tot_rebinned.fits'
mixing = euclidlib.le3.pk_gc.power_spectrum_multipole_mixing_matrix(folder_path+filename, *labels_file)

# Fiducial cosmology is read from the data-vector FITS header. The likelihood
# uses it only for the AP distances H(z) and D_A(z).
dv = datavec[("SPE", "SPE", 0, 0)]
fiducial_cosmology = dv.fiducial_cosmology
print("Fiducial cosmology from data vector:", fiducial_cosmology)

# cloelib works in Mpc; the files are stored in Mpc/h. The likelihood rescales
# internally. These factors are only for the comparison plots below.
fid_h = fiducial_cosmology["H0"] / 100.0
k_fac = fid_h
pk_fac = 1.0 / fid_h**3
cov_fac = 1.0 / fid_h**6

labels = [f"{z:.2f}".rstrip("0") for z in np.round(redshifts, 2)]

def covariance_for_cloelike(cv):
    """cloelike looks up covariance blocks as '0-0', '0-2', ...

    euclidlib 2026.7 still labels those blocks 'ELL_0-0'. Newer euclidlib
    already uses '0-0', so leave those objects unchanged.
    """
    if "0-0" in cv.covariance:
        return cv
    return replace(
        cv,
        covariance={key.removeprefix("ELL_"): value for key, value in cv.covariance.items()},
    )

# Likelihood input: raw euclidlib objects, one redshift bin per key.
# k, P_ell and nbar below are only for the comparison plots. The likelihood
# rescales units itself from the objects under 'datavec', 'covariance' and 'mixing'.
data = {"GCspectro": {}}
for ii, z in enumerate(labels):
    dv_inst = datavec[("SPE", "SPE", ii, ii)]
    cv_inst = covariance_for_cloelike(covariance[("SPE", "SPE", ii, ii)])
    mm_inst = mixing[("SPE", "SPE", ii, ii)]

    # The likelihood multiplies nbar by h^3, assuming (h/Mpc)^3.
    # This file already stores nbar in Mpc^{-3}, so undo that conversion
    # on the object passed to the likelihood. The plot nbar stays in Mpc^{-3}.
    dv_like = replace(dv_inst, nbar=dv_inst.nbar / fid_h**3)

    data["GCspectro"][z] = {
        "datavec": dv_like,
        "covariance": cv_inst,
        "mixing": mm_inst,
        "nbar": dv_inst.nbar, #already in 1/Mpc^3
        "k": dv_inst.keff * k_fac,
        "pk0": dv_inst.multipoles[0] * pk_fac,
        "pk2": dv_inst.multipoles[2] * pk_fac,
        "pk4": dv_inst.multipoles[4] * pk_fac,
        "mixing_matrix": replace(
            mm_inst,
            kout=mm_inst.kout * k_fac,
            kin={ell: val * k_fac for ell, val in mm_inst.kin.items()},
            mixing={key: val.squeeze() for key, val in mm_inst.mixing.items()},
        ),
    }
    print(z, "nbar [Mpc^-3]", data["GCspectro"][z]["nbar"])
    print(dv_inst.keff)


# ============================================================================
# 2. BUILD LIKELIHOOD DATA AND SETTINGS
# ============================================================================

# Scale cuts are in Mpc (cloelike applies them after the h-rescaling of k).
# Keys are the same redshift labels as data["GCspectro"], not bin1/bin2/bin3.
kmax_h = 0.20
settings = {
    "GCspectro": {
        "scale_cuts": {
            z: {
                "ell0": [0.0, kmax_h * fid_h],
                "ell2": [0.0, kmax_h * fid_h],
                "ell4": [0.0, kmax_h * fid_h],
            }
            for z in labels
        }
    }
}


# ============================================================================
# 3. INITIALIZE LIKELIHOOD OBJECT
# ============================================================================

# These are the fiducial parametes for COMET
parameters = {
    'H0': 67.0,
    'Omega_cdm0': 0.27, 'Omega_b0': 0.049, 'Omega_k0': 0.0, 'mnu': 0.00001, 'N_mnu': 1,
    'w0': -1.0, 'wa': 0.0,
    'ns': 0.96, 'As': 2.1e-9, 'alpha_s': 0.0,
    'gamma_MG': 0.545,
    'b1': np.array([1.537, 2.07, 2.1]),
    'b2': np.array([0.695, 0.870, 1.162]),
    'bG2': np.array([-0.156, -0.299, -0.400]),
    'bGam3':  np.array([3.46121933e+00,  1.84293956e+00,  8.35302819e+00]),
    'c0':     np.array([4.92649455e+01,  2.28405327e+01, -1.61265049e+00]),
    'c2':     np.array([ 4.31120206e+01,  3.18420310e+01,  6.74422117e+01]),
    'c4':     np.array([-1.25077281e+01, -2.84513988e+01, -6.76616588e+01]),
    'cnlo':   np.array([-4.34672822e+02, -1.08102331e+03, -2.06601882e+02]),
    'NP0':    np.array([1.30543441e+00,  2.26616744e-01,  9.12768142e-01]),
    'NP20':   np.array([-5.62410948e+00, -3.73494300e+00, -1.22546846e+01]),
    'NP22':   np.array([-5.94837043e-01, -5.18488492e+00,  2.96041321e+00]),
    'fcorr':  np.array([0.5, 0.5, 0.5]),
    'sigmaz': np.array([0.0, 0.0, 0.0])}



background = CAMBBackground(
    H0=parameters['H0'], Omega_cdm0=parameters['Omega_cdm0'], Omega_b0=parameters['Omega_b0'], Omega_k0=parameters['Omega_k0'],
    w0=parameters['w0'], wa=parameters['wa'], ns=parameters['ns'], As=parameters['As'], gamma_MG=parameters['gamma_MG'], mnu=parameters['mnu'],
    N_mnu=parameters['N_mnu']
)

zs_zero = np.hstack((np.array([0.]), np.array(np.float64(labels))))
linear_perturbations_emu = HMemuLinearPerturbations(background, zs_zero)
print('redshift: ', linear_perturbations_emu.z)
f_fid = linear_perturbations_emu.growth_rate()[1:]
print('f: ', f_fid)


def conv_comet_to_pbj(pars_dict_comet,f_fid_arr):
    print(pars_dict_comet)
    print(f_fid_arr)
    ck4_pbj_mono = -1.*pars_dict_comet['cnlo']*(pars_dict_comet['b1']+5./7.*f_fid_arr)/(pars_dict_comet['b1']**2+10./7.*pars_dict_comet['b1']*f_fid_arr+5./9.*f_fid_arr**2)
    ck4_pbj_quad = -1.*pars_dict_comet['cnlo']*(pars_dict_comet['b1']+70./84.*f_fid_arr)/(pars_dict_comet['b1']**2+140./84.*pars_dict_comet['b1']*f_fid_arr+5./9.*f_fid_arr**2)

    pars_dict_pbj = deepcopy(pars_dict_comet)

    #f_fid = np.array([0.87355692, 0.91199674, 0.94065152])
    f_fid = f_fid_arr
    pars_dict_pbj.update({
        'c0': pars_dict_comet['c0']-pars_dict_comet['c2']/2. + 3./8. * pars_dict_comet['c4'],
        'c2': 1 / f_fid * (3./2. *pars_dict_comet['c2'] - 30./8 * pars_dict_comet['c4']),
        'c4': 1 / f_fid**2 * 35./8. * pars_dict_comet['c4'],'mnu': 0.00001, 'N_mnu': 1,
        'bG3': pars_dict_comet['bGam3'],
        'ck4': (ck4_pbj_mono+ck4_pbj_quad)/2, # average of mono and quad contributions, the only parameter not identically mapped between comet and pbj
    })
    # changed here for a better fit
    pars_dict_pbj['ck4'] = -(ck4_pbj_mono+ck4_pbj_quad)
    print(pars_dict_pbj['ck4'])
    return pars_dict_pbj

parameters_pbj =  conv_comet_to_pbj(parameters,f_fid)


w0 = -1.0
wa = 0.

def w_of_z_cpl(z, w0, wa):
    z = np.asarray(z)
    return w0 + wa * z / (1.0 + z)
def fde_cpl(z):
    de_integrand = lambda zp: (1.0 + w_of_z_cpl(zp, w0, wa)) / (1.0 + zp)
    return np.exp(3.0 * quad(de_integrand, 0.0, float(z))[0])


zs = np.linspace(1e-4, 3, 100)
zfinal = 1000.
zmax = 3.
zmin = 0.
number_of_bins = 4

#zbin_edges = np.array([zmin+(zmax-zmin)/number_of_bins*i for i in range(number_of_bins+1)]+[zfinal])
zbin_edges = np.array([0., 0.3, 0.7, 1.1, 1.85, 1100])
zbin_centers = 0.5*(zbin_edges[1:] + zbin_edges[:-1])
#zbin_centers[-1] = 3.
zbin_widths = np.diff(np.array(zbin_edges))
w_i_amp_cpl_centers = np.array([w0+wa*(zbin_centers[i]/(1.+zbin_centers[i])) for i in range(len(zbin_centers))])
fde_i_amp_cpl_centers = np.array([fde_cpl(zbin_centers[i]) for i in range(len(zbin_centers))])
n_bin = len(zbin_centers)
print('for step-function (without smoothing):')
print('w_i_centers: ', w_i_amp_cpl_centers)
print('fde_i_centers: ', fde_i_amp_cpl_centers)
print('z-bin edges: ', zbin_edges)
print('z-bin widths: ', zbin_widths)
print('z-bin centers: ', zbin_centers)
print('Nbin: ', n_bin, len(w_i_amp_cpl_centers))

print("🔍 Timing log-likelihood initialisation for spectroscopic GC:")

start = time.time()

# Smoothing of the bin edges, fixed for a run (0 keeps the bins sharp)
w_transition = 0.3

like_spec = EuclidLikelihood_GCspectro_Pls(
    data=data,
    settings=settings,
    Background=DEBinnedEoSBackground,
    BackgroundLCDM=CAMBBackground,
    Perturbations=HMemuLinearPerturbations,
    SpectroPower=PBJSpectroPowerDarkEnergy,
    zbin_edges=zbin_edges,
    w_transition=w_transition,
)

end = time.time()

print(f"✅ Spectroscopic GC likelihood initialised.")
print(f"⏱️ Time elapsed: {end - start:.3f} seconds")

parameters_pbj["w_i"] = w_i_amp_cpl_centers

start = time.time()
loglike_val = like_spec.loglike(parameters_pbj)
end = time.time()

print(f"Log-likelihood: {loglike_val}")
print(f"-2 * log-likelihood: {-2 * loglike_val}")
print(f"⏱️ Time elapsed: {end - start:.3f} seconds")


AM_priors_pbj = {
    z: {'bG3': [0.0, 50.0], 
    'c0': [0.0, 200.0], 
    'c2': [0.0, 300.0], 
    'c4': [0.0, 1500.0], 
    'ck4': [0.0, 2000.0], 
    'NP0':[1,2], 
    'NP20': [0.0, 30.0], 
    'NP22': [0.0, 30.0]} 
    for z in labels}


like_AM_pbj = EuclidLikelihood_GCspectro_Pls( data=data,
    settings=settings,
    Background=DEBinnedEoSBackground,
    BackgroundLCDM=CAMBBackground,
    Perturbations=HMemuLinearPerturbations,
    SpectroPower=PBJSpectroPowerDarkEnergy,
    zbin_edges=zbin_edges, w_transition=w_transition, AM_priors=AM_priors_pbj)



print (-2*like_AM_pbj.loglike_AM(parameters_pbj, use_Jeffreys=False))
print (-2*like_AM_pbj.loglike_AM(parameters_pbj, use_Jeffreys=True))
# ============================================================================
# 4. DEFINE PRIOR DISTRIBUTION FOR NAUTILUS
# ============================================================================

print("Setting up prior distribution...")
prior = Prior()

# Add parameters to the prior
# Format: prior.add_parameter(name, dist=(min, max)) for uniform
#         prior.add_parameter(name, dist=norm(loc=mean, scale=std)) for Gaussian
for i in range(n_bin):
    prior.add_parameter('w'+str(i+1), dist=(-3.0, 0.0))
# Cosmological parameters (wide priors)
# prior.add_parameter('omch2', dist=(0.05, 0.20))
# prior.add_parameter('ombh2', dist=norm(loc=0.0219961, scale=0.00055))
# prior.add_parameter('As', dist=(0.5e-9, 3.0e-9))
# prior.add_parameter('ns', dist=norm(loc=0.9649, scale=0.042))
# prior.add_parameter('H0', dist=(50, 100))

# Galaxy bias parameters
prior.add_parameter('b1_z1', dist=(0.1, 4.0))
prior.add_parameter('b1_z2', dist=(0.1, 4.0))
prior.add_parameter('b1_z3', dist=(0.1, 4.0))


prior.add_parameter('b2_z1', dist=(-5.0, 5.0))
prior.add_parameter('b2_z2', dist=(-5.0, 5.0))
prior.add_parameter('b2_z3', dist=(-5.0, 5.0))
prior.add_parameter('bG2_z1', dist=(-4.0, 4.0))
prior.add_parameter('bG2_z2', dist=(-4.0, 4.0))
prior.add_parameter('bG2_z3', dist=(-4.0, 4.0))



print(f"Total number of sampled parameters: {prior.dimensionality()}")
print("All sampled parameters", prior.keys)

# ============================================================================
# 5. DEFINE LIKELIHOOD WRAPPER FOR NAUTILUS
# ============================================================================

def like_Nautilus(param_dict):
    """
    Wrapper function connecting Nautilus sampler to cloelike likelihood.
    
    This function:
    1. Takes parameters from Nautilus sampler
    2. Converts sampling parameters to cloelib base parameters
    3. Evaluates the likelihood
    4. Returns log-likelihood for Nautilus
    
    Args:
        param_dict: Dictionary of sampled parameters from Nautilus
        
    Returns:
        float: log-likelihood value (or -inf if evaluation fails)
    """
    
    # Start with default parameters
    pars = parameters_pbj.copy()
    
    # Update with sampled parameters
    pars.update(param_dict)

    pars["w_i"] = np.array([param_dict['w'+str(i+1)] for i in range(n_bin)])

    # IMPORTANT: Convert physical parameters to cloelib base parameters
    # Nautilus samples in convenient physical units, but cloelib expects
    # certain base parameters. This is the KEY CONVERSION STEP.
    # pars['Omega_cdm0'] = param_dict['omch2'] / (pars['H0']/100)**2
    # pars['Omega_b0'] = param_dict['ombh2'] / (pars['H0']/100)**2
    #pars['As'] = np.exp(param_dict['logAs']) * 1e-10
    pars['b1'] = np.array([param_dict['b1_z%d'%iz]for iz in range(1,4)])
    pars['b2'] = np.array([param_dict['b2_z%d'%iz]for iz in range(1,4)])
    pars['bG2'] = np.array([param_dict['bG2_z%d'%iz]for iz in range(1,4)])
    # Evaluate likelihood with cloelike
    try:
        log_likelihood = like_AM_pbj.loglike_AM(pars, use_Jeffreys=True)
    except (ValueError, RuntimeError):
        # If evaluation fails (e.g., unphysical parameters), return -inf
        log_likelihood = -np.inf
    
    return log_likelihood

# ====================================================================================
# 6. RUN NAUTILUS SAMPLER
#
# This will run the sampler and save results
#
# Note: The sampling process may take several minutes depending on the number
# of live points and the complexity of the likelihood. You can adjust the
# number of live points in the Sampler initialization for faster testing.
#
# For parallel runs, you can use the 'pool' argument in the Sampler to provide a multiprocessing pool.
# Check https://nautilus-sampler.readthedocs.io/en/latest/guides/parallelization.html
#
# ====================================================================================
"""
def main():   
    print("=" * 60)
    print("Running Nautilus sampler...")
    print("=" * 60)

    # Initialize sampler with prior and likelihood
    sampler = Sampler(
        prior,
        like_Nautilus,
        n_live=2000,                           # Number of live points
        filepath='chains/hdf5/checkpoint_spec_pbj_DR1_like_jeffreys_binnedwz_v1_priors_fixcosmo_2Nov.hdf5',
        pool=12,       # Checkpoint file
        resume=False
    )

    # Run the sampler
    t_start = time.time()
    sampler.run(verbose=True)
    t_end = time.time()

    print()
    print(f"Sampling completed in {(t_end - t_start):.1f} seconds")
    print()

    # ============================================================================
    # 7. SAVE RESULTS
    # ============================================================================

    # Extract posterior samples
    points, log_w, log_l = sampler.posterior()

    # Save to compressed file
    np.savez_compressed(
        "chains/checkpoint_spec_pbj_DR1_like_jeffreys_binnedwz_v1_priors_fixcosmo_2Nov.npz",
        chain=points,           # Posterior samples
        weights=log_w,          # Log-weights
        logl=log_l,              # Log-likelihood values
        zbin_edges=zbin_edges,
        AM_priors = AM_priors_pbj,
    
    )


if __name__ == "__main__":
    try:
        main()
    finally:
        # Ensure all pools are properly closed
        multiprocessing.active_children()

"""