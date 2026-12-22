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
from tkinter import FALSE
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


from cloelib.observables.spectro.PBJ_spectro import PBJSpectroPower

# Avoid warnings for cleaner output 
np.seterr(divide='ignore', over='ignore', invalid='ignore') # Ignore divide by zero and overflow errors in numpy operations, which can occur in loglike calculation, it is annoying otherwise

abacus_fiducial = True
# ============================================================================
# 1. LOAD AND PREPARE DATA
# ============================================================================
redshifts = np.array([0.950, 1.250, 1.625]) 
labels_file = ['085-110','110-145','145-185']

folder_path = '/Users/s2265800/Desktop/GitHub/abacus_sims/LCDM/'

fits_NZ={}
z_mean={}

datavec={}
covariance={}
mixing={}

# This uses the functionality of euclidlib of reading multiple files at the same time
filename = 'fiducial_abacus_lcdm_cold_warm_dm_GCsp_{}.fits'
datavec = euclidlib.le3.pk_gc.power_spectrum_multipoles(folder_path+filename, *labels_file)

filename = 'covariances/Gaussian_Cov_DR1_{}_from_abacus_pk_area1100.fits'
covariance = euclidlib.le3.pk_gc.power_spectrum_multipole_covariance(folder_path+filename, *labels_file)


# Fiducial cosmology is read from the data-vector FITS header. The likelihood
# uses it only for the AP distances H(z) and D_A(z).
dv = datavec[("SPE", "SPE", 0, 0)]
fiducial_cosmology_data = dv.fiducial_cosmology
print("Fiducial cosmology from data vector:", fiducial_cosmology_data)


fiducial_cosmology_abacus = {'H0': 67.36,
  'Omega_cdm0': 0.26447041034523616,
  'Omega_b0': 0.049301692328524445,
  'Omega_k0': 0.0,
  'As': 2.083e-09,
  'ns': 0.9649,
  'alpha_s': 0.0,
  'mnu': 0.06,
  'N_mnu': 1,
  'N_ur': 2.0328,
  'w0': -1.0,
  'wa': 0.0,
  'gamma_MG': 0.545}
print("Fiducial cosmology from actual abacus:", fiducial_cosmology_abacus)

if abacus_fiducial:
    fiducial_cosmology = fiducial_cosmology_abacus
else:
    fiducial_cosmology = fiducial_cosmology_data
fiducial_cosmology['gamma_MG'] = 0.545
fiducial_cosmology['alpha_s'] = 0.
# cloelib works in Mpc; the files are stored in Mpc/h. The likelihood rescales
# internally. These factors are only for the comparison plots below.
fid_h = fiducial_cosmology["H0"] / 100.0
k_fac = fid_h
pk_fac = 1.0 / fid_h**3
cov_fac = 1.0 / fid_h**6

print('fid_h: ', fid_h)



labels = [f"{z:.3f}".rstrip("0") for z in np.round(redshifts, 3)]
print('labels: ', labels)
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
yaml_nbar = [0.0014252513185409115, 0.0007604921213610736, 0.0003717653731764639]
for ii, z in enumerate(labels):
    dv_inst = datavec[("SPE", "SPE", ii, ii)]
    cv_inst = covariance_for_cloelike(covariance[("SPE", "SPE", ii, ii)])

    # The likelihood multiplies nbar by h^3, assuming (h/Mpc)^3.
    # This file already stores nbar in Mpc^{-3}, so undo that conversion
    # on the object passed to the likelihood. The plot nbar stays in Mpc^{-3}.
    if abacus_fiducial:
        dv_inst = replace(dv_inst, nbar=yaml_nbar[ii])
        dv_inst = replace(dv_inst, fiducial_cosmology=fiducial_cosmology_abacus)
    else:    
        dv_inst = replace(dv_inst, nbar=dv_inst.nbar / fid_h**3)

    # This Gaussian file was built with the shell volume in (Gpc/h)^3.
    # The multipole formula expects (Mpc/h)^3, and the covariance scales as
    # 1/V, so the matrix is large by (10^3)^3. cloelike still applies the
    # separate (Mpc/h)^6 -> Mpc^6 conversion on top of this.
    cv_inst = replace(
        cv_inst,
        covariance={key: value * 1e-9 for key, value in cv_inst.covariance.items()},
    )
    data["GCspectro"][z] = {
        "datavec": dv_inst,
        "covariance": cv_inst,
    }
    print(z, "nbar [h^3 Mpc^-3]", dv_inst.nbar)


# ============================================================================
# 2. BUILD LIKELIHOOD DATA AND SETTINGS
# ============================================================================

# Scale cuts are in Mpc (cloelike applies them after the h-rescaling of k).
# Keys are the same redshift labels as data["GCspectro"], not bin1/bin2/bin3.
kmax = 0.20 * fid_h
kmin = 0.02 * fid_h
settings = {
    "GCspectro": {
        "scale_cuts": {
            z: {
                "ell0": [kmin, kmax],
                "ell2": [kmin, kmax],
                "ell4": [kmin, kmin],
            }
            for z in labels
        }
    }
}


# ============================================================================
# 3. INITIALIZE LIKELIHOOD OBJECT
# ============================================================================

# These are the fiducial parametes for PBJ
parameters = fiducial_cosmology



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
s12 = linear_perturbations_emu.sigma12()[1:]
print('s12: ', s12)

#ind = 2
b1_fid_arr = np.array([1.567086271427712, 1.9522695168616833, 2.651083849415022])
b2_fid_arr = np.array([-2.481108290736884,  -3.822053099287159, -3.6807407777484307])
bG2_fid_arr = np.array([-2.1654032832064205, -3.8067374870050337, -4.0])
bG3_fid_arr = np.array([5.318993829444766, 9.35813213136897, 9.724819358430828])
c0_fid_arr = np.array([-11.819005824973912, -17.753141678986353, -13.037327150502039])
c2_fid_arr = np.array([52.03078702498934, 76.28360488597647, 84.64423675032907])
c4_fid_arr = np.array([35.968565708997794, 37.87454582320171, 28.034434399719494])
ck4_fid_arr = np.array([0., 0., 0.])
NP0_fid_arr = np.array([1.956226496577239, 1.746188555924634, 1.2912695008884718])
NP20_fid_arr = np.array([10.280970393791483, 8.380095082832725, 1.3280941407959412])
NP22_fid_arr = np.array([-0., 0., 0.])
fcorr_fid_arr = np.array([1.0, 1.0, 1.0])  # fcorr = 1 - fout (fout: outlier fraction)
sigmaz_fid_arr = np.array([0.0, 0.0, 0.0])
parameters_pbj =  {'H0': parameters['H0'],
    'Omega_cdm0': parameters['Omega_cdm0'],
    'Omega_b0': parameters['Omega_b0'],
    'Omega_k0': parameters['Omega_k0'],
    'mnu': parameters['mnu'],
    'N_mnu': parameters['N_mnu'],
    'ns': parameters['ns'],
    'As': parameters['As'],
    'alpha_s': parameters['alpha_s'],
    'gamma_MG': parameters['gamma_MG'],
    'w0': parameters['w0'],
    'wa': parameters['wa'],
    'b1': b1_fid_arr,
    'b2': b2_fid_arr,
    'bG2': bG2_fid_arr,
    'bG3': bG3_fid_arr,
    'c0': c0_fid_arr,
    'c2': c2_fid_arr,
    #'c4': c4_fid_arr,
    'c4': np.array([0.0, 0.0, 0.0]),
    'ck4': ck4_fid_arr,
    'NP0': NP0_fid_arr,
    'NP20': NP20_fid_arr,
    'NP22': NP22_fid_arr,
    'fcorr': fcorr_fid_arr,
    'sigmaz': sigmaz_fid_arr}




print("🔍 Timing log-likelihood initialisation for spectroscopic GC:")

start = time.time()

like_spec = EuclidLikelihood_GCspectro_Pls(
    data=data,
    settings=settings,
    Background=CAMBBackground,
    SpectroPower=PBJSpectroPower,
    Perturbations=HMemuLinearPerturbations
)

end = time.time()

print(f"✅ Spectroscopic GC likelihood initialised.")
print(f"⏱️ Time elapsed: {end - start:.3f} seconds")


start = time.time()
loglike_val = like_spec.loglike(parameters_pbj)
end = time.time()

print(f"Log-likelihood: {loglike_val}")
print(f"-2 * log-likelihood: {-2 * loglike_val}")
print(f"⏱️ Time elapsed: {end - start:.3f} seconds")


AM_priors_pbj = {
    z: {'bG3': [0.0, 5.0], 
    'c0': [0.0, 750.0], 
    'c2': [0.0, 750.0], 
    #'c4': [0.0, 750.0], 
    'ck4': [0.0, 2000.0], 
    'NP0':[0,2], 
    'NP20': [0.0, 30.0], 
    'NP22': [0.0, 30.0]} 
    for z in labels}

AM_priors_pbj_narrow = {
    labels[i]: {'bG3': [0.0, 5.0*s12[i]**4], 
    'c0': [0.0, 750.0*s12[i]**2], 
    'c2': [0.0, 750.0*s12[i]**2], 
    #'c4': [0.0, 750.0*s12[i]**2], 
    'ck4': [0.0, 2000.0*s12[i]**2], 
    'NP0':[0,2], 
    'NP20': [0.0, 30.0], 
    'NP22': [0.0, 30.0]} 
    for i in range(len(labels))
    }


like_AM_pbj = EuclidLikelihood_GCspectro_Pls(data=data,
    settings=settings,
    Background=CAMBBackground,
    SpectroPower=PBJSpectroPower,
    Perturbations=HMemuLinearPerturbations, 
    AM_priors=AM_priors_pbj)



print (-2*like_AM_pbj.loglike_AM(parameters_pbj, use_Jeffreys=False))
print (-2*like_AM_pbj.loglike_AM(parameters_pbj, use_Jeffreys=True))


TCM_pbj_lin = {
    'bG3': (1, 4), 'c0': (1, 2), 'c2': (1, 2), #'c4': (1, 2), 
    'ck4': (1, 2),
    'NP0': (1, 0), 'NP20': (1, 0), 'NP22': (1, 0),
}

TCM_pbj_tot = {
    'b1': (0.5, 1), 'b2': (0.5, 2), 'bG2': (0.5, 2),
    'bG3': (1, 4), 'c0': (1, 2), 'c2': (1, 2), #'c4': (1, 2), 
    'ck4': (1, 2),
    'NP0': (1, 0), 'NP20': (1, 0), 'NP22': (1, 0),
}

TCM_pbj_Jeffreys = {
    'b1': (0.5, 1), 'b2': (0.5, 2), 'bG2': (0.5, 2),
}

like_AM_pbj_TCM = EuclidLikelihood_GCspectro_Pls(data=data,
    settings=settings,
    Background=CAMBBackground,
    SpectroPower=PBJSpectroPower,
    Perturbations=HMemuLinearPerturbations, 
    AM_priors=AM_priors_pbj_narrow,
    TCM_params=TCM_pbj_tot 
    )

import camb 
def theta_to_H0_camb(param_dict):
    w0 = param_dict['w0']
    wa = param_dict['wa']
    try:
        camb.set_feedback_level(0)
        p = camb.CAMBparams()
        p.set_dark_energy(w=w0, wa=wa, dark_energy_model='ppf')
        p.set_cosmology(ombh2 = param_dict['ombh2'],
                        omch2 = param_dict['omch2'],
                        omk = param_dict['Omega_k0'],
                        mnu = param_dict['mnu'],
                        num_massive_neutrinos=param_dict['N_mnu'],
                        nnu=3.044,
                        cosmomc_theta=param_dict['cosmomc_theta']/100.)
        H0 = p.h * 100.
    except:
        H0 = np.nan
    return H0
def H0_to_theta_camb(param_dict):
    w0 = param_dict['w0']
    wa = param_dict['wa']
    h = param_dict['H0'] / 100.0
    ombh2 = param_dict['Omega_b0'] * h**2
    omch2 = param_dict['Omega_cdm0'] * h**2
    try:
        camb.set_feedback_level(0)
        p = camb.CAMBparams()
        h = param_dict['H0'] / 100.0
        p.set_dark_energy(w=w0, wa=wa, dark_energy_model='ppf')
        p.set_cosmology(ombh2 = ombh2,
                        omch2 = omch2,
                        omk = param_dict['Omega_k0'],
                        mnu = param_dict['mnu'],
                        num_massive_neutrinos=param_dict['N_mnu'],
                        nnu=3.044,
                        H0=param_dict['H0'])
        r = camb.get_background(p)
        theta = r.cosmomc_theta()
    except:
        theta = np.nan
    return theta

cosmomc_theta_fid = H0_to_theta_camb(fiducial_cosmology_data)*100.
print('cosmomc_theta_fid: ', cosmomc_theta_fid)
# ============================================================================
# 4. DEFINE PRIOR DISTRIBUTION FOR NAUTILUS
# ============================================================================

print("Setting up prior distribution...")
prior = Prior()

# Add parameters to the prior
# Format: prior.add_parameter(name, dist=(min, max)) for uniform
#         prior.add_parameter(name, dist=norm(loc=mean, scale=std)) for Gaussian
# Cosmological parameters (wide priors)
prior.add_parameter('w0', dist=(-3.0, -0.3))
prior.add_parameter('wa', dist=(-3.0, 3.0))
prior.add_parameter('omch2', dist=(0.05, 0.20))
prior.add_parameter('ombh2', dist=norm(loc=fiducial_cosmology_abacus['Omega_b0']*fid_h**2, scale=0.00055))
#prior.add_parameter('omch2', norm(loc=0.1200 , scale=0.0014))
#prior.add_parameter('ombh2', norm(loc=0.02237, scale=0.00015))
prior.add_parameter('As', dist=(0.5e-9, 3.0e-9))
#prior.add_parameter('As', dist=norm(loc=2.314e-9, scale=0.3e-9))
prior.add_parameter('ns', dist=norm(loc=fiducial_cosmology_abacus['ns'], scale=0.042))
prior.add_parameter('H0', dist=(50, 100))
#prior.add_parameter('cosmomc_theta', norm(loc=cosmomc_theta_fid, scale=0.00025731303892340937))
# Galaxy bias parameters
for i in range(1, 4):
    prior.add_parameter(f'b1_z{i}', dist=(0.1, 4.0))
    prior.add_parameter(f'b2_z{i}', dist=(-5.0, 5.0))
    prior.add_parameter(f'bG2_z{i}', dist=(-4.0, 4.0))
# for i in range(1, 4):
#     prior.add_parameter(f'b1_z{i}', dist=(0.1 * s12[i - 1], 4.0 * s12[i - 1]))
#     prior.add_parameter(f'b2_z{i}', dist=(-5.0 * s12[i - 1]**2, 5.0 * s12[i - 1]**2))
#     prior.add_parameter(f'bG2_z{i}', dist=(-4.0 * s12[i - 1]**2, 4.0 * s12[i - 1]**2))


print(f"Total number of sampled parameters: {prior.dimensionality()}")
print("All sampled parameters", prior.keys)
print(parameters_pbj['w0'], parameters_pbj['wa'])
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

    # Every return must be (log-likelihood, H0). Nautilus reads the first
    # result as a blob and then indexes every later result the same way.
    if pars['w0'] + pars['wa'] >= 0:
        return -np.inf
        #return (-np.inf, np.nan)

    # IMPORTANT: Convert physical parameters to cloelib base parameters
    # Nautilus samples in convenient physical units, but cloelib expects
    # certain base parameters. This is the KEY CONVERSION STEP.
    pars['Omega_cdm0'] = param_dict['omch2'] / (pars['H0']/100)**2
    pars['Omega_b0'] = param_dict['ombh2'] / (pars['H0']/100)**2
    #pars['As'] = np.exp(param_dict['logAs']) * 1e-10
    pars['b1'] = np.array([param_dict['b1_z%d'%iz]for iz in range(1,4)])
    pars['b2'] = np.array([param_dict['b2_z%d'%iz]for iz in range(1,4)])
    pars['bG2'] = np.array([param_dict['bG2_z%d'%iz]for iz in range(1,4)])
    # H0 = theta_to_H0_camb(pars)
    # # np.nan != np.nan, so a failed theta solve must be tested with isfinite.
    # if np.isfinite(H0):
    #     h = H0 / 100.0
    #     pars['H0'] = H0
    #     pars['Omega_cdm0'] = param_dict['omch2'] / h**2
    #     pars['Omega_b0'] = param_dict['ombh2'] / h**2
    #     if  (h>0.50 and h<1.):
    #         try:
    #             like = like_AM_pbj.loglike_AM(pars, use_Jeffreys=True)
    #         #except ValueError:
    #         except Exception:
    #             like = -np.inf
    #     else:
    #         like = -np.inf
    # else:
    #     like = -np.inf
    #     pars['H0'] = np.nan
    # return (like, pars['H0'])      
    # pars['b1'] = np.array([param_dict['b1_z1']])
    # pars['b2'] = np.array([param_dict['b2_z1']])
    # pars['bG2'] = np.array([param_dict['bG2_z1']])
    try:
        #log_likelihood = like_AM_pbj.loglike_AM(pars, use_Jeffreys=True)
        log_likelihood = like_AM_pbj.loglike_AM(pars, use_Jeffreys=False)
        #log_likelihood = like_AM_pbj_TCM.loglike_AM(pars, use_Jeffreys=False)
        #log_likelihood = like_AM_pbj_TCM.loglike_AM(pars, use_Jeffreys=True)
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
blob_vec = [('H0', float)]

def main():   
    print("=" * 60)
    print("Running Nautilus sampler...")
    print("=" * 60)

    # Initialize sampler with prior and likelihood
    sampler = Sampler(
        prior,
        like_Nautilus,
        n_live=3000,                           # Number of live points
        filepath='checkpoint_spec_pbj_abacus_P02_baseline_lcdm_abacuscosmo_cpl_12Dec.hdf5',
        pool=12,       # Checkpoint file
        resume=False
    )

    # Run the sampler
    t_start = time.time()
    sampler.run(verbose=True)
    t_end = time.time()

    print()
    print(f"Sampling completed in {(t_end - t_start):.1f} seconds; {(t_end - t_start)/60:.1f} minutes")
    print()

    # ============================================================================
    # 7. SAVE RESULTS
    # ============================================================================

    # Extract posterior samples
    points, log_w, log_l = sampler.posterior()
    #points, log_w, log_l, derived = sampler.posterior(return_blobs=True)

    # derived_names = [name for name, _ in blob_vec]
    # print('derived names: ', derived_names)

    # derived = np.asarray(derived)
    # if derived.dtype.names:
    #     fields = derived.dtype.names
    #     if len(fields) != len(derived_names):
    #         raise ValueError(
    #             f"blob has fields {fields}, expected {derived_names}"
    #         )
    #     derived_dict = {
    #         name: np.asarray(derived[field], dtype=float)
    #         for name, field in zip(derived_names, fields)
    #     }
    # else:
    #     derived_dict = {derived_names[0]: np.asarray(derived, dtype=float)}

    # Save to compressed file
    np.savez_compressed(
        "chains/checkpoint_spec_pbj_abacus_P02_baseline_lcdm_abacuscosmo_cpl_12Dec.npz",
        chain=points,           # Posterior samples
        weights=log_w,          # Log-weights
        logl=log_l,              # Log-likelihood values
        AM_priors = AM_priors_pbj,
        settings = settings,
        abacus_fiducial = abacus_fiducial,
        # derived_names=derived_names,
        # derived=derived_dict
    )


if __name__ == "__main__":
    try:
        main()
    finally:
        # Ensure all pools are properly closed
        multiprocessing.active_children()

