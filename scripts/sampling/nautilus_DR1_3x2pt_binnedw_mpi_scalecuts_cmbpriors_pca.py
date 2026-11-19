# General imports

import os
import sys
# One thread per process. Set before NumPy, CAMB, or JAX are imported.
# A forked Nautilus worker deadlocks if the parent already started those
# thread pools, and the whole exploration batch waits on that worker.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
)
sys.path.insert(0, "/Users/s2265800/Desktop/GitHub/cloelib")

import numpy as np
from scipy.interpolate import interp1d
from scipy import integrate
from copy import deepcopy
from multiprocessing import get_context
import time
from datetime import timedelta
# MPI parallelization (replaces multiprocessing for HPC clusters)
#from mpi4py.futures import MPIPoolExecutor
import yaml
import ast

from nautilus import Prior
from nautilus import Sampler
from scipy.stats import norm

# Import euclidlib for reading the Euclid data
import euclidlib as el

# Import cloelib for cosmology and theoretical predictions
from cloelib.cosmology.camb_cosmology import CAMBBackground
from cloelib.observables.photo import ShearTracer, PositionsTracer
from cloelib.summary_statistics.angular_two_point import AngularTwoPoint
from cloelib.cosmology.HMcode2020Emu_cosmology import HMemuLinearPerturbations, HMemuNonLinearPerturbations
from cloelib.cosmology.binned_wz_cosmology import DEBinnedEoSBackground, DEBinnedEoSLinearPerturbations, DEBinnedEoSNonlinearPerturbations

from cloelib.cosmology.theta_h0 import theta_to_H0
from cloelib.cosmology.binned_wz_cosmology import get_de_density


# Import cloelike for likelihoods
from cloelike.EuclidLikelihood_photo_Cls_de_speedup import EuclidLikelihood_3x2pt




# We read with euclidlib v2025.2 (v2025.1 is also compatible)


hdf5_name = chain_name = 'checkpoint_3x2pt_DR1_binnedw_hmcode_chi2totcuts_contaminated_compressedCMB_newmodelling'
baryons_in_data = False

data_path = "/Users/s2265800/Desktop/GitHub/playground_th1/tutorials/th1-kp4/scale_cut_data/" #r"/leonardo/home/userexternal/mtsedrik/playground/synthetic_data/synthetic_data_dr1/TR1_13.01.26/"
full_cov=np.load(data_path+'covariance_Gauss_Euclid_DR1_TR1_v2.0_2D.npz')['Gauss']


# Get n(z)
z_nz_pos, nz_pos = el.phz.redshift_distributions(data_path+'South_positions_nz_euclidlib.fits')
z_nz_she, nz_she = el.phz.redshift_distributions(data_path+'South_shear_nz_euclidlib.fits')


# Normalize and resample n(z) for both position and shear
myz = np.linspace(1e-4, 3.0, 128)
def normalize_and_resample(nz_dict, z_grid, z_target):
    nz_array = np.vstack([nz / integrate.trapezoid(nz, z_grid) for nz in nz_dict.values()])
    return np.array([np.interp(z_target, z_grid, nz) for nz in nz_array])

my_dndz_pos_norm = normalize_and_resample(nz_pos, z_nz_pos, myz)
my_dndz_she_norm = normalize_and_resample(nz_she, z_nz_she, myz)

fiducial_cosmology = {
    'H0': 62.78,                # Hubble constant
    'Omega_cdm0': 0.3044659,        # Cold dark matter density
    'Omega_b0': 0.0567575,         # Baryon density
    'Omega_k0': 0.0,           # Curvature
    'mnu': 0.06,                # Neutrino mass
    'w0': -0.7,                # Dark energy equation of state (present)
    'wa': -0.5,                 # Dark energy equation of state (evolution)
    'ns': 0.9649,                # Scalar spectral index
    'As': 2.314e-9, # Scalar amplitude
    'gamma_MG': 0.545,         # Modified gravity parameter
    'log10TAGN': 7.75,          # AGN feedback parameter
    'N_mnu': 1,                  # Number of massive neutrino species
    'N_eff': 3.044,#3.046             # Effective number of relativistic species
    #'N_ur': 2.0308 #2.0328,
}

fiducial_cosmology_lcdm = {
    'H0': 62.78,                # Hubble constant
    'Omega_cdm0': 0.3044659,        # Cold dark matter density
    'Omega_b0': 0.0567575,         # Baryon density
    'Omega_k0': 0.0,           # Curvature
    'mnu': 0.06,                # Neutrino mass
    'w0': -1,                # Dark energy equation of state (present)
    'wa': 0.,                 # Dark energy equation of state (evolution)
    'ns': 0.9649,                # Scalar spectral index
    'As': 2.314e-9, # Scalar amplitude
    'gamma_MG': 0.545,         # Modified gravity parameter
    'log10TAGN': 7.75,          # AGN feedback parameter
    'N_mnu': 1,                  # Number of massive neutrino species
    'N_eff': 3.044,#3.046             # Effective number of relativistic species
    #'N_ur': 2.0308 #2.0328,
}


fiducial_nuisance = {
    # Intrinsic alignment
    'AIA': 0.16, 'EtaIA': 1.66, 'CIA': 0.0134,
    # Galaxy bias (poly coefficients)
    #'b1_photo_poly0': 1.33291, 'b1_photo_poly1': -0.72414, 
    #'b1_photo_poly2': 1.0183, 'b1_photo_poly3': -0.14913,
    #1.14, 1.25, 1.40, 1.45, 1.60, 1.75
    'b1_photo_bin0': 1.14, 'b1_photo_bin1': 1.25,
    'b1_photo_bin2': 1.40, 'b1_photo_bin3': 1.45,
    'b1_photo_bin4': 1.60, 'b1_photo_bin5': 1.75,

    # Magnification bias (per bin)
    #0.69, 0.68, 0.79, 0.89, 1.20, 2.18
    'magnification_bias_1': 0.69, 'magnification_bias_2': 0.68,
    'magnification_bias_3': 0.79, 'magnification_bias_4': 0.89,
    'magnification_bias_5': 1.20, 'magnification_bias_6': 2.18,

    # Redshift errors (positions)
    'dz_pos_1': 0.0, 'dz_pos_2': 0.0, 'dz_pos_3': 0.0, 
    'dz_pos_4': 0.0, 'dz_pos_5': 0.0, 'dz_pos_6': 0.0,
    'width_pos_1': 1.0, 'width_pos_2': 1.0,
    'width_pos_3': 1.0, 'width_pos_4': 1.0,
    'width_pos_5': 1.0, 'width_pos_6': 1.0,

    # Multiplicative shear bias
    'multiplicative_bias_1': 0.0, 'multiplicative_bias_2': 0.0,
    'multiplicative_bias_3': 0.0, 'multiplicative_bias_4': 0.0,
    'multiplicative_bias_5': 0.0, 'multiplicative_bias_6': 0.0,

    # Redshift errors (shear)
    'dz_shear_1': 0.0, 'dz_shear_2': 0.0, 'dz_shear_3': 0.0,
    'dz_shear_4': 0.0, 'dz_shear_5': 0.0, 'dz_shear_6': 0.0,
    'width_shear_1': 1.0, 'width_shear_2': 1.0,
    'width_shear_3': 1.0, 'width_shear_4': 1.0,
    'width_shear_5': 1.0, 'width_shear_6': 1.0

}

ell_theory = np.array([
    10.97557970,
    13.11709027,
    15.67644367,
    18.73516773,
    22.39069761,
    26.75947964,
    31.98068069,
    38.22062129,
    45.67807378,
    54.59059412,
    65.24208925,
    77.97186088,
    93.18541388,
    111.36737359,
    133.09692347,
    159.06625492,
    190.10261691,
    227.19466787,
    271.52396925,
    324.50262398,
    387.81825878,
    463.48778323,
    553.92163814,
    662.00057974,
    791.16744571,
    945.53682628,
    1130.02613377,
    1350.51224608,
    1614.01871364,
    1928.93949355,
    2305.30633773,
    2755.10835283
])

from scipy.integrate import quad
from scipy.interpolate import make_interp_spline, CubicSpline

w0 = fiducial_cosmology['w0']
wa = fiducial_cosmology['wa']

def w_of_z(z, z_i, w_i):
    """
    Returns the equation of state as a function of redshift.

    Outside the knot range, w is held constant at the endpoint values:
    w_i[0] for z < z_i[0] and w_i[-1] for z > z_i[-1].
    """
    z = np.asarray(z)
    #spl_i = make_interp_spline(z_i, w_i)
    spl_i = CubicSpline(z_i, w_i)
    return spl_i(np.clip(z, z_i[0], z_i[-1]))
    #return spl_i(z)

def fde_of_z(z, z_i, fde_i):
    z = np.asarray(z)
    #spl_i = make_interp_spline(z_i, fde_i)
    spl_i = CubicSpline(z_i, fde_i)
    return spl_i(np.clip(z, z_i[0], z_i[-1]))

def w_of_z_cpl(z, w0, wa):
    z = np.asarray(z)
    return w0 + wa * z / (1.0 + z)
def fde_cpl(z, w0, wa):
    de_integrand = lambda zp: (1.0 + w_of_z_cpl(zp, w0, wa)) / (1.0 + zp)
    return np.exp(3.0 * quad(de_integrand, 0.0, float(z))[0])

#zbin_edges = np.array([0., 0.3, 0.7, 1.1, 1.85, 1100])
number_of_bins = 12
zmax = 3.0
zmin = 0.
zfinal = 1100.
zbin_edges = np.array([zmin+(zmax-zmin)/number_of_bins*i for i in range(number_of_bins+1)]+[zfinal])
zbin_centers = 0.5*(zbin_edges[1:] + zbin_edges[:-1])
zbin_widths = np.diff(np.array(zbin_edges))
w_i_bin_centers = np.array([w0+wa*(zbin_centers[i]/(1.+zbin_centers[i])) for i in range(len(zbin_centers))])
fde_i_bin_centers = np.array([fde_cpl(zbin_centers[i], w0, wa) for i in range(len(zbin_centers))])
w_nbins = len(zbin_centers)


print('for step-function (without smoothing:')
print('w_i_centers: ', w_i_bin_centers)
print('fde_i_centers: ', fde_i_bin_centers)
print('z-bin edges: ', zbin_edges)
print('z-bin widths: ', zbin_widths)
print('z-bin centers: ', zbin_centers)
print('Nbin: ', w_nbins, len(w_i_bin_centers))

# --- Cosmology and Tracers: Easy to Change! ---
### find cosmomc_theta
import camb
h_fid = fiducial_cosmology['H0']/100.
camb.set_feedback_level(0)
p = camb.CAMBparams()
p.set_cosmology(ombh2 = fiducial_cosmology['Omega_b0']*h_fid**2,
                omch2 = fiducial_cosmology['Omega_cdm0']*h_fid**2,
                omk = fiducial_cosmology['Omega_k0'],
                mnu = fiducial_cosmology['mnu'],
                num_massive_neutrinos=fiducial_cosmology['N_mnu'],
                nnu=3.044,
                H0=fiducial_cosmology['H0'])
p.set_dark_energy(w=w0, wa=wa, dark_energy_model='ppf')
r = camb.get_background(p)
theta_cpl = r.cosmomc_theta()
cosmomc_theta_fid = theta_cpl*100.
print('cpl theta: ', theta_cpl)
p.set_dark_energy(w=-1, wa=0., dark_energy_model='ppf')
r = camb.get_background(p)
theta_lcdm = r.cosmomc_theta()
cosmomc_theta_lcdm = theta_lcdm*100.
print('lcdm theta: ', theta_lcdm)

# Cosmology parameters (easy to modify)
cosmo_params = fiducial_cosmology.copy()
nuisance_params = fiducial_nuisance.copy()

# Create background
background = CAMBBackground(
    H0=cosmo_params['H0'],
    Omega_cdm0=cosmo_params['Omega_cdm0'],
    Omega_b0=cosmo_params['Omega_b0'],
    w0=cosmo_params['w0'],
    wa=cosmo_params['wa'],
    Omega_k0=cosmo_params['Omega_k0'],
    ns=cosmo_params['ns'],
    As=cosmo_params['As'],
    mnu=cosmo_params['mnu'],
    gamma_MG=cosmo_params['gamma_MG'],
    N_mnu=cosmo_params['N_mnu']
)

background_lcdm = CAMBBackground(
    H0=cosmo_params['H0'],
    Omega_cdm0=cosmo_params['Omega_cdm0'],
    Omega_b0=cosmo_params['Omega_b0'],
    w0=-1.,
    wa=0,
    Omega_k0=cosmo_params['Omega_k0'],
    ns=cosmo_params['ns'],
    As=cosmo_params['As'],
    mnu=cosmo_params['mnu'],
    gamma_MG=cosmo_params['gamma_MG'],
    N_mnu=cosmo_params['N_mnu']
)

cosmo_dict = {
    'H0': fiducial_cosmology['H0'], 
    'Omega_cdm0': fiducial_cosmology['Omega_cdm0'], 
    'Omega_b0': fiducial_cosmology['Omega_b0'], 
    'Omega_k0': fiducial_cosmology['Omega_k0'], 
    'ns': fiducial_cosmology['ns'], 
    'As': fiducial_cosmology['As'],
    'mnu': fiducial_cosmology['mnu'],
    'N_mnu': fiducial_cosmology['N_mnu'],
    'N_eff': fiducial_cosmology['N_eff']
}

background_binned_wz = DEBinnedEoSBackground(cosmo_dict,
                            zbin_edges = zbin_edges,
                            w_i = w_i_bin_centers
                            )

# Choose perturbations
perturbations_hmcode = HMemuNonLinearPerturbations(
    background, 
    HMemuLinearPerturbations(background, myz), 
    myz, 
    log10TAGN=cosmo_params['log10TAGN']
)
linear_perturbations_lcdm_hmcode = HMemuLinearPerturbations(background_lcdm, myz)
linear_perturbations_binned_wz = DEBinnedEoSLinearPerturbations(background_binned_wz, linear_perturbations_lcdm_hmcode)
perturbations_binnedw = DEBinnedEoSNonlinearPerturbations(background_binned_wz, linear_perturbations_binned_wz, myz, log10TAGN=cosmo_params['log10TAGN'])


#Create datavectors

# Tracer definitions (easy to swap dndz, bias model, etc.)
tracer_pos_binnedw = PositionsTracer(
    perturbations=perturbations_binnedw,
    dndz=my_dndz_pos_norm,
    z=myz,
    galaxy_bias_model='per_bin',
    nuisance_params=nuisance_params
)

tracer_she_binnedw = ShearTracer(
    perturbations=perturbations_binnedw,
    dndz=my_dndz_she_norm,
    z=myz,
    ia_model='NLA',
    nuisance_params=nuisance_params
)

tracer_pos_cpl = PositionsTracer(
    perturbations=perturbations_hmcode,
    dndz=my_dndz_pos_norm,
    z=myz,
    galaxy_bias_model='per_bin',
    nuisance_params=nuisance_params
)

tracer_she_cpl = ShearTracer(
    perturbations=perturbations_hmcode,
    dndz=my_dndz_she_norm,
    z=myz,
    ia_model='NLA',
    nuisance_params=nuisance_params
)


# 🎯 Compute all the 2-point angular power spectra in one go!
cls_sheshe_binnedw = AngularTwoPoint(tracer_she_binnedw, tracer_she_binnedw).get_Cl(ell_theory, 0, perturbations_binnedw.k)
cls_posshe_binnedw = AngularTwoPoint(tracer_pos_binnedw, tracer_she_binnedw).get_Cl(ell_theory, 0, perturbations_binnedw.k)
cls_pospos_binnedw = AngularTwoPoint(tracer_pos_binnedw, tracer_pos_binnedw).get_Cl(ell_theory, 0, perturbations_binnedw.k)

cls_sheshe_cpl = AngularTwoPoint(tracer_she_cpl, tracer_she_cpl).get_Cl(ell_theory, 0, perturbations_hmcode.k)
cls_posshe_cpl = AngularTwoPoint(tracer_pos_cpl, tracer_she_cpl).get_Cl(ell_theory, 0, perturbations_hmcode.k)
cls_pospos_cpl = AngularTwoPoint(tracer_pos_cpl, tracer_pos_cpl).get_Cl(ell_theory, 0, perturbations_hmcode.k)


# 🚀 Combine all spectra into a single dictionary for easy access!
uncoupled_cls_binnedw = {**cls_posshe_binnedw, **cls_sheshe_binnedw, **cls_pospos_binnedw}
uncoupled_cls_cpl = {**cls_posshe_cpl, **cls_sheshe_cpl, **cls_pospos_cpl}

def build_data(cls, mapa_key, cov, zs, nzs, include_pos=False, include_she=False):
    data = {
        'cells': cls,
        'ells': cls[mapa_key].ell,
        'z_arr': zs,
        'cov': cov,
        'mixmat': {},
    }
    if include_pos:
        data['dndz_pos'] = nzs[0]
    if include_she:
        data['dndz_she'] = nzs[1]
    return data


def build_settings():
    scales_file = 'scalecuts/scale_cuts_gcggl_linear_shear_chi2tot1p5_binnedw_newmodelling.yaml'  
    
    # Load scale cuts configuration
    with open(scales_file, "r") as file_in:
        scale_cuts = yaml.safe_load(file_in)
    
    # Convert string keys to tuples for tomographic bin pairs
    # e.g., "(1,1)" -> (1,1) for proper dictionary indexing
    converted = {}
    for k, v in scale_cuts.items():
        try:
            tuple_key = ast.literal_eval(k)
            if isinstance(tuple_key, tuple):
                converted[tuple_key] = v
            else:
                converted[k] = v
        except (SyntaxError, ValueError):
            converted[k] = v
    
    return {'n_ell_bins': 32, 'scale_cuts': converted}

data_3x2pt_binnedw  = build_data(uncoupled_cls_binnedw, ('SHE', 'SHE', 1, 1), 
                             full_cov, 
                             myz, [my_dndz_pos_norm, my_dndz_she_norm],
                             include_pos=True, include_she=True)
data_3x2pt_cpl  = build_data(uncoupled_cls_cpl, ('SHE', 'SHE', 1, 1), 
                             full_cov, 
                             myz, [my_dndz_pos_norm, my_dndz_she_norm],
                             include_pos=True, include_she=True)
settings_3x2pt  = build_settings()
#print("settings_3x2pt: ", settings_3x2pt)

like_instance_contaminated = EuclidLikelihood_3x2pt(
        data=data_3x2pt_cpl,
        settings=settings_3x2pt,
        Background=DEBinnedEoSBackground,
        LinPerturbations=DEBinnedEoSLinearPerturbations,
        NonLinPerturbations=DEBinnedEoSNonlinearPerturbations,
        mode="uncoupled"
    )

like_instance_baseline = EuclidLikelihood_3x2pt(
        data=data_3x2pt_binnedw,
        settings=settings_3x2pt,
        Background=DEBinnedEoSBackground,
        LinPerturbations=DEBinnedEoSLinearPerturbations,
        NonLinPerturbations=DEBinnedEoSNonlinearPerturbations,
        mode="uncoupled"
    )


fiducial_cosmology_de = fiducial_cosmology_lcdm.copy()
fiducial_cosmology_de["zbin_edges"] = np.array(zbin_edges)
fiducial_cosmology_de["w_i"] = np.array(w_i_bin_centers)
fiducial_cosmology_de["binning"] = "step"

loglike = like_instance_contaminated.loglike(fiducial_cosmology_de | fiducial_nuisance)
print("✨ Log-likelihood at fiducial (3x2pt) contaminated: ", loglike)
print("Fiducial sigma8_0 = ", like_instance_contaminated.derived['sigma8_0'][0, 0])
print("Derived H_0 = ", like_instance_contaminated.derived['H0'])

loglike = like_instance_baseline.loglike(fiducial_cosmology_de | fiducial_nuisance)
print("✨ Log-likelihood at fiducial (3x2pt) baseline: ", loglike)
print("Fiducial sigma8_0 = ", like_instance_baseline.derived['sigma8_0'][0, 0])



def theta_to_H0_de(param_dict):
    """H0 from 100*theta_*, omega_c and omega_b, for the sampled binned w(z)."""
    w_i = np.asarray(param_dict["w_i"], dtype=float)
    try:
        H0 = theta_to_H0(
            param_dict["cosmomc_theta"] / 100.0,
            param_dict["Omch2"],
            param_dict["Ombh2"],
            lambda z: get_de_density(z, zbin_edges, zbin_widths, zbin_centers, w_i),
            mnu=fiducial_cosmology["mnu"],
            nnu=3.044,
            omega_k=fiducial_cosmology["Omega_k0"],
        )
    except Exception:
        H0 = np.nan
    return H0


param_dict_fid = {
    "Omch2": fiducial_cosmology["Omega_cdm0"] * h_fid * h_fid,
    "Ombh2": fiducial_cosmology["Omega_b0"] * h_fid * h_fid,
    "cosmomc_theta": cosmomc_theta_fid,
    "w_i": w_i_bin_centers,
}
print("theta->H0 round trip:", theta_to_H0_de(param_dict_fid), "fiducial H0", fiducial_cosmology["H0"])


CPZ_prior = False
# CPZ correlated prior on the redshift step bins.
# astro-ph/0510293 eqs. (3)–(10): the correlation is translation invariant in z,
#   xi(|z-z'|) = xi(0) / (1 + (|z-z'|/z_c)^2),
#   C_ij = 1/(Dz_i Dz_j) ∬_{bins i,j} xi(|z-z'|) dz dz',
# and xi(0) is fixed by sigma_m, the rms of the mean of w over [0, z_max].
# Eq. (8) is that integral for equal bin widths. These steps are unequal, and the
# last one runs to z=1100, so the integral is done with the antiderivatives in
# eqs. (6)–(7). z_c >= 0.4 needs the exact mean integral, not the pi*z_c/z_max limit.
# The mean in the exponent is the floating local average (arXiv:1112.1693 eq. 23,
# arXiv:2506.18477 eq. 3.6): each bin is measured from the bins whose coordinate
# lies within z_c. The bin coordinate is the left edge, as in astro-ph/0510293 eq. (4).
z_c = 0.4
sigma_m = 0.04
z_max = float(zbin_edges[-2])  # resolved steps, z in [0, z_max]

def _cpz_kernel_integral(a1, a2, b1, b2, zc):
    """∫_a1^a2 dz ∫_b1^b2 dz' / (1 + ((z-z')/zc)^2)."""
    def Psi(z, b):
        u = (z - b) / zc
        return (z - b) * np.arctan(u) - 0.5 * zc * np.log1p(u * u)
    return zc * (Psi(a2, b1) - Psi(a1, b1) - Psi(a2, b2) + Psi(a1, b2))

_I_mean = _cpz_kernel_integral(0.0, z_max, 0.0, z_max, z_c)
xi0_cpz = sigma_m**2 * z_max**2 / _I_mean

C_cpz = np.zeros((w_nbins, w_nbins))
for _i in range(w_nbins):
    for _j in range(_i, w_nbins):
        _I = _cpz_kernel_integral(
            zbin_edges[_i], zbin_edges[_i + 1],
            zbin_edges[_j], zbin_edges[_j + 1], z_c)
        C_cpz[_i, _j] = C_cpz[_j, _i] = xi0_cpz * _I / (zbin_widths[_i] * zbin_widths[_j])
Cinv_cpz = np.linalg.inv(C_cpz)


# Floating average on the left-edge coordinate of the resolved steps only.
# The last step runs from z_max to z=1100. Its left edge sits one bin width
# from the previous step, so a z_c cut would tie w(z>z_max) to that neighbor.
# It is left out of every average, and its own residual is zero, so the prior
# leaves w(z>z_max) to the data.
_z_i = zbin_edges[:-1]
_resolved = np.arange(w_nbins - 1)
S_cpz = np.zeros((w_nbins, w_nbins))
for _i in _resolved:
    _close = _resolved[np.abs(_z_i[_resolved] - _z_i[_i]) <= z_c]
    S_cpz[_i, _close] = 1.0 / _close.size
S_cpz[-1, -1] = 1.0

print('CPZ redshift prior: z_c =', z_c, ', sigma_m =', sigma_m, ', z_max =', z_max)
print('xi(0) =', xi0_cpz, '(small-z_c approximation', sigma_m**2 * z_max / (np.pi * z_c), ')')
print('prior sigma per step:', np.sqrt(np.diag(C_cpz)))
print('prior correlation:\n', C_cpz / np.sqrt(np.outer(np.diag(C_cpz), np.diag(C_cpz))))
print('floating-average matrix:\n', S_cpz)

def corr_priors(w_i_array):
    """Log of the CPZ prior, added to the log-likelihood (astro-ph/0510293 eq. 10)."""
    w = np.asarray(w_i_array, dtype=float)
    delta = w - S_cpz @ w
    return -0.5 * float(delta @ Cinv_cpz @ delta)



# Set priors
prior = Prior()
for i in range(w_nbins):
    prior.add_parameter('w'+str(i+1), dist=(-3.0, 3.0))
# prior.add_parameter('Omega_cdm0', dist=(0.1, 0.7))
# prior.add_parameter('Omega_b0', dist=(0.03, 0.07))
# prior.add_parameter('H0', dist=(58., 80.))
prior.add_parameter('Omch2', norm(loc=fiducial_cosmology['Omega_cdm0']*h_fid*h_fid , scale=0.0014))
prior.add_parameter('Ombh2', norm(loc=fiducial_cosmology['Omega_b0']*h_fid*h_fid , scale=0.00015))
prior.add_parameter('cosmomc_theta', norm(loc=cosmomc_theta_fid, scale=0.00025731303892340937))
prior.add_parameter('logAs', dist=(np.log(0.5e-9*1e10), np.log(5e-9*1e10)))
prior.add_parameter('ns', dist=(0.94, 1.))
prior.add_parameter('log10TAGN', dist=(7.6, 8.3))
prior.add_parameter('AIA', dist=(-1, 3))
prior.add_parameter('EtaIA', dist=(-5, 5))
prior.add_parameter('b1_photo_bin0', dist=(-2.0, 2.0))
prior.add_parameter('b1_photo_bin1', dist=(-2.0, 2.0))
prior.add_parameter('b1_photo_bin2', dist=(-2.0, 2.0))
prior.add_parameter('b1_photo_bin3', dist=(-2.0, 2.0))
prior.add_parameter('b1_photo_bin4', dist=(-2.0, 2.0))
prior.add_parameter('b1_photo_bin5', dist=(-2.0, 2.0))
prior.add_parameter('multiplicative_bias_1', norm(loc=0.0, scale=0.01))
prior.add_parameter('multiplicative_bias_2', norm(loc=0.0, scale=0.01))
prior.add_parameter('multiplicative_bias_3', norm(loc=0.0, scale=0.01))
prior.add_parameter('multiplicative_bias_4', norm(loc=0.0, scale=0.01))
prior.add_parameter('multiplicative_bias_5', norm(loc=0.0, scale=0.01))
prior.add_parameter('multiplicative_bias_6', norm(loc=0.0, scale=0.01)) 
prior.add_parameter('magnification_bias_1', dist=(-2.0, 2.0))
prior.add_parameter('magnification_bias_2', dist=(-2.0, 2.0))
prior.add_parameter('magnification_bias_3', dist=(-2.0, 2.0))
prior.add_parameter('magnification_bias_4', dist=(-2.0, 2.0))
prior.add_parameter('magnification_bias_5', dist=(-2.0, 2.0))
prior.add_parameter('magnification_bias_6', dist=(-2.0, 2.0))
prior.add_parameter('dz_pos_1', norm(loc=0.0, scale=0.01))
prior.add_parameter('dz_pos_2', norm(loc=0.0, scale=0.01))
prior.add_parameter('dz_pos_3', norm(loc=0.0, scale=0.01))
prior.add_parameter('dz_pos_4', norm(loc=0.0, scale=0.01))
prior.add_parameter('dz_pos_5', norm(loc=0.0, scale=0.01))
prior.add_parameter('dz_pos_6', norm(loc=0.0, scale=0.01))
prior.add_parameter('dz_shear_1', norm(loc=0.0, scale=0.01))
prior.add_parameter('dz_shear_2', norm(loc=0.0, scale=0.01))    
prior.add_parameter('dz_shear_3', norm(loc=0.0, scale=0.01))
prior.add_parameter('dz_shear_4', norm(loc=0.0, scale=0.01))
prior.add_parameter('dz_shear_5', norm(loc=0.0, scale=0.01))
prior.add_parameter('dz_shear_6', norm(loc=0.0, scale=0.01))

print("✨ Prior set up completed.")
print("Parameters sampled: ", prior.keys)
print("Number of sampled parameters:", len(prior.keys))

default_pars = fiducial_cosmology_de | fiducial_nuisance
like_instance = like_instance_contaminated
def like_Naut_test(param_dict):
    param_dict = dict(param_dict)
    param_dict["w_i"] = np.array([param_dict["w"+str(i+1)] for i in range(len(w_i_bin_centers))])

    pars_in = default_pars.copy()
    pars_in.update(param_dict)
    pars_in["As"] = np.exp(param_dict["logAs"]) * 1e-10

    H0 = theta_to_H0_de(param_dict)
    if CPZ_prior:
        priors = corr_priors(param_dict["w_i"] )
    else:
        priors = 0.0
    # NaN != NaN, so a comparison with np.nan does not catch a failed solve.
    if np.isfinite(H0):
        h = H0 / 100.0
        pars_in["H0"] = H0
        pars_in["Omega_cdm0"] = param_dict["Omch2"] / h**2
        pars_in["Omega_b0"] = param_dict["Ombh2"] / h**2
        if (pars_in["Omega_cdm0"] > 0.1 and pars_in["Omega_cdm0"] < 0.7
        and pars_in["Omega_b0"] > 0.03 and pars_in["Omega_b0"] < 0.07
        and h > 0.58 and h < 0.8):
            try:
                like = float(np.ravel(like_instance.loglike(pars_in))[0]) 
                sigma8 = float(np.ravel(like_instance.derived["sigma8_0"])[0])
            except Exception:
                like = -np.inf
                sigma8 = 0.0
            # NaN is not a likelihood. Nautilus' bound update does not return
            # if a batch contains NaNs, and a restart then skips that batch.
            if not np.isfinite(like) or not np.isfinite(sigma8):
                like = -np.inf
                sigma8 = 0.0
        else:
            like = -np.inf
            sigma8 = 0.0
    else:
        like = -np.inf
        sigma8 = 0.0
        pars_in["H0"] = 0.0
    return (like+priors, sigma8, pars_in["H0"])

blob_vec = [('sigma8_0', float), ('H0', float)]

parallelisation_option = "MPI"
"""

if __name__ == '__main__':
    # spawn, not fork. Fork copies the parent's CAMB/JAX/OpenMP locks and the
    # worker then never returns from the first likelihood call.
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    # Initialize Nautilus sampler
    sampler = Sampler(
        prior, 
        like_Naut_test, 
        n_live=5000,
        filepath='chains/hdf5/'+hdf5_name+'.hdf5', 
        resume=True,
        blobs_dtype=blob_vec,
        #pool=MPIPoolExecutor()  # MPI-based parallelization
    )
    start = time.time()
    sampler.run(verbose=True, discard_exploration=True)
    finish = time.time()
    chain_time = finish - start

    # Extract results
    log_z = sampler.log_z
    #points, log_w, log_l = sampler.posterior()
    points, log_w, log_l, derived = sampler.posterior(return_blobs=True)


    # Save text chain with header and timing footer
    #output_header = gen_output_header(header_dic, params_dic)
    chain_time_hms = timedelta(seconds=chain_time)
    footer = f'log_Z = {log_z}; chain_time = {chain_time} (--> {chain_time_hms} hh:mm:ss)'

    # --- Sampled parameters ---
    param_names = list(prior.keys)
    chain_dict = {
        name: points[:, i]
        for i, name in enumerate(param_names)
    }

    print('derived: ', derived)

    # --- Derived parameters ---
    # Nautilus packs every value after loglike into one structured array,
    # with fields blob_0, blob_1, ... in the order returned by like_Naut_test.
    derived_names = [name for name, _ in blob_vec]
    print('derived names: ', derived_names)

    derived = np.asarray(derived)
    if derived.dtype.names:
        fields = derived.dtype.names
        if len(fields) != len(derived_names):
            raise ValueError(
                f"blob has fields {fields}, expected {derived_names}"
            )
        derived_dict = {
            name: np.asarray(derived[field], dtype=float)
            for name, field in zip(derived_names, fields)
        }
    else:
        derived_dict = {derived_names[0]: np.asarray(derived, dtype=float)}
    
    # --- Save everything in a labelled way ---
    np.savez_compressed(
        'chains/chain_' + chain_name + '.npz',
        chain=chain_dict,
        derived=derived_dict,
        weights=log_w,
        logl=log_l,
        param_names=param_names,
        derived_names=derived_names,
        logz=log_z,
        chain_time=chain_time,
        chain_time_hms=chain_time_hms,
        fiducial=default_pars
    )


    print(f"{parallelisation_option} : sampling complete!")
    print(f"  Evidence: log_Z = {log_z:.6f}")
    print(f"  Total time: {chain_time:.2f} s ({chain_time_hms})")
    print(f"  Output files:")
    print(f"    HDF5: chains/hdf5/{hdf5_name}.hdf5")
    print(f"    Chain: chains/chain_{chain_name}.npz")

"""