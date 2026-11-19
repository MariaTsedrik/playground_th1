# General imports

import os
os.environ["OMP_NUM_THREADS"] = "1"
#os.environ["OPENBLAS_NUM_THREADS"] = "1"
#os.environ["MKL_NUM_THREADS"] = "1"
#os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
#os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from scipy.interpolate import interp1d
from scipy import integrate
from copy import deepcopy
from multiprocessing import get_context
import time
from datetime import timedelta
# MPI parallelization (replaces multiprocessing for HPC clusters)
from mpi4py.futures import MPIPoolExecutor
import yaml
import ast
import camb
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
from cloelib.cosmology.baccoemu_cosmology import BACCOemuLinearPerturbations, BACCOemuNonLinearPerturbations
# Import cloelike for likelihoods
from cloelike.EuclidLikelihood_photo_Cls_speedup import EuclidLikelihood_3x2pt

# We read with euclidlib v2025.2 (v2025.1 is also compatible)


hdf5_name = chain_name = 'checkpoint_3x2pt_DR1_cpl_baccovshmcode_nobaryons_chi2totcuts_baseline_compressedCMB'
baryons_in_data = False
setup = 'baseline' #baseline or contaminated

data_path = r"/leonardo/home/userexternal/mtsedrik/playground/synthetic_data/scale_cut_data/"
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
    'log10TAGN': None,          # AGN feedback parameter
    'N_mnu': 1,                  # Number of massive neutrino species
    #'N_eff': 3.046             # Effective number of relativistic species
    'N_ur': 2.0308 #2.0328,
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

# --- Cosmology and Tracers: Easy to Change! ---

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

# Choose perturbations
perturbations_hmcode = HMemuNonLinearPerturbations(
    background, 
    HMemuLinearPerturbations(background, myz), 
    myz, 
    log10TAGN=None
)

perturbations_bacco = BACCOemuNonLinearPerturbations(
    background, 
    BACCOemuLinearPerturbations(background, myz), 
    myz, 
    "Arico2023", 
    None
)

#Create datavectors

# Tracer definitions (easy to swap dndz, bias model, etc.)
tracer_pos_bacco = PositionsTracer(
    perturbations=perturbations_bacco,
    dndz=my_dndz_pos_norm,
    z=myz,
    galaxy_bias_model='per_bin',
    nuisance_params=nuisance_params
)

tracer_she_bacco = ShearTracer(
    perturbations=perturbations_bacco,
    dndz=my_dndz_she_norm,
    z=myz,
    ia_model='NLA',
    nuisance_params=nuisance_params
)

tracer_pos_hmcode = PositionsTracer(
    perturbations=perturbations_hmcode,
    dndz=my_dndz_pos_norm,
    z=myz,
    galaxy_bias_model='per_bin',
    nuisance_params=nuisance_params
)

tracer_she_hmcode = ShearTracer(
    perturbations=perturbations_hmcode,
    dndz=my_dndz_she_norm,
    z=myz,
    ia_model='NLA',
    nuisance_params=nuisance_params
)


# 🎯 Compute all the 2-point angular power spectra in one go!
cls_sheshe_bacco = AngularTwoPoint(tracer_she_bacco, tracer_she_bacco).get_Cl(ell_theory, 0, perturbations_bacco.k)
cls_posshe_bacco = AngularTwoPoint(tracer_pos_bacco, tracer_she_bacco).get_Cl(ell_theory, 0, perturbations_bacco.k)
cls_pospos_bacco = AngularTwoPoint(tracer_pos_bacco, tracer_pos_bacco).get_Cl(ell_theory, 0, perturbations_bacco.k)

cls_sheshe_hmcode = AngularTwoPoint(tracer_she_hmcode, tracer_she_hmcode).get_Cl(ell_theory, 0, perturbations_hmcode.k)
cls_posshe_hmcode = AngularTwoPoint(tracer_pos_hmcode, tracer_she_hmcode).get_Cl(ell_theory, 0, perturbations_hmcode.k)
cls_pospos_hmcode = AngularTwoPoint(tracer_pos_hmcode, tracer_pos_hmcode).get_Cl(ell_theory, 0, perturbations_hmcode.k)


# 🚀 Combine all spectra into a single dictionary for easy access!
uncoupled_cls_bacco = {**cls_posshe_bacco, **cls_sheshe_bacco, **cls_pospos_bacco}
uncoupled_cls_hmcode = {**cls_posshe_hmcode, **cls_sheshe_hmcode, **cls_pospos_hmcode}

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
    scales_file = 'scalecuts/scale_cuts_gcggl_linear_shear_chi2tot1p5_cpl_hmcodeonbacco.yaml'  
    #scales_file = 'scalecuts/scale_cuts_gcggl_linear_shear_chi2tot1p5_binnedw.yaml'  
    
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

data_3x2pt_bacco  = build_data(uncoupled_cls_bacco, ('SHE', 'SHE', 1, 1), 
                             full_cov, 
                             myz, [my_dndz_pos_norm, my_dndz_she_norm],
                             include_pos=True, include_she=True)
data_3x2pt_hmcode  = build_data(uncoupled_cls_hmcode, ('SHE', 'SHE', 1, 1), 
                             full_cov, 
                             myz, [my_dndz_pos_norm, my_dndz_she_norm],
                             include_pos=True, include_she=True)
settings_3x2pt  = build_settings()
#print("settings_3x2pt: ", settings_3x2pt)

like_instance_contaminated = EuclidLikelihood_3x2pt(
        data=data_3x2pt_bacco,
        settings=settings_3x2pt,
        Background=CAMBBackground,
        LinPerturbations=HMemuLinearPerturbations,
        NonLinPerturbations=HMemuNonLinearPerturbations,
        mode="uncoupled"
    )

like_instance_baseline = EuclidLikelihood_3x2pt(
        data=data_3x2pt_hmcode,
        settings=settings_3x2pt,
        Background=CAMBBackground,
        LinPerturbations=HMemuLinearPerturbations,
        NonLinPerturbations=HMemuNonLinearPerturbations,
        mode="uncoupled"
    )

loglike = like_instance_contaminated.loglike(fiducial_cosmology | fiducial_nuisance)
print("✨ Log-likelihood at fiducial (3x2pt) contaminated: ", loglike)
print("Fiducial sigma8_0 = ", like_instance_contaminated.derived['sigma8_0'])

loglike = like_instance_baseline.loglike(fiducial_cosmology | fiducial_nuisance)
print("✨ Log-likelihood at fiducial (3x2pt) baseline: ", loglike)
print("Fiducial sigma8_0 = ", like_instance_baseline.derived['sigma8_0'])

def theta_to_H0_camb(param_dict):
    w0 = param_dict['w0']
    wa = param_dict['wa']
    try:
        camb.set_feedback_level(0)
        p = camb.CAMBparams()
        p.set_dark_energy(w=w0, wa=wa, dark_energy_model='ppf')
        p.set_cosmology(ombh2 = param_dict['Ombh2'],
                        omch2 = param_dict['Omch2'],
                        omk = fiducial_cosmology['Omega_k0'],
                        mnu = fiducial_cosmology['mnu'],
                        num_massive_neutrinos=fiducial_cosmology['N_mnu'],
                        nnu=3.044,
                        cosmomc_theta=param_dict['cosmomc_theta']/100.)
        H0 = p.h * 100.
    except:
        H0 = np.nan
    return H0

def H0_to_theta_camb(param_dict):
    w0 = param_dict['w0']
    wa = param_dict['wa']
    try:
        camb.set_feedback_level(0)
        p = camb.CAMBparams()
        p.set_dark_energy(w=w0, wa=wa, dark_energy_model='ppf')
        p.set_cosmology(ombh2 = param_dict['Ombh2'],
                        omch2 = param_dict['Omch2'],
                        omk = fiducial_cosmology['Omega_k0'],
                        mnu = fiducial_cosmology['mnu'],
                        num_massive_neutrinos=fiducial_cosmology['N_mnu'],
                        nnu=3.044,
                        H0=param_dict['H0'])
        r = camb.get_background(p)
        theta = r.cosmomc_theta()
    except:
        theta = np.nan
    return theta

h_fid = fiducial_cosmology['H0']/100.
param_dict_fid = {
    'Omch2': fiducial_cosmology['Omega_cdm0']*h_fid*h_fid,
    'Ombh2': fiducial_cosmology['Omega_b0']*h_fid*h_fid,
    'w0': fiducial_cosmology['w0'],
    'wa': fiducial_cosmology['wa'],
    'H0': fiducial_cosmology['H0']
}
cosmomc_theta_fid = H0_to_theta_camb(param_dict_fid)*100.
print(cosmomc_theta_fid)

param_dict_fid['cosmomc_theta'] = cosmomc_theta_fid
print(theta_to_H0_camb(param_dict_fid))

# Set priors
prior = Prior()
prior.add_parameter('w0', dist=(-3.0, -0.3))
prior.add_parameter('wa', dist=(-3.0, 3.0))
# prior.add_parameter('Omega_cdm0', dist=(0.1, 0.7))
# prior.add_parameter('Omega_b0', dist=(0.03, 0.07))
# prior.add_parameter('H0', dist=(58., 80.))
prior.add_parameter('Omch2', norm(loc=fiducial_cosmology['Omega_cdm0']*h_fid*h_fid , scale=0.0014))
prior.add_parameter('Ombh2', norm(loc=fiducial_cosmology['Omega_b0']*h_fid*h_fid , scale=0.00015))
prior.add_parameter('cosmomc_theta', norm(loc=cosmomc_theta_fid, scale=0.00025731303892340937))
prior.add_parameter('logAs', dist=(np.log(0.5e-9*1e10), np.log(5e-9*1e10)))
prior.add_parameter('ns', dist=(0.93, 1.))
#prior.add_parameter('log10TAGN', dist=(7.6, 8.3))
prior.add_parameter('AIA', dist=(-1, 3))
prior.add_parameter('EtaIA', dist=(-5, 5))
prior.add_parameter('b1_photo_bin0', dist=(0.4, 4.0))
prior.add_parameter('b1_photo_bin1', dist=(0.4, 4.0))
prior.add_parameter('b1_photo_bin2', dist=(0.4, 4.0))
prior.add_parameter('b1_photo_bin3', dist=(0.4, 4.0))
prior.add_parameter('b1_photo_bin4', dist=(0.4, 4.0))
prior.add_parameter('b1_photo_bin5', dist=(0.4, 4.0))
prior.add_parameter('multiplicative_bias_1', norm(loc=0.0, scale=0.01))
prior.add_parameter('multiplicative_bias_2', norm(loc=0.0, scale=0.01))
prior.add_parameter('multiplicative_bias_3', norm(loc=0.0, scale=0.01))
prior.add_parameter('multiplicative_bias_4', norm(loc=0.0, scale=0.01))
prior.add_parameter('multiplicative_bias_5', norm(loc=0.0, scale=0.01))
prior.add_parameter('multiplicative_bias_6', norm(loc=0.0, scale=0.01)) 
prior.add_parameter('magnification_bias_1', dist=(-1.0, 4.0))
prior.add_parameter('magnification_bias_2', dist=(-1.0, 4.0))
prior.add_parameter('magnification_bias_3', dist=(-1.0, 4.0))
prior.add_parameter('magnification_bias_4', dist=(-1.0, 4.0))
prior.add_parameter('magnification_bias_5', dist=(-1.0, 4.0))
prior.add_parameter('magnification_bias_6', dist=(-1.0, 4.0))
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

default_pars = fiducial_cosmology | fiducial_nuisance
if setup=='contaminated':
    like_instance = like_instance_contaminated
elif setup=='baseline':
    like_instance = like_instance_baseline
else: 
    print('Setup is not specified!')



def like_Naut_test(param_dict):
    # Enforce physical prior on w0 + wa
    if param_dict['w0'] + param_dict['wa'] >= 0:
        return (-np.inf, 0, 0)

    pars_in = default_pars.copy()
    pars_in.update(param_dict)

    pars_in['As'] = np.exp(param_dict['logAs']) * 1e-10
    H0 = theta_to_H0_camb(param_dict)
    if H0 != np.nan:
        h = H0 / 100.0
        pars_in['H0'] = H0
        pars_in['Omega_cdm0'] = param_dict['Omch2'] / h**2
        pars_in['Omega_b0'] = param_dict['Ombh2'] / h**2
        if  (pars_in['Omega_cdm0']>0.1 and pars_in['Omega_cdm0']<0.7
        and pars_in['Omega_b0']>0.03 and pars_in['Omega_b0']<0.07
        and h>0.58 and h<0.8):
            try:
                like = like_instance.loglike(pars_in)
                sigma8 = like_instance.derived['sigma8_0'] 
            #except ValueError:
            except Exception:
                like = -np.inf
                sigma8 = 0
        else:
            like = -np.inf
            sigma8 = 0
    else:
        like = -np.inf 
        sigma8 = 0
        pars_in['H0'] = 0       
    return (like, sigma8, pars_in['H0'])


#blob_vec     = [('sigma8_0', float)]
blob_vec = [('sigma8_0', float), ('H0', float)]

parallelisation_option = "MPI"


if __name__ == '__main__':
    # Initialize Nautilus sampler 
    sampler = Sampler(
        prior, 
        like_Naut_test, 
        n_live=5000,
        filepath='chains/hdf5/'+hdf5_name+'.hdf5', 
        resume=False, 
        pool=MPIPoolExecutor()  # MPI-based parallelization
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

