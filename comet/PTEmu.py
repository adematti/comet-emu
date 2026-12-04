"""Main PTEmu module."""

import numpy as np
import os, pickle
from copy import deepcopy
from scipy.interpolate import UnivariateSpline, make_interp_spline
from scipy.integrate import quad_vec, quad, dblquad
from scipy.special import eval_legendre
from astropy.io import fits
from functools import reduce
from comet.cosmology import Cosmology, JAXCosmology
from comet.data import MeasuredData
from comet.tables import Tables
from comet.splines import Splines, ppoly_table_jax
from comet.grid import Grid
from comet.bispectrum import Bispectrum, BispectrumNum, _PdwEvaluator


base_dir = os.path.dirname(__file__)
data_dir = os.environ.get('COMET_DATA_DIR') or os.path.join(base_dir, 'data_dir')

# Module-level caches keyed by file path so that multiple PTEmu instances for the
# same model share the immutable training data (Tables + GP objects) without re-reading
# disk.  Mutable per-instance state (params, Pk_lin, Pk_ratios, Bisp, BispNum, …) is
# always created fresh for each PTEmu instance.
_EMULATOR_DATA_CACHE = {}   # fname  (FITS path) → snapshot dict of read-only attrs
_EMULATOR_PICKLE_CACHE = {} # fname_base (pickle stem) → emu dict of sklearn GP objects


def _is_jax(x):
    """True if x is a JAX array or tracer (not a plain numpy array)."""
    return not isinstance(x, (np.ndarray, float, int, np.floating, np.integer))


def _xp_zeros_like(x):
    if isinstance(x, np.ndarray):
        return np.zeros_like(x)
    import jax.numpy as jnp
    return jnp.zeros_like(x)


def _xp_clip(x, lo, hi):
    """Clip x to [lo, hi]; works for both numpy arrays and JAX tracers."""
    if isinstance(x, (np.ndarray, float, int, np.floating, np.integer)):
        return np.clip(x, lo, hi)
    import jax.numpy as jnp
    return jnp.clip(x, lo, hi)


def _xp_ones_like(x):
    if isinstance(x, np.ndarray):
        return np.ones_like(x)
    import jax.numpy as jnp
    return jnp.ones_like(x)


def _xp_stack(arrays):
    """Stack 1-D arrays into a 2-D matrix.  Works for numpy and JAX."""
    if isinstance(arrays[0], np.ndarray):
        return np.array(arrays)
    import jax.numpy as jnp
    return jnp.stack([jnp.atleast_1d(jnp.asarray(a)) for a in arrays])


def _xp_safe_param(x, ref):
    """Return x as a 1-D array; ref is used to select the array module."""
    if isinstance(x, (np.ndarray, float, int, np.floating, np.integer)):
        return np.atleast_1d(np.asarray(x))
    import jax.numpy as jnp
    return jnp.atleast_1d(x)


# --------------------------------------------------------------------------- #
#  JAX-native GP helpers                                                      #
# --------------------------------------------------------------------------- #

def _gp_stable_arrays(gp):
    """Cholesky factor and whitened targets of a fitted sklearn GP, for :func:`_gp_predict_stable`.

    The emulators interpolate their training sets (white noise ~0), so the kernel matrix is ill-conditioned
    and ``alpha = K^-1 y`` is large with alternating signs: ``K_star @ alpha`` then cancels, amplifying float64
    rounding by 1e9 - 1e11 (measured), a 1e-7 - 1e-5 relative jitter of the prediction that does not shrink
    with the input step. ``(L^-1 K_star^T)^T (L^-1 y)``, with ``K = L L^T``, is the same prediction with the
    amplification reduced to ~sqrt(cond K).
    """
    from scipy.linalg import solve_triangular
    L = np.asarray(gp.L_, dtype=np.float64)
    beta = solve_triangular(L, np.asarray(gp.y_train_, dtype=np.float64), lower=True)  # L^-1 y
    return L, beta


def _gp_kernel_star(X_test, gp_dict, xp=np):
    """Cross-covariance K(X_test, X_train) of the (C1^2 RBF + C2^2 Matern(1.5)) kernel."""
    diff = X_test[:, None, :] - gp_dict['X_train'][None, :, :]        # (N, n_train, d)
    d_rbf = diff / gp_dict['rbf_ls']
    K_rbf = gp_dict['rbf_amp2'] * xp.exp(-0.5 * xp.sum(d_rbf**2, axis=-1))
    d_mat = diff / gp_dict['mat_ls']
    dist_sq3 = 3.0 * xp.sum(d_mat**2, axis=-1)
    # Safe sqrt: avoid NaN gradient at dist_sq3=0 (e.g. when X_test == X_train)
    safe_dist = xp.where(dist_sq3 > 0, dist_sq3, xp.ones_like(dist_sq3))
    r_sq3 = xp.where(dist_sq3 > 0, xp.sqrt(safe_dist), 0.0)
    K_mat = gp_dict['mat_amp2'] * (1.0 + r_sq3) * xp.exp(-r_sq3)
    return K_rbf + K_mat                                              # (N, n_train)


def _gp_predict_stable(X_test, gp_dict, xp=np):
    """GP mean K_star K^-1 y + y_mean, evaluated as (L^-1 K_star^T)^T (L^-1 y) + y_mean (see :func:`_gp_stable_arrays`)."""
    if xp is np:
        from scipy.linalg import solve_triangular
    else:
        from jax.scipy.linalg import solve_triangular
    K_star = _gp_kernel_star(X_test, gp_dict, xp=xp)
    v = solve_triangular(gp_dict['L'], K_star.T, lower=True)         # (n_train, N)
    return v.T @ gp_dict['beta'] + gp_dict['y_mean']                  # (N, n_out)


def _jax_gp_predict(X_test, gp_dict):
    """JAX GP prediction: K_star K^-1 y + y_mean, in the numerically stable form of :func:`_gp_predict_stable`."""
    import jax.numpy as jnp
    return _gp_predict_stable(X_test, gp_dict, xp=jnp)




def _jax_legendre_outer(ells, x):
    """Return stacked Legendre polynomials P_ell(x) for ells in [0,2,4,6]."""
    import jax.numpy as jnp
    x2 = x**2
    out = []
    for ell in ells:
        if ell == 0:
            out.append(jnp.ones_like(x))
        elif ell == 2:
            out.append((3.0*x2 - 1.0) / 2.0)
        elif ell == 4:
            out.append((35.0*x2**2 - 30.0*x2 + 3.0) / 8.0)
        elif ell == 6:
            out.append((231.0*x2**3 - 315.0*x2**2 + 105.0*x2 - 5.0) / 16.0)
    return jnp.stack(out, axis=0)   # (n_ell, *x.shape)


class PTEmu:
    r"""Main class for the emulator of the power spectrum Legendre multipoles.

    The emulator makes use of evolution mapping (first introduced in `Sanchez
    2020 <https://journals.aps.org/prd/abstract/10.1103/PhysRevD.102.123511>`_
    and later extended in `Sanchez et al 2021
    <https://arxiv.org/abs/2108.12710>`_) to compress
    the information of evolution parameters :math:`\mathbf{\Theta_{e}}`
    (e.g. :math:`h,\,\Omega_\mathrm{K},\,w_0,\,w_\mathrm{a},\,A_\mathrm{s},\,
    \ldots`) into the single quantity :math:`\sigma_{12}`, defined as the rms
    fluctuation of the linear density contrast :math:`\delta` within spheres
    of radius :math:`R=12\,\mathrm{Mpc}`.

    This parameter, together with the parameters affecting the shape of the
    power spectrum :math:`\mathbf{\Theta_{s}}` (e.g.
    :math:`\omega_\mathrm{b},\,\omega_\mathrm{c},\,n_\mathrm{s}`), and
    the linear growth rate :math:`f`, are used as base of the emulator.

    The redshift-dependency of the multipoles can also be treated similarly to
    the impact that different evolution parameters have on the power spectrum,
    that is, by a simple rescaling of the amplitude of the power spectrum in
    order to match the desired value of :math:`\sigma_{12}`.

    Internally to the emulator, the pair :math:`\left[k,P(k)\right]` is
    expressed in :math:`\left[\mathrm{Mpc}^{-1},\mathrm{Mpc}^3\right]` units,
    since this is the only set of units for which the evolution parameter
    degeneracy is present. If the user wishes to use the more conventional
    unit set :math:`\left[h\,\mathrm{Mpc}^{-1},h^{-3}\,\mathrm{Mpc}^3\right]`,
    they can do so by specifying it in the proper class attribute flag. In this
    case, the input/output are converted into :math:`\mathrm{Mpc}` units
    before being used/returned.

    Geometrical distortions (AP corrections) are included a posteriori without
    the need of including them in the emulation. This process is carried out
    by first reconstructing the full anisotropic 2d galaxy power spectrum
    :math:`P_\mathrm{gg}(k,\mu)`, summing up all the even multipoles up to
    :math:`\ell=6`, applying distortions to :math:`k` and :math:`\mu`, and then
    projecting again over the Legendre polynomials.

    Parameters
    ----------
    model: str
        Identifier of the selected model. Must be specified from the following
        list: ['EFT', 'VDG_infty'].
    use_Mpc: bool, optional
        Flag that determines if the input and output quantities are
        specified in :math:`\mathrm{Mpc}` (**True**) or
        :math:`h^{-1}\mathrm{Mpc}` (**False**) units. Defaults to **True**.
    bias_basis: str, optional
        Type of parametrisation for the galaxy bias expansion. Must be
        specified from the following list:
        ['EggScoSmi', 'AssBauGre', AmiGleKok]. Defaults to 'EggScoSmi'.
    counterterm_basis: str, optional
        Identifier for the counterterm basis convention, possible choices
        are "Comet" (default), "ClassPT", and "PBJ". Defaults to "Comet"
    reparametrisation: str, optional
        Scheme for the reparametrisation of nuisance parameters, possible
        choices are None and "TCM". Defaults to None.
    clip: bool, optional
        If **True** (default), the emulator inputs (the shape parameters and
        the derived :math:`\sigma_{12}` and :math:`f`) are clipped to their
        training ranges, so that outside them the prediction is the one at
        the nearest edge. If **False**, the emulators are evaluated at the
        requested point, extrapolated beyond the training ranges. Either
        way, out-of-range derived :math:`\sigma_{12}` / :math:`f` are flagged
        in **_range_nan_factor** on the JAX path.
    """

    def __init__(self, model, use_Mpc=True, bias_basis='EggScoSmi',
                 counterterm_basis='Comet', reparametrisation=None, clip=True):

        self.model = model
        self.clip = bool(clip)
        self.bias_basis = bias_basis
        self.counterterm_basis = counterterm_basis
        self.reparametrisation = reparametrisation

        self.bias_params_list = []

        if self.bias_basis == 'EggScoSmi':
            self.bias_params_list += ['b1', 'b2', 'g2', 'g21']
        elif self.bias_basis == 'AssBauGre':
            self.bias_params_list += ['b1', 'b2', 'bG2', 'bGam3']
        elif self.bias_basis == 'DESI':
            self.bias_params_list += ['b1', 'b2d', 'bk2', 'btd']
        elif self.bias_basis == 'AmiGleKok':
            self.bias_params_list += ['b1t', 'b2t', 'b3t', 'b4t']
        else:
            print('Warning. Bias basis not recognised, defaulting to '
                  '"EggScoSmi".')
            self.bias_basis = 'EggScoSmi'
            self.bias_params_list += ['b1', 'b2', 'g2', 'g21']

        if self.counterterm_basis == 'Comet':
            self.bias_params_list += ['c0', 'c2', 'c4', 'cnlo', 'NP0', 'NP20', 'NP22']
        elif self.counterterm_basis == 'ClassPT':
            self.bias_params_list += ['c0*', 'c2*', 'c4*', 'cnlo*', 'NP0', 'NP20*', 'NP22*']
        elif self.counterterm_basis == 'PBJ':
            self.bias_params_list += ['c0t', 'c2t', 'c4t', 'cnlo', 'NP0', 'eps0', 'eps2']
        elif self.counterterm_basis == 'DESIct':
            self.bias_params_list += ['a0', 'a2', 'a4', 'cnlo',
                                      'SN0', 'SN20', 'SN22', 'SN4']
        else:
            print('Warning. Counterterms and noise basis not recognised, defaulting to '
                  '"Comet".')
            self.counterterm_basis = 'Comet'
            self.bias_params_list += ['c0', 'c2', 'c4', 'cnlo', 'NP0', 'NP20', 'NP22']

        self.bias_params_list += ['cnloB', 'NB0', 'MB0', 'cB1', 'cB2']

        # If model with massive neutrinos is loaded, then As is no longer
        # an evolution parameter, and must be treated as a shape parameter
        self.de_model_params_list = {
            'lambda': ['h', 'Ok', 'z'],
            'w0': ['h', 'Ok', 'w0', 'z'],
            'w0wa': ['h', 'Ok', 'w0', 'wa', 'z']}
        if 'nonu' in self.model:
            for key in self.de_model_params_list.keys():
                self.de_model_params_list[key].append('As')

        if 'VDG_infty' in self.model:
            self.RSD_params_list = ['avir', 'avirB']
        else:
            self.RSD_params_list = []

        self.z_error_types = ['Gaussian','Voigt']
        self.obs_syst_params_list = ['sigma_z', 'gamma_z', 'f_out']

        self.cnloB_type = 'EggLeeSco'

        self.n_diagrams = 19
        self.diagrams_emulated = ['P0L_b1b1', 'PNL_b1', 'PNL_id',
                                  'Pctr_c0', 'Pctr_c2', 'Pctr_c4',
                                  'Pctr_b1b1cnlo', 'Pctr_b1cnlo', 'Pctr_cnlo',
                                  'P1L_b1b1', 'P1L_b1b2', 'P1L_b1g2',
                                  'P1L_b1g21', 'P1L_b2b2', 'P1L_b2g2',
                                  'P1L_g2g2', 'P1L_b2', 'P1L_g2', 'P1L_g21']
        self.diagrams_all = ['P0L_b1b1', 'PNL_b1', 'PNL_id',
                             'Pctr_c0', 'Pctr_c2', 'Pctr_c4',
                             'Pctr_b1b1cnlo', 'Pctr_b1cnlo', 'Pctr_cnlo',
                             'P1L_b1b1', 'P1L_b1b2', 'P1L_b1g2',
                             'P1L_b1g21', 'P1L_b2b2', 'P1L_b2g2',
                             'P1L_g2g2', 'P1L_b2', 'P1L_g2', 'P1L_g21',
                             'Pnoise_NP0', 'Pnoise_NP20', 'Pnoise_NP22',
                             'Pctr_c6']

        self.diagrams_to_marg = {'g21': ['P1L_b1g21', 'P1L_g21'],
                                 'bGam3': ['P1L_b1g21', 'P1L_g21'],
                                 'btd': ['P1L_b1g21', 'P1L_g21'], # needed?
                                 'c0': ['Pctr_c0'],
                                 'c2': ['Pctr_c2'],
                                 'c4': ['Pctr_c4'],
                                 'c0*': ['Pctr_c0'],
                                 'c2*': ['Pctr_c2'],
                                 'c4*': ['Pctr_c4'],
                                 'a0': ['Pctr_c0'],
                                 'a2': ['Pctr_c2'],
                                 'a4': ['Pctr_c4'],
                                 'c0t': ['Pctr_c0'],
                                 'c2t': ['Pctr_c2'],
                                 'c4t': ['Pctr_c4'],
                                 'cnlo': ['Pctr_b1b1cnlo', 'Pctr_b1cnlo',
                                          'Pctr_cnlo'],
                                 'cnlo*': ['Pctr_b1b1cnlo', 'Pctr_b1cnlo',
                                           'Pctr_cnlo'],
                                 'NP0': ['Pnoise_NP0'],
                                 'NP20': ['Pnoise_NP20'],
                                 'NP22': ['Pnoise_NP22'],
                                 'NP20*': ['Pnoise_NP20'],
                                 'NP22*': ['Pnoise_NP22'],
                                 'eps0': ['Pnoise_NP20'],
                                 'eps2': ['Pnoise_NP22'],
                                 'SN0': ['Pnoise_NP0'],
                                 'SN20': ['Pnoise_NP20'],
                                 'SN22': ['Pnoise_NP22'],
                                 'SN4': ['Pnoise_NP4'],
                                 }

        if 'EFT' in self.model:
            self.Bisp_diagrams_all = ['B0L_b1b1b1', 'B0L_b1b1', 'B0L_b1',
                                      'B0L_b1b1b1cnloB', 'B0L_b1b1cnloB',
                                      'B0L_b1cnloB', 'B0L_b1b1b2', 'B0L_b1b2',
                                      'B0L_b2', 'B0L_b1b1b2cnloB',
                                      'B0L_b1b2cnloB', 'B0L_b2cnloB',
                                      'B0L_b1b1g2', 'B0L_b1g2', 'B0L_g2',
                                      'B0L_b1b1g2cnloB', 'B0L_b1g2cnloB',
                                      'B0L_g2cnloB', 'B0L_id', 'B0L_cnloB',
                                      'Bnoise_MB0b1b1', 'Bnoise_MB0b1',
                                      'Bnoise_NP0','Bnoise_NB0']
        else:
            self.Bisp_diagrams_all = ['B0L_b1b1b1', 'B0L_b1b1', 'B0L_b1',
                                      'B0L_b1b1b2', 'B0L_b1b2', 'B0L_b2',
                                      'B0L_b1b1g2', 'B0L_b1g2', 'B0L_g2',
                                      'B0L_id', 'Bnoise_MB0b1b1',
                                      'Bnoise_MB0b1', 'Bnoise_NP0',
                                      'Bnoise_NB0']

        self.use_Mpc = use_Mpc
        self.nbar = 1.0  # in units of Mpc^3 or (Mpc/h)^3 depending on use_Mpc
        self.sigma12_ref = 1.0
        self.Neff = 3.044
        # Neutrino mass fraction of CAMB (for num_massive = 1)
        self.neutrino_mass_fac = 94.06410581217612 / (3.044/3.0)**0.75

        self.training = {}

        self.emu = {}
        self.cosmo = Cosmology(0.3, 67.0)  # Initialise with arbitrary values

        self.Pk_lin = None
        self.Pk_nw = None
        self.Pk_ratios = {0: None, 2: None, 4: None}
        # Whether c6 / NP4 may be non-zero (see _update_bias_params)
        self._c6_active = self.counterterm_basis == 'DESIct'
        self._NP4_active = self.counterterm_basis == 'DESIct'

        self.gl_x, self.gl_weights = np.polynomial.legendre.leggauss(10)
        self.gl_x = 0.5 * self.gl_x + 0.5
        self.gl_x2 = self.gl_x**2

        self.data = {}
        self.data_tri_id_ell = None
        self.grid = None

        self.splines_up_to_date = False
        self.lin_spline_up_to_date = False
        self.nw_spline_up_to_date = False
        self.dw_spline_up_to_date = False
        self.dwmu_spline_up_to_date = False
        self._dw_spline_key = None
        self._dwmu_spline_key = None
        self.Pdw_mu = 'leg'
        self.X_splines_up_to_date = {X: False for X in self.diagrams_all}
        self.X_obs_id = None
        self.X_binning = None
        self.Bisp_binning = None
        self._Bisp_binning_last = {}
        self._Bisp_tri_has_changed = False
        self.emu_params_updated = False

        self.chi2_decomposition = None
        self.chi2_decomposition_convolve_window = False
        self.Bisp_chi2_decomposition = None

        self._load_emulator_data(
            fname=os.path.join(data_dir, 'tables/{}.fits'.format(model)))
        self._load_emulator(
            fname_base=os.path.join(data_dir, 'models/{}'.format(model)))

        self.ncol = 1 if self.real_space else 4
        self.Pell_spline = Splines(use_Mpc=self.use_Mpc, ncol=self.ncol,
                                   crossover_check=True)
        self.PL_spline = Splines(use_Mpc=self.use_Mpc, ncol=0)
        self.Pnw_spline = Splines(use_Mpc=self.use_Mpc, ncol=0)
        self.Pdw_spline = Splines(use_Mpc=self.use_Mpc, ncol=0)
        self.Pdw_mu_spline = Splines(use_Mpc=self.use_Mpc, ncol=0)
        self.PX_ell_spline = {}
        for X in self.diagrams_all:
            id_min = self.nk - self.nkloop if 'P1L' in X else 0
            self.PX_ell_spline[X] = Splines(use_Mpc=self.use_Mpc,
                                            ncol=(1,self.ncol),
                                            id_min=id_min,
                                            crossover_check=True)

    def _init_params_dict(self):
        r"""Initialize params dictionary.

        Sets up the internal class attribute which stores the complete list
        of model parameters. This includes cosmological parameters as well as
        biases, noises, counterterms, and other nuisance parameters.
        """
        self.params = {p: np.array([0.0]) for p in self.params_list +
                       self.bias_params_list + self.RSD_params_list +
                       self.de_model_params_list['w0wa'] +
                       self.obs_syst_params_list}
        self.params['w0'] = np.array([-1.0])
        self.params['q_tr'] = np.array([1.0])
        # NaN taint factor for out-of-training-range derived GP coordinates (s12, f),
        # set in _eval_emulator on the JAX path only (1.0 in range, NaN outside, None when
        # unset / numpy path).  Consumers (e.g. desilike) read it after a prediction call
        # and fold it into their own output masking.
        self._range_nan_factor = None
        self.params['q_lo'] = np.array([1.0])
        self.params['alpha_tr'] = np.array([1.0])
        self.params['alpha_lo'] = np.array([1.0])
        self.params['alpha_iso'] = np.array([1.0])
        self.params['alpha_AP'] = np.array([1.0])
        self.nparams = 1
        self.params_check = deepcopy(self.params)

    def _load_emulator_data(self, fname):
        r"""Load tables of the emulator.

        Loads a fits file, reads the tables and stores them as class
        attributes, as instances of the **Tables** class. Additionally sets up
        the internal dictionary that stores the full list of model parameters,
        by calling **_init_params_dict**. Determine if the emulator is for real-
        or redshift-space, checking if the growth rate :math:`f` is part of the
        parameter sample or not.

        The read-only attributes derived from *fname* (training Tables, k_table,
        parameter lists/ranges, …) are cached in ``_EMULATOR_DATA_CACHE`` so that
        subsequent PTEmu instances for the same model avoid redundant FITS I/O.
        Mutable per-instance attributes (``params``, ``Bisp``, ``BispNum``) are
        always created fresh.

        Parameters
        ----------
        fname: str
            Name of the output fits file to read from.
        """
        if fname in _EMULATOR_DATA_CACHE:
            for attr, val in _EMULATOR_DATA_CACHE[fname].items():
                setattr(self, attr, val)
            self._init_params_dict()
            self.Bisp = Bispectrum(self.real_space, self.model, self.use_Mpc)
            self.BispNum = BispectrumNum(
                self.real_space, self.model, self.use_Mpc,
                reparametrisation=self.reparametrisation)
            return

        hdul = fits.open(fname)

        # Fiducial parameters used to build training set of shape parameters
        self.emu_LCDM_params = ({
            p: hdul['PRIMARY'].header['TRAINING:{}'.format(p)]
            for p in ['h', 'As', 'z']})

        # Define shape parameters and read prior range
        self.params_shape_list = ([
            hdul['PARAMS_SHAPE'].header['TTYPE{}'.format(n+1)]
            for n in range(hdul['PARAMS_SHAPE'].header['TFIELDS'])])
        self.params_shape_ranges = {}
        for p in self.params_shape_list:
            pmin = hdul['PARAMS_SHAPE'].header['MIN:{}'.format(p)]
            pmax = hdul['PARAMS_SHAPE'].header['MAX:{}'.format(p)]
            self.params_shape_ranges[p] = [pmin, pmax]

        # Define linear parameters and read prior range
        if 'nonu' not in self.model:
            self.params_linear_list = ([
                hdul['PARAMS_LINEAR'].header['TTYPE{}'.format(n+1)]
                for n in range(hdul['PARAMS_LINEAR'].header['TFIELDS'])])
            self.params_linear_ranges = {}
            for p in self.params_shape_list:
                pmin = hdul['PARAMS_LINEAR'].header['MIN:{}'.format(p)]
                pmax = hdul['PARAMS_LINEAR'].header['MAX:{}'.format(p)]
                self.params_linear_ranges[p] = [pmin, pmax]
        else:
            self.params_linear_list = self.params_shape_list
            self.params_linear_ranges = self.params_shape_ranges

        # Define full parameters and read prior range
        self.params_list = ([
            hdul['PARAMS_FULL'].header['TTYPE{}'.format(n+1)]
            for n in range(hdul['PARAMS_FULL'].header['TFIELDS'])])
        self.params_ranges = {}
        for p in self.params_list:
            pmin = hdul['PARAMS_FULL'].header['MIN:{}'.format(p)]
            pmax = hdul['PARAMS_FULL'].header['MAX:{}'.format(p)]
            self.params_ranges[p] = [pmin, pmax]

        # Check if the model is in real or redshift space
        self.real_space = False if 'f' in self.params_list else True

        # Read k table, total number of bins, and number of bins that include
        # loop corrections.  Convert to native float64 (FITS columns may be big-endian
        # or float32, which JAX cannot handle directly as a jnp.asarray input).
        self.k_table = np.asarray(hdul['K_TABLE'].data['bins'], dtype=np.float64)
        self.nk = self.k_table.shape[0]
        self.nkloop = sum(self.k_table > hdul['K_TABLE'].header['k1loop'])

        # Length of stacked terms for a single multipole
        self.emu_output_length = 9*self.nk + 10*self.nkloop

        # Initialise list of parameters (including params_list read in the
        # previous step, bias_params_list, and de_model_params_list)
        self._init_params_dict()

        # Create instances of Tables class for shape, linear, and full,
        # and assign tables read from fits file
        self.training['SHAPE'] = Tables(self.params_shape_list)
        self.training['SHAPE'].assign_samples(hdul['PARAMS_SHAPE'])
        self.training['SHAPE'].assign_table(hdul['MODEL_SHAPE'],
                                            self.nk, self.nkloop)

        if 'nonu' not in self.model:
            self.training['LINEAR'] = Tables(self.params_linear_list)
            self.training['LINEAR'].assign_samples(hdul['PARAMS_LINEAR'])
            self.training['LINEAR'].assign_table(hdul['MODEL_LINEAR'],
                                                 self.nk, self.nkloop)
        else:
            self.training['LINEAR'] = self.training['SHAPE']

        self.training['FULL'] = Tables(self.params_list, self.real_space)
        self.training['FULL'].assign_samples(hdul['PARAMS_FULL'])
        self.training['FULL'].assign_table(hdul['MODEL_FULL'],
                                           self.nk, self.nkloop)

        # If redshift-space model is selected, then also load P6 table
        if not self.real_space:
            self.s12_for_P6 = hdul['MODEL_Pell6'].header['SIG12']
            self.P6 = np.asarray(hdul['MODEL_Pell6'].data['P_all'], dtype=np.float64)
            # better compute P6 table for full k-range...
            # the shift by 12 is because the P6 models become noisy at low k,
            # making the extrapolation unreliable otherwise
            nkdiff = self.nk-self.nkloop + 12
            for i in range(3,25):
                dly = np.log10(
                    np.abs(self.P6[nkdiff+2,i]/self.P6[nkdiff,i]))
                dlx = np.log10(
                    np.abs(self.k_table[nkdiff+2]/self.k_table[nkdiff]))
                neff = dly/dlx
                self.P6[:nkdiff,i] = self.P6[nkdiff,i] \
                    * (self.k_table[:nkdiff]/self.k_table[nkdiff])**neff

        # Save read-only attributes to the module-level cache so future instances
        # with the same fname skip FITS I/O entirely.
        _cached_attrs = [
            'emu_LCDM_params', 'params_shape_list', 'params_shape_ranges',
            'params_linear_list', 'params_linear_ranges', 'params_list',
            'params_ranges', 'real_space', 'k_table', 'nk', 'nkloop',
            'emu_output_length', 'training',
        ]
        if not self.real_space:
            _cached_attrs += ['s12_for_P6', 'P6']
        _EMULATOR_DATA_CACHE[fname] = {attr: getattr(self, attr) for attr in _cached_attrs}

        self.Bisp = Bispectrum(self.real_space, self.model, self.use_Mpc)
        self.BispNum = BispectrumNum(
            self.real_space, self.model, self.use_Mpc,
            reparametrisation=self.reparametrisation)

    def _load_emulator(self, fname_base):
        r"""Load the emulator from pickle file.

        Loads an emulator object from a file (pickle format) and adds it to the
        internal dictionary containing the emulators.  The loaded sklearn GP objects
        are cached in ``_EMULATOR_PICKLE_CACHE`` (keyed by *fname_base*) so that
        subsequent PTEmu instances for the same model avoid redundant pickle I/O.
        ``_init_jax_gp_arrays`` is always called per-instance to create fresh
        per-instance JAX arrays derived from those GP objects.

        Parameters
        ----------
        fname_base: str
            Root name of the input pickle file.
        """
        if fname_base in _EMULATOR_PICKLE_CACHE:
            self.emu = _EMULATOR_PICKLE_CACHE[fname_base]
        else:
            self.emu['shape'] = pickle.load(
                open('{}_shape.pickle'.format(fname_base), "rb"))
            if 'nonu' not in self.model:
                self.emu['linear'] = pickle.load(
                    open('{}_linear.pickle'.format(fname_base), "rb"))
            self.emu['ratios'] = pickle.load(
                open('{}_ratios.pickle'.format(fname_base), "rb"))
            _EMULATOR_PICKLE_CACHE[fname_base] = self.emu
        self._init_jax_gp_arrays()

    def _init_jax_gp_arrays(self):
        """Extract the arrays of the stable GP prediction (:func:`_gp_predict_stable`) from the sklearn GP objects
        after loading: numpy ones in ``self._np_gp``, JAX ones in ``self._jax_gp``."""
        self._np_gp = {}
        for name, gp in self.emu.items():
            k = gp.kernel_
            L, beta = _gp_stable_arrays(gp)
            # Kernel structure: (C1^2 * RBF + C2^2 * Matern(1.5)) + WhiteKernel
            self._np_gp[name] = {
                'X_train':  np.asarray(gp.X_train_, dtype=np.float64),
                'L':        L,
                'beta':     beta,
                'y_mean':   np.asarray(gp._y_train_mean, dtype=np.float64),
                'rbf_amp2': np.float64(k.k1.k1.k1.constant_value),
                'rbf_ls':   np.asarray(k.k1.k1.k2.length_scale, dtype=np.float64),
                'mat_amp2': np.float64(k.k1.k2.k1.constant_value),
                'mat_ls':   np.asarray(k.k1.k2.k2.length_scale, dtype=np.float64),
            }
        try:
            import jax.numpy as jnp
        except ImportError:
            return
        self._jax_gp = {name: {key: jnp.asarray(value, dtype=jnp.float64) for key, value in arrays.items()}
                        for name, arrays in self._np_gp.items()}

    def clear_jax_state(self):
        """Reset all quantities that may have been set to JAX arrays during a traced run.

        Replaces every JAX tracer or non-numpy array in ``self.params`` with a numpy
        zero of the same shape, and resets ``Pk_lin``, ``Pk_nw``, and ``Pk_ratios`` to
        ``None`` so that the next call to ``_eval_emulator`` recomputes them from
        scratch.

        Call this at the end of any ``__call__`` that ran under JAX tracing to prevent
        stale ``DynamicJaxprTracer`` objects from escaping into the next trace context.
        The constants that are safe to keep (``_jax_gp``, ``emu``, ``training``,
        ``k_table``, …) are left untouched.
        """
        import jax.core as _jaxcore
        for _p, _v in list(self.params.items()):
            if isinstance(_v, _jaxcore.Tracer) or (_is_jax(_v) and not isinstance(_v, np.ndarray)):
                try:
                    self.params[_p] = np.zeros(_v.shape, dtype=np.float64)
                except Exception:
                    self.params[_p] = np.zeros(1, dtype=np.float64)
        self.Pk_lin = None
        self.Pk_nw = None
        self.Pk_ratios = {key: None for key in self.Pk_ratios}
        self._range_nan_factor = None

    def define_units(self, use_Mpc):
        r"""Define units for the power spectrum and number density.

        Sets the internal class attribute **use_Mpc**, clears all the data
        objects (if defined), and resets the number density to 1 in the units
        corresponding to the input flag. The number density value can be
        subsequently explicitly changed calling **define_nbar**.

        Parameters
        ----------
        use_Mpc: bool
            Flag that determines if the input and output quantities are
            specified in :math:`\mathrm{Mpc}` (**True**) or
            :math:`h^{-1}\,\mathrm{Mpc}` (**False**) units.
        """
        if use_Mpc != self.use_Mpc:
            self.use_Mpc = use_Mpc
            self.nbar = 1.0  # units of Mpc^3 or (Mpc/h)^3 depending on use_Mpc
            for obs_id in self.data.keys():
                self.data[obs_id].clear_data()

            self.Pk_lin = None
            self.Pk_nw = None
            self.Pell_spline = Splines(use_Mpc=self.use_Mpc, ncol=self.ncol,
                                       crossover_check=True)
            self.PL_spline = Splines(use_Mpc=self.use_Mpc, ncol=0)
            self.Pnw_spline = Splines(use_Mpc=self.use_Mpc, ncol=0)
            self.Pdw_spline = Splines(use_Mpc=self.use_Mpc, ncol=0)
            self.Pdw_mu_spline = Splines(use_Mpc=self.use_Mpc, ncol=0)
            self.PX_ell_spline = {}
            for X in self.diagrams_all:
                id_min = self.nk - self.nkloop if 'P1L' in X else 0
                self.PX_ell_spline[X] = Splines(use_Mpc=self.use_Mpc,
                                                ncol=(1,self.ncol),
                                                id_min=id_min,
                                                crossover_check=True)
                self.X_splines_up_to_date[X] = False
            self.splines_up_to_date = False
            self.lin_spline_up_to_date = False
            self.nw_spline_up_to_date = False
            self.dw_spline_up_to_date = False
            self.dwmu_spline_up_to_date = False
            self.Bisp.define_units(self.use_Mpc)
            self.Bisp.define_nbar(self.nbar)
            self.BispNum.define_units(self.use_Mpc)
            self.BispNum.define_nbar(self.nbar)
            nbar_unit = '(1/Mpc)^3' if self.use_Mpc else '(h/Mpc)^3'
            self.H_fid = None
            self.Dm_fid = None
            print("Number density resetted to nbar = 1 {}. Fiducial background "
                  "cosmology and data sets (if defined)"
                  "cleared.".format(nbar_unit))

    def change_basis(self, bias_basis=None, counterterm_basis=None):
        r"""Change basis.

        Changes the parametrisation assumed for the bias, counterterm, and
        shot noise expansion, and additionally resets the input params
        dictionary by calling **_init_params_dict**.

        Parameters
        ----------
        bias_basis: str
            Type of parametrisation for the galaxy bias expansion. Must be
            specified from the following list:
            ['EggScoSmi', 'AssBauGre', 'AmiGleKok']. Defaults to 'EggScoSmi'.
        counterterm_basis: str
            Type of parametrisation for the counterterm and shot-noise
            expansion. Must be specified from the following list:
            ['Comet', 'ClassPT', 'PBJ', 'DESIct']. Defaults to 'ClassPT'.
        """
        bias_params = []
        counterterm_params = []

        for param in self.bias_params_list:
            if param in ['b1', 'b2', 'g2', 'g21',
                         'bG2', 'bGam3',
                         'b1t', 'b2t', 'b3t', 'b4t']:
                bias_params.append(param)
            elif param in ['c0', 'c2', 'c4', 'cnlo', 'NP0', 'NP20', 'NP22',
                           'c0*', 'c2*', 'c4*', 'cnlo*', 'NP20*', 'NP22*',
                           'c0t', 'c2t', 'c4t', 'eps0', 'eps2',
                           'a0', 'a2', 'a4', 'SN0', 'SN20', 'SN22', 'SN4']:
                counterterm_params.append(param)

        if bias_basis is not None and bias_basis != self.bias_basis:
            self.bias_basis = bias_basis
            bias_params.clear()

            if bias_basis == 'EggScoSmi':
                bias_params.extend(['b1', 'b2', 'g2', 'g21'])
            elif bias_basis == 'AssBauGre':
                bias_params.extend(['b1', 'b2', 'bG2', 'bGam3'])
            elif bias_basis == 'AmiGleKok':
                bias_params.extend(['b1t', 'b2t', 'b3t', 'b4t'])
            else:
                print('Warning. Bias basis not recognised, choose between '
                      '"EggScoSmi", "AssBauGre", or "AmiGleKok". Deafulting '
                      'to "EggScoSmi"')
                self.bias_basis = 'EggScoSmi'
                bias_params.extend(['b1', 'b2', 'g2', 'g21'])

        if (counterterm_basis is not None and
                counterterm_basis != self.counterterm_basis):
            self.counterterm_basis = counterterm_basis
            counterterm_params.clear()

            if counterterm_basis == 'Comet':
                counterterm_params.extend(['c0', 'c2', 'c4', 'cnlo',
                                           'NP0', 'NP20', 'NP22'])
            elif counterterm_basis == 'ClassPT':
                counterterm_params.extend(['c0*', 'c2*', 'c4*', 'cnlo*',
                                           'NP0', 'NP20*', 'NP22*'])
            elif counterterm_basis == 'PBJ':
                counterterm_params.extend(['c0t', 'c2t', 'c4t', 'cnlo',
                                           'NP0', 'eps0', 'eps2'])
            elif counterterm_basis == 'DESIct':
                counterterm_params.extend(['a0', 'a2', 'a4', 'cnlo',
                                           'SN0', 'SN20', 'SN22', 'SN4'])
            else:
                print('Warning. Counterterm basis not recognised, choose '
                      'between "Comet", "ClassPT", "PBJ" or "DESIct". '
                      'Defaulting to "Comet"')
                self.counterterm_basis = 'Comet'
                counterterm_params.extend(['c0', 'c2', 'c4', 'cnlo',
                                          'NP0', 'NP20', 'NP22'])

        fixed_params = ['cnloB', 'NB0', 'MB0', 'cB1', 'cB2']

        self.bias_params_list = bias_params + counterterm_params + fixed_params

        self._init_params_dict()
        self.splines_up_to_date = False
        self.dw_spline_up_to_date = False
        self.dwmu_spline_up_to_date = False

    def change_gauss_legendre_degree(self, degree):
        self.gl_x, self.gl_weights = np.polynomial.legendre.leggauss(degree)
        self.gl_x = 0.5 * self.gl_x + 0.5

    def change_Pdw_mu(self, mu):
        r"""Set the :math:`\mu` at which the numerical bispectrum
        (**Bell_Sugi**, **Bell_Scocc** and their diagram-resolved companions)
        evaluates the IR-resummed :math:`P_\mathrm{IR-res}^\mathrm{LO}(k,\mu)`
        of each leg.

        Parameters
        ----------
        mu: float or str
            ``'leg'`` (default) to use the (AP-corrected) cosine of each
            leg with the line of sight, reconstructing :math:`P(k,\mu)`
            from the multipoles in **ell_for_recon** as **Pdw** does; or a
            fixed value used for all legs. ``change_Pdw_mu(0.6)`` reproduces
            the previous behaviour (and the analytic **Bell**).
        """
        if isinstance(mu, str):
            if mu != 'leg':
                raise ValueError("mu must be a float or 'leg'.")
            self.Pdw_mu = mu
        else:
            self.Pdw_mu = float(mu)

    def change_cnloB_type(self, type):
        if type in ['EggLeeSco','IvaPhiNis']:
            self.cnloB_type = type
            self.Bisp.change_cnlo_type(type)
            self.BispNum.change_cnlo_type(type)
        else:
            print('Warning. Type not recognised, choose between '
                  '"EggLeeSco" (default), or "IvaPhiNis".')

    def define_nbar(self, nbar):
        r"""Define the number density of the sample.

        Sets the internal class attribute **nbar** to the value provided as
        input. The latter is intended to be in the set of units currently used
        by the emulator, which can be specified at class instanciation, or
        using the method **define_units**.

        Parameters
        ----------
        nbar: np.ndarray
            Number density of the sample, in units of
            :math:`\mathrm{Mpc}^{-3}` or :math:`h^3\,\mathrm{Mpc}^{-3}`,
            depending on the value of the class attribute **use_Mpc**.
        """
        if np.any(nbar != self.nbar) or np.array(nbar).shape != self.nbar.shape:
            self.nbar = np.copy(nbar)
            self.Bisp.define_nbar(self.nbar)
            self.BispNum.define_nbar(self.nbar)
            self.splines_up_to_date = False

    def define_s12_ref(self, sigma12_ref):
        r"""Define the reference value for sigma12. Used for the reparametrisation of nuisance parameters.

        Sets the internal class attribute **sigma12_ref** to the value provided as
        input.

        Parameters
        ----------
        sigma12_ref: float, np.ndarray
            Reference value for sigma12.
        """
        if (np.shape(sigma12_ref) != np.shape(self.sigma12_ref)
                or np.any(sigma12_ref != self.sigma12_ref)):
            self.sigma12_ref = np.copy(sigma12_ref)
    def define_data_set(self, obs_id, **kwargs):
        r"""Define data sample.

        If the identifier of the data sample is not present in the internal
        data dictionary, it assigns a new **MeasuredData** object to it.
        Otherwise it updates the already existing entry.

        Parameters
        ----------
        obs_id: str
            Identifier of the data sample.
        **kwargs: dict
            Dictionary of keyword arguments (check docs of **MeasuredData**
            class for the list of allowed keyword arguments).
        """
        temp_kwargs = kwargs.copy()
        if 'fiducial_cosmology' in temp_kwargs:
            if not isinstance(temp_kwargs['fiducial_cosmology'], list):
                params_fid = temp_kwargs['fiducial_cosmology']
                if 'z' not in params_fid:
                    params_fid['z'] = temp_kwargs['zeff']
                wnu = (params_fid['Mnu'] / self.neutrino_mass_fac
                       if 'Mnu' in params_fid.keys() else 0.0)
                Om0 = (params_fid['wc'] + params_fid['wb'] + wnu) \
                      / params_fid['h']**2
                H0 = params_fid['h'] * 100.0
                Ok0 = 0.0 if 'Ok' not in params_fid else params_fid['Ok']
                if ('w0' in params_fid and params_fid['w0'] != -1) and \
                        ('wa' in params_fid and params_fid['wa'] != 0):
                    de_model = 'w0wa'
                    w0 = params_fid['w0']
                    wa = params_fid['wa']
                elif 'w0' in params_fid and params_fid['w0'] != -1:
                    de_model = 'w0'
                    w0 = params_fid['w0']
                    wa = 0.0
                else:
                    de_model = 'lambda'
                    w0 = -1.0
                    wa = 0.0
                self.cosmo.update_cosmology(Om0, H0, Ok0=Ok0, de_model=de_model,
                                            w0=w0, wa=wa)
                wm = Om0 * params_fid['h']**2
                #rd_fid = (147.05
                #    * (wm / 0.1432)**(-0.23) * (self.Neff / 3.044)**(-0.1)
                #    * (params_fid['wb'] / 0.02236)**(-0.13))
                rd_fid = (56.067
                    * np.exp(-49.7 * (wnu + 0.002) ** 2)
                    / ((params_fid['wc'] + params_fid['wb'])**0.2436 * params_fid['wb']**0.128876 * (1 + (self.Neff - 3.046) / 30.6))
                )
                if 'composition' not in kwargs or kwargs['composition'] is None:
                    H_fid = self.cosmo.Hz(np.atleast_1d(params_fid['z']))
                    Dm_fid = self.cosmo.comoving_transverse_distance(
                        params_fid['z'])
                else:
                    zs = [np.array([kwargs['composition'][spec]['zeff']])
                          for spec in kwargs['composition']]
                    H_fid = np.array([self.cosmo.Hz(z) for z in zs])
                    Dm_fid = np.array(
                        [self.cosmo.comoving_transverse_distance(z)
                         for z in zs])
                    rd_fid = np.full_like(zs, rd_fid)
                if not self.use_Mpc:
                    H_fid /= params_fid['h']
                    Dm_fid *= params_fid['h']
                    rd_fid *= params_fid['h']
                temp_kwargs['fiducial_cosmology'] = [H_fid, Dm_fid, rd_fid]
        if 'composition' in kwargs and kwargs['composition'] is not None \
                and 'fiducial_cosmology' in kwargs:
            for species in kwargs['composition']:
                if 'gamma_tr_lo' not in kwargs['composition'][species]:
                    params_fid = kwargs['fiducial_cosmology']
                    wnu = (params_fid['Mnu'] / self.neutrino_mass_fac
                           if 'Mnu' in params_fid.keys() else 0.0)
                    Om0 = (params_fid['wc'] + params_fid['wb'] + wnu) \
                          / params_fid['h']**2
                    H0 = params_fid['h'] * 100.0
                    Ok0 = 0.0 if 'Ok' not in params_fid else params_fid['Ok']
                    if ('w0' in params_fid and params_fid['w0'] != -1) and \
                            ('wa' in params_fid and params_fid['wa'] != 0):
                        de_model = 'w0wa'
                        w0 = params_fid['w0']
                        wa = params_fid['wa']
                    elif 'w0' in params_fid and params_fid['w0'] != -1:
                        de_model = 'w0'
                        w0 = params_fid['w0']
                        wa = 0.0
                    else:
                        de_model = 'lambda'
                        w0 = -1.0
                        wa = 0.0
                    self.cosmo.update_cosmology(Om0, H0, Ok0=Ok0,
                                                de_model=de_model,
                                                w0=w0, wa=wa)
                    Dm_measured = self.cosmo.comoving_transverse_distance(
                        kwargs['zeff'])
                    Dm_true = self.cosmo.comoving_transverse_distance(
                        kwargs['composition'][species]['zeff'])
                    H_measured = self.cosmo.Hz(np.atleast_1d(kwargs['zeff']))
                    H_true = self.cosmo.Hz(
                        np.atleast_1d(kwargs['composition'][species]['zeff']))
                    gamma_tr = np.squeeze(Dm_true/Dm_measured)
                    gamma_lo = np.squeeze(
                        (1.0 + kwargs['composition'][species]['zeff']) \
                        / (1.0 + kwargs['zeff']) * H_measured / H_true
                    )
                    temp_kwargs['composition'][species]['gamma_tr_lo'] = \
                        [gamma_tr,gamma_lo]

        if obs_id not in self.data:
            self.data[obs_id] = MeasuredData(**temp_kwargs)
        else:
            self.data[obs_id].update(**temp_kwargs)

        self.chi2_decomposition = None
        self.Bisp_chi2_decomposition = None

    def stack_mixing_matrices(self, obs_id_list, obs_id_stacked,
                              nparams_per_oi):
        if self.data[obs_id_list[0]].composition is not None:
            composition = set([species for oi in obs_id_list
                               for species in self.data[oi].composition])
            composition = dict.fromkeys(composition, {})
        else:
            composition = None
        if np.all([self.data[oi].mixing_matrix_exists for oi in obs_id_list]):
            shapes = [Ellipsis if self.data[oi].W_mixing_matrix.ndim > 2
                      else (None,Ellipsis) for oi in obs_id_list]
            W_stacked = np.vstack([self.data[oi].W_mixing_matrix[shapes[n]]
                                   for i in range(nparams_per_oi)
                                   for n,oi in enumerate(obs_id_list)])
            # ids = np.arange(nparams) % len(obs_id_list)
            # W_stacked = np.ascontiguousarray(W_stacked[ids])
            self.data[obs_id_stacked] = MeasuredData(
                stat='powerspectrum',
                bins_mixing_matrix=self.data[obs_id_list[0]].bins_mixing_matrix,
                W_mixing_matrix=W_stacked)
            self.data[obs_id_stacked].update(stat='powerspectrum',
                                             composition=composition)
        else:
            self.data[obs_id_stacked] = MeasuredData(
                stat='powerspectrum', composition=composition)

    def _match_params_with_obs_id(self, params, obs_id, obs_id_use):
        r"""Order parameter dictionary for evaluation.

        Orders the parameter dictionary by observables with increasing effective
        redshift. In case the observables are composed of multiple species and/or
        there are multiple parameter samples per redshift, the parameter
        dictionary is ordered over species first, then observables, then parameter
        multiples.
        """
        nobs = len(obs_id)
        if any([self.data[oi].composition is not None for oi in obs_id]):
            unique_z, nparams_per_oi, match_zeff = {}, {}, {}
            for spec in params:
                unique_z[spec], nparams_per_oi[spec] = np.unique(
                    params[spec]['z'], return_counts=True)
                match_zeff[spec] = (unique_z[spec] == [
                    self.data[oi].composition[spec]['zeff'] for oi in obs_id
                    if spec in self.data[oi].composition])
            nparams_per_oi = set().union(*[set(x) for x
                                           in nparams_per_oi.values()])
            if not np.all([np.all(x) for x in match_zeff.values()]) \
                    or len(nparams_per_oi) != 1:
                raise AssertionError(
                    "The list of redshifts either does not match the redshifts"
                    " of the data samples/species, or not all redshifts have the"
                    " same number of occurrences.")
            nparams_per_oi = nparams_per_oi.pop()
            if nparams_per_oi > 1:
                obs_id_use += ':{}'.format(nparams_per_oi)
            if (nobs > 1 or nparams_per_oi > 1) \
                    and obs_id_use not in self.data:
                self.stack_mixing_matrices(obs_id, obs_id_use,
                                            nparams_per_oi)

            for spec in params:
                for p in params[spec]:
                    params[spec][p] = np.atleast_1d(params[spec][p])

            sets_spec = [set(self.data[oi].composition.keys()) for oi in obs_id]
            common_spec = list(sets_spec[0].intersection(*sets_spec))[0]
            ids_sorting = np.argsort(params[common_spec]['z'])[
                np.arange(len(params[common_spec]['z'])).reshape(
                    len(obs_id),nparams_per_oi).flatten(order='F')]
            inv_ids_sorting = np.argsort(ids_sorting)

             # get parameters for eval, fractions, gammas, set up HDm_fid and nbar
            params_list = {p for spec in params for p in list(params[spec].keys())
                           if p != 'fraction'}
            params_eval = {p:[] for p in params_list}
            fractions = []
            gamma_tr_lo = [[],[]]
            z_error = []
            nbar = []
            HDm_fid = [[],[],[]]
            ids = {oi:{spec:np.where(np.array(params[spec]['z']) ==
                           self.data[oi].composition[spec]['zeff'])[0]
                       for spec in self.data[oi].composition}
                   for oi in obs_id}
            ireduc = [0]
            i = 0
            for n in range(nparams_per_oi):
                for oi in obs_id:
                    nspec = len(self.data[oi].composition)
                    for spec in self.data[oi].composition:
                        for p in params_eval:
                            val = params[spec][p][ids[oi][spec][n]] \
                                    if p in params[spec] else 0.0
                            params_eval[p].append(val)
                        fractions.append(
                            params[spec]['fraction'][ids[oi][spec][n]])
                        for j in range(2):
                            gamma_tr_lo[j].append(
                                self.data[oi].composition[spec]['gamma_tr_lo'][j])
                        z_error.append(self.data[oi].z_error[spec])
                        i += 1
                    ireduc.append(i)
                    for j in range(3):
                        HDm_fid[j].extend(
                            self.data[oi].fiducial_cosmology[j])
                    nbar.extend([self.data[oi].nbar] * nspec)
            for j in range(3):
                HDm_fid[j] = np.concatenate([*HDm_fid[j]])
            fractions = np.array(fractions)**2
            for p in params_eval:
                params_eval[p] = np.array(params_eval[p])
        else:
            unique_z, nparams_per_oi = np.unique(params['z'], return_counts=True)
            match_zeff = (unique_z == [self.data[oi].zeff for oi in obs_id])
            if not np.all(match_zeff) or len(set(nparams_per_oi)) != 1:
                raise AssertionError(
                    "The list of redshifts either does not match the redshifts"
                    " of the data samples, or not all redshifts have the same"
                    " number of occurrences.")
            nparams_per_oi = nparams_per_oi[0]
            if nparams_per_oi > 1:
                obs_id_use += ':{}'.format(nparams_per_oi)
            if (nobs > 1 or nparams_per_oi > 1) \
                    and obs_id_use not in self.data:
                self.stack_mixing_matrices(obs_id, obs_id_use, nparams_per_oi)

            ids_sorting = np.argsort(params['z'])[
                np.arange(len(np.atleast_1d(params['z']))).reshape(
                    len(obs_id),nparams_per_oi).flatten(order='F')]
            inv_ids_sorting = np.argsort(ids_sorting)

            nbar = np.tile(
                np.hstack([self.data[oi].nbar for oi in obs_id]), nparams_per_oi)
            sigma12_ref = np.tile(
                np.hstack([self.data[oi].sigma12_ref for oi in obs_id]), nparams_per_oi)
            H_fid = np.tile(
                np.hstack([self.data[oi].fiducial_cosmology[0] for oi in obs_id]),
                nparams_per_oi)
            Dm_fid = np.tile(
                np.hstack([self.data[oi].fiducial_cosmology[1] for oi in obs_id]),
                nparams_per_oi)
            rd_fid = np.tile(
                np.hstack([self.data[oi].fiducial_cosmology[2] for oi in obs_id]),
                nparams_per_oi)
            HDm_fid = [H_fid,Dm_fid,rd_fid]

            params_eval = {}
            for p in params:
                params_eval[p] = np.atleast_1d(params[p])[ids_sorting]
            z_error = [self.data[oi].z_error for oi in obs_id]
            gamma_tr_lo, fractions, ireduc = None, None, None

        self.define_nbar(nbar)
        self.define_s12_ref(sigma12_ref)
        self.define_fiducial_cosmology(HDm_fid=HDm_fid)
        return params_eval, obs_id_use, inv_ids_sorting, gamma_tr_lo, fractions, \
               z_error, ireduc

    def define_fiducial_cosmology(self, params_fid=None, HDm_fid=None,
                                  de_model='lambda'):
        r"""Define fiducial cosmology.

        Sets the internal attributes of the class to store the parameters of
        the fiducial cosmology, required for the calculation of the AP
        corrections.

        Parameters
        ----------
        params_fid: dict, optional
            Dictionary containing the parameters of the fiducial cosmology,
            used to compute the expansion factor :math:`H(z)` and angular
            diameter distance :math:`D_\mathrm{A}(z)`, in the units defined
            by the class attribute **use_Mpc**. Defaults to **None**.
        HDm_fid: list or numpy.ndarray, optional
            List containing the fiducial expansion factor :math:`H(z)` and
            angular diameter distance :math:`D_\mathrm{A}(z)`, in the units
            defined by the class attribute **use_Mpc**. If **None**, this
            method expects to find a dictionary containing the parameters
            of the fiducial cosmology (see **params_fid** below). Defaults to
            **None**.
        de_model: str, optional
            String that determines the dark energy equation of state. Can be
            chosen form the list [`"lambda"`, `"w0"`, `"w0wa"`].
            Defaults to `"lambda"`.
        """
        # If background distances are directly loaded, set them as class
        # attributes
        if HDm_fid is not None:
            self.H_fid = HDm_fid[0]
            self.Dm_fid = HDm_fid[1]
            self.rd_fid = HDm_fid[2]
        # If not, compute values using the Cosmology class
        else:
            # Compute omnuh2
            wnu = (params_fid['Mnu'] / self.neutrino_mass_fac
                   if 'Mnu' in params_fid.keys()
                   else np.zeros_like(params_fid['wc']))
            # Compute fractional matter content, and set the other parameters
            Om0 = np.atleast_1d(
                (params_fid['wc'] + params_fid['wb'] + wnu) /
                 params_fid['h']**2)
            H0 = np.atleast_1d(params_fid['h'] * 100.0)
            Ok0 = np.array([0.0]) if 'Ok' not in params_fid \
                else np.atleast_1d(params_fid['Ok'])
            if de_model == 'lambda':
                w0 = -np.ones_like(Om0)
                wa = np.zeros_like(Om0)
            elif de_model == 'w0':
                w0 = np.atleast_1d(params_fid['w0'])
                wa = np.zeros_like(Om0)
            elif de_model == 'w0wa':
                w0 = np.atleast_1d(params_fid['w0'])
                wa = np.atleast_1d(params_fid['wa'])
            # Update the cosmo instance and compute the background distances
            # (these are in Mpc units)
            self.cosmo.update_cosmology(Om0, H0, Ok0=Ok0, de_model=de_model,
                                        w0=w0, wa=wa)
            self.H_fid = self.cosmo.Hz(np.atleast_1d(params_fid['z']))
            self.Dm_fid = self.cosmo.comoving_transverse_distance(
                params_fid['z'])
            wm = Om0 * params_fid['h']**2
            self.rd_fid = (147.05
                * (wm / 0.1432)**(-0.23) * (self.Neff / 3.044)**(-0.1)
                * (params_fid['wb'] / 0.02236)**(-0.13))
            # If Mpc/h are selected, the fiducial distances need to be
            # rescaled by the fiducial value of h
            if not self.use_Mpc:
                self.H_fid /= params_fid['h']
                self.Dm_fid *= params_fid['h']
                self.rd_fid *= params_fid['h']

    def _update_params(self, params, de_model=None):
        r"""Update parameters of the emulator.

        Sets the internal attributes of the class to store the parameters
        of the emulator, based on the input argument, and resets to **None**
        the internal dictionary containing the model ingredients.

        Parameters
        ----------
        params: dict
            Dictionary containing the list of total model parameters which are
            internally used by the emulator. The keyword/value pairs of the
            dictionary specify the names and the values of the parameters,
            respectively.
        de_model: str, optional
            String that determines the dark energy equation of state. Can be
            chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`] to work with
            the standard cosmological parameters, or be left undefined to use
            only :math:`\sigma_{12}`. Defaults to **None**.
        """
        # Fresh evaluation: reset the out-of-range NaN taint factor (re-set in
        # _eval_emulator's JAX path when the derived s12 / f fall outside their ranges).
        self._range_nan_factor = None

        def clip_to_ranges(params_list):
            if not self.clip:
                return
            for p in params_list:
                if p in self.params_ranges:
                    lo, hi = self.params_ranges[p]
                    self.params[p] = _xp_clip(self.params[p], lo, hi)

        if de_model is None and self.use_Mpc:
            try:
                emu_params_updated = np.any([params[p] != self.params[p] for p
                                             in self.params_list])
            except Exception:
                emu_params_updated = True
            for p in self.params_list:
                self.params[p] = _xp_safe_param(params[p], params[p])
            #self.params['As'] = np.zeros_like(self.params['wc'])
            self.params['z'] = _xp_zeros_like(self.params['wc'])
            self.params['h'] = _xp_zeros_like(self.params['wc'])
            clip_to_ranges(self.params_list)
        elif de_model is None and not self.use_Mpc:
            try:
                emu_params_updated = np.any([
                  not np.array_equal(np.atleast_1d(params[p]), self.params[p])
                  for p in self.params_list + ['h']
                ])
            except Exception:
                emu_params_updated = True
            for p in self.params_list + ['h']:
                self.params[p] = _xp_safe_param(params[p], params[p])
            #self.params['As'] = np.zeros_like(self.params['wc'])
            self.params['z'] = _xp_zeros_like(self.params['wc'])
            clip_to_ranges(self.params_list)
        else:
            expected_params = self.params_linear_list \
                + self.de_model_params_list[de_model]
            if 'nonu' not in self.model:
                expected_params.remove('s12')
            if 'Ok' not in params:
                expected_params.remove('Ok')
            try:
                emu_params_updated = np.any([
                  not np.array_equal(np.atleast_1d(params[p]), self.params[p])
                  for p in expected_params
                ])
            except Exception:
                emu_params_updated = True
            for p in expected_params:
                if p == 'z':
                    # 1-d numpy, as upstream: float() of a size-1 array raises
                    # with numpy >= 2.4, which left z silently at 0
                    try:
                        self.params[p] = np.atleast_1d(
                            np.asarray(params[p], dtype=float))
                    except Exception:
                        pass  # z must be concrete (numpy/float); skip if it's a JAX tracer
                else:
                    self.params[p] = _xp_safe_param(params[p], params[p])
            for p in ['w0', 'wa']:
                if self.params[p].size != self.params['wc'].size:
                    try:
                        self.params[p] = np.full_like(self.params['wc'], self.params[p].item())
                    except Exception:
                        import jax.numpy as jnp
                        self.params[p] = jnp.broadcast_to(self.params[p], self.params['wc'].shape)
            if de_model == 'lambda':
                # Guard: stale JAX tracers in w0/wa (not in expected_params for lambda)
                # would silently enter the computation graph via !=; check wc instead
                if _is_jax(self.params['wc']):
                    should_reset_w0wa = True
                else:
                    try:
                        should_reset_w0wa = (np.any(self.params['w0'] != -1.0) or
                                             np.any(self.params['wa'] != 0.0))
                    except Exception:
                        should_reset_w0wa = True
                if should_reset_w0wa:
                    self.params['w0'] = _xp_zeros_like(self.params['wc']) - 1.0
                    self.params['wa'] = _xp_zeros_like(self.params['wc'])
                    emu_params_updated = True
            elif de_model == 'w0':
                if _is_jax(self.params['wc']):
                    should_reset_wa = True
                else:
                    try:
                        should_reset_wa = np.any(self.params['wa'] != 0.0)
                    except Exception:
                        should_reset_wa = True
                if should_reset_wa:
                    self.params['wa'] = _xp_zeros_like(self.params['wc'])
                    emu_params_updated = True
            clip_to_ranges(self.params_shape_list)

        # Add omnuh2 to params dictionary
        self.params['wnu'] = (self.params['Mnu']/self.neutrino_mass_fac
                              if 'Mnu' in self.params.keys()
                              else _xp_zeros_like(self.params['wc']))

        if len(self.params['wc']) != self.nparams:
            self.nparams = len(self.params['wc'])
            emu_params_updated = True

        # Switching between numpy and JAX inputs: the cached emulator outputs
        # and splines were built for the other array type (on JAX values
        # Splines.build does not fit the scipy splines that the numpy path
        # evaluates), so they must be rebuilt even if the values are equal
        if self.Pk_lin is not None and \
                _is_jax(self.params['wc']) != _is_jax(self.Pk_lin):
            emu_params_updated = True

        if emu_params_updated:
            self.Pk_ratios = {0: None, 2: None, 4: None}
            self.splines_up_to_date = False
            self.lin_spline_up_to_date = False
            self.nw_spline_up_to_date = False
            self.dw_spline_up_to_date = False
            self.dwmu_spline_up_to_date = False
            self.X_splines_up_to_date = {X: False for X
                                         in self.X_splines_up_to_date}
            self.chi2_decomposition = None
            self.Bisp_chi2_decomposition = None

        _rsd_obs_keys = (list(set(params) & set(self.RSD_params_list)) +
                         list(set(params) & set(self.obs_syst_params_list)))
        if _rsd_obs_keys and _is_jax(params.get(_rsd_obs_keys[0])):
            # Skip comparison: reading self.params with a stale JAX tracer in it
            # would include the stale tracer in the traced computation graph
            RSD_params_updated = True
        else:
            try:
                RSD_params_updated = np.any([params[p] != self.params[p]
                                             for p in _rsd_obs_keys])
            except Exception:
                RSD_params_updated = True
        if RSD_params_updated:
            self.chi2_decomposition = None
            self.Bisp_chi2_decomposition = None

        try:
            self.params_check.update(deepcopy(self.params))
        except Exception:
            pass  # JAX tracers cannot be deepcopied

        return emu_params_updated

    def _update_bias_params(self, params, include_RSD_params=False,
                            include_obs_syst_params=False):
        r"""Update bias parameters.

        Sets the bias (and RSD and observational systematics, depending on the
        **include_RSD_params** flag and **include_obs_syst_params**) parameters
        according to the input params dictionary. If the bias parametrisation
        model is not 'EggScoSmi', higher-order bias parameters are converted
        and stored in the params dictionary.

        Parameters
        ----------
        params: dict
            Dictionary containing the list of bias and RSD parameters.
            The keyword/value pairs of the dictionary specify the names and
            the values of the parameters, respectively.
        include_RSD_params: bool, optional
            Determines whether to also update the RSD parameters or not.
            Defaults to **False**.
        include_obs_syst_params: bool, optional
            Determines whether to also update the observational systematics
            parameters or not. Defaults to **False**.
        """
        params_list = self.bias_params_list.copy()
        if include_RSD_params:
            params_list += self.RSD_params_list
        if include_obs_syst_params:
            params_list += self.obs_syst_params_list

        for p in params_list:
            if p in params.keys():
                self.params[p] = _xp_safe_param(params[p], self.params['wc'])
            else:
                self.params[p] = _xp_zeros_like(self.params['wc'])

        # Octopole (L6) counterterm and k^4 mu^4 shot-noise term: computed
        # in the DESIct basis (alpha4 contributes to mu^6), and in any basis
        # taken as is when passed directly in params. The flags are static
        # (c6 / NP4 may be tracers): they switch the terms on in the JAX path
        for p in ['c6', 'NP4']:
            if p in params.keys():
                self.params[p] = _xp_safe_param(params[p], self.params['wc'])
            else:
                self.params[p] = _xp_zeros_like(self.params['wc'])
        self._c6_active = (self.counterterm_basis == 'DESIct'
                           or 'c6' in params.keys())
        self._NP4_active = (self.counterterm_basis == 'DESIct'
                            or 'NP4' in params.keys())

        if 'VDG_infty' in self.model:
            self.params['cnlo'] = _xp_zeros_like(self.params['wc'])
            self.params['cnloB'] = _xp_zeros_like(self.params['wc'])
            self.params['cB1'] = _xp_zeros_like(self.params['wc'])
            self.params['cB2'] = _xp_zeros_like(self.params['wc'])

        if self.bias_basis == 'AssBauGre':
            self.params['g2'] = self.params['bG2']
            self.params['g21'] = -4.0/7.0 * (self.params['bG2']
                                             + self.params['bGam3'])
        elif self.bias_basis == 'AmiGleKok':
            self.params['b1'] = self.params['b1t']
            self.params['b2'] = 2.0 * (-self.params['b1t'] + self.params['b2t']
                                       + self.params['b4t'])
            self.params['g2'] = -2.0/7.0 * (self.params['b1t']
                                            - self.params['b2t'])
            self.params['g21'] = -2.0/147.0 * (11*self.params['b1t']
                                               - 18*self.params['b2t']
                                               + 7*self.params['b3t'])
        elif self.bias_basis == 'DESI':
            if self.reparametrisation:
                self._rescale_params()
            self.params['b1']=self.params['b1']
            self.params['b2']=(self.params['b2d']+4*self.params['bk2']/(3))
            self.params['g2']=self.params['bk2']
            self.params['g21']=-(4/7)*(self.params['bk2']+self.params['btd'])

        if self.counterterm_basis == 'ClassPT':
            self.params['c0'] = self.params['c0*']
            self.params['c2'] = 2.0/3.0 * self.params['f'] * self.params['c2*']
            self.params['c4'] = 8.0/35.0 * self.params['f']**2 \
                                * self.params['c4*']
            self.params['cnlo'] = - self.params['cnlo*']
            self.params['NP20'] = self.params['NP20*'] + 1.0/3.0 \
                                  * self.params['NP22*']
            self.params['NP22'] = 2.0/3.0 * self.params['NP22*']
        elif self.counterterm_basis == 'PBJ':
            self.params['c0'] = (
                self.params['c0t']
                + 1.0/3.0*self.params['f']*self.params['c2t']
                + 1.0/5.0*self.params['f']**2*self.params['c4t'])
            self.params['c2'] = (
                2.0/3.0*self.params['f']*self.params['c2t']
                + 4.0/7.0*self.params['f']**2*self.params['c4t'])
            self.params['c4'] = 8.0/35.0*self.params['f']**2*self.params['c4t']
            self.params['NP20'] = (
                self.params['eps0'] + 1.0/3.0* self.params['eps2'])
            self.params['NP22'] = 2.0/3.0 * self.params['eps2']
        elif self.counterterm_basis == 'DESIct':
            self.params['c0'] = -0.5*(self.params['a0']*(self.params['b1']**2+self.params['b1']*self.params['f']/3)+self.params['a2']*(self.params['b1']*self.params['f']/3+(self.params['f']**2)/5)+self.params['a4']*(self.params['b1']*self.params['f']/5+(self.params['f']**2)/7))
            self.params['c2'] = -0.5*(2*self.params['a0']*self.params['b1']*self.params['f']/3+self.params['a2']*(2*self.params['b1']*self.params['f']/3+4*(self.params['f']**2)/7)+self.params['a4']*(4*self.params['b1']*self.params['f']/7+10*(self.params['f']**2)/21))
            self.params['c4'] = -0.5*(8*self.params['a2']*(self.params['f']**2)/35+self.params['a4']*(8*self.params['b1']*self.params['f']/35+24*(self.params['f']**2)/77))
            # L6 part of the f^2 alpha4 mu^6 term: mu^6 = ... + 16/231 L6
            self.params['c6'] = -0.5*(16.0/231.0)*self.params['a4']*self.params['f']**2
            # DESI stochastic terms: SN0 + SN20 k^2 + SN22 k^2 mu^2
            # + SN4 k^4 mu^4, with mu^2 = L0/3 + 2 L2/3
            self.params['NP0'] = self.params['SN0']
            self.params['NP20'] = self.params['SN20'] + self.params['SN22']/3.0
            self.params['NP22'] = 2.0/3.0 * self.params['SN22']
            self.params['NP4'] = self.params['SN4']
        try:
            self.params_check.update(deepcopy(self.params))
        except Exception:
            pass  # JAX tracers cannot be deepcopied
        if self.bias_basis != 'DESI':
            if self.reparametrisation: self._rescale_params()

    def _update_AP_params(self, params, de_model=None, q_tr_lo=None,
                          gamma_tr_lo=None):
        r"""Update AP parameters.

        Sets the internal attributes of the class to store the AP parameters.

        Parameters
        ----------
        params: dict
            Dictionary containing the list of total model parameters which are
            internally used by the emulator. The keyword/value pairs of the
            dictionary specify the names and the values of the parameters,
            respectively.
        de_model: str, optional
            String that determines the dark energy equation of state. Can be
            chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`] to work with
            the standard cosmological parameters, or be left undefined to use
            only :math:`\sigma_{12}`. Defaults to **None**.
        q_tr_lo: list or numpy.ndarray, optional
            List containing the user-provided AP parameters, in the form
            :math:`(q_\perp, q_\parallel)`. If provided, prevents
            computation from correct formulas (ratios of expansion factors and
            angular diameter distance). Defaults to **None**.
        """
        # If a de_model is specified and no AP parameters are specified,
        # the latter are computed using the input params dictionary
        if de_model is not None and q_tr_lo is None:
            Om0 = ((self.params['wc'] + self.params['wb'] + self.params['wnu'])
                   / self.params['h']**2)
            H0  = 100.0 * self.params['h']
            if _is_jax(self.params['wc']):
                z_val  = float(np.squeeze(self.params['z']))
                jcosmo = JAXCosmology(Om0=Om0, H0=H0, Ok0=self.params['Ok'],
                                      de_model=de_model,
                                      w0=self.params['w0'], wa=self.params['wa'])
                self.params['q_lo'] = self.H_fid / jcosmo.Hz(z_val)
                self.params['q_tr'] = jcosmo.comoving_transverse_distance(z_val) / self.Dm_fid
            else:
                self.cosmo.update_cosmology(
                    Om0=Om0, H0=H0, Ok0=self.params['Ok'],
                    de_model=de_model, w0=self.params['w0'], wa=self.params['wa'])
                self.params['q_lo'] = self.H_fid / self.cosmo.Hz(np.atleast_1d(self.params['z']))
                self.params['q_tr'] = self.cosmo.comoving_transverse_distance(
                    self.params['z']) / self.Dm_fid
            if not self.use_Mpc:
                self.params['q_lo'] *= self.params['h']
                self.params['q_tr'] *= self.params['h']
        # If de_model is specified and AP parameters are specified,
        # the latter are used
        elif de_model is not None:
            _q_lo_val = q_tr_lo[1]
            _q_tr_val = q_tr_lo[0]
            _nparams = self.params['wc'].size
            if _is_jax(_q_lo_val) or _is_jax(_q_tr_val):
                import jax.numpy as jnp
                q_lo = jnp.atleast_1d(_q_lo_val)
                q_tr = jnp.atleast_1d(_q_tr_val)
                if q_lo.size != _nparams:
                    q_lo = jnp.repeat(q_lo, _nparams)
                if q_tr.size != _nparams:
                    q_tr = jnp.repeat(q_tr, _nparams)
            else:
                q_lo = np.atleast_1d(_q_lo_val)
                q_tr = np.atleast_1d(_q_tr_val)
                if q_lo.size != _nparams:
                    q_lo = np.repeat(q_lo, _nparams)
                if q_tr.size != _nparams:
                    q_tr = np.repeat(q_tr, _nparams)
            self.params['q_lo'] = q_lo
            self.params['q_tr'] = q_tr
        # If no de_model is specified, the AP parameters must be specified in
        # the input params dictionary
        elif de_model is None:
            self.params['q_lo'] = np.atleast_1d(params['q_lo']) if 'q_lo' \
                in params else np.repeat(1.0, self.nparams)
            self.params['q_tr'] = np.atleast_1d(params['q_tr']) if 'q_tr' \
                in params else np.repeat(1.0, self.nparams)

        if hasattr(self, 'rd_fid'):
            wm = self.params['wc'] + self.params['wb'] + self.params['wnu']
            if _is_jax(self.params['wc']):
                import jax.numpy as jnp
                _exp = jnp.exp
            else:
                _exp = np.exp
            rd = (56.067
                * _exp(-49.7 * (self.params['wnu'] + 0.002) ** 2)
                / ((self.params['wc'] + self.params['wb'])**0.2436 * self.params['wb']**0.128876 * (1 + (self.Neff - 3.046) / 30.6))
            )
            if not self.use_Mpc:
                rd *= self.params['h']
            self.params['alpha_tr'] = self.params['q_tr'] * self.rd_fid / rd
            self.params['alpha_lo'] = self.params['q_lo'] * self.rd_fid / rd
            # Compute alpha_AP first so alpha_iso never reads a stale tracer
            self.params['alpha_AP'] = self.params['alpha_lo'] / self.params['alpha_tr']
            self.params['alpha_iso'] = (self.params['alpha_tr'] * self.params['alpha_lo'])**(1./3.)

        if gamma_tr_lo is not None:
            self.params['q_lo'] *= gamma_tr_lo[1]
            self.params['q_tr'] *= gamma_tr_lo[0]

        try:
            self.params_check.update(deepcopy(self.params))
        except Exception:
            pass  # JAX tracers cannot be deepcopied

    def _get_bias_coeff(self):
        r"""Get bias coefficients for the emulated terms.

        Each term of the :math:`P_{\ell}` expansion is multiplied by a
        combination of bias parameters. This method returns such
        combinations in an array format.

        Returns
        -------
        params_comb: numpy.ndarray
            Combinations of bias parameters that multiply each term of the
            expansion of the multipole of order :math:`\ell`. The output
            corresponds to

            .. math::
                :nowrap:

                    \begin{flalign*}
                        & P_{\delta\delta}^\mathrm{tree} \rightarrow b_1^2 \\
                        & P_{\delta\theta}^\mathrm{tree+1\mbox{-}loop} \
                        \rightarrow b_1 \\
                        & P_{\theta\theta}^\mathrm{tree+1\mbox{-}loop} \
                        \rightarrow 1 \\
                        & P_{\mathrm{ctr},k^2} \rightarrow \
                        [c_0,\: c_2,\: c_4] \\
                        & P_{\mathrm{ctr},k^4} \rightarrow \
                        [b_1^2c_\mathrm{nlo},\: b_1c_\mathrm{nlo},\: \
                        c_\mathrm{nlo}] \\
                        & P_{\delta\delta}^\mathrm{1\mbox{-}loop} \
                        \rightarrow b_1^2 \\
                        & P_{b_\mathrm{X}b_\mathrm{Y}} \rightarrow [b_1b_2, \
                        \: b_1\gamma_2,\: b_1\gamma_{21},\: \
                        b_2^2,\: b_2\gamma_2,\: \gamma_2^2,\: b_2,\: \
                        \gamma_2,\: \gamma_{21}]
                    \end{flalign*}

        """
        b1 = self.params['b1']
        b2 = self.params['b2']
        g2 = self.params['g2']
        g21 = self.params['g21']
        c0 = self.params['c0'] if self.use_Mpc \
            else self.params['c0'] / self.params['h']**2
        c2 = self.params['c2'] if self.use_Mpc \
            else self.params['c2'] / self.params['h']**2
        c4 = self.params['c4'] if self.use_Mpc \
            else self.params['c4'] / self.params['h']**2
        cnlo = self.params['cnlo'] if self.use_Mpc \
            else self.params['cnlo'] / self.params['h']**4
        b1sq = b1**2

        return _xp_stack([b1sq, b1, _xp_ones_like(b1), c0, c2, c4,
                          b1sq*cnlo, b1*cnlo, cnlo, b1sq, b1*b2, b1*g2,
                          b1*g21, b2**2, b2*g2, g2**2, b2, g2, g21])

    def _get_bias_coeff_for_P6(self):
        r"""Get bias coefficients for the emulated terms of the octopole.

        Differently from the lower-order multipoles :math:`P_{0,2,4}`, the
        shape parameters of :math:`P_6` are kept fixed to the best values
        from Planck 2018 (TT+TE+EE+lowE+lensing), while each of the terms is
        rescaled by the current value of the growth rate :math:`f` and
        :math:`\sigma_{12}`. Each term of the :math:`P_6` expansion is
        therefore multiplied by a combination of growth rate and bias
        parameters. This method returns such combinations in an array format.

        Returns
        -------
        params_comb: numpy.ndarray
            Combinations of bias parameters that multiply each term of the
            expansion of the multipole of order 6. The output corresponds to

            .. math::
                :nowrap:

                    \begin{flalign*}
                    &P^\mathrm{tree}\rightarrow[b_1^2,\: fb_1,\: f^2] \\
                    &P^\mathrm{1\mbox{-}loop}\rightarrow[b_1^2,\: fb_1^2,\
                    \: f^2b_1^2,\: fb_1,\: f^2b_1,\: f^3b_1,\: f^2,\: \
                    f^3,\: f^4, \\
                    &\hspace{2.3cm} b_1b_2,\: fb_1b_2,\: b_1\gamma_2, \
                    \: fb_1\gamma_2,\: b_1\gamma_{21},\: b_2^2,\: \
                    b_2\gamma_2, \\
                    &\hspace{2.3cm} \gamma_2^2,\: fb_2,\: f^2b_2,\: \
                    f\gamma_2,\: f^2\gamma_2,\: f\gamma_{21}] \\
                    &P_{\mathrm{ctr},k^4}\rightarrow[f^4b_1^2 \
                    c_\mathrm{nlo},\: f^5b_1c_\mathrm{nlo},\: \
                    f^6c_\mathrm{nlo}]
                    \end{flalign*}
        """
        b1 = self.params['b1']
        b2 = self.params['b2']
        g2 = self.params['g2']
        g21 = self.params['g21']
        cnlo = self.params['cnlo'] if self.use_Mpc \
            else self.params['cnlo'] / self.params['h']**4
        f = self.params['f']

        b1sq = b1**2
        b1f = b1*f
        f2 = f**2
        f3 = f**3
        f4 = f**4

        bb_tree  = _xp_stack([b1sq, b1*f, f2])
        bb_loop  = _xp_stack([b1sq, b1sq*f, b1sq*f2, b1f, b1f*f, b1f*f2,
                               f2, f3, f4, b1*b2, b1f*b2, b1*g2, b1f*g2, b1*g21,
                               b2**2, b2*g2, g2**2, b2*f, b2*f2, g2*f, g2*f2,
                               g21*f])
        bb_k4ctr = _xp_stack([b1sq*f4, b1f*f4, f2*f4]) * cnlo

        s12ratio = (self.params['s12'] / self.s12_for_P6)**2
        bb_tree  = bb_tree  * s12ratio
        bb_loop  = bb_loop  * s12ratio**2
        bb_k4ctr = bb_k4ctr * s12ratio

        if isinstance(bb_tree, np.ndarray):
            return np.vstack([bb_tree, bb_loop, bb_k4ctr])
        import jax.numpy as jnp
        return jnp.concatenate([bb_tree, bb_loop, bb_k4ctr], axis=0)

    def _get_bias_coeff_for_chi2_decomposition(self):
        r"""Get bias coefficients for the :math:`\chi^2` tables.

        In order to speed up the evaluation of the likelihood, the total
        :math:`\chi^2` is factorised into separate contributions scaling with
        different combinations of the bias and shot-noise parameters (the
        latter are expressed in units of the sample mean number density
        :math:`\bar{n}`). This method returns such combinations in an array
        format.

        Returns
        -------
        params_comb: numpy.ndarray
            Combinations of bias and noise parameters that multiply each term
            of the factorisation of the total :math:`\chi^2` into individual
            terms. The output correpsonds to

            .. math::
                :nowrap:

                    \begin{flalign*}
                        & P_{\delta\delta}^\mathrm{tree} \rightarrow b_1^2 \\
                        & P_{\delta\theta}^\mathrm{tree+1\mbox{-}loop} \
                        \rightarrow b_1 \\
                        & P_{\theta\theta}^\mathrm{tree+1\mbox{-}loop} \
                        \rightarrow 1 \\
                        & P_{\mathrm{ctr},k^2} \rightarrow [c_0,\: c_2,\: \
                        c_4] \\
                        & P_{\mathrm{ctr},k^4} \rightarrow \
                        [b_1^2c_\mathrm{nlo},\: b_1c_\mathrm{nlo},\: \
                        c_\mathrm{nlo}] \\
                        & P_{\delta\delta}^\mathrm{1\mbox{-}loop} \
                        \rightarrow b_1^2 \\
                        & P_{b_\mathrm{X}b_\mathrm{Y}} \rightarrow [b_1b_2, \
                        \: b_1\gamma_2,\: b_1\gamma_{21},\: \
                        b_2^2,\: b_2\gamma_2,\: \gamma_2^2,\: b_2,\: \
                        \gamma_2,\: \gamma_{21}] \\
                        & P_\mathrm{noise} \rightarrow [N_0/\bar{n},\: \
                        N_{20}/\bar{n},\: N_{22}/\bar{n}]
                    \end{flalign*}
        """
        b1 = self.params['b1']
        b2 = self.params['b2']
        g2 = self.params['g2']
        g21 = self.params['g21']
        c0 = self.params['c0'] if self.use_Mpc \
            else self.params['c0'] / self.params['h']**2
        c2 = self.params['c2'] if self.use_Mpc \
            else self.params['c2'] / self.params['h']**2
        c4 = self.params['c4'] if self.use_Mpc \
            else self.params['c4'] / self.params['h']**2
        cnlo = self.params['cnlo'] if self.use_Mpc \
            else self.params['cnlo'] / self.params['h']**4
        N0 = self.params['NP0'] if self.use_Mpc \
            else self.params['NP0'] / self.params['h']**3
        N20 = self.params['NP20'] if self.use_Mpc \
            else self.params['NP20'] / self.params['h']**5
        N22 = self.params['NP22'] if self.use_Mpc \
            else self.params['NP22'] / self.params['h']**5
        c6 = self.params['c6'] if self.use_Mpc \
            else self.params['c6'] / self.params['h']**2
        b1sq = b1**2

        return _xp_stack([b1sq, b1, _xp_ones_like(b1), c0, c2, c4,
                          b1sq*cnlo, b1*cnlo, cnlo, b1sq, b1*b2, b1*g2, b1*g21,
                          b2**2, b2*g2, g2**2, b2, g2, g21, N0/self.nbar,
                          N20/self.nbar, N22/self.nbar, c6])

    def _get_bias_coeff_for_Bisp_chi2_decomposition(self):
        r"""Get bias coefficients for the bispectrum :math:`\chi^2` tables.

        In order to speed up the evaluation of the likelihood, the total
        :math:`\chi^2` is factorised into separate contributions scaling with
        different combinations of the bias and shot-noise parameters (the
        latter are expressed in units of the sample mean number density
        :math:`\bar{n}`). This method returns such combinations in an array
        format.

        Returns
        -------
        params_comb: numpy.ndarray
            Combinations of bias and noise parameters that multiply each term
            of the factorisation of the total :math:`\chi^2` into individual
            terms.
        """
        b1 = self.params['b1']
        b2 = self.params['b2']
        g2 = self.params['g2']
        cnloB = self.params['cnloB']*self.params['f']**2
        MB0 = self.params['MB0']
        NB0 = self.params['NB0']
        NP0 = self.params['NP0']
        b1sq = b1**2

        if 'EFT' in self.model:
            params_comb = np.array([b1sq*b1, b1sq, b1, b1sq*b1*cnloB,
                                    b1sq*cnloB, b1*cnloB, b1sq*b2, b1*b2, b2,
                                    b1sq*b2*cnloB, b1*b2*cnloB, b2*cnloB,
                                    b1sq*g2, b1*g2, g2, b1sq*g2*cnloB,
                                    b1*g2*cnloB, g2*cnloB, np.ones_like(b1),
                                    cnloB, MB0*b1sq/self.nbar,
                                    (MB0+NP0)*b1/self.nbar, NP0/self.nbar,
                                    NB0/self.nbar**2])
        else:
            params_comb = np.array([b1sq*b1, b1sq, b1, b1sq*b2, b1*b2, b2,
                                    b1sq*g2, b1*g2, g2, np.ones_like(b1),
                                    MB0*b1sq/self.nbar, (MB0+NP0)*b1/self.nbar,
                                    NP0/self.nbar, NB0/self.nbar**2])

        return params_comb

    def _get_bias_coeff_for_AM(self, diagrams_to_marg):
        r"""Get bias coefficients for the analytical marginalization.

        Parameters
        ----------
        diagrams_to_marg: list
            List of tables that must be analytically marginalized.

        Returns
        -------
        params_comb: numpy.ndarray
            Combinations of bias and noise parameters that multiply each term
            of the factorisation of the total :math:`\chi^2` into individual
            terms.
        """
        b1 = self.params['b1']
        b1sq = b1**2
        h = np.ones_like(b1) if self.use_Mpc else self.params['h']
        h2 = h**2
        h4 = h**4
        #array([0.62469875, 0.56705006, 0.51262079, 0.5050584 , 0.43297989,0.40714599])

        s12 = self.params['s12']/self.sigma12_ref
        f= self.params['f']
        Aap = 1.0 / (self.params['q_tr']**2 * self.params['q_lo'])

        bias = {}
        if self.bias_basis == 'EggScoSmi':
            bias['P1L_b1g21'] = b1
            bias['P1L_g21'] = np.ones_like(b1)
        elif self.bias_basis == 'AssBauGre':
            bias['P1L_b1g21'] = -4.0/7.0 * b1
            bias['P1L_g21'] = -4.0/7.0 * np.ones_like(b1)
        elif self.bias_basis == 'DESI':
            bias['P1L_b1g21'] = -4.0/7.0 * b1
            bias['P1L_g21'] = -4.0/7.0 * np.ones_like(b1)
        elif self.bias_basis == 'AmiGleKok':
            bias['P1L_b1g21'] = -18.0/147.0 * b1
            bias['P1L_g21'] = -18.0/147.0 * np.ones_like(b1)
        bias['Pctr_c0'] = 1.0 / h2
        bias['Pctr_c2'] = 1.0 / h2
        bias['Pctr_c4'] = 1.0 / h2
        bias['Pctr_b1b1cnlo'] = b1sq / h4
        bias['Pctr_b1cnlo'] = b1 / h4
        bias['Pctr_cnlo'] = 1.0 / h4
        bias['Pnoise_NP0'] = 1.0 / (h*h2*self.nbar)
        bias['Pnoise_NP20'] = 1.0 / (h*h4*self.nbar)
        bias['Pnoise_NP22'] = 1.0 / (h*h4*self.nbar)
        bias['Pnoise_NP4'] = 1.0 / (h*h2*h4*self.nbar)
        if self.counterterm_basis == 'ClassPT':
            bias['Pctr_c2'] *= (2.0/3.0 * self.params['f'])
            bias['Pctr_c4'] *= (8.0/35.0 * self.params['f']**2)
            bias['Pctr_b1b1cnlo'] = -bias['Pctr_b1b1cnlo']
            bias['Pctr_b1cnlo'] = -bias['Pctr_b1cnlo']
            bias['Pctr_cnlo'] = -bias['Pctr_cnlo']
        if self.reparametrisation == 'TCM' or self.reparametrisation == 'TCMlinear':
            bias['P1L_b1g21'] /= (Aap * s12**4)
            bias['P1L_g21'] /= (Aap * s12**4)
            bias['Pctr_c0'] /= (Aap * s12**2)
            bias['Pctr_c2'] /= (Aap * s12**2)
            bias['Pctr_c4'] /= (Aap * s12**2)
            bias['Pctr_b1b1cnlo'] /= (Aap * s12**2)
            bias['Pctr_b1cnlo'] /= (Aap * s12**2)
            bias['Pctr_cnlo'] /= (Aap * s12**2)
            bias['Pnoise_NP0'] /= Aap
            bias['Pnoise_NP20'] /= Aap
            bias['Pnoise_NP22'] /= Aap
            bias['Pnoise_NP4'] /= Aap

        return np.array([bias[x] for x in diagrams_to_marg]).squeeze()

    def _eval_emulator(self, params, ell, de_model=None):
        r"""Evaluate the emulators for the different terms.

        Sets up the internal parameters of the class, and evaluate the
        emulators for the various ingredients of the model, that are then
        stored as class attributes.

        The list of emulated quantities comprises the linear power spectrum
        :math:`P_\mathrm{L}(k)`, the no-wiggle power spectrum
        :math:`P_\mathrm{nw}(k)`, the value of :math:`\sigma_{12}`, and all
        the integral tables consisting of ratios between individual
        contributions to the one-loop galaxy power spectrum and the linear one.
        For the `VDG_infty` model, an additional emulator is evaluated to
        obtain the value of the pairwise velocity dispersion, i.e.
        :math:`\sigma_\mathrm{v}`.

        Parameters
        ----------
        params: dict
            Dictionary containing the list of total model parameters which are
            internally used by the emulator. The keyword/value pairs of the
            dictionary specify the names and the values of the parameters,
            respectively.
        ell: list or numpy.ndarray
            Specific multipole order :math:`\ell`.
            Can be chosen from the list [0,2,4], whose entries correspond to
            monopole (:math:`\ell=0`), quadrupole (:math:`\ell=2`) and
            hexadecapole (:math:`\ell=4`).
        de_model: str, optional
            String that determines the dark energy equation of state. Can be
            chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`] to work with
            the standard cosmological parameters, or be left undefined to use
            only :math:`\sigma_{12}`. Defaults to **None**.
        """
        # Before _update_params: clear any stale JAX tracers from self.params.
        # After a jax.jit call, self.params holds DynamicJaxprTracers from the
        # completed trace.  If the *next* call is also JAX-traced (e.g. jax.grad),
        # those stale tracers silently enter the new computation graph the moment
        # any `!=` / arithmetic touches them, which JAX then rejects during
        # compilation with UnexpectedTracerError — even when the read is wrapped in
        # try/except (the comparison creates the graph node before np.any() raises).
        # Replacing stale tracers with numpy zeros is safe: _update_params or the
        # code below overwrites every entry it needs before reading it.
        if any(_is_jax(params.get(k)) for k in list(params.keys())[:1]):
            import jax.core as _jaxcore
            for _p, _v in list(self.params.items()):
                if isinstance(_v, _jaxcore.Tracer):
                    try:
                        self.params[_p] = np.zeros(_v.shape, dtype=np.float64)
                    except Exception:
                        self.params[_p] = np.zeros(1, dtype=np.float64)

        emu_params_updated = self._update_params(params, de_model=de_model)

        _use_jax = _is_jax(self.params['wc'])

        # The ratios only need to be re-emulated if the emulator inputs
        # changed or some of the requested multipoles are missing. Always on
        # the JAX path (fresh tracers), and if the cached ratios are JAX
        # arrays left by a previous JAX call.
        ratios_needed = _use_jax or self.Pk_lin is None \
            or emu_params_updated \
            or any(self.Pk_ratios.get(m) is None
                   or _is_jax(self.Pk_ratios[m]) for m in ell)

        # Selecting all the parameters needed for the shape emulator
        if _use_jax:
            import jax.numpy as jnp
            params_shape = _xp_stack(
                [self.params[p] for p in self.params_shape_list]).T  # (N, n_shape)
            params_shape = params_shape.at[:, 1].add(
                jnp.atleast_1d(jnp.asarray(self.params['wnu'])))
        else:
            params_shape = np.array(
                [self.params[p] for p in self.params_shape_list]).T
            # The second entry of the parameter list is wc
            params_shape[:, 1] += self.params['wnu']

        if _use_jax:
            import jax.numpy as jnp

        def _gp_predict(name, X):
            if _use_jax:
                return _jax_gp_predict(X, self._jax_gp[name])
            # not self.emu[name].predict(X): sklearn computes K_star @ alpha_, which cancels (see _gp_stable_arrays)
            return _gp_predict_stable(np.atleast_2d(X), self._np_gp[name])

        def _build_params(keys):
            if _use_jax:
                return _xp_stack([self.params[p] for p in keys]).T
            return np.array([self.params[p] for p in keys]).T

        if de_model is None:

            params_linear = _build_params(self.params_linear_list)
            params_all    = _build_params(self.params_list)

            if self.Pk_lin is None or emu_params_updated:

                if 'nonu' not in self.model:
                    linear_all = _gp_predict('linear', params_linear)
                    self.Pk_lin = self.training['LINEAR'].transform_inv(
                        linear_all[:,:self.nk], 'PL').T
                    self.Pk_nw = self.training['LINEAR'].transform_inv(
                        linear_all[:,self.nk:-1], 'PNW').T
                    if 'VDG_infty' in self.model:
                        sv_raw = self.training['LINEAR'].transform_inv(
                            linear_all[:,-1], 'sv').squeeze()
                        self.params['sv'] = (jnp.atleast_1d(sv_raw) if _use_jax
                                             else np.atleast_1d(sv_raw))
                        if not self.use_Mpc:
                            self.params['sv'] *= self.params['h']

                else:
                    shape_all = _gp_predict('shape', params_shape)
                    sigma12 = self.training['SHAPE'].transform_inv(
                        shape_all[:,-2], 's12').squeeze()
                    self.Pk_lin = self.training['SHAPE'].transform_inv(
                        shape_all[:,:self.nk], 'PL').T
                    self.Pk_nw = self.training['SHAPE'].transform_inv(
                        shape_all[:,self.nk:-2], 'PNW').T
                    self.Pk_lin = self.Pk_lin * (self.params['s12'] / sigma12)**2
                    self.Pk_nw  = self.Pk_nw  * (self.params['s12'] / sigma12)**2
                    if 'VDG_infty' in self.model:
                        sv_raw = self.training['SHAPE'].transform_inv(
                            shape_all[:,-1], 'sv').squeeze()
                        self.params['sv'] = (jnp.atleast_1d(sv_raw) if _use_jax
                                             else np.atleast_1d(sv_raw))
                        self.params['sv'] = (self.params['sv']
                                             * (self.params['s12'] / sigma12))
                        if not self.use_Mpc:
                            self.params['sv'] *= self.params['h']

            if ratios_needed:
                ratios_all = _gp_predict('ratios', params_all)
                for i, m in enumerate(ell):
                    self.Pk_ratios[m] = self.training['FULL'].transform_inv(
                        ratios_all[:,i*self.emu_output_length:(i+1)*self.emu_output_length], m).T
        else:

            if self.Pk_lin is None or emu_params_updated:

                shape_all = _gp_predict('shape', params_shape)

                if 'nonu' not in self.model:
                    sigma12 = (self.training['SHAPE'].transform_inv(
                                     shape_all, 's12').squeeze())
                else:
                    sigma12 = (
                        self.training['SHAPE'].transform_inv(shape_all[:,-2],
                        's12').squeeze())

                # compute growth factors corresponding to fiducial and target
                # parameters + growth rate
                Om0_fid = (self.params['wc'] + self.params['wb'] +
                           self.params['wnu']) / self.emu_LCDM_params['h']**2
                if _use_jax:
                    z_fid = float(np.squeeze(self.emu_LCDM_params['z']))
                    jcosmo_fid = JAXCosmology(Om0=Om0_fid, H0=100.0, de_model='lambda')
                    Dfid, _ = jcosmo_fid.growth_factor(z_fid, get_growth_rate=True)

                    Om0  = (self.params['wc'] + self.params['wb'] +
                            self.params['wnu']) / self.params['h']**2
                    z_tgt = float(np.squeeze(self.params['z']))
                    jcosmo = JAXCosmology(Om0=Om0, H0=100.0, Ok0=self.params['Ok'],
                                          de_model=de_model,
                                          w0=self.params['w0'], wa=self.params['wa'])
                    D, f  = jcosmo.growth_factor(z_tgt, get_growth_rate=True)

                    amplitude_scaling = (jnp.sqrt(self.params['As'] /
                                         self.emu_LCDM_params['As'])
                                         * D / Dfid)
                    self.params['s12'] = sigma12 * amplitude_scaling
                    self.params['f']   = f
                else:
                    H0_fid = 100.0 * self.emu_LCDM_params['h']
                    self.cosmo.update_cosmology(Om0=Om0_fid, H0=H0_fid)
                    Dfid = self.cosmo.growth_factor(self.emu_LCDM_params['z'])

                    Om0 = (self.params['wc'] + self.params['wb'] +
                           self.params['wnu']) / self.params['h']**2
                    H0  = 100.0 * self.params['h']
                    self.cosmo.update_cosmology(
                        Om0=Om0, H0=H0, Ok0=self.params['Ok'],
                        de_model=de_model, w0=self.params['w0'],
                        wa=self.params['wa'])
                    D, f = self.cosmo.growth_factor(self.params['z'],
                                                    get_growth_rate=True)

                    amplitude_scaling = np.sqrt(
                        self.params['As'] / self.emu_LCDM_params['As']) \
                        * np.diag(D) / np.squeeze(Dfid)
                    self.params['s12'] = sigma12 * amplitude_scaling
                    self.params['f']   = np.diag(f)

                for p in list(set(['s12', 'f']) & set(self.params_list)):
                    if p in self.params_ranges:
                        lo, hi = self.params_ranges[p]
                        if _use_jax:
                            # JAX path only: record out-of-range derived GP coordinates
                            # in _range_nan_factor for consumers to mask their outputs with
                            # (with clip, the values are then clipped below, so the GP /
                            # spline evaluation itself stays finite; without, extrapolated).
                            import jax.numpy as jnp
                            in_range = jnp.all((self.params[p] >= lo)
                                               & (self.params[p] <= hi))
                            factor = jnp.where(in_range, 1.0, jnp.nan)
                            self._range_nan_factor = (factor if self._range_nan_factor is None
                                                      else self._range_nan_factor * factor)
                        if self.clip:
                            self.params[p] = _xp_clip(self.params[p], lo, hi)

                if 'nonu' not in self.model:

                    params_linear = _build_params(self.params_linear_list)
                    linear_all = _gp_predict('linear', params_linear)
                    self.Pk_lin = self.training['LINEAR'].transform_inv(
                        linear_all[:,:self.nk], 'PL').T
                    self.Pk_nw = self.training['LINEAR'].transform_inv(
                        linear_all[:,self.nk:-1], 'PNW').T

                    if 'VDG_infty' in self.model:
                        sv_raw = self.training['LINEAR'].transform_inv(
                            linear_all[:,-1], 'sv').squeeze()
                        self.params['sv'] = (jnp.atleast_1d(sv_raw) if _use_jax
                                             else np.atleast_1d(sv_raw))
                        if not self.use_Mpc:
                            self.params['sv'] *= self.params['h']

                else:

                    self.Pk_lin = self.training['SHAPE'].transform_inv(
                        shape_all[:,:self.nk], 'PL').T
                    self.Pk_nw = self.training['SHAPE'].transform_inv(
                        shape_all[:,self.nk:-2], 'PNW').T
                    self.Pk_lin = self.Pk_lin * amplitude_scaling**2
                    self.Pk_nw  = self.Pk_nw  * amplitude_scaling**2

                    if 'VDG_infty' in self.model:
                        sv_raw = self.training['SHAPE'].transform_inv(
                            shape_all[:,-1], 'sv').squeeze()
                        self.params['sv'] = (jnp.atleast_1d(sv_raw) if _use_jax
                                             else np.atleast_1d(sv_raw))
                        self.params['sv'] = self.params['sv'] * amplitude_scaling
                        if not self.use_Mpc:
                            self.params['sv'] *= self.params['h']

            if ratios_needed:
                params_all = _build_params(self.params_list)
                ratios_all = _gp_predict('ratios', params_all)
                for i, m in enumerate(ell):
                    self.Pk_ratios[m] = self.training['FULL'].transform_inv(
                        ratios_all[:,i*self.emu_output_length:(i+1) \
                                   *self.emu_output_length], m).T

    def _rescale_params(self):
        if self.reparametrisation == 'TCM':
            Aap = 1.0 / (self.params['q_tr']**2 * self.params['q_lo'])
            #array([0.62469875, 0.56705006, 0.51262079, 0.5050584 , 0.43297989,0.40714599])
            s12 = self.params['s12']/self.sigma12_ref
            #np.array([0.62469875, 0.56705006, 0.51262079, 0.5050584 ,0.43297989,0.40714599])
            if self.bias_basis=='DESI':
                self.params['b1'] /= (np.sqrt(Aap) * s12)
                self.params['b2d'] /= (np.sqrt(Aap) * s12**2)
                self.params['bk2'] /= (np.sqrt(Aap) * s12**2)
                self.params['btd'] /= (Aap * s12**4)
                self.params['a0'] /= (Aap * s12**2)
                self.params['a2'] /= (Aap * s12**2)
                self.params['a4'] /= (Aap * s12**2)
                if 'EFT' in self.model:
                    self.params['cnlo'] /= (Aap * s12**2)
                self.params['SN0'] /= Aap
                self.params['SN20'] /= Aap
                self.params['SN22'] /= Aap
                self.params['SN4'] /= Aap
                self.params['NB0'] /= Aap**2
                self.params['MB0'] /= Aap
            else:
                self.params['b1'] /= (np.sqrt(Aap) * s12)
                self.params['b2'] /= (np.sqrt(Aap) * s12**2)
                self.params['g2'] /= (np.sqrt(Aap) * s12**2)
                self.params['g21'] /= (Aap * s12**4)
                self.params['c0'] /= (Aap * s12**2)
                self.params['c2'] /= (Aap * s12**2)
                self.params['c4'] /= (Aap * s12**2)
                self.params['c6'] /= (Aap * s12**2)
                if 'EFT' in self.model:
                    self.params['cnlo'] /= (Aap * s12**2)
                self.params['NP0'] /= Aap
                self.params['NP20'] /= Aap
                self.params['NP22'] /= Aap
                self.params['NP4'] /= Aap
                self.params['NB0'] /= Aap**2
                self.params['MB0'] /= Aap
            # Bispectrum counterterms, independent of the bias basis.
            self.params['cnloB'] /= (Aap**2 * s12**4)
            self.params['cB1'] /= (Aap * s12**2)
            self.params['cB2'] /= (Aap * s12**2)

    def _W_kurt(self, k, mu):
        r"""Large scale limit of the velocity difference generating function.

        Method used exclusively if the `VDG_infty` model is specified. In the
        large scale limit, :math:`r\rightarrow\infty`, the velocity
        difference generating function :math:`W_\mathrm{G}` becomes
        scale-independent, with a gaussian limit given by

        .. math::
            W_\infty(\lambda)=e^{-\lambda^2\sigma_\mathrm{v}^2},

        where :math:`\lambda=fk\mu`, and :math:`\sigma_\mathrm{v}` is the
        pairwise velocity dispersion. This method returns a modified version
        of the gaussian limit, which also allows for non-zero kurtosis of the
        pairwise velocity distribution,

        .. math::
            W_\infty(\lambda)=\frac{1}{\sqrt(1+a_\mathrm{vir}^2\lambda^2)}
            e^{-\frac{\lambda^2\sigma_\mathrm{v}^2}
            {1+a_\mathrm{vir}^2\lambda^2}},

        where :math:`a_\mathrm{vir}` is a free parameter of the model, that can
        be specified in the list of model parameters when instantiating or
        updating the class.

        Parameters
        ----------
        k: float
            Value of the wavemode :math:`k`.
        mu: float
            Value of the cosine :math:`\mu` of the angle between
            the pair separation and the line of sight.

        Returns
        -------
        Winfty: float
            Value of the pairwise velocity generating function in the large
            scale limit.
        """
        t1 = (self.params['f']*k*mu)**2
        t2 = 1.0 + t1*self.params['avir']**2
        if _is_jax(self.params['f']):
            import jax.numpy as jnp
            return 1.0/jnp.sqrt(t2)*jnp.exp(-t1*self.params['sv']**2/t2)
        return 1.0/np.sqrt(t2)*np.exp(-t1*self.params['sv']**2/t2)

    def get_kmu_products(self, tri, mu1, mu2, mu3):
        r"""Computes the products k1*mu1, k2*mu2, and k3*mu3.

        The method returns the products in a format needed for the computation
        of the bispectrum damping function. It also applies Alcock-Paczynski
        distortions to the wave modes and cosines.

        Parameters
        ----------
        tri: numpy.ndarray
            Wavemodes :math:`k_1`, :math:`k_2`, :math:`k_3`.
        mu1: numpy.ndarray
            Cosines of the angle between :math:`k_1` and the LOS.
        mu2: numpy.ndarray
            Cosines of the angle between :math:`k_2` and the LOS.
        mu3: numpy.ndarray
            Cosines of the angle between :math:`k_3` and the LOS.

        Returns
        -------
        kmu1: numpy.ndarray
            Product of k1 and mu1.
        kmu2: numpy.ndarray
            Product of k2 and mu2.
        kmu2: numpy.ndarray
            Product of k3 and mu3.
        """
        k1 = tri[:,0].reshape((-1,1))
        k2 = tri[:,1].reshape((-1,1))
        k3 = tri[:,2].reshape((-1,1))
        kmu1 = np.einsum("...,ab->ab...", 1.0/self.params['q_lo'],
                         np.outer(k1,mu1))
        kmu2 = np.einsum("...,ab->ab...", 1.0/self.params['q_lo'], k2*mu2)
        kmu3 = np.einsum("...,ab->ab...", 1.0/self.params['q_lo'], k3*mu3)
        return kmu1, kmu2, kmu3

    def _WB_kurt(self, tri, mu1, mu2, mu3):
        # including AP effect!
        k1 = tri[:,0].reshape((-1,1))
        k2 = tri[:,1].reshape((-1,1))
        k3 = tri[:,2].reshape((-1,1))
        lsq = 0.5 * np.einsum(
            "...,ab->ab...", (self.params['f']/self.params['q_lo'])**2,
            np.outer(k1,mu1)**2 + (k2*mu2)**2 + (k3*mu3)**2
        )
        t = 1.0 + lsq*self.params['avirB']**2
        return 1.0/np.sqrt(t**3) * np.exp(-lsq*self.params['sv']**2/t)

    def _W_Gaussian(self, k, mu, sigma_r):
        t = np.exp(-(k * mu * sigma_r)**2)
        return t

    def _W_Voigt(self, k, mu, sigma_r, gamma_r):
        kmu = k * mu
        t = np.exp(-(kmu * sigma_r)**2 - np.abs(kmu) * gamma_r)
        return t

    def _W_obs_syst(self, k, mu, z_error=None):
        r"""Observational systematics damping function.

        Damping function introduced by the currently available systematic
        effects, i.e. sample purity (scale-independent) and redshift
        uncertainty (scale-dependent).

        Parameters
        ----------
        k: float
            Value of the wavemode :math:`k`.
        mu: float
            Value of the cosine :math:`\mu` of the angle between
            the pair separation and the line of sight.

        Returns
        -------
        W_obs: np.ndarray
            Value of the observational systematics damping.
        """

        # if np.all(self.params['sigma_z'] == 0.0):
        #     t = np.ones_like(k)
        # else:
        #     sigma_r = self.cosmo.light_speed/self.H_fid * self.params['sigma_z']
        #     t = np.exp(-(k * mu * sigma_r)**2)

        t = _xp_ones_like(k)
        # loop over nparams_per_oi, oi (if given) and spec
        if isinstance(z_error, list):
            for z_error_type in self.z_error_types:
                ids = np.where(np.array(z_error) == z_error_type)[0]
                if len(ids) > 0:
                    if z_error_type == 'Gaussian':
                        k_sub = k[...,ids]
                        mu_sub = k[...,ids]
                        sigma_r = self.cosmo.light_speed/self.H_fid[ids] \
                                * self.params['sigma_z'][ids]
                        t[...,ids] = self._W_Gaussian(k_sub, mu_sub, sigma_r)
                    elif z_error_type == 'Voigt':
                        k_sub = k[...,ids]
                        mu_sub = k[...,ids]
                        sigma_r = self.cosmo.light_speed/self.H_fid[ids] \
                                * self.params['sigma_z'][ids]
                        gamma_r = self.cosmo.light_speed/self.H_fid[ids] \
                                * self.params['gamma_z'][ids]
                        t[...,ids] = self._W_Voigt(k_sub, mu_sub, sigma_r,
                                                    gamma_r)
        else:
            if z_error == 'Gaussian':
                t = self._W_Gaussian(k, mu, self.params['sigma_z'])
            elif z_error == 'Voigt':
                t = self._W_Voigt(k, mu, self.params['sigma_z'],
                                  self.params['gamma_z'])

        return t * (1.0 - self.params['f_out'])**2

    def PL(self, k, params, de_model=None):
        r"""Compute the linear power spectrum predictions.

        Evaluates the emulator calling **_eval_emulator**, and returns the
        linear power spectrum :math:`P_\mathrm{L}(k)` at the specified
        wavemodes.

        Parameters
        ----------
        k: float or numpy.ndarray
            Value of the requested wavemodes :math:`k`.
        params: dict
            Dictionary containing the list of total model parameters which are
            internally used by the emulator. The keyword/value pairs of the
            dictionary specify the names and the values of the parameters,
            respectively.
        de_model: str, optional
            String that determines the dark energy equation of state. Can be
            chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`] to work with
            the standard cosmological parameters, or be left undefined to use
            only :math:`\sigma_{12}`. Defaults to **None**.

        Returns
        -------
        PL: float or numpy.ndarray
            Linear power spectrum :math:`P_\mathrm{L}(k)` evaluated at the
            input wavemodes :math:`k`.
        """
        self._eval_emulator(params, ell=[], de_model=de_model)
        if not self.lin_spline_up_to_date:
            h = None if self.use_Mpc else self.params['h']
            self.PL_spline.build(self.k_table, self.Pk_lin, h=h)
            self.lin_spline_up_to_date = True
        PL = np.squeeze(self.PL_spline.eval(np.atleast_1d(k)))
        return PL

    def sigmaR(self, R, params, de_model):
        r"""Compute the rms density fluctuations within a given radius.

        Parameters
        ----------
        R: float or numpy.ndarray
            Value of the requested scale :math:`R`.
        params: dict
            Dictionary containing the list of total model parameters which are
            internally used by the emulator. The keyword/value pairs of the
            dictionary specify the names and the values of the parameters,
            respectively.
        de_model: str
            String that determines the dark energy equation of state. Can be
            chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`].

        Returns
        -------
        sigmaR: float or numpy.ndarray
            Rms density fluctuations at a scale :math:`R`.
        """
        PL_spline = Splines(use_Mpc=self.use_Mpc, ncol=0)
        self._eval_emulator(params, ell=[], de_model=de_model)
        h = None if self.use_Mpc else params['h']
        PL_spline.build(self.k_table, self.Pk_lin, h=h)
        def W(x):
            return 3.0 * (np.sin(x) - x*np.cos(x)) / x**3
        def integrand(x):
            return (x**2 * np.squeeze(PL_spline.eval(np.atleast_1d(x))) *
                    W(x*R)**2)
        return (np.sqrt(quad_vec(integrand, 1e-4, 5, limit=100)[0] /
                (2*np.pi**2)))

    def sigmaR_fixed(self, R, params, de_model, nk=2048, kmin=1e-4, kmax=5.0):
        r"""Rms density fluctuations within radius :math:`R`, on a fixed quadrature.

        Same integrand and spline path as :meth:`sigmaR`, but with a static log-spaced
        trapezoid rule instead of :func:`scipy.integrate.quad_vec`, so the result is
        JAX-traceable and differentiable when the emulator is evaluated with JAX inputs.
        :meth:`sigmaR` remains the reference; this is validated against it.

        Parameters
        ----------
        R: float
            Radius, in Mpc when ``use_Mpc`` else Mpc/h.
        params: dict
            Emulator parameters, as for :meth:`sigmaR`.
        de_model: str
            One of [`"lambda"`, `"w0"`, `"w0wa"`].
        nk: int
            Number of log-spaced quadrature points.
        kmin, kmax: float
            Integration range, matching :meth:`sigmaR`'s quad limits.

        Returns
        -------
        sigmaR: float or jax array
        """
        self._eval_emulator(params, ell=[], de_model=de_model)
        return self.sigmaR_from_pklin(R, self.Pk_lin, h=None if self.use_Mpc else params['h'],
                                      nk=nk, kmin=kmin, kmax=kmax)

    def sigmaR_from_pklin(self, R, pk_lin, h=None, nk=2048, kmin=1e-4, kmax=5.0):
        r"""Rms fluctuations at radius *R* from an already-computed linear P(k) on ``k_table``.

        Same fixed quadrature as :meth:`sigmaR_fixed`, but takes *pk_lin* directly, so a caller
        that has just evaluated the emulator does not pay for a second evaluation.
        JAX-traceable when *pk_lin* is a JAX array.
        """
        PL_spline = Splines(use_Mpc=self.use_Mpc, ncol=0)
        PL_spline.build(self.k_table, pk_lin, h=h)
        # eval_varx (not eval) is the one with a JAX branch, and it selects that branch from the
        # dtype of *x*, so x must match pk_lin: build() early-exits for JAX y, leaving the
        # numpy extrapolation attributes unset.
        use_jax = _is_jax(pk_lin)
        if use_jax:
            import jax.numpy as jnp
            xp = jnp
        else:
            xp = np
        x = np.geomspace(kmin, kmax, nk)
        xx = np.repeat(x[:, None], PL_spline.size_last, axis=1)
        pk = PL_spline.eval_varx(xp.asarray(xx) if use_jax else xx)
        pk = xp.squeeze(xp.reshape(xp.asarray(pk), (nk, -1))[:, 0])
        xR = x * R
        window = 3.0 * (xp.sin(xR) - xR * xp.cos(xR)) / xR**3
        integrand = x**2 * pk * window**2
        return xp.sqrt(xp.trapezoid(integrand, x) / (2.0 * np.pi**2))

    def Pnw(self, k, params, de_model=None):
        r"""Compute the no-wiggle power spectrum predictions.

        Evaluates the emulator calling **_eval_emulator**, and returns the
        no-wiggle power spectrum :math:`P_\mathrm{nw}(k)` at the specified
        wavemodes.

        Parameters
        ----------
        k: float or numpy.ndarray
            Value of the requested wavemodes :math:`k`.
        params: dict
            Dictionary containing the list of total model parameters which are
            internally used by the emulator. The keyword/value pairs of the
            dictionary specify the names and the values of the parameters,
            respectively.
        de_model: str, optional
            String that determines the dark energy equation of state. Can be
            chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`] to work with
            the standard cosmological parameters, or be left undefined to use
            only :math:`\sigma_{12}`. Defaults to **None**.

        Returns
        -------
        Pnw: float or numpy.ndarray
            No-wiggle power spectrum :math:`P_\mathrm{nw}(k)` evaluated at the
            input wavemodes :math:`k`.
        """
        self._eval_emulator(params, ell=[], de_model=de_model)
        if not self.nw_spline_up_to_date:
            h = None if self.use_Mpc else self.params['h']
            self.Pnw_spline.build(self.k_table, self.Pk_nw, h=h)
            self.nw_spline_up_to_date = True
        Pnw = np.squeeze(self.Pnw_spline.eval(np.atleast_1d(k)))
        return Pnw

    # TODO
    # def Pdw_2d(self, k, mu, params, de_model=None, ell_for_recon=None):
    #     r"""Compute the anisotropic leading order IR-resummed power spectrum.
    #
    #     Evaluates the emulator calling **_eval_emulator**, and returns the
    #     anisotropic leading order IR-resummed power spectrum
    #     :math:`P_\mathrm{IR-res}^\mathrm{LO}(k,\mu)`, defined as
    #
    #     .. math::
    #         P_\mathrm{IR-res}^\mathrm{LO}(k,\mu) = P_\mathrm{nw}(k) + \
    #         e^{-k^2\Sigma^2(f,\mu)}P_\mathrm{w}(k),
    #
    #     where :math:`P_\mathrm{nw}` and :math:`P_\mathrm{w}` are the no-wiggle
    #     and wiggle-only component of the linear matter power spectrum, and
    #     :math:`\Sigma(f,\mu)` is the anisotropic BAO damping factor due to
    #     infrared modes.
    #
    #     Notice how this function does not include the leading order Kaiser
    #     effect due to the impact of the velocity field on the amplitude of
    #     the power spectrum.
    #
    #     Parameters
    #     ----------
    #     k: float or numpy.ndarray
    #         Value of the requested wavemodes :math:`k`.
    #     mu: float or numpy.ndarray
    #         Value of the cosine :math:`\mu` of the angle between
    #         the pair separation and the line of sight.
    #     params: dict
    #         Dictionary containing the list of total model parameters which are
    #         internally used by the emulator. The keyword/value pairs of the
    #         dictionary specify the names and the values of the parameters,
    #         respectively.
    #     de_model: str, optional
    #         String that determines the dark energy equation of state. Can be
    #         chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`] to work with
    #         the standard cosmological parameters, or be left undefined to use
    #         only :math:`\sigma_{12}`. Defaults to **None**.
    #     ell_for_recon: list, optional
    #         List of :math:`\ell` values used for the reconstruction of the
    #         2d leading-order IR-resummed power spectrum. If **None**, all the
    #         even multipoles up to :math:`\ell=6` are used in the
    #         reconstruction. Defaults to **None**.
    #
    #     Returns
    #     -------
    #     Pdw_2d: numpy.ndarray
    #         Leading-order infrared resummed power spectrum
    #         :math:`P_\mathrm{IR-res}^\mathrm{LO}(k,\mu)` evaluated at the
    #         input wavemodes :math:`k` and angles :math:`\mu`.
    #     """
    #     if ell_for_recon is None:
    #         ell_for_recon = [0, 2, 4, 6] if not self.real_space else [0]
    #     ell_eval_emu = ell_for_recon.copy()
    #     if 6 in ell_eval_emu:
    #         ell_eval_emu.remove(6)
    #
    #     self._eval_emulator(params, ell=ell_eval_emu, de_model=de_model)
    #
    #     Pdw_ell = np.zeros([self.nk, len(ell_for_recon)])
    #     for i, ell in enumerate(ell_for_recon):
    #         if ell != 6:
    #             Pdw_ell[:, i] = self.Pk_ratios[ell][:self.nk]
    #         else:
    #             Pdw_ell[:, i] = self.P6[:, 0]
    #     Pdw_ell[:, :len(ell_eval_emu)] = (Pdw_ell[:, :len(ell_eval_emu)].T *
    #                                       self.Pk_lin).T
    #
    #     Pdw_spline = {}
    #     for i, ell in enumerate(ell_for_recon):
    #         if self.use_Mpc:
    #             Pdw_spline[ell] = UnivariateSpline(self.k_table, Pdw_ell[:, i],
    #                                                k=3, s=0)
    #         else:
    #             Pdw_spline[ell] = UnivariateSpline(
    #                 self.k_table/self.params['h'],
    #                 Pdw_ell[:, i]*self.params['h']**3,
    #                 k=3, s=0)
    #
    #     Pdw_2d = 0.0
    #     for ell in ell_for_recon:
    #         Pdw_2d += np.outer(Pdw_spline[ell](k), eval_legendre(ell, mu))
    #
    #     return Pdw_2d

    def Pdw(self, k, params, de_model=None, mu=0.0, ell_for_recon=None):
        r"""Compute the real space leading order IR-resummed power spectrum.

        Evaluates the emulator calling **_eval_emulator**, and returns the
        real space (:math:`\mu = 0`) leading order IR-resummed power spectrum
        :math:`P_\mathrm{IR-res}^\mathrm{LO}(k,\mu)`, defined as

        .. math::
            P_\mathrm{IR-res}^\mathrm{LO}(k,\mu) = P_\mathrm{nw}(k) + \
            e^{-k^2\Sigma^2(f,\mu)}P_\mathrm{w}(k),

        where :math:`P_\mathrm{nw}` and :math:`P_\mathrm{w}` are the no-wiggle
        and wiggle-only component of the linear matter power spectrum, and
        :math:`\Sigma(f,\mu)` is the anisotropic BAO damping factor due to
        infrared modes.

        Notice how this function does not include the leading order Kaiser
        effect due to the impact of the velocity field on the amplitude of
        the power spectrum.

        Parameters
        ----------
        k: float or numpy.ndarray
            Value of the requested wavemodes :math:`k`.
        mu: float or numpy.ndarray
            Value of the cosine :math:`\mu` of the angle between
            the pair separation and the line of sight.
        params: dict
            Dictionary containing the list of total model parameters which are
            internally used by the emulator. The keyword/value pairs of the
            dictionary specify the names and the values of the parameters,
            respectively.
        de_model: str, optional
            String that determines the dark energy equation of state. Can be
            chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`] to work with
            the standard cosmological parameters, or be left undefined to use
            only :math:`\sigma_{12}`. Defaults to **None**.
        ell_for_recon: list, optional
            List of :math:`\ell` values used for the reconstruction of the
            2d leading-order IR-resummed power spectrum. If **None**, all the
            even multipoles up to :math:`\ell=6` are used in the
            reconstruction. Defaults to **None**.

        Returns
        -------
        Pdw_2d: numpy.ndarray
            Leading-order infrared resummed power spectrum
            :math:`P_\mathrm{IR-res}^\mathrm{LO}(k,\mu)` evaluated at the
            input wavemodes :math:`k` and angles :math:`\mu`.
        """
        if ell_for_recon is None:
            ell_for_recon = [0, 2, 4, 6] if not self.real_space else [0]
        ell_eval_emu = ell_for_recon.copy()
        if 6 in ell_eval_emu:
            ell_eval_emu.remove(6)

        self._eval_emulator(params, ell=ell_eval_emu, de_model=de_model)

        # The spline also depends on mu and ell_for_recon
        dw_key = (np.atleast_1d(mu).astype(float), tuple(ell_for_recon))
        if self.dw_spline_up_to_date and (
                self._dw_spline_key is None
                or dw_key[1] != self._dw_spline_key[1]
                or not np.array_equal(dw_key[0], self._dw_spline_key[0])):
            self.dw_spline_up_to_date = False

        if not self.dw_spline_up_to_date:
            Pdw = np.einsum("abc,b", self._Pdw_ell_ktable(ell_for_recon),
                            eval_legendre.outer(ell_for_recon, mu))

            self.Pdw_spline.build(self.k_table, Pdw, h=self.params['h'])
            self.dw_spline_up_to_date = True
            self._dw_spline_key = dw_key

        Pdw = np.squeeze(self.Pdw_spline.eval(k))
        return Pdw

    def _Pdw_ell_ktable(self, ell_for_recon):
        r"""Multipoles of :math:`P_\mathrm{IR-res}^\mathrm{LO}(k,\mu)` at
        the training wavemodes, shape (nk, len(ell_for_recon), nparams).
        Assumes the emulator has already been evaluated (see **Pdw**).

        Works on both paths: a JAX array is returned if the emulator outputs
        are JAX arrays (see **_jax_Pdw_ppoly_table**)."""
        cols = []
        for ell in ell_for_recon:
            if ell != 6:
                cols.append(self.Pk_ratios[ell][:self.nk] * self.Pk_lin)
            else:
                cols.append(np.broadcast_to(
                    np.asarray(self.P6[:, 0, None], dtype=float),
                    (self.nk, self.nparams)))
        if _is_jax(self.Pk_lin):
            import jax.numpy as jnp
            return jnp.stack([jnp.asarray(c) for c in cols], axis=1)
        return np.stack(cols, axis=1)

    @staticmethod
    def _Pdw_mu2_matrix(ell_for_recon):
        r"""Matrix ``A[l, n]`` of the coefficients of :math:`\mu^{2n}` in
        :math:`\mathcal{L}_\ell(\mu)`, for the :math:`\ell` in
        **ell_for_recon**, so that :math:`P(k,\mu) = \sum_n c_n(k)\,
        \mu^{2n}` with :math:`c_n = \sum_\ell P_\ell A_{\ell n}`."""
        nmu2 = max(ell_for_recon)//2 + 1
        A = np.zeros((len(ell_for_recon), nmu2))
        for i, ell in enumerate(ell_for_recon):
            A[i, :ell//2 + 1] = np.polynomial.legendre.leg2poly(
                np.eye(ell + 1)[ell])[::2]
        return A

    def _Pdw_mu_ppoly_table(self, ell_for_recon):
        r"""Spline table of :math:`P_\mathrm{IR-res}^\mathrm{LO}(k,\mu)`
        as a polynomial in :math:`\mu^2`, for the numerical bispectrum with
        a per-leg :math:`\mu` (see **change_Pdw_mu**).

        Writing :math:`P(k,\mu) = \sum_\ell P_\ell(k)\mathcal{L}_\ell(\mu)
        = \sum_n c_n(k)\,\mu^{2n}`, each :math:`c_n` is splined on the
        same knots as **Pdw_spline**, so a single segment lookup serves all
        of them. The power-law tails are kept for :math:`c_0` only: outside
        the k-table the BAO wiggles are either undamped or fully damped, so
        the :math:`\mu` dependence vanishes there.

        Returns the dict of :meth:`Splines.ppoly_table`, with ``coeffs``
        reshaped to (4, nseg, nmu2, nparams), and ``tails`` and ``scale``
        restricted to :math:`c_0`. Numpy path only; its JAX counterpart is
        **_jax_Pdw_ppoly_table**.
        """
        dw_key = tuple(ell_for_recon)
        if not self.dwmu_spline_up_to_date or dw_key != self._dwmu_spline_key:
            A = self._Pdw_mu2_matrix(ell_for_recon)
            nmu2 = A.shape[1]
            c = np.einsum("alm,ln->anm", self._Pdw_ell_ktable(ell_for_recon),
                          A)
            h = np.tile(np.broadcast_to(self.params['h'], self.nparams),
                        nmu2)
            self.Pdw_mu_spline.build(
                self.k_table, c.reshape(self.nk, nmu2*self.nparams), h=h)
            t = dict(self.Pdw_mu_spline.ppoly_table())
            nseg = t['coeffs'].shape[1]
            t['coeffs'] = np.ascontiguousarray(
                t['coeffs'].reshape(4, nseg, nmu2, self.nparams))
            t['tails'] = np.ascontiguousarray(t['tails'][:, :self.nparams])
            t['scale'] = np.ascontiguousarray(t['scale'][:self.nparams])
            self._dwmu_table = t
            self.dwmu_spline_up_to_date = True
            self._dwmu_spline_key = dw_key
        return self._dwmu_table

    def _Pctr_c6_table(self, ell):
        r"""Build the :math:`\ell=6` Legendre counterterm table.

        Returns the multipoles of
        :math:`-2k^2\mathcal{L}_6(\mu)P_\mathrm{IR}(k,\mu)`, i.e. the
        analogue of `Pctr_c0`, `Pctr_c2` and `Pctr_c4` for :math:`\ell=6`. It
        is not emulated, but obtained from the :math:`\mu^6` moment carried by
        `Pctr_b1cnlo` (:math:`2k^4f^5\mu^6P_\mathrm{IR}`), using

        .. math::
            \mathcal{L}_6 = \frac{231}{16}\left[\mu^6 - \frac{1}{7}
            \mathcal{L}_0 - \frac{10}{21}\mathcal{L}_2 - \frac{24}{77}
            \mathcal{L}_4\right].

        The octopole is taken from the fixed-shape :math:`P_6` table, where
        the :math:`\ell=6` components of `Pctr_c0`, `Pctr_c2` and `Pctr_c4`
        are not available (they only arise from the anisotropic IR damping
        and are neglected).

        Works on both paths: a JAX array is returned if the emulator outputs
        are JAX arrays.

        Parameters
        ----------
        ell: list
            Multipoles at which to evaluate the table.

        Returns
        -------
        Pc6: numpy.ndarray
            Table with shape (nk, len(ell), nparams), on the internal
            :math:`k` grid and in :math:`\mathrm{Mpc}` units.
        """
        k2 = (self.k_table**2)[:, None]
        f = self.params['f']
        cols = []
        for m in ell:
            if m != 6:
                R = lambda n: self.Pk_ratios[m][n*self.nk:(n+1)*self.nk]
                cols.append(231.0/16.0 * self.Pk_lin * (
                    -R(7) / (k2 * f**5) - R(3)/7.0 - 10.0/21.0 * R(4)
                    - 24.0/77.0 * R(5)))
            else:
                s12ratio = (self.params['s12']/self.s12_for_P6)**2
                cols.append(-231.0/16.0 * self.P6[:, 26, None] * s12ratio
                            / k2)
        if _is_jax(self.Pk_lin):
            import jax.numpy as jnp
            return jnp.stack([jnp.broadcast_to(c, (self.nk, self.nparams))
                              for c in cols], axis=1)
        return np.stack([np.broadcast_to(c, (self.nk, self.nparams))
                         for c in cols], axis=1)

    def _Pnoise_NP4_table(self, ell):
        r"""Build the multipoles of the :math:`k^4\mu^4` shot-noise term.

        Uses :math:`\mu^4 = \mathcal{L}_0/5 + 4\mathcal{L}_2/7 +
        8\mathcal{L}_4/35`, so the multipoles are exact for :math:`\ell\le4`
        and vanish for :math:`\ell=6`. As for the other noise tables, the
        :math:`1/\bar{n}` factor is not included.

        Parameters
        ----------
        ell: list
            Multipoles at which to evaluate the table.

        Returns
        -------
        PN4: numpy.ndarray
            Table with shape (nk, len(ell), nparams), on the internal
            :math:`k` grid and in :math:`\mathrm{Mpc}` units.
        """
        coeff = {0: 1.0/5.0, 2: 4.0/7.0, 4: 8.0/35.0}
        PN4 = np.zeros([self.nk, len(ell), self.nparams])
        for i, m in enumerate(ell):
            if m in coeff:
                PN4[:, i] = (coeff[m] * self.k_table**4)[:, None]
        return PN4

    def _Pell_fid_ktable(self, params, ell, de_model=None):
        r"""Compute the power spectrum multipoles at the training wavemodes.

        Returns the specified multipole at a fixed :math:`k` grid
        corresponding to the wavemodes used to train the emulator (without
        the need to recur to a spline interpolation in :math:`k`). The output
        power spectrum multipole is not corrected for AP distortions. Used
        for validation purposes.

        Parameters
        ----------
        params: dict
            Dictionary containing the list of total model parameters which are
            internally used by the emulator. The keyword/value pairs of the
            dictionary specify the names and the values of the parameters,
            respectively.
        ell: int, list
            Specific multipole order :math:`\ell`.
            Can be chosen from the list [0,2,4,6], whose entries correspond to
            monopole (:math:`\ell=0`), quadrupole (:math:`\ell=2`),
            hexadecapole (:math:`\ell=4`) and octopole (:math:`\ell=6`).
        de_model: str, optional
            String that determines the dark energy equation of state. Can be
            chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`] to work with
            the standard cosmological parameters, or be left undefined to use
            only :math:`\sigma_{12}`. Defaults to **None**.

        Returns
        -------
        Pell: numpy.ndarray
            Power spectrum multipole of order :math:`\ell` at the fixed
            :math:`k` grid used for the training of the emulator.
        """
        ell = [ell] if not isinstance(ell, list) else ell

        bij = self._get_bias_coeff()
        _jax = _is_jax(self.Pk_lin)

        if _jax:
            import jax.numpy as jnp
            Pell_cols = []
            for i, m in enumerate(ell):
                if m != 6:
                    ratios_9 = jnp.moveaxis(
                        self.Pk_ratios[m][:9*self.nk].reshape(
                            (9, self.nk, self.nparams)) * self.Pk_lin, 0, 1)
                    ratios_10 = jnp.moveaxis(
                        self.Pk_ratios[m][9*self.nk:].reshape(
                            (10, self.nkloop, self.nparams))
                        * self.Pk_lin[(self.nk-self.nkloop):], 0, 1)
                    zeros_upper = jnp.zeros((self.nk - self.nkloop, 10, self.nparams))
                    Pk_bij = jnp.concatenate(
                        [ratios_9,
                         jnp.concatenate([zeros_upper, ratios_10], axis=0)],
                        axis=1)
                    Pell_cols.append(jnp.einsum("abc,bc->ac", Pk_bij, bij))
                else:
                    bij_for_P6 = self._get_bias_coeff_for_P6()
                    Pell_cols.append(jnp.einsum("ab,bc->ac", jnp.asarray(self.P6), bij_for_P6))
            Pell = jnp.stack(Pell_cols, axis=1)  # (nk, n_ell, N)
            # c6 is only non-zero in the DESIct basis or when passed
            # directly (static check: c6 may be a tracer)
            if self._c6_active:
                c6 = self.params['c6'] if self.use_Mpc \
                    else self.params['c6'] / self.params['h']**2
                Pell = Pell + self._Pctr_c6_table(ell) * c6
            return Pell
        else:
            Pell = np.zeros([self.nk, len(ell), self.nparams])
            for i, m in enumerate(ell):
                if m != 6:
                    Pk_bij = np.zeros([self.nk, self.n_diagrams, self.nparams])
                    Pk_bij[:, :9] = np.moveaxis(np.multiply(
                        self.Pk_ratios[m][:9*self.nk].reshape(
                            (9, self.nk, self.nparams)),
                        self.Pk_lin), 0, 1)
                    Pk_bij[(self.nk-self.nkloop):, 9:19] = np.moveaxis(np.multiply(
                        self.Pk_ratios[m][9*self.nk:].reshape(
                            (10, self.nkloop, self.nparams)),
                        self.Pk_lin[(self.nk-self.nkloop):]), 0, 1)
                    Pell[:, i] = np.einsum("abc,bc->ac", Pk_bij, bij)
                else:
                    bij_for_P6 = self._get_bias_coeff_for_P6()
                    Pell[:, i] = np.einsum("ab,bc->ac", self.P6, bij_for_P6)
            c6 = self.params['c6'] if self.use_Mpc \
                else self.params['c6'] / self.params['h']**2
            if np.any(c6 != 0):
                Pell += self._Pctr_c6_table(ell) * c6
            return Pell

    # TODO
    # def _Pell_quad(self, k, params, ell, de_model=None, binning=None,
    #               obs_id=None, q_tr_lo=None, W_damping=None,
    #               ell_for_recon=None):
    #     r"""Compute the power spectrum multipoles.
    #
    #     Main method to compute the galaxy power spectrum multipoles.
    #     Returns the specified multipole at the given wavemodes :math:`k`.
    #
    #     Parameters
    #     ----------
    #     k: float or list or numpy.ndarray
    #         Wavemodes :math:`k` at which to evaluate the multipoles. If a list
    #         is passed, it has to match the size of `ell`, and in that case
    #         each wavemode refer to a given multipole.
    #     params: dict
    #         Dictionary containing the list of total model parameters which are
    #         internally used by the emulator. The keyword/value pairs of the
    #         dictionary specify the names and the values of the parameters,
    #         respectively.
    #     ell: int or list
    #         Specific multipole order :math:`\ell`.
    #         Can be chosen from the list [0,2,4,6], whose entries correspond to
    #         monopole (:math:`\ell=0`), quadrupole (:math:`\ell=2`),
    #         hexadecapole (:math:`\ell=4`) and octopole (:math:`\ell=6`).
    #     de_model: str, optional
    #         String that determines the dark energy equation of state. Can be
    #         chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`] to work with
    #         the standard cosmological parameters, or be left undefined to use
    #         only :math:`\sigma_{12}`. Defaults to **None**.
    #     binning: dict, optional
    #
    #     obs_id: str, optional
    #         If not **None** the returned power spectrum will be convolved with
    #         a survey window function. In that case the string must be a valid
    #         data set identifier and the window function mixing matrix must
    #         have been loaded beforehand. Defaults to **None**.
    #     q_tr_lo: list or numpy.ndarray, optional
    #         List containing the user-provided AP parameters, in the form
    #         :math:`(q_\perp, q_\parallel)`. If provided, prevents
    #         computation from correct formulas (ratios of angular diameter
    #         distances and expansion factors wrt to the corresponding quantities
    #         of the fiducial cosmology). Defaults to **None**.
    #     W_damping: Callable[[float, float], float], optional
    #         Function returning the shape of the pairwise velocity generating
    #         function in the large scale limit, :math:`r\rightarrow\infty`. The
    #         function accepts two floats as arguments, corresponding to the
    #         wavemode :math:`k` and the cosinus of the angle between pair
    #         separation and line of sight :math:`\mu`, and returns a float. This
    #         function is used only with the **VDG_infty** model. If **None**, it
    #         uses the free kurtosis distribution defined by **_W_kurt**.
    #         Defaults to **None**.
    #     ell_for_recon: list, optional
    #         List of :math:`\ell` values used for the reconstruction of the
    #         2d leading-order IR-resummed power spectrum. If **None**, all the
    #         even multipoles up to :math:`\ell=6` are used in the
    #         reconstruction. Defaults to **None**.
    #
    #     Returns
    #     -------
    #     Pell_dict: dict
    #         Dictionary containing all the requested power spectrum multipoles
    #         of order :math:`\ell` at the specified :math:`k`.
    #     """
    #     if ell_for_recon is None:
    #         ell_for_recon = [0, 2, 4, 6] if not self.real_space else [0]
    #
    #     ell = [ell] if not isinstance(ell, list) else ell
    #
    #     if isinstance(k, list):
    #         if len(k) != len(ell):
    #             raise ValueError("If 'k' is given as a list, it must match the"
    #                              " length of 'ell'.")
    #         else:
    #             k_list = k
    #             k = np.unique(np.hstack(k_list))
    #     else:
    #         k_list = [k]*len(ell)
    #         k = np.unique(np.hstack(k_list))
    #
    #     use_effective_modes = False
    #     if binning is not None:
    #         if self.grid is None:
    #             self.grid = Grid(binning['kfun'], binning['dk'])
    #         else:
    #             self.grid.update(binning['kfun'], binning['dk'])
    #         self.grid.find_discrete_modes(k, **binning)
    #         if binning.get('effective') is not None:
    #             use_effective_modes = binning['effective']
    #             if use_effective_modes:
    #                 self.grid.compute_effective_modes(k, **binning)
    #
    #     keff = self.grid.keff if use_effective_modes else k
    #
    #     def P2d(q, mu):
    #         t = 0.0
    #         for m in ell_for_recon:
    #             t += eval_legendre(m, mu) * self.eval_Pell_spline(q, m)
    #         return t
    #
    #     def P2d_stoch(q, mu):
    #         t = self.params['NP0'] + q**2 * (self.params['NP20'] \
    #             + self.params['NP22']*eval_legendre(2,mu))
    #         return t/self.nbar
    #
    #     def damping_zerr(q, mu):
    #         sigma_r = \
    #             self.cosmo.light_speed / self.H_fid * self.params['sigma_z']
    #         t = np.exp(-(q * mu * sigma_r)**2)
    #         return t
    #
    #     if 'EFT' in self.model:
    #
    #         if binning is None or use_effective_modes:
    #             def integrand(mu):
    #                 mu2 = mu**2
    #                 APfac = np.sqrt(mu2/self.params['q_lo']**2 +
    #                                 (1.0 - mu2)/self.params['q_tr']**2)
    #                 kp = keff*APfac
    #                 mup = mu/self.params['q_lo']/APfac
    #                 P2d_tot = P2d(kp, mup) * damping_zerr(kp, mup) \
    #                     * (1.0 - self.params['f_out'])**2 + P2d_stoch(kp, mup)
    #                 return np.outer(P2d_tot, eval_legendre(ell, mu))
    #         else:
    #             def shell_average():
    #                 mu2 = self.grid.mu**2
    #                 APfac = np.sqrt(mu2/self.params['q_lo']**2 +
    #                                 (1.0 - mu2)/self.params['q_tr']**2)
    #                 kp = self.grid.k*APfac
    #                 mup = self.grid.mu/self.params['q_lo']/APfac
    #                 legendre = np.array([eval_legendre(l, self.grid.mu)
    #                                      for l in ell])
    #                 prod = (P2d(kp, mup) * damping_zerr(kp, mup)
    #                         * (1.0 - self.params['f_out'])**2
    #                         + P2d_stoch(kp, mup)) * legendre
    #                 avg = np.zeros([len(self.grid.nmodes)-1, len(ell)])
    #                 for i in range(len(self.grid.nmodes)-1):
    #                     n1 = self.grid.nmodes[i]
    #                     n2 = self.grid.nmodes[i+1]
    #                     avg[i] = np.average(prod[:,n1:n2], axis=1,
    #                                         weights=self.grid.weights[n1:n2])
    #                 return avg
    #
    #     elif 'VDG_infty' in self.model:
    #         if W_damping is None:
    #             W_damping = self._W_kurt
    #
    #         if binning is None or use_effective_modes:
    #             def integrand(mu):
    #                 mu2 = mu**2
    #                 APfac = np.sqrt(mu2/self.params['q_lo']**2 +
    #                                 (1.0 - mu2)/self.params['q_tr']**2)
    #                 kp = keff*APfac
    #                 mup = mu/self.params['q_lo']/APfac
    #                 P2d_damped = P2d(kp, mup) * W_damping(kp, mup)
    #                 P2d_tot = P2d_damped * damping_zerr(kp, mup) \
    #                     * (1.0 - self.params['f_out'])**2 + P2d_stoch(kp, mup)
    #                 return np.outer(P2d_tot, eval_legendre(ell, mu))
    #         else:
    #             def  shell_average():
    #                 mu2 = self.grid.mu**2
    #                 APfac = np.sqrt(mu2/self.params['q_lo']**2 +
    #                                 (1.0 - mu2)/self.params['q_tr']**2)
    #                 kp = self.grid.k*APfac
    #                 mup = self.grid.mu/self.params['q_lo']/APfac
    #                 legendre = np.array([eval_legendre(l, self.grid.mu)
    #                                      for l in ell])
    #                 P2d_damped = P2d(kp, mup) * W_damping(kp, mup)
    #                 prod = (P2d_damped * damping_zerr(kp, mup)
    #                         * (1.0 - self.params['f_out'])**2
    #                         + P2d_stoch(kp, mup)) * legendre
    #                 avg = np.zeros([len(self.grid.nmodes)-1, len(ell)])
    #                 for i in range(len(self.grid.nmodes)-1):
    #                     n1 = self.grid.nmodes[i]
    #                     n2 = self.grid.nmodes[i+1]
    #                     avg[i] = np.average(prod[:,n1:n2], axis=1,
    #                                         weights=self.grid.weights[n1:n2])
    #                 return avg
    #
    #     else:
    #         raise ValueError('Unsupported RSD model.')
    #
    #     if obs_id is None:
    #         params_updated = [params[p] != self.params[p] for p in
    #                           params.keys()]
    #         params_nonzero = [x for x in self.bias_params_list +
    #                           self.RSD_params_list +
    #                           self.obs_syst_params_list if self.params[x] != 0]
    #
    #         if (any(params_updated) or
    #                 any(p not in params.keys() for p in params_nonzero) or
    #                 not self.splines_up_to_date):
    #             Pell = self.Pell_fid_ktable(params, ell=ell_for_recon,
    #                                         de_model=de_model)
    #             for i, m in enumerate(ell_for_recon):
    #                 self.build_Pell_spline(Pell[:, i], m)
    #             self.splines_up_to_date = True
    #             # self.X_splines_up_to_date = {X: False for X in self.diagrams_all}
    #             # self.chi2_decomposition = None
    #
    #         self._update_AP_params(params, de_model=de_model,
    #                                q_tr_lo=q_tr_lo)
    #         q3 = self.params['q_tr']**2 * self.params['q_lo']
    #
    #         if binning is None or use_effective_modes:
    #             Pell_model = quad_vec(integrand, 0.0, 1.0)[0]
    #         else:
    #             Pell_model = shell_average()
    #         Pell_model *= (2.0*np.array(ell)+1.0) / q3
    #
    #         Pell_dict = {}
    #         for i, m in enumerate(ell):
    #             ids = np.intersect1d(k, k_list[i], return_indices=True)[1]
    #             Pell_dict['ell{}'.format(m)] = Pell_model[ids, i]
    #     else:
    #         mixing_matrix_exists = True
    #         try:
    #             self.data[obs_id].bins_mixing_matrix
    #         except AttributeError:
    #             mixing_matrix_exists = False
    #         try:
    #             self.data[obs_id].W_mixing_matrix
    #         except AttributeError:
    #             mixing_matrix_exists = False
    #         if mixing_matrix_exists:
    #             ell_for_mixing_matrix = [0,2,4] if not self.real_space else [0]
    #             Pell_model = self.Pell(
    #                 self.data[obs_id].bins_mixing_matrix_compressed,
    #                 params, ell_for_mixing_matrix, de_model, obs_id=None,
    #                 q_tr_lo=q_tr_lo, W_damping=W_damping,
    #                 ell_for_recon=ell_for_recon)
    #             Pell_list = []
    #             for l in ell_for_mixing_matrix:
    #                 spline = UnivariateSpline(
    #                     self.data[obs_id].bins_mixing_matrix_compressed,
    #                     Pell_model['ell{}'.format(l)], k=3, s=0)
    #                 Pell_list = np.hstack(
    #                     [Pell_list,
    #                      spline(self.data[obs_id].bins_mixing_matrix[1])])
    #             Pell_convolved = np.dot(self.data[obs_id].W_mixing_matrix,
    #                                     Pell_list)
    #             nb = len(self.data[obs_id].bins_mixing_matrix[0])
    #
    #             Pell_dict = {}
    #             if k.size != np.intersect1d(
    #                 k, self.data[obs_id].bins_mixing_matrix[0]).size:
    #                     for i, m in enumerate(ell):
    #                         spline = UnivariateSpline(
    #                             self.data[obs_id].bins_mixing_matrix[0],
    #                             Pell_convolved[int(m/2)*nb:(int(m/2)+1)*nb],
    #                             k=3, s=0)
    #                         Pell_dict['ell{}'.format(m)] = spline(k_list[i])
    #             else:
    #                 for i, m in enumerate(ell):
    #                     ids = np.intersect1d(
    #                         k_list[i],
    #                         self.data[obs_id].bins_mixing_matrix[0],
    #                         return_indices=True)[1]
    #                     Pell_dict['ell{}'.format(m)] = Pell_convolved[ids +
    #                         int(m/2)*nb]
    #         else:
    #             print('Warning! Bins for mixing matrix and/or mixing matrix '
    #                   'itself not provided. Returning unconvolved power '
    #                   'spectrum.')
    #             Pell_dict = self.Pell(k, params, ell, de_model, binning, None,
    #                                   q_tr_lo, W_damping, ell_for_recon)
    #
    #     return Pell_dict

    def P2d_nostoch(self, k, mu, params, de_model=None, ell_for_recon=None):
        r"""Compute the 2d anisotropic power spectrum including all
            contributions from coupling of density and velocity fields
            and counterterms. For the VDG model this does not include the
            analytical damping function.

        Parameters
        ----------
        k: float or numpy.ndarray
            Wavemodes :math:`k` at which to evaluate the multipoles. If a list
            is passed, it has to match the size of `ell`, and in that case
            each wavemode refer to a given multipole.
        mu: float or numpy.ndarray
            Cosinus of the angle between the pair separation and the line of
            sight.
        params: dict
            Dictionary containing the list of total model parameters which are
            internally used by the emulator. The keyword/value pairs of the
            dictionary specify the names and the values of the parameters,
            respectively.
        de_model: str, optional
            String that determines the dark energy equation of state. Can be
            chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`] to work with
            the standard cosmological parameters, or be left undefined to use
            only :math:`\sigma_{12}`. Defaults to **None**.
        ell_for_recon: list, optional
            List of :math:`\ell` values used for the reconstruction of the
            2d leading-order IR-resummed power spectrum. If **None**, all the
            even multipoles up to :math:`\ell=6` are used in the
            reconstruction. Defaults to **None**.

        Returns
        -------
        P2d_rsd: numpy.ndarray
            2d anisotropic power spectrum
        """
        if ell_for_recon is None:
            ell_for_recon = [0, 2, 4, 6] if not self.real_space else [0]
        ell_eval_emu = [0, 2, 4] if not self.real_space else [0]

        params_updated = [
            not np.array_equal(np.array(params[p]), self.params_check[p])
            for p in params.keys()
        ]
        params_nonzero = [x for x in self.bias_params_list +
                          self.RSD_params_list + self.obs_syst_params_list
                          if np.any(self.params_check[x] != 0)]
        diff_shape = np.any([np.array(params[p]).shape != self.params_check[p].shape
                             for p in params.keys()])

        if (np.any(params_updated) or
                np.any([p not in params.keys() for p in params_nonzero]) or
                not self.splines_up_to_date or diff_shape):
            self._eval_emulator(params, ell_eval_emu, de_model=de_model)
            #self._update_AP_params(params, de_model=de_model,
            #                       q_tr_lo=q_tr_lo, gamma_tr_lo=gamma_tr_lo)
            self._update_bias_params(params, include_RSD_params=True,
                                     include_obs_syst_params=True)
            Pell = self._Pell_fid_ktable(params, ell=ell_for_recon,
                                         de_model=de_model)
            h = None if self.use_Mpc else self.params['h']
            self.Pell_spline.build(self.k_table, Pell, h=h)
            self.splines_up_to_date = True

        t = np.einsum("...bcd,cbd->...bd", self.Pell_spline.eval_varx(k),
                      eval_legendre.outer(np.array(ell_for_recon),mu))

        return t

    def Pell(self, k, params, ell, de_model=None, binning=None, obs_id=None,
             q_tr_lo=None, gamma_tr_lo=None, W_damping=None, z_error=None,
             ell_for_recon=None, preserve_param_order=True,
             extra_damping=None):
        r"""Compute the power spectrum multipoles.

        Main method to compute the galaxy power spectrum multipoles.
        Returns the specified multipole at the given wavemodes :math:`k`.

        Parameters
        ----------
        k: float or list or numpy.ndarray
            Wavemodes :math:`k` at which to evaluate the multipoles. If a list
            is passed, it has to match the size of `ell`, and in that case
            each wavemode refer to a given multipole.
        params: dict
            Dictionary containing the list of total model parameters which are
            internally used by the emulator. The keyword/value pairs of the
            dictionary specify the names and the values of the parameters,
            respectively.
        ell: int or list
            Specific multipole order :math:`\ell`.
            Can be chosen from the list [0,2,4,6], whose entries correspond to
            monopole (:math:`\ell=0`), quadrupole (:math:`\ell=2`),
            hexadecapole (:math:`\ell=4`) and octopole (:math:`\ell=6`).
        de_model: str, optional
            String that determines the dark energy equation of state. Can be
            chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`] to work with
            the standard cosmological parameters, or be left undefined to use
            only :math:`\sigma_{12}`. Defaults to **None**.
        binning: dict, optional

        obs_id: str, optional
            If not **None** the returned power spectrum will be convolved with
            a survey window function. In that case the string must be a valid
            data set identifier and the window function mixing matrix must
            have been loaded beforehand. Defaults to **None**.
        q_tr_lo: list or numpy.ndarray, optional
            List containing the user-provided AP parameters, in the form
            :math:`(q_\perp, q_\parallel)`. If provided, prevents
            computation from correct formulas (ratios of angular diameter
            distances and expansion factors wrt to the corresponding quantities
            of the fiducial cosmology). Defaults to **None**.
        W_damping: Callable[[float, float], float], optional
            Function returning the shape of the pairwise velocity generating
            function in the large scale limit, :math:`r\rightarrow\infty`. The
            function accepts two floats as arguments, corresponding to the
            wavemode :math:`k` and the cosinus of the angle between pair
            separation and line of sight :math:`\mu`, and returns a float. This
            function is used only with the **VDG_infty** model. If **None**, it
            uses the free kurtosis distribution defined by **_W_kurt**.
            Defaults to **None**.
        ell_for_recon: list, optional
            List of :math:`\ell` values used for the reconstruction of the
            2d leading-order IR-resummed power spectrum. If **None**, all the
            even multipoles up to :math:`\ell=6` are used in the
            reconstruction. Defaults to **None**.
        extra_damping: Callable[[float], float], optional
            Extra multiplicative factor on the assembled :math:`P(k, \mu)`,
            called with the **observed** (pre-AP) product :math:`k\mu` in the
            units of *k*. Unlike **W_damping**, it is applied after the
            stochastic term has been added and for every model, so it damps
            the whole of what the estimator measures. Meant for effects that
            act on the observed coordinates rather than on the true ones ---
            residual redshift errors, for instance, whose line-of-sight
            displacement lives in the fiducial frame the catalogue was built
            in. Defaults to **None**, i.e. no extra factor.

        Returns
        -------
        Pell_dict: dict
            Dictionary containing all the requested power spectrum multipoles
            of order :math:`\ell` at the specified :math:`k`.
        """
        if ell_for_recon is None:
            ell_for_recon = [0, 2, 4, 6] if not self.real_space else [0]

        ell = [ell] if not isinstance(ell, list) else ell
        ell_eval_emu = ell_for_recon.copy()
        if 6 in ell_eval_emu:
            ell_eval_emu.remove(6)

        if isinstance(k, list):
            if len(k) != len(ell):
                raise ValueError("If 'k' is given as a list, it must match the "
                                 "length of 'ell'.")
            else:
                k_list = k
                k = np.unique(np.hstack(k_list))
        else:
            k_list = [k]*len(ell)
            k = np.unique(np.hstack(k_list))

        if obs_id is not None:
            obs_id = [obs_id] if not isinstance(obs_id, list) else obs_id

        use_effective_modes = False
        if binning is not None:
            if self.grid is None:
                self.grid = Grid(binning['kfun'], binning['dk'])
            else:
                self.grid.update(binning['kfun'], binning['dk'])
            self.grid.find_discrete_modes(k, **binning)
            if binning.get('effective') is not None:
                use_effective_modes = binning['effective']
                if use_effective_modes:
                    self.grid.compute_effective_modes(k, **binning)

        keff = self.grid.keff if use_effective_modes else k

        if 'EFT' in self.model or 'RS' in self.model:
            W_damping = self._W_obs_syst
        elif 'VDG_infty' in self.model:
            if W_damping is None:
                W_damping = lambda k, mu, z_error: \
                    self._W_kurt(k,mu) * self._W_obs_syst(k, mu, z_error)
        else:
            raise ValueError('Unsupported RSD model.')

        def P2d(q, mu):
            spline_val = self.Pell_spline.eval_varx(q)  # (..., ncol, N)
            if _is_jax(q):
                import jax.numpy as jnp
                leg = _jax_legendre_outer(ell_for_recon, mu)  # (n_ell, *mu.shape)
                t = jnp.einsum("...bcd,cbd->...bd", spline_val, leg)
            else:
                t = np.einsum("...bcd,cbd->...bd", spline_val,
                              eval_legendre.outer(np.array(ell_for_recon), mu))
            return t  # nk x nmu x N

        def P2d_stoch(q, mu):
            mu2_val = mu**2
            t = self.params['NP0'] + q**2 * (self.params['NP20']
                + self.params['NP22'] * (3.0*mu2_val - 1.0) / 2.0)
            # NP4 is only non-zero in the DESIct basis or when passed
            # directly (static check: NP4 may be a tracer)
            if self._NP4_active:
                t = t + self.params['NP4'] * q**4 * mu2_val**2
            return t/self.nbar  # nk x nmu x N

        def LOS_average_continuous():
            mu  = self.gl_x   # (nmu,) numpy
            mu2 = self.gl_x2  # (nmu,) numpy
            q_lo = self.params['q_lo']   # (N,)
            q_tr = self.params['q_tr']   # (N,)
            if _is_jax(q_lo):
                import jax.numpy as jnp
                APfac = jnp.sqrt(
                    mu2[:, None] / q_lo[None, :]**2
                    + (1.0 - mu2[:, None]) / q_tr[None, :]**2)   # (nmu, N)
                kp   = keff[:, None, None] * APfac[None, :, :]   # (nk, nmu, N)
                mup  = (mu[:, None] / q_lo[None, :]) / APfac     # (nmu, N)
                P2d_tot = P2d(kp, mup) * W_damping(kp, mup, z_error) + P2d_stoch(kp, mup)
                if extra_damping is not None:
                    # kp*mup = keff*mu/q_lo, so kp*mup*q_lo is the observed (pre-AP) k*mu
                    P2d_tot = P2d_tot * extra_damping(kp * mup * q_lo)
                legendre = eval_legendre.outer(ell, mu)           # (n_ell, nmu) numpy
                return 0.5 * jnp.einsum("abc,db,b->adc", P2d_tot,
                                        jnp.asarray(legendre),
                                        jnp.asarray(self.gl_weights))
            else:
                APfac = np.sqrt(
                    np.divide.outer(mu2, q_lo**2)
                    + np.divide.outer(1.0 - mu2, q_tr**2))
                kp   = np.multiply.outer(keff, APfac)
                mup  = np.divide.outer(mu, q_lo) / APfac
                P2d_tot = P2d(kp, mup) * W_damping(kp, mup, z_error) + P2d_stoch(kp, mup)
                if extra_damping is not None:
                    P2d_tot = P2d_tot * extra_damping(kp * mup * q_lo)
                legendre = eval_legendre.outer(ell, mu)
                return 0.5 * np.einsum("abc,db,b->adc", P2d_tot, legendre,
                                       self.gl_weights)  # nk x nell x N

        def LOS_average_discrete():
            APfac = np.sqrt(
                np.divide.outer(self.grid.mu2, self.params['q_lo']**2) \
                + np.divide.outer(1.0 - self.grid.mu2,
                                  self.params['q_tr']**2))
            kp = self.grid.k[:,None] * APfac
            mup = np.divide.outer(self.grid.mu, self.params['q_lo'])/APfac
            legendre = eval_legendre.outer(ell, self.grid.mu)
            P2d_tot = P2d(kp, mup) * W_damping(kp, mup, z_error) \
                      + P2d_stoch(kp, mup)
            if extra_damping is not None:
                P2d_tot = P2d_tot * extra_damping(
                    kp * mup * self.params['q_lo'])
            avg = np.add.reduceat(
                np.einsum("ab,bc,b->bac", legendre, P2d_tot,
                          self.grid.weights),
                self.grid.nmodes[:-1], axis=0)
            avg /= self.grid.weights_sum[:,None,None]
            return avg

        if obs_id is None:
            # JAX inputs always recompute (as in PX_ell): concrete JAX arrays
            # compare equal to the numpy values cached by a previous numpy
            # call, which would otherwise be returned as the JAX result
            if any(_is_jax(v) for v in params.values()):
                should_recompute = True
            else:
                try:
                    params_updated = [
                        not np.array_equal(np.array(params[p]), self.params_check[p])
                        for p in params.keys()
                    ]
                    params_nonzero = [x for x in self.bias_params_list +
                                      self.RSD_params_list + self.obs_syst_params_list +
                                      ['c6', 'NP4']
                                      if np.any(self.params_check[x] != 0)]
                    diff_shape = np.any(
                        [np.array(params[p]).shape != self.params_check[p].shape
                         for p in params.keys()])
                    # Also recompute if Pk_lin is a JAX array from a previous JAX call:
                    # the numpy path needs numpy Pk_lin so the spline is rebuilt correctly.
                    _pk_lin_is_jax = self.Pk_lin is not None and _is_jax(self.Pk_lin)
                    should_recompute = (np.any(params_updated) or
                                        np.any([p not in params.keys() for p in params_nonzero]) or
                                        not self.splines_up_to_date or diff_shape or _pk_lin_is_jax)
                except Exception:
                    should_recompute = True  # cannot compare with the cached values

            if should_recompute:
                self._eval_emulator(params, ell_eval_emu, de_model=de_model)
                self._update_AP_params(params, de_model=de_model,
                                       q_tr_lo=q_tr_lo, gamma_tr_lo=gamma_tr_lo)
                self._update_bias_params(params, include_RSD_params=True,
                                         include_obs_syst_params=True)
                Pell = self._Pell_fid_ktable(params, ell=ell_for_recon,
                                             de_model=de_model)
                h = None if self.use_Mpc else self.params['h']
                self.Pell_spline.build(self.k_table, Pell, h=h)
                self.splines_up_to_date = True

            q3 = self.params['q_tr']**2 * self.params['q_lo']

            if binning is None or use_effective_modes:
                Pell_model = LOS_average_continuous()
            else:
                Pell_model = LOS_average_discrete()

            if _is_jax(q3):
                import jax.numpy as jnp
                ell_factor = (2.0*np.asarray(ell) + 1.0)[:, None] / q3[None, :]
                Pell_model = Pell_model * ell_factor
            else:
                Pell_model *= np.divide.outer(2.0*np.array(ell)+1.0, q3)

            Pell_dict = {}
            for i, m in enumerate(ell):
                ids = np.intersect1d(k, k_list[i], return_indices=True)[1]
                Pell_dict['ell{}'.format(m)] = np.squeeze(Pell_model[ids, i])
        else:
            nobs = len(obs_id)
            if nobs > 1:
                obs_id_sorted = sorted([oi for oi in obs_id],
                                        key=lambda x: self.data[x].zeff)
                obs_id_use = reduce(lambda s1, s2: s1+'|'+s2, obs_id_sorted)
            else:
                obs_id_sorted = obs_id
                obs_id_use = obs_id[0]

            if gamma_tr_lo is None:
                params_eval, obs_id_use, inv_sorting, gamma_tr_lo, fractions, \
                    z_error, ireduc = self._match_params_with_obs_id(
                        params, obs_id_sorted, obs_id_use)
            else:
                params_eval, obs_id_use, inv_sorting, _, fractions, z_error, \
                    ireduc = self._match_params_with_obs_id(
                        params, obs_id_sorted, obs_id_use)

            if self.data[obs_id_use].mixing_matrix_exists:
                ell_for_mixing_matrix = [0,2,4] if not self.real_space else [0]
                Pell_model = self.Pell(
                    self.data[obs_id_use].bins_mixing_matrix_compressed,
                    params_eval, ell_for_mixing_matrix, de_model,
                    binning=None, obs_id=None, q_tr_lo=q_tr_lo,
                    gamma_tr_lo=gamma_tr_lo, W_damping=W_damping,
                    z_error=z_error, ell_for_recon=ell_for_recon,
                    extra_damping=extra_damping)
                Pell_list = np.stack([Pell_model[ell] for ell in Pell_model],
                                     axis=1)
                spline = make_interp_spline(
                    self.data[obs_id_use].bins_mixing_matrix_compressed,
                    Pell_list, axis=0)(
                        self.data[obs_id_use].bins_mixing_matrix[1])
                spline = spline.reshape((spline.shape[0]*spline.shape[1],) \
                                        + spline.shape[2:], order='F')

                # convolve with mixing matrix and add up interloper contributions
                if self.data[obs_id_use].composition is not None:
                    Pell_convolved = (self.data[obs_id_use].W_mixing_matrix \
                                      @ spline.T[...,None]).squeeze().T
                    if Pell_convolved.ndim > 1:
                        Pell_convolved = np.add.reduceat(Pell_convolved*fractions,
                                                         ireduc[:-1], axis=1)
                    else:
                        Pell_convolved *= fractions
                elif len(obs_id) > 1:
                    Pell_convolved = (self.data[obs_id_use].W_mixing_matrix \
                                      @ spline.T[...,None]).squeeze().T
                else:
                    Pell_convolved = self.data[obs_id_use].W_mixing_matrix \
                                     @ spline

                nb = len(self.data[obs_id_use].bins_mixing_matrix[0])
                Pell_dict = {}
                if k.size != np.intersect1d(
                        k, self.data[obs_id_use].bins_mixing_matrix[0]).size:
                    Pell_convolved = Pell_convolved.reshape(
                        (nb, len(ell_for_mixing_matrix),
                         Pell_convolved.shape[-1]), order='F')
                    ell_ids = (np.array(ell)/2).astype(np.int64)
                    spline = make_interp_spline(
                        self.data[obs_id_use].bins_mixing_matrix[0],
                        Pell_convolved[:,ell_ids], axis=0)(k)
                    for i, m in enumerate(ell):
                        ids = np.intersect1d(
                            k, k_list[i], return_indices=True)[1]
                        Pell_dict['ell{}'.format(m)] = np.squeeze(
                            spline[ids,i])
                else:
                    for i, m in enumerate(ell):
                        ids = np.intersect1d(
                            self.data[obs_id_use].bins_mixing_matrix[0],
                            k_list[i],
                            return_indices=True)[1]
                        Pell_dict['ell{}'.format(m)] = np.squeeze(
                            Pell_convolved[ids + int(m/2)*nb])
            else:
                # print('Warning! Bins for mixing matrix and/or mixing matrix '
                #       'itself not provided. Returning unconvolved power '
                #       'spectrum.')
                Pell_dict = self.Pell(k_list, params_eval, ell, de_model, binning,
                                      None, q_tr_lo, gamma_tr_lo, W_damping,
                                      ell_for_recon)
                # add up interloper contributions
                if self.data[obs_id_use].composition is not None:
                    for ell in Pell_dict:
                        if Pell_dict[ell].ndim > 1:
                            Pell_dict[ell] = np.squeeze(np.add.reduceat(
                                Pell_dict[ell]*fractions, ireduc[:-1], axis=1))
                        else:
                            Pell_dict[ell] *= fractions

            # in case obs_id was given unsorted, restore original sorting
            if preserve_param_order and len(inv_sorting) > 1:
                for ell in Pell_dict:
                    Pell_dict[ell] = Pell_dict[ell][...,inv_sorting]

        return Pell_dict

    # TODO
    # def _Pell_fixed_cosmo_boost(self, k, params, ell, de_model=None,
    #                             binning=None, obs_id=None, q_tr_lo=None,
    #                             W_damping=None, ell_for_recon=None):
    #     r"""Compute the power spectrum multipoles (fast for fixed cosmology).
    #
    #     Main method to compute the galaxy power spectrum multipoles.
    #     Returns the specified multipole at the given wavemodes :math:`k`.
    #     Differently from **Pell**, if the cosmology has not been varied from
    #     the last call, this method simply reconstruct the final multipoles by
    #     multiplying the stored model ingredients (which, at fixed cosmology
    #     are the same) by the new bias parameters.
    #
    #     Parameters
    #     ----------
    #     k: float or list or numpy.ndarray
    #         Wavemodes :math:`k` at which to evaluate the multipoles. If a list
    #         is passed, it has to match the size of `ell`, and in that case
    #         each wavemode refer to a given multipole.
    #     params: dict
    #         Dictionary containing the list of total model parameters which are
    #         internally used by the emulator. The keyword/value pairs of the
    #         dictionary specify the names and the values of the parameters,
    #         respectively.
    #     ell: int or list
    #         pecific multipole order :math:`\ell`.
    #         Can be chosen from the list [0,2,4,6], whose entries correspond to
    #         monopole (:math:`\ell=0`), quadrupole (:math:`\ell=2`),
    #         hexadecapole (:math:`\ell=4`) and octopole (:math:`\ell=6`).
    #     de_model: str, optional
    #         String that determines the dark energy equation of state. Can be
    #         chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`] to work with
    #         the standard cosmological parameters, or be left undefined to use
    #         only :math:`\sigma_{12}`. Defaults to **None**.
    #     binning: dict, optional
    #
    #     obs_id: str, optional
    #         If not **None** the returned power spectrum will be convolved with
    #         a survey window function. In that case the string must be a valid
    #         data set identifier and the window function mixing matrix must
    #         have been loaded beforehand. Defaults to **None**.
    #     q_tr_lo: list or numpy.ndarray, optional
    #         List containing the user-provided AP parameters, in the form
    #         :math:`(q_\perp, q_\parallel)`. If provided, prevents
    #         computation from correct formulas (ratios of angular diameter
    #         distances and expansion factors wrt to the corresponding quantities
    #         of the fiducial cosmology). Defaults to **None**.
    #     W_damping: Callable[[float, float], float], optional
    #         Function returning the shape of the pairwise velocity generating
    #         function in the large scale limit, :math:`r\rightarrow\infty`. The
    #         function accepts two floats as arguments, corresponding to the
    #         wavemode :math:`k` and the cosinus of the angle between pair
    #         separation and line of sight :math:`\mu`, and returns a float. This
    #         function is used only with the **VDG_infty** model. If **None**, it
    #         uses the free kurtosis distribution defined by **_W_kurt**.
    #         Defaults to **None**.
    #     ell_for_recon: list, optional
    #         List of :math:`\ell` values used for the reconstruction of the
    #         2d leading-order IR-resummed power spectrum. If **None**, all the
    #         even multipoles up to :math:`\ell=6` are used in the
    #         reconstruction. Defaults to **None**.
    #
    #     Returns
    #     -------
    #     Pell_dict: dict
    #         Dictionary containing all the requested power spectrum multipoles
    #         of order :math:`\ell` at the specified :math:`k`.
    #     """
    #     ell = [ell] if not isinstance(ell, list) else ell
    #
    #     if isinstance(k, list):
    #         if len(k) != len(ell):
    #             raise ValueError("If 'k' is given as a list, it must match the"
    #                              " length of 'ell'.")
    #         else:
    #             k_list = k
    #             k = np.unique(np.hstack(k_list))
    #     else:
    #         k_list = [k]*len(ell)
    #
    #     if de_model is None and self.use_Mpc:
    #         check_params = (self.params_list + self.RSD_params_list +
    #                         self.obs_syst_params_list)
    #     elif de_model is None and not self.use_Mpc:
    #         check_params = (self.params_list + ['h'] + self.RSD_params_list +
    #                         self.obs_syst_params_list)
    #     else:
    #         check_params = self.params_shape_list \
    #                        + self.de_model_params_list[de_model] \
    #                        + self.RSD_params_list + self.obs_syst_params_list
    #         if 'Ok' not in params:
    #             check_params.remove('Ok')
    #
    #     for p in self.RSD_params_list+self.obs_syst_params_list:
    #         if p not in params:
    #             check_params.remove(p)
    #
    #     if obs_id != self.X_obs_id:
    #         self.X_splines_up_to_date = {X: False for X in self.diagrams_all}
    #         self.X_obs_id = obs_id
    #
    #     if binning != self.X_binning:
    #         self.X_splines_up_to_date = {X: False for X in self.diagrams_all}
    #         self.X_binning = binning
    #
    #     if (any(params[p] != self.params[p] for p in check_params) or
    #             not all(self.X_splines_up_to_date.values())):
    #         self.PX_ell_list = {
    #             'ell{}'.format(m): np.zeros(
    #                 [k_list[i].shape[0], len(self.diagrams_all)])
    #             for i, m in enumerate(ell)}
    #         for i, X in enumerate(self.diagrams_all):
    #             PX_ell = self.PX_ell(k_list, params, ell, X, de_model=de_model,
    #                                  binning=self.X_binning,
    #                                  obs_id=self.X_obs_id,
    #                                  q_tr_lo=q_tr_lo,
    #                                  W_damping=W_damping,
    #                                  ell_for_recon=ell_for_recon)
    #             for m in PX_ell.keys():
    #                 self.PX_ell_list[m][:, i] = PX_ell[m]
    #
    #     for p in self.bias_params_list:
    #         if p in params.keys():
    #             self.params[p] = params[p]
    #         else:
    #             self.params[p] = 0.0
    #     # self.splines_up_to_date = False
    #     # self.dw_spline_up_to_date = False
    #     bX = self._get_bias_coeff_for_chi2_decomposition()
    #
    #     Pell_dict = {}
    #     for i, m in enumerate(ell):
    #         Pell_dict['ell{}'.format(m)] = np.dot(
    #             self.PX_ell_list['ell{}'.format(m)], bX)
    #
    #     return Pell_dict

    # TODO
    # def _PX(self, k, mu, params, X, de_model=None):
    #     r"""Compute the individual contribution X to the galaxy power spectrum.
    #
    #     Returns the individual anisotropic contribution X to the galaxy power
    #     spectrum :math:`P_\mathrm{gg}(k,\mu)`.
    #
    #     Parameters
    #     ----------
    #     k: float or list or numpy.ndarray
    #         Wavemodes :math:`k` at which to evaluate the X contribution.
    #     mu: float or list or numpy.ndarray
    #         Cosinus :math:`\mu` between the pair separation and the line of
    #         sight at which to evaluate the X contribution.
    #     params: dict
    #         Dictionary containing the list of total model parameters which are
    #         internally used by the emulator. The keyword/value pairs of the
    #         dictionary specify the names and the values of the parameters,
    #         respectively.
    #     X: str
    #         Identifier of the contribution to the galaxy power spectrum. Can
    #         be chosen from the list [`"P0L_b1b1"`, `"PNL_b1"`, `"PNL_id"`,
    #         `"Pctr_c0"`, `"Pctr_c2"`, `"Pctr_c4"`,
    #         `"Pctr_b1b1cnlo"`, `"Pctr_b1cnlo"`, `"Pctr_cnlo"`,
    #         `"P1L_b1b1"`, `"P1L_b1b2"`, `"P1L_b1g2"`, `"P1L_b1g21"`,
    #         `"P1L_b2b2"`, `"P1L_b2g2"`, `"P1L_g2g2"`, `"P1L_b2"`, `"P1L_g2"`,
    #         `"P1L_g21"`].
    #     de_model: str, optional
    #         String that determines the dark energy equation of state. Can be
    #         chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`] to work with
    #         the standard cosmological parameters, or be left undefined to use
    #         only :math:`\sigma_{12}`. Defaults to **None**.
    #
    #     Returns
    #     -------
    #     PX_2d: numpy.ndarray
    #         2-d array containing the X contribution to the galaxy power
    #         spectrum at the specified :math:`k` and :math:`\mu`.
    #     """
    #     ids = None
    #     for n, diagram in enumerate(self.diagrams_emulated):
    #         if diagram == X:
    #             if n < 9:
    #                 ids = [n*self.nk, (n+1)*self.nk]
    #             else:
    #                 ids = [9*self.nk + (n-9)*self.nkloop,
    #                        9*self.nk + (n-8)*self.nkloop]
    #
    #     if ids is not None:
    #         ell_for_recon = [0, 2, 4] if not self.real_space else [0]
    #         self._eval_emulator(params, ell=ell_for_recon, de_model=de_model)
    #
    #         PX_ell = np.zeros([self.nk, 3])
    #         for i, ell in enumerate(ell_for_recon):
    #             PX_ell[self.nk - (ids[1]-ids[0]):, i] = \
    #                 self.Pk_ratios[ell][ids[0]:ids[1]]
    #         PX_ell = (PX_ell.T*self.Pk_lin).T
    #
    #         PX_spline = {}
    #         for i, ell in enumerate(ell_for_recon):
    #             if self.use_Mpc:
    #                 PX_spline[ell] = UnivariateSpline(self.k_table,
    #                                                   PX_ell[:, i],
    #                                                   k=3, s=0)
    #             else:
    #                 PX_spline[ell] = UnivariateSpline(
    #                     self.k_table/self.params['h'],
    #                     PX_ell[:, i]*self.params['h']**3,
    #                     k=3, s=0)
    #
    #         PX_2d = 0.0
    #         for ell in ell_for_recon:
    #             PX_2d += np.outer(PX_spline[ell](k), eval_legendre(ell, mu))
    #     else:
    #         raise ValueError('{}: invalid identifier.'.format(X))
    #
    #     return PX_2d

    def PX_2d(self, k, mu, params, X_list, de_model=None, ell_for_recon=None):
        r"""Compute the 2d anisotropic power spectrum for a specific list
        of terms from X_list

        Parameters
        ----------
        k: float or numpy.ndarray
            Wavemodes :math:`k` at which to evaluate the multipoles. If a list
            is passed, it has to match the size of `ell`, and in that case
            each wavemode refer to a given multipole.
        mu: float or numpy.ndarray
            Cosinus of the angle between the pair separation and the line of
            sight.
        params: dict
            Dictionary containing the list of total model parameters which are
            internally used by the emulator. The keyword/value pairs of the
            dictionary specify the names and the values of the parameters,
            respectively.
        X_list: list
            Terms to be evaluated.
        de_model: str, optional
            String that determines the dark energy equation of state. Can be
            chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`] to work with
            the standard cosmological parameters, or be left undefined to use
            only :math:`\sigma_{12}`. Defaults to **None**.
        ell_for_recon: list, optional
            List of :math:`\ell` values used for the reconstruction of the
            2d leading-order IR-resummed power spectrum. If **None**, all the
            even multipoles up to :math:`\ell=6` are used in the
            reconstruction. Defaults to **None**.

        Returns
        -------
        P2d_rsd: numpy.ndarray
            2d anisotropic power spectrum
        """
        if ell_for_recon is None:
            ell_for_recon = [0, 2, 4, 6] if not self.real_space else [0]
        ell_eval_emu = ell_for_recon.copy()
        if 6 in ell_eval_emu:
            ell_eval_emu.remove(6)

        params_updated = [params[p] != self.params_check[p] for p in
                          params.keys()]
        params_nonzero = [x for x in self.bias_params_list +
                          self.RSD_params_list + self.obs_syst_params_list
                          if np.any(self.params_check[x] != 0)]

        if np.any(params_updated) \
                or np.any([p not in params.keys() for p in params_nonzero]):
            self._eval_emulator(params, ell=ell_eval_emu, de_model=de_model)
            self._update_bias_params(params, include_RSD_params=True,
                                     include_obs_syst_params=True)

        X_list = [X_list] if not isinstance(X_list, list) else X_list
        X0L_list = [t for t in X_list if not 'P1L' in t]
        X1L_list = [t for t in X_list if 'P1L' in t]
        X_grouped_list = [t for t in [X0L_list,X1L_list] if len(t) > 0]
        X_grouped_list_flat = [t for tt in X_grouped_list for t in tt]
        col_for_damping = [X_list.index(X) for X in X_list if 'Pnoise' not in X]
        ordering = [X_grouped_list_flat.index(x) for x in X_list]
        nXNL = np.insert(np.cumsum([len(t) for t in X_grouped_list]),0,0)
        for XNL_list in X_grouped_list:
            XNL = '|'.join(XNL_list)
            id_min = self.nk - self.nkloop if 'P1L' in XNL else 0
            if not XNL in self.PX_ell_spline:
                self.PX_ell_spline[XNL] = Splines(
                    use_Mpc=self.use_Mpc, ncol=(len(XNL_list),self.ncol),
                    id_min=id_min, crossover_check=True)
                self.X_splines_up_to_date[XNL] = False

        for XNL_list in X_grouped_list:
            XNL = '|'.join(XNL_list)
            if not self.X_splines_up_to_date[XNL]:
                PXNL_ell = np.zeros([self.nk, len(XNL_list),
                                     len(ell_for_recon), self.nparams])
                for nx, X_emu in enumerate(XNL_list):
                    if X_emu in self.diagrams_emulated:
                        for n, diagram in enumerate(self.diagrams_emulated):
                            if diagram == X_emu:
                                if n < 9:
                                    ids = [n*self.nk, (n+1)*self.nk]
                                else:
                                    ids = [9*self.nk + (n-9)*self.nkloop,
                                           9*self.nk + (n-8)*self.nkloop]
                        if X_emu in ['Pctr_c0', 'Pctr_c2', 'Pctr_c4']:
                            for i, m in enumerate(ell_eval_emu):
                                PXNL_ell[self.nk-(ids[1]-ids[0]):,nx,i] = \
                                    self.Pk_ratios[m][ids[0]:ids[1]]
                        else:
                            for i, m in enumerate(ell_for_recon):
                                if m != 6:
                                    PXNL_ell[self.nk-(ids[1]-ids[0]):,
                                           nx,i] = \
                                        self.Pk_ratios[m][ids[0]:ids[1]]
                                else:
                                    PXNL_ell[:, nx, i] = \
                                        self._PX_ell6_novir_noAP(X_emu)
                        PXNL_ell[:, nx, :len(ell_eval_emu)] = \
                            np.einsum("abc,ac->abc",
                                PXNL_ell[:, nx, :len(ell_eval_emu)],
                                self.Pk_lin)
                    elif X_emu == 'Pctr_c6':
                        PXNL_ell[:, nx] = self._Pctr_c6_table(ell_for_recon)
                    else:
                        if X_emu == 'Pnoise_NP0':
                            PXNL_ell[:, nx, 0] = \
                                np.ones_like(self.k_table)[:,None]
                        elif X_emu == 'Pnoise_NP20':
                            PXNL_ell[:, nx, 0] = (self.k_table**2)[:,None]
                        elif X_emu == 'Pnoise_NP22' \
                                and len(ell_for_recon) > 1:
                            if self.counterterm_basis in ['Comet', 'PBJ',
                                                          'DESIct']:
                                PXNL_ell[:, nx, 1] = (self.k_table**2)[:,None]
                            elif self.counterterm_basis == 'ClassPT':
                                PXNL_ell[:, nx, 0] = (1.0/3.0*self.k_table**2)[:,None]
                                PXNL_ell[:, nx, 1] = (2.0/3.0*self.k_table**2)[:,None]
                        elif X_emu == 'Pnoise_NP4':
                            PXNL_ell[:, nx] = self._Pnoise_NP4_table(
                                ell_for_recon)

                nk_safety = 15
                h = None if self.use_Mpc else self.params['h']
                self.PX_ell_spline[XNL].build(self.k_table[nk_safety:], PXNL_ell[nk_safety:], h=h)
                self.X_splines_up_to_date[XNL] = True

        PX2d = np.empty((len(X_list), *k.shape))
        for i, XNL_list in enumerate(X_grouped_list):
            XNL = '|'.join(XNL_list)
            n1 = nXNL[i]
            n2 = nXNL[i+1]
            PX2d[n1:n2] = np.einsum("...bacd,cbd->a...bd",
                self.PX_ell_spline[XNL].eval_varx(k),
                eval_legendre.outer(np.array(ell_for_recon), mu))
        PX2d = PX2d[ordering]

        return PX2d

    def _PX_ell6_novir_noAP(self, X):
        r"""Compute the individual contribution X to the octopole.

        Returns the individual contribution X to the octopole
        :math:`P_6(k)` of the training sample, multiplying it by the
        correspondent bias and growth coefficients.

        Parameters
        ----------
        X: str
            Identifier of the contribution to the octopole of the galaxy power
            spectrum. Can be chosen from the list [`"P0L_b1b1"`, `"PNL_b1"`,
            `"PNL_id"`, `"Pctr_b1b1cnlo"`, `"Pctr_b1cnlo"`,
            `"Pctr_cnlo"`, `"P1L_b1b1"`, `"P1L_b1b2"`, `"P1L_b1g2"`,
            `"P1L_b1g21"`, `"P1L_b2b2"`, `"P1L_b2g2"`, `"P1L_g2g2"`,
            `"P1L_b2"`, `"P1L_g2"`, `"P1L_g21"`].

        Returns
        -------
        P6X: numpy.ndarray
            Array containing the X contribution to the octopole :math:`P_6(k)`.
        """
        _use_jax = _is_jax(self.params['s12'])
        if _use_jax:
            import jax.numpy as jnp
            s12 = self.params['s12']
            f = self.params['f']
            ones_f = jnp.ones_like(f)
            def _P6s(col):  # (nk, 1) JAX
                return jnp.asarray(self.P6[:, col:col + 1])
            def _P6m(cols):  # (nk, len(cols)) JAX
                return jnp.asarray(self.P6[:, cols])
            def _stack(*args):  # (len(args), N) JAX
                return jnp.stack(list(args), axis=0)
        else:
            s12 = np.asarray(self.params['s12'])
            f = np.asarray(self.params['f'])
            ones_f = np.ones_like(f)
            def _P6s(col):
                return self.P6[:, col, None]
            def _P6m(cols):
                return self.P6[:, cols]
            def _stack(*args):
                return np.array(list(args))
        s12ratio = (s12 / self.s12_for_P6)**2
        s12ratio_sq = s12ratio**2
        if X == 'P0L_b1b1':
            P6X = _P6s(0) * s12ratio
        elif X == 'PNL_b1':
            P6X = _P6m([1, 6, 7, 8]) @ _stack(f*s12ratio, f*s12ratio_sq, f**2*s12ratio_sq, f**3*s12ratio_sq)
        elif X == 'PNL_id':
            f2 = f**2
            P6X = _P6m([2, 9, 10, 11]) @ _stack(f2*s12ratio, f2*s12ratio_sq, f*f2*s12ratio_sq, f2**2*s12ratio_sq)
        elif X == 'P1L_b1b1':
            P6X = (_P6m([3, 4, 5]) @ _stack(ones_f, f, f**2)) * s12ratio_sq
        elif X == 'P1L_b1b2':
            P6X = (_P6m([12, 13]) @ _stack(ones_f, f)) * s12ratio_sq
        elif X == 'P1L_b1g2':
            P6X = (_P6m([14, 15]) @ _stack(ones_f, f)) * s12ratio_sq
        elif X == 'P1L_b1g21':
            P6X = _P6s(16) * s12ratio_sq
        elif X == 'P1L_b2b2':
            P6X = _P6s(17) * s12ratio_sq
        elif X == 'P1L_b2g2':
            P6X = _P6s(18) * s12ratio_sq
        elif X == 'P1L_g2g2':
            P6X = _P6s(19) * s12ratio_sq
        elif X == 'P1L_b2':
            P6X = (_P6m([20, 21]) @ _stack(f, f**2)) * s12ratio_sq
        elif X == 'P1L_g2':
            P6X = (_P6m([22, 23]) @ _stack(f, f**2)) * s12ratio_sq
        elif X == 'P1L_g21':
            P6X = _P6s(24) * f * s12ratio_sq
        elif X == 'Pctr_b1b1cnlo':
            P6X = _P6s(25) * f**4 * s12ratio
        elif X == 'Pctr_b1cnlo':
            P6X = _P6s(26) * f**5 * s12ratio
        elif X == 'Pctr_cnlo':
            P6X = _P6s(27) * f**6 * s12ratio
        return P6X

    def PX_ell(self, k, params, ell, X_list, de_model=None, binning=None,
               obs_id=None, q_tr_lo=None, gamma_tr_lo=None, W_damping=None,
               z_error=None, ell_for_recon=None, preserve_param_order=True,
               extra_damping=None):
        r"""Get the individual contribution to the power spectrum multipoles.

        Computes the individual contribution X to the galaxy power spectrum
        multipoles. Returns the contribution to the specified multipole at the
        specified wavemodes :math:`k`.

        Parameters
        ----------
        k: float or list or numpy.ndarray
            Wavemodes :math:`k` at which to evaluate the multipoles. If a list
            is passed, it has to match the size of `ell`, and in that case
            each wavemode refer to a given multipole.
        params: dict
            Dictionary containing the li_st of total model parameters which are
            internally used by the emulator. The keyword/value pairs of the
            dictionary specify the names and the values of the parameters,
            respectively.
        ell: int or list
            pecific multipole order :math:`\ell`.
            Can be chosen from the list [0,2,4,6], whose entries correspond to
            monopole (:math:`\ell=0`), quadrupole (:math:`\ell=2`),
            hexadecapole (:math:`\ell=4`) and octopole (:math:`\ell=6`).
        X: str
            Identifier of the contribution to the galaxy power spectrum. Can
            be chosen from the list [`"P0L_b1b1"`, `"PNL_b1"`, `"PNL_id"`,
            `"Pctr_c0"`, `"Pctr_c2"`, `"Pctr_c4"`,
            `"Pctr_b1b1cnlo"`, `"Pctr_b1cnlo"`, `"Pctr_cnlo"`,
            `"P1L_b1b1"`, `"P1L_b1b2"`, `"P1L_b1g2"`, `"P1L_b1g21"`,
            `"P1L_b2b2"`, `"P1L_b2g2"`, `"P1L_g2g2"`, `"P1L_b2"`, `"P1L_g2"`,
            `"P1L_g21"`, `"Pnoise_NP0"`, `"Pnoise_NP20"`, `"Pnoise_NP22"`].
        de_model: str, optional
            String that determines the dark energy equation of state. Can be
            chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`] to work with
            the standard cosmological parameters, or be left undefined to use
            only :math:`\sigma_{12}`. Defaults to **None**.
        binning: dict, optional

        obs_id: str, optional
            If not **None** the returned power spectrum contribution will be
            convolved with a survey window function. In that case the string
            must be a valid data set identifier and the window function mixing
            matrix must have been loaded beforehand. Defaults to **None**.
        q_tr_lo: list or numpy.ndarray, optional
            List containing the user-provided AP parameters, in the form
            :math:`(q_\perp, q_\parallel)`. If provided, prevents
            computation from correct formulas (ratios of angular diameter
            distances and expansion factors wrt to the corresponding quantities
            of the fiducial cosmology). Defaults to **None**.
        W_damping: Callable[[float, float], float], optional
            Function returning the shape of the pairwise velocity generating
            function in the large scale limit, :math:`r\rightarrow\infty`. The
            function accepts two floats as arguments, corresponding to the
            wavemode :math:`k` and the cosinus of the angle between pair
            separation and line of sight :math:`\mu`, and returns a float. This
            function is used only with the **VDG_infty** model. If **None**, it
            uses the free kurtosis distribution defined by **_W_kurt**.
            Defaults to **None**.
        ell_for_recon: list, optional
            List of :math:`\ell` values used for the reconstruction of the
            2d leading-order IR-resummed power spectrum. If **None**, all the
            even multipoles up to :math:`\ell=6` are used in the
            reconstruction. Defaults to **None**.
        extra_damping: Callable[[float], float], optional
            Extra multiplicative factor on :math:`P(k, \mu)`, called with the
            **observed** (pre-AP) product :math:`k\mu`; see :meth:`Pell`. It
            multiplies *every* column, the **Pnoise** ones included, unlike
            **W_damping**, which skips them. Defaults to **None**.

        Returns
        -------
        PX_ell_dict: dict
            Dictionary containing the contributions to all the requested power
            spectrum multipoles of order :math:`\ell` at the specified
            :math:`k`.
        """
        if ell_for_recon is None:
            ell_for_recon = [0, 2, 4, 6] if not self.real_space else [0]
        ell_eval_emu = ell_for_recon.copy()
        if 6 in ell_eval_emu:
            ell_eval_emu.remove(6)

        ell = [ell] if not isinstance(ell, list) else ell

        if isinstance(k, list):
            if len(k) != len(ell):
                raise ValueError("If 'k' is given as a list, it must match the"
                                 " length of 'ell'.")
            else:
                k_list = k
                k = np.unique(np.hstack(k_list))
        else:
            k_list = [k]*len(ell)

        if obs_id is not None:
            obs_id = [obs_id] if not isinstance(obs_id, list) else obs_id

        use_effective_modes = False
        if binning is not None:
            if self.grid is None:
                self.grid = Grid(binning['kfun'], binning['dk'])
            else:
                self.grid.update(binning['kfun'], binning['dk'])
            self.grid.find_discrete_modes(k, **binning)
            if binning.get('effective') is not None:
                use_effective_modes = binning['effective']
                if use_effective_modes:
                    self.grid.compute_effective_modes(k, **binning)

        keff = self.grid.keff if use_effective_modes else k

        X_list = [X_list] if not isinstance(X_list, list) else X_list
        X0L_list = [t for t in X_list if not 'P1L' in t]
        X1L_list = [t for t in X_list if 'P1L' in t]
        X_grouped_list = [t for t in [X0L_list,X1L_list] if len(t) > 0]
        X_grouped_list_flat = [t for tt in X_grouped_list for t in tt]
        col_for_damping = {}
        for XNL_list in X_grouped_list:
            XNL = '|'.join(XNL_list)
            col_for_damping[XNL] = [XNL_list.index(x) for x \
                                    in XNL_list if not 'Pnoise' in x]
        ordering = [X_grouped_list_flat.index(x) for x in X_list]
        nXNL = np.insert(np.cumsum([len(t) for t in X_grouped_list]),0,0)
        for XNL_list in X_grouped_list:
            XNL = '|'.join(XNL_list)
            id_min = self.nk - self.nkloop if 'P1L' in XNL else 0
            if not XNL in self.PX_ell_spline:
                self.PX_ell_spline[XNL] = Splines(
                    use_Mpc=self.use_Mpc, ncol=(len(XNL_list),self.ncol),
                    id_min=id_min, crossover_check=True)
                self.X_splines_up_to_date[XNL] = False

        if 'EFT' in self.model or 'RS' in self.model:
            W_damping = self._W_obs_syst
        elif 'VDG_infty' in self.model:
            if W_damping is None:
                W_damping = lambda k, mu, z_error: \
                    self._W_kurt(k, mu) * self._W_obs_syst(k, mu, z_error)
        else:
            raise ValueError('Unsupported RSD model.')

        def P2d(XNL, q, mu):
            varx_result = self.PX_ell_spline[XNL].eval_varx(q)
            if _is_jax(varx_result):
                import jax.numpy as jnp
                legendre_mat = _jax_legendre_outer(np.array(ell_for_recon), mu)
                return jnp.einsum("...bacd,cbd->...abd", varx_result, legendre_mat)
            return np.einsum("...bacd,cbd->...abd", varx_result,
                             eval_legendre.outer(np.array(ell_for_recon), mu))

        def LOS_average_continuous(XNL):
            mu = self.gl_x
            mu2 = self.gl_x2
            q_lo = self.params['q_lo']
            q_tr = self.params['q_tr']
            if _is_jax(q_lo):
                import jax.numpy as jnp
                APfac = jnp.sqrt(mu2[:, None] / q_lo[None, :]**2
                                 + (1.0 - mu2[:, None]) / q_tr[None, :]**2)
                kp = keff[:, None, None] * APfac[None, :, :]
                mup = (mu[:, None] / q_lo[None, :]) / APfac
                P2d_tot = P2d(XNL, kp, mup)
                if col_for_damping[XNL]:
                    w_d = W_damping(kp, mup, z_error)
                    P2d_tot = P2d_tot.at[:, col_for_damping[XNL], :, :].set(
                        P2d_tot[:, col_for_damping[XNL], :, :] * w_d[:, None, :, :])
                if extra_damping is not None:
                    # every column, Pnoise included: it acts on the observed
                    # (pre-AP) coordinates, kp*mup*q_lo, not on the model
                    P2d_tot = P2d_tot * extra_damping(kp * mup * q_lo)[:, None, :, :]
                legendre = jnp.asarray(eval_legendre.outer(np.array(ell), np.array(mu)))
                return 0.5 * jnp.einsum("aebc,db,b->adec", P2d_tot, legendre,
                                        jnp.asarray(self.gl_weights))
            APfac = np.sqrt(
                np.divide.outer(mu2, q_lo**2) \
                + np.divide.outer(1.0 - mu2, q_tr**2))
            kp = np.multiply.outer(keff, APfac)
            mup = np.divide.outer(mu, q_lo) / APfac
            P2d_tot = P2d(XNL, kp, mup)
            P2d_tot[:, col_for_damping[XNL]] *= \
                W_damping(kp, mup, z_error)[:, None, ...]
            if extra_damping is not None:
                P2d_tot = P2d_tot * extra_damping(kp * mup * q_lo)[:, None, ...]
            legendre = eval_legendre.outer(ell, mu)
            return 0.5 * np.einsum("aebc,db,b->adec", P2d_tot, legendre,
                                   self.gl_weights) # nk x nell x nXNL x N

        def LOS_average_discrete(XNL):
            APfac = np.sqrt(
                np.divide.outer(self.grid.mu2, self.params['q_lo']**2) \
                + np.divide.outer(1.0 - self.grid.mu2,
                                  self.params['q_tr']**2))
            kp = self.grid.k[:,None] * APfac
            mup = np.divide.outer(self.grid.mu, self.params['q_lo'])/APfac
            legendre = eval_legendre.outer(ell, self.grid.mu)
            P2d_tot = P2d(XNL, kp, mup)
            P2d_tot[col_for_damping[XNL]] *= W_damping(kp, mup, z_error)
            if extra_damping is not None:
                P2d_tot = P2d_tot * extra_damping(
                    kp * mup * self.params['q_lo'])
            avg = np.add.reduceat(
                np.einsum("ab,dbc,b->badc", legendre, P2d_tot,
                          self.grid.weights),
                self.grid.nmodes[:-1], axis=0)
            avg /= self.grid.weights_sum[:,None,None,None]
            return avg # nk x nell x nXNL x N

        if obs_id is None:
            # For JAX inputs always recompute to avoid stale abstract tracers;
            # for numpy inputs use params_check comparison to skip if unchanged.
            _is_jax_input = _is_jax(params.get('wc', 0.0))
            if _is_jax_input:
                should_recompute_emu = True
            else:
                try:
                    params_updated = [
                        not np.array_equal(np.array(params[p]), self.params_check[p])
                        for p in params.keys()
                    ]
                    params_nonzero = [x for x in self.bias_params_list +
                                      self.RSD_params_list + self.obs_syst_params_list +
                                      ['c6', 'NP4']
                                      if np.any(self.params_check[x] != 0)]
                    # Also recompute if Pk_lin is a JAX array from a previous JAX call:
                    # the numpy path needs numpy Pk_lin to correctly set _use_jax_build=False.
                    _pk_lin_is_jax = self.Pk_lin is not None and _is_jax(self.Pk_lin)
                    should_recompute_emu = (np.any(params_updated) or
                                            np.any([p not in params.keys() for p in params_nonzero]) or
                                            _pk_lin_is_jax)
                except Exception:
                    should_recompute_emu = True

            if should_recompute_emu:
                self._eval_emulator(params, ell=ell_eval_emu, de_model=de_model)
                self._update_bias_params(params, include_RSD_params=True,
                                         include_obs_syst_params=True)

            _use_jax_build = self.Pk_lin is not None and _is_jax(self.Pk_lin)

            for XNL_list in X_grouped_list:
                XNL = '|'.join(XNL_list)
                # In JAX mode always rebuild to ensure fresh y_raw (no stale abstract tracers);
                # in numpy mode respect the cache.
                if _use_jax_build or not self.X_splines_up_to_date[XNL]:
                    if _use_jax_build:
                        import jax.numpy as jnp
                        PXNL_ell = jnp.zeros([self.nk, len(XNL_list),
                                              len(ell_for_recon), self.nparams])
                        for nx, X_emu in enumerate(XNL_list):
                            if X_emu in self.diagrams_emulated:
                                for n, diagram in enumerate(self.diagrams_emulated):
                                    if diagram == X_emu:
                                        if n < 9:
                                            ids = [n * self.nk, (n + 1) * self.nk]
                                        else:
                                            ids = [9 * self.nk + (n - 9) * self.nkloop,
                                                   9 * self.nk + (n - 8) * self.nkloop]
                                nk_slice = self.nk - (ids[1] - ids[0])
                                if X_emu in ['Pctr_c0', 'Pctr_c2', 'Pctr_c4']:
                                    for i, m in enumerate(ell_eval_emu):
                                        PXNL_ell = PXNL_ell.at[nk_slice:, nx, i, :].set(
                                            self.Pk_ratios[m][ids[0]:ids[1]])
                                else:
                                    for i, m in enumerate(ell_for_recon):
                                        if m != 6:
                                            PXNL_ell = PXNL_ell.at[nk_slice:, nx, i, :].set(
                                                self.Pk_ratios[m][ids[0]:ids[1]])
                                        else:
                                            PXNL_ell = PXNL_ell.at[:, nx, i, :].set(
                                                jnp.asarray(self._PX_ell6_novir_noAP(X_emu)))
                                new_emu = jnp.einsum(
                                    "abc,ac->abc",
                                    PXNL_ell[:, nx, :len(ell_eval_emu), :],
                                    self.Pk_lin)
                                PXNL_ell = PXNL_ell.at[:, nx, :len(ell_eval_emu), :].set(new_emu)
                            elif X_emu == 'Pctr_c6':
                                PXNL_ell = PXNL_ell.at[:, nx].set(
                                    self._Pctr_c6_table(ell_for_recon))
                            else:
                                k2 = jnp.asarray(self.k_table**2)[:, None]
                                if X_emu == 'Pnoise_NP0':
                                    PXNL_ell = PXNL_ell.at[:, nx, 0, :].set(
                                        jnp.broadcast_to(jnp.ones((self.nk, 1)), (self.nk, self.nparams)))
                                elif X_emu == 'Pnoise_NP20':
                                    PXNL_ell = PXNL_ell.at[:, nx, 0, :].set(
                                        jnp.broadcast_to(k2, (self.nk, self.nparams)))
                                elif X_emu == 'Pnoise_NP4':
                                    PXNL_ell = PXNL_ell.at[:, nx].set(
                                        jnp.asarray(self._Pnoise_NP4_table(
                                            ell_for_recon)))
                                elif X_emu == 'Pnoise_NP22' and len(ell_for_recon) > 1:
                                    if self.counterterm_basis in ['Comet', 'PBJ',
                                                                  'DESIct']:
                                        PXNL_ell = PXNL_ell.at[:, nx, 1, :].set(
                                            jnp.broadcast_to(k2, (self.nk, self.nparams)))
                                    elif self.counterterm_basis == 'ClassPT':
                                        PXNL_ell = PXNL_ell.at[:, nx, 0, :].set(
                                            jnp.broadcast_to(jnp.asarray(1.0 / 3.0 * self.k_table**2)[:, None],
                                                             (self.nk, self.nparams)))
                                        PXNL_ell = PXNL_ell.at[:, nx, 1, :].set(
                                            jnp.broadcast_to(jnp.asarray(2.0 / 3.0 * self.k_table**2)[:, None],
                                                             (self.nk, self.nparams)))
                    else:
                        PXNL_ell = np.zeros([self.nk, len(XNL_list),
                                             len(ell_for_recon), self.nparams])
                        for nx, X_emu in enumerate(XNL_list):
                            if X_emu in self.diagrams_emulated:
                                for n, diagram in enumerate(self.diagrams_emulated):
                                    if diagram == X_emu:
                                        if n < 9:
                                            ids = [n * self.nk, (n + 1) * self.nk]
                                        else:
                                            ids = [9 * self.nk + (n - 9) * self.nkloop,
                                                   9 * self.nk + (n - 8) * self.nkloop]
                                nk_slice = self.nk - (ids[1] - ids[0])
                                if X_emu in ['Pctr_c0', 'Pctr_c2', 'Pctr_c4']:
                                    for i, m in enumerate(ell_eval_emu):
                                        PXNL_ell[nk_slice:, nx, i] = \
                                            self.Pk_ratios[m][ids[0]:ids[1]]
                                else:
                                    for i, m in enumerate(ell_for_recon):
                                        if m != 6:
                                            PXNL_ell[nk_slice:, nx, i] = \
                                                self.Pk_ratios[m][ids[0]:ids[1]]
                                        else:
                                            PXNL_ell[:, nx, i] = \
                                                self._PX_ell6_novir_noAP(X_emu)
                                PXNL_ell[:, nx, :len(ell_eval_emu)] = \
                                    np.einsum(
                                        "abc,ac->abc",
                                        PXNL_ell[:, nx, :len(ell_eval_emu)],
                                        self.Pk_lin)
                            elif X_emu == 'Pctr_c6':
                                PXNL_ell[:, nx] = \
                                    self._Pctr_c6_table(ell_for_recon)
                            else:
                                if X_emu == 'Pnoise_NP0':
                                    PXNL_ell[:, nx, 0] = \
                                        np.ones_like(self.k_table)[:, None]
                                elif X_emu == 'Pnoise_NP20':
                                    PXNL_ell[:, nx, 0] = (self.k_table**2)[:, None]
                                elif X_emu == 'Pnoise_NP22' \
                                        and len(ell_for_recon) > 1:
                                    if self.counterterm_basis in ['Comet', 'PBJ',
                                                                  'DESIct']:
                                        PXNL_ell[:, nx, 1] = (self.k_table**2)[:, None]
                                    elif self.counterterm_basis == 'ClassPT':
                                        PXNL_ell[:, nx, 0] = (1.0 / 3.0 * self.k_table**2)[:, None]
                                        PXNL_ell[:, nx, 1] = (2.0 / 3.0 * self.k_table**2)[:, None]
                                elif X_emu == 'Pnoise_NP4':
                                    PXNL_ell[:, nx] = self._Pnoise_NP4_table(
                                        ell_for_recon)

                    nk_safety = 15
                    h = None if self.use_Mpc else self.params['h']
                    self.PX_ell_spline[XNL].build(self.k_table[nk_safety:],
                                                  PXNL_ell[nk_safety:], h=h)
                    if not _use_jax_build:
                        self.X_splines_up_to_date[XNL] = True

            self._update_AP_params(params, de_model=de_model,
                                   q_tr_lo=q_tr_lo, gamma_tr_lo=gamma_tr_lo)
            q3 = self.params['q_tr']**2 * self.params['q_lo']

            if _use_jax_build:
                import jax.numpy as jnp
                parts = []
                for i, XNL_list in enumerate(X_grouped_list):
                    XNL = '|'.join(XNL_list)
                    if binning is None or use_effective_modes:
                        parts.append(LOS_average_continuous(XNL))
                    else:
                        parts.append(LOS_average_discrete(XNL))
                PX_ell_model = jnp.concatenate(parts, axis=2)
                PX_ell_model = PX_ell_model[:, :, np.array(ordering), :]
                PX_ell_model = jnp.where(jnp.isfinite(PX_ell_model), PX_ell_model, 0.0)
                norm = (2.0 * jnp.array(ell, dtype=float) + 1.0)[:, None] / q3[None, :]
                PX_ell_model = PX_ell_model * norm[None, :, None, :]
                PX_ell_dict = {}
                for ell_idx, m in enumerate(ell):
                    ids = np.intersect1d(k, k_list[ell_idx], return_indices=True)[1]
                    PX_ell_dict['ell{}'.format(m)] = jnp.squeeze(PX_ell_model[ids, ell_idx])
            else:
                PX_ell_model = np.empty((len(keff), len(ell), len(X_list),
                                         self.nparams))
                for i, XNL_list in enumerate(X_grouped_list):
                    XNL = '|'.join(XNL_list)
                    n1 = nXNL[i]
                    n2 = nXNL[i+1]
                    if binning is None or use_effective_modes:
                        PX_ell_model[:,:,n1:n2] = LOS_average_continuous(XNL)
                    else:
                        PX_ell_model[:,:,n1:n2] = LOS_average_discrete(XNL)
                PX_ell_model = PX_ell_model[:,:,ordering,:]
                mask = ~np.isfinite(PX_ell_model)  # To remove presence of infs and nans
                PX_ell_model[mask] = 0.0           # To remove presence of infs and nans
                norm = np.divide.outer(2.0*np.array(ell)+1.0, q3)
                PX_ell_model *= norm[None,:,None,:]
                PX_ell_dict = {}
                for i, m in enumerate(ell):
                    ids = np.intersect1d(k, k_list[i], return_indices=True)[1]
                    PX_ell_dict['ell{}'.format(m)] = np.squeeze(PX_ell_model[ids, i])
        else:
            nobs = len(obs_id)
            if nobs > 1:
                obs_id_sorted = sorted([oi for oi in obs_id],
                                        key=lambda x: self.data[x].zeff)
                obs_id_use = reduce(lambda s1, s2: s1+'|'+s2, obs_id_sorted)
            else:
                obs_id_sorted = obs_id
                obs_id_use = obs_id[0]

            params_eval, obs_id_use, inv_sorting, gamma_tr_lo, \
                fractions, z_error, _, = self._match_params_with_obs_id(
                    params, obs_id_sorted, obs_id_use)

            if self.data[obs_id_use].mixing_matrix_exists:
                ell_for_mixing_matrix = [0,2,4] if not self.real_space else [0]
                PX_ell_model = self.PX_ell(
                    self.data[obs_id_use].bins_mixing_matrix_compressed,
                    params_eval, ell_for_mixing_matrix, X_list, de_model,
                    binning=None, obs_id=None, q_tr_lo=q_tr_lo,
                    gamma_tr_lo=gamma_tr_lo, W_damping=W_damping,
                    z_error=z_error, ell_for_recon=ell_for_recon)
                PX_ell_list = np.stack([PX_ell_model[ell]
                                        for ell in PX_ell_model],
                                       axis=1) # nk x nell x (nX) x (N)
                spline = make_interp_spline(
                    self.data[obs_id_use].bins_mixing_matrix_compressed,
                    PX_ell_list, axis=0)(
                        self.data[obs_id_use].bins_mixing_matrix[1])
                spline = spline.reshape((spline.shape[0]*spline.shape[1],) \
                                        + spline.shape[2:], order='F')

                nspec = 0 if self.data[obs_id_use].composition is None else \
                        len(self.data[obs_id_use].composition)

                if nobs > 1 or nspec > 1:
                    if len(X_list) > 1:
                        spline = np.moveaxis(spline, -1, 0)
                        PX_ell_convolved = np.moveaxis(
                            self.data[obs_id_use].W_mixing_matrix @ spline,
                            0, -1
                        )
                    else:
                        PX_ell_convolved = \
                            (self.data[obs_id_use].W_mixing_matrix \
                             @ spline.T[...,None]).squeeze().T
                else:
                    PX_ell_convolved = \
                        self.data[obs_id_use].W_mixing_matrix @ spline
                if nspec > 0:
                    PX_ell_convolved *= fractions
                nb = len(self.data[obs_id_use].bins_mixing_matrix[0])

                PX_ell_dict = {}
                if k.size != np.intersect1d(
                        k, self.data[obs_id_use].bins_mixing_matrix[0]).size:
                    PX_ell_convolved = PX_ell_convolved.reshape(
                        (nb, len(ell_for_mixing_matrix),) \
                         + PX_ell_convolved.shape[1:], order='F')
                    ell_ids = (np.array(ell)/2).astype(np.int64)
                    spline = make_interp_spline(
                        self.data[obs_id_use].bins_mixing_matrix[0],
                        PX_ell_convolved[:,ell_ids], axis=0)(k)
                    for i, m in enumerate(ell):
                        ids = np.intersect1d(
                            k, k_list[i], return_indices=True)[1]
                        PX_ell_dict['ell{}'.format(m)] = np.squeeze(
                            spline[ids,i])
                else:
                    for i, m in enumerate(ell):
                        ids = np.intersect1d(
                            self.data[obs_id_use].bins_mixing_matrix[0],
                            k_list[i],
                            return_indices=True)[1]
                        PX_ell_dict['ell{}'.format(m)] = np.squeeze(
                            PX_ell_convolved[ids + int(m/2)*nb])
            else:
                # print('Warning! Bins for mixing matrix and/or mixing matrix '
                #       'itself not provided. Returning unconvolved power '
                #       'spectrum.')
                PX_ell_dict = self.PX_ell(k_list, params_eval, ell, X_list, de_model,
                                          binning, None, q_tr_lo, gamma_tr_lo,
                                          W_damping, ell_for_recon)
                if self.data[obs_id_use].composition is not None:
                    for ell in PX_ell_dict:
                        PX_ell_dict[ell] *= fractions
            if preserve_param_order and len(inv_sorting) > 1:
                for ell in PX_ell_dict:
                    PX_ell_dict[ell] = PX_ell_dict[ell][...,inv_sorting]

        return PX_ell_dict

    def Bell(self, tri, params, ell, de_model=None, kfun=None, binning=None,
             q_tr_lo=None, W_damping=None, ell_for_recon=None, gl_deg=8,
             cnloB_mapping=None):
        ell = [ell] if not isinstance(ell, list) else ell
        if tri.ndim == 1:
            tri = tri[None,:]
        tri_sorted = np.flip(np.sort(tri, axis=1), axis=1)
        if np.any(tri != tri_sorted):
            tri = tri_sorted
            print('Warning. Triangle configurations sorted such that '
                  'k1 >= k2 >= k3.')
        if kfun is None:
            kfun = tri[1,0] - tri[0,0]
            print('Warning. kfun not specified. Using kfun = {}'.format(kfun))

        if 'VDG_infty' in self.model:
            if W_damping is None:
                W_damping = self._WB_kurt
        else:
            W_damping = None

        tri_has_changed, binning_has_changed = \
            self.Bisp.set_tri(tri, ell, kfun, gl_deg, binning)

        if binning:
            if de_model is None:
                print("Bispectrum binning option only supported for "
                      "`de_model = 'lambda'`, `'w0'`, or `'w0wa'`.")
                return
            tri_unique = self.Bisp.tri_eff_unique
            if len(np.atleast_1d(params['z'])) != self.Bisp.num_fiducials:
                num_fiducials_has_changed = True
            else:
                num_fiducials_has_changed = False
            do_binning_computation = tri_has_changed | binning_has_changed | \
                                     num_fiducials_has_changed
            if not binning.get('effective', False) and do_binning_computation:
                self.Bisp.set_fiducial_cosmology(params)
                Pdw_eff = self.Pdw(tri_unique, self.Bisp.fiducial_cosmology,
                                   de_model, 0.6, ell_for_recon)
                self.Bisp.init_Pdw_eff(Pdw_eff)
                if self.Bisp.generate_discrete_kernels:
                    # print('Recompute (binned) kernels!')
                    Pdw = np.swapaxes(np.array([
                        self.Pdw(self.Bisp.grid.kmu123[:,j],
                                 self.Bisp.fiducial_cosmology,
                                 de_model, 0.6, ell_for_recon)
                        for j in range(3)
                    ]), 0, 1)
                    self.Bisp.init_Pdw(Pdw, ell)
                    self.Bisp.compute_kernels_shell_average(max(ell))
                else:
                    # print('Load (binned) kernels!')
                    self.Bisp.load_kernels_shell_average()
        else:
            tri_unique = self.Bisp.tri_unique

        Pdw = self.Pdw(tri_unique, params, de_model=de_model, mu=0.6,
                       ell_for_recon=ell_for_recon)

        if self.real_space:
            neff = None
        else:
            # making sure neff is of size ntri_unique x nparams
            # this can be done more nicely for sure...
            neff = np.atleast_2d(
                np.einsum(
                    "ij,i...->i...", tri_unique[:,None],
                    np.squeeze(self.Pdw_spline.eval_derivative(tri_unique))/Pdw
                ).T
            ).T

        if binning and 'VDG_infty' in self.model:
            if cnloB_mapping is not None:
                coeff = cnloB_mapping(np.stack(
                    (self.params['avirB'],self.params['sv']),-1))
                self.params['cnloB'] = \
                    - (coeff*self.params['avirB']**self.Bisp.pow_ctr \
                       + 0.5*self.params['sv']**self.Bisp.pow_ctr)

        self._update_AP_params(params, de_model=de_model,
                               q_tr_lo=q_tr_lo)

        Bell_dict = self.Bisp.Bell(Pdw, neff, self.params, ell, W_damping)
        return Bell_dict

    def _get_pdw_fn(self, params, de_model, q_tr_lo, ell_for_recon):
        if ell_for_recon is None:
            ell_for_recon = [0, 2, 4, 6] if not self.real_space else [0]
        ell_eval_emu = ell_for_recon.copy()
        if 6 in ell_eval_emu:
            ell_eval_emu.remove(6)
        self._eval_emulator(params, ell=ell_eval_emu, de_model=de_model)
        self._update_bias_params(params, include_RSD_params=True,
                                 include_obs_syst_params=True)
        self._update_AP_params(params, de_model=de_model, q_tr_lo=q_tr_lo)
        return _PdwEvaluator(self, params, de_model, ell_for_recon)

    def _jax_Pdw_ppoly_table(self, ell_for_recon):
        r"""JAX counterpart of `_PdwEvaluator.ppoly_table`, differentiable
        through the emulator outputs, for `BispectrumNum._ppoly_eval_jax` (via
        `BispectrumNum._jax_spline_table`).

        Builds the values of :math:`P_\mathrm{dw}` at ``k_table`` from the
        traced emulator outputs and turns them into the power-basis spline
        table with `comet.splines.ppoly_table_jax`, which reproduces
        `Splines.ppoly_table` without scipy. Must be called after
        `_eval_emulator`. As on the numpy path, ``Pdw_mu == 'leg'`` gives the
        coefficients of :math:`P(k,\mu)` as a polynomial in :math:`\mu^2`
        (see `_Pdw_mu_ppoly_table`), with the tails of :math:`c_0` only, and
        a fixed ``Pdw_mu`` the spline of :math:`P(k,\mu=\mathrm{Pdw\_mu})`
        (``nmu2 = 1``).

        Returns
        -------
        tab: tuple
            ``(G, scale, seg, last_index, V, log_lo, inv_dlog, coeffs,
            tails)``, as unpacked from the dict of `Splines.ppoly_table` by
            `BispectrumNum._fused_moments`; ``coeffs`` (4, nseg, nmu2,
            nparams), ``scale`` (nparams,) and ``tails`` (4, nparams) are JAX
            arrays.
        """
        import jax.numpy as jnp
        Pdw_ell = self._Pdw_ell_ktable(ell_for_recon)      # (nk, nell, npar)
        if self.Pdw_mu == 'leg':
            A = self._Pdw_mu2_matrix(ell_for_recon)        # (nell, nmu2)
        else:
            A = eval_legendre(np.array(ell_for_recon), self.Pdw_mu)[:, None]
        y = jnp.einsum('alm,ln->anm', Pdw_ell, jnp.asarray(A))
        t = ppoly_table_jax(self.k_table, y,
                            h=None if self.use_Mpc else self.params['h'])
        return (t['G'], t['scale'], t['seg'], t['last_index'], t['V'],
                t['log_lo'], t['inv_dlog'], t['coeffs'], t['tails'])

    def _jax_bisp_damping(self, _p, npar):
        """(avirB, sv) for the JAX bispectrum kernels; zero (W_infty = 1) unless
        VDG_infty, as in `BispectrumNum._get_damping_arrays`."""
        import jax.numpy as jnp
        if 'VDG_infty' not in self.model:
            return jnp.zeros(npar), jnp.zeros(npar)
        return _p('avirB'), _p('sv')

    def _jax_bisp_ctr(self, _p, npar):
        """(cnloB, cB1, cB2) for the JAX fused bispectrum kernel, selected by
        model and cnlo_type, as in `BispectrumNum._get_ctr_arrays`."""
        import jax.numpy as jnp
        zeros = jnp.zeros(npar)
        if not self.BispNum._has_ctr():
            return zeros, zeros, zeros
        if self.BispNum.cnlo_type == 'EggLeeSco':
            return _p('cnloB'), zeros, zeros
        return zeros, _p('cB1'), _p('cB2')

    def _jax_sugi(self, pair_arr, params, ell, de_model, q_tr_lo, quad_deg,
                  mu12_transform, ell_for_recon, X_list=None,
                  extra_damping=None, dedupe=True):
        r"""JAX-traceable Sugiyama multipoles, shared by `_jax_bell_sugi` and
        `_jax_bx_ell_sugi`; see `_jax_sugi_pairs` for the outputs.

        As in `BispectrumNum.Bell_Sugi_factorized`, each pair is evaluated
        once up to the order of ``(k1, k2)``, and the others are filled from
        :math:`B_{\ell_1\ell_2L}(k_2,k_1)=B_{\ell_2\ell_1L}(k_1,k_2)`. The
        pairs are static, so the deduplication
        (`BispectrumNum._sugi_unique_pairs`) runs in numpy at trace time and
        only adds a gather with a constant index to the traced graph. With an
        **extra_damping**, the identity requires it to be symmetric in its
        first two arguments, which is assumed (see `Bell_Sugi`).
        """
        import jax.numpy as jnp
        BN = self.BispNum
        ell = tuple(tuple(int(x) for x in ll) for ll in ell)
        uniq = BN._sugi_unique_pairs(pair_arr) if dedupe else None
        if uniq is None:
            return self._jax_sugi_pairs(
                pair_arr, params, ell, de_model, q_tr_lo, quad_deg,
                mu12_transform, ell_for_recon, X_list=X_list,
                extra_damping=extra_damping)
        upair, src = uniq
        out, nb0, qiso6 = self._jax_sugi_pairs(
            upair, params, BN._sugi_swapped_ell(ell), de_model, q_tr_lo,
            quad_deg, mu12_transform, ell_for_recon, X_list=X_list,
            extra_damping=extra_damping)

        def _fill(d, ll):
            swap = (ll[1], ll[0], ll[2])
            if isinstance(d[ll], dict):
                return {name: jnp.concatenate((B, d[swap][name]))[src]
                        for name, B in d[ll].items()}
            return jnp.concatenate((d[ll], d[swap]))[src]

        return ({ll: _fill(out, ll) for ll in ell},
                {ll: _fill(nb0, ll) for ll in ell}, qiso6)

    def _jax_sugi_pairs(self, pair_arr, params, ell, de_model, q_tr_lo,
                        quad_deg, mu12_transform, ell_for_recon, X_list=None,
                        extra_damping=None):
        """`_jax_sugi` evaluated at every pair, as given.

        Same quadrature, factorised projection and fused kernels as the numpy
        path (`BispectrumNum.Bell_Sugi_factorized`): the geometry and the
        projection weights are static (numpy), while the Pdw spline table
        (`_jax_Pdw_ppoly_table`), the AP and the bias parameters are traced,
        and fed to `BispectrumNum._fused_moments_jax` (or its diagram
        companion), called once on all the pairs. Pdw is evaluated on the exact
        emulator spline at each leg, with no resampling, and at the mu of
        **change_Pdw_mu**.

        Returns
        -------
        If **X_list** is None, ``(proj, nb0, qiso6)``, with ``proj``
        ``{(l1, l2, L): (n_pair, nparams)}`` the projected bispectrum without
        the constant NB0 term, and ``nb0`` ``{(l1, l2, L): (n_pair, nparams)}``
        the projection of a unit constant (the damping, if any). Otherwise
        ``(BX, nb0, qiso6)`` with ``BX`` ``{(l1, l2, L): {name: (n_pair,
        nparams)}}`` for the diagrams in **X_list** other than NB0.
        """
        import jax.numpy as jnp
        BN = self.BispNum
        nmu1, nmu12, nphi = quad_deg
        n_pair = pair_arr.shape[0]
        ell = tuple(tuple(int(x) for x in ll) for ll in ell)

        # 1. Evaluate emulator + update params (sets Pk_ratios, Pk_lin, q_lo, q_tr …)
        ell_eval = [e for e in ell_for_recon if e != 6]
        self._eval_emulator(params, ell=ell_eval, de_model=de_model)
        self._update_bias_params(params, include_RSD_params=True,
                                 include_obs_syst_params=True)
        self._update_AP_params(params, de_model=de_model, q_tr_lo=q_tr_lo)

        # 2. Traced spline table of Pdw(k, mu), with the static lookup tables
        # of the JAX kernels
        stab = BN._jax_spline_table(self._jax_Pdw_ppoly_table(ell_for_recon))

        # 3. Static geometry and projection weights (numpy, cached)
        _, LM, combos, terms = BN._sugi_factorized_plan(ell)
        q_lo = jnp.atleast_1d(jnp.asarray(self.params['q_lo']))
        q_tr = jnp.atleast_1d(jnp.asarray(self.params['q_tr']))
        qiso6 = q_lo**2 * q_tr**4
        npar = int(q_lo.shape[0])
        zeros = jnp.zeros((n_pair, npar))
        if not combos:
            # no multipole survives the Wigner-3j selection
            proj = {ll: zeros for ll in ell}
            nb0 = {ll: zeros + (1.0 if ll == (0, 0, 0) else 0.0)
                   for ll in ell}
            if X_list is None:
                return proj, nb0, qiso6
            return {ll: {} for ll in ell}, nb0, qiso6
        k3, mu12, ang, ang_id, rad = BN._sugi_cached_weights(
            LM, combos, pair_arr, nmu1, nmu12, nphi, mu12_transform)
        mu1_g, _, _, _, cphi_g, _, _ = BN._sugi_get_quadrature(
            nmu1, nmu12, nphi, mu12_transform)
        mu1 = mu1_g.ravel()
        cphi, ang = BN._merge_phi_nodes(cphi_g.ravel(), ang)
        ang_q = jnp.asarray(ang[ang_id])
        k1 = pair_arr[:, 0].astype(float)
        k2 = pair_arr[:, 1].astype(float)

        # 4. AP parameters (traced), as in BispectrumNum._fused_moments
        inv_qtr = 1.0 / q_tr
        inv_F = q_tr / q_lo
        c = inv_F*inv_F - 1.0
        inv_qiso6 = 1.0 / qiso6

        # 5. Extra damping, on the observed (pre-AP) k_i mu_i, one argument
        # per field: the AP transform maps to the model frame, while the extra
        # damping acts on the coordinates the catalogue was built in. Grid
        # (pair, mu1, mu12, phi, params), with the merged phi nodes (the
        # damping only depends on phi through cos(phi), as the bispectrum).
        damp = None
        if extra_damping is not None:
            k1_ = k1[:, None, None, None, None]
            k2_ = k2[:, None, None, None, None]
            k3_ = k3[:, None, :, None, None]
            mu1_ = mu1[None, :, None, None, None]
            mu12_ = mu12[:, None, :, None, None]
            cphi_ = cphi[None, None, None, :, None]
            sin1 = np.sqrt(np.clip(1.0 - mu1_*mu1_, 0.0, None))
            sin12 = np.sqrt(np.clip(1.0 - mu12_*mu12_, 0.0, None))
            mu2_ = mu12_*mu1_ + sin12*sin1*cphi_
            mu3_ = -(k1_*mu1_ + k2_*mu2_) / k3_
            damp = jnp.broadcast_to(
                extra_damping(k1_*mu1_, k2_*mu2_, k3_*mu3_),
                (n_pair, nmu1, nmu12, cphi.size, npar))

        # 6. Fused kernels, called once on all the pairs. Splitting the pairs
        # into blocks (as BispectrumNum._jax_blocks does) is not faster inside
        # a jit: XLA keeps the node arrays of every block alive anyway, so it
        # saves no memory, and the padding of the last block costs time
        geom = (jnp.asarray(k1), jnp.asarray(k2), jnp.asarray(k3),
                jnp.asarray(mu12), jnp.asarray(mu1), jnp.asarray(cphi),
                inv_qtr, inv_F, c)
        rad = jnp.asarray(rad)

        def _combine(moments):
            # Sugiyama multipoles from the (l2, L, M) moments, see
            # BispectrumNum._sugi_factorized_plan
            out = {}
            for ll in ell:
                B = jnp.zeros(moments.shape[:1] + moments.shape[2:])
                for iq, coeff in terms[ll]:
                    B = B + coeff * moments[:, iq]
                out[ll] = B
            return out

        # projection of a unit constant: delta_{ll, (0, 0, 0)} undamped; with
        # the damping the constant NB0 field is displaced like every other
        # term, so it goes through the same damped angular integral
        if damp is None:
            nb0 = {ll: zeros + (1.0 if ll == (0, 0, 0) else 0.0)
                   for ll in ell}
        else:
            nb0 = _combine(jnp.einsum('pajbm,qab,pqj->pqm', damp, ang_q, rad))

        def _p(k):
            v = self.params.get(k)
            return jnp.zeros(npar) if v is None else \
                jnp.broadcast_to(jnp.atleast_1d(jnp.asarray(v)), (npar,))

        f = _p('f')
        avirB, sv = self._jax_bisp_damping(_p, npar)

        if X_list is None:
            b1 = _p('b1'); b2 = _p('b2'); g2 = _p('g2')
            MB0 = _p('MB0'); NP0 = _p('NP0')
            cnloB, cB1, cB2 = self._jax_bisp_ctr(_p, npar)
            # nbar may be a scalar or a per-z array (define_nbar stores np.copy)
            inv_nbar = jnp.broadcast_to(1.0 / jnp.asarray(
                np.asarray(BN.nbar, dtype=float).reshape(-1)), (npar,))
            bias = (b1, b2, g2, f, avirB, sv, MB0, NP0, cnloB, cB1, cB2,
                    inv_nbar, inv_qiso6)
            vdg, ctr = BN._jax_kernel_flags()
            mom = BN._fused_moments_jax(*geom, stab, *bias, ang_q, rad, damp,
                                        vdg=vdg, ctr=ctr)
            return _combine(mom), nb0, qiso6

        # Diagram selection (static Python tuples, for JIT specialisation)
        tree_keep = tuple(sorted({BN.tree_index[x] for x in X_list
                                  if x in BN.tree_index}))
        stoch_keep = tuple(sorted({BN.stoch_index[x] for x in X_list
                                   if x in BN.stoch_diagrams[:-1]}))
        BX = {ll: {} for ll in ell}
        if not tree_keep and not stoch_keep:
            return BX, nb0, qiso6
        tree_spec, stoch_spec, _ = BN._diagram_kernel_tables(tree_keep,
                                                             stoch_keep)
        mt, ms = BN._fused_moments_diagrams_jax(
            *geom, stab, f, avirB, sv, inv_qiso6, ang_q, rad, tree_spec,
            stoch_spec, damp, vdg=BN._jax_kernel_flags()[0])
        proj_t = _combine(mt)                   # (n_pair, npar, n_tree_keep)
        proj_s = _combine(ms)                   # (n_pair, npar, n_stoch_keep)
        for ll in ell:
            for k, d in enumerate(tree_keep):
                BX[ll][BN.tree_diagrams[d]] = proj_t[ll][..., k]
            for k, d in enumerate(stoch_keep):
                BX[ll][BN.stoch_diagrams[d]] = proj_s[ll][..., k]
        return BX, nb0, qiso6

    def _jax_bell_sugi(self, pair_arr, params, ell, de_model, q_tr_lo, quad_deg,
                       mu12_transform, ell_for_recon, extra_damping=None):
        """JAX-traceable Bell_Sugi for use with jax.grad / jax.jit."""
        import jax.numpy as jnp
        self.BispNum._check_model('Bell_Sugi')
        proj, nb0, qiso6 = self._jax_sugi(
            pair_arr, params, ell, de_model, q_tr_lo, quad_deg,
            mu12_transform, ell_for_recon, extra_damping=extra_damping)
        NB0 = jnp.atleast_1d(jnp.asarray(self.params['NB0']))
        inv_nbar = 1.0 / jnp.asarray(
            np.asarray(self.BispNum.nbar, dtype=float).reshape(-1))
        nb0_coeff = (NB0 * inv_nbar**2 / qiso6)[None, :]
        return {ll: jnp.squeeze(proj[ll] + nb0_coeff * nb0[ll])
                for ll in proj}

    def _jax_bx_ell_sugi(self, pair_arr, params, ell, de_model, q_tr_lo, quad_deg,
                          mu12_transform, ell_for_recon, X_list, extra_damping=None):
        """JAX-traceable BX_ell_Sugi for use with jax.grad / jax.jit.

        Returns ``{(l1, l2, L): {diagram_name: Array}}`` if **X_list** is None,
        and otherwise ``{(l1, l2, L): Array(n_pair, nx[, nparams])}`` ordered
        as **X_list**, matching the numpy `BX_ell_Sugi`. The `Bnoise_NB0`
        slice is ``1/qiso6`` for ``(0, 0, 0)`` and zero otherwise (projected
        with the damping, if any)."""
        import jax.numpy as jnp
        self.BispNum._check_model('BX_ell_Sugi')
        names = self.BispNum._diagram_names(X_list)
        BX, nb0, qiso6 = self._jax_sugi(
            pair_arr, params, ell, de_model, q_tr_lo, quad_deg,
            mu12_transform, ell_for_recon, X_list=names,
            extra_damping=extra_damping)
        nb0_name = self.BispNum.stoch_diagrams[-1]
        out = {}
        for ll, BX_ll in BX.items():
            if nb0_name in names:
                BX_ll[nb0_name] = nb0[ll] / qiso6[None, :]
            if X_list is None:
                out[ll] = {name: jnp.squeeze(BX_ll[name]) for name in names}
            else:
                out[ll] = jnp.squeeze(jnp.stack(
                    [BX_ll[name] for name in names], axis=1))
        return out

    def Bell_Sugi(self, pair, params, ell=((0, 0, 0), (2, 0, 2)),
                  de_model=None, q_tr_lo=None,
                  quad_deg=(7, 16, 5), mu12_transform='k3',
                  ell_for_recon=None, extra_damping=None):
        """Numerical-projection path for the Sugiyama bispectrum multipoles.

        Parameters
        ----------
        pair : ndarray, shape (n_pair, 2)
            Wavenumber pairs (k1, k2).
        params : dict
            COMET parameter dictionary, including bias and AP parameters.
        ell : iterable of (l1, l2, L) tuples
        de_model : str or None
        quad_deg : tuple of ints
            Quadrature degrees for (mu1, mu12, phi) integrations. The number
            of phi nodes must be odd (see `BispectrumNum._check_nphi`).
        mu12_transform : str
            Transformation to apply to the mu12 variable
            to improve stability around mu12~-1.
        extra_damping : callable or None
            Extra multiplicative factor on the bispectrum integrand, called as
            ``extra_damping(k1*mu1, k2*mu2, k3*mu3)`` with the **observed**
            (pre-AP) products; see :meth:`Pell`. One argument per field, since
            the three galaxies are independent -- a pair, in :meth:`Pell`,
            gives a single argument that the caller squares. It multiplies the
            whole integrand, the stochastic diagrams included. jax path only.
            It must be symmetric in its first two arguments (e.g. a product
            ``D(k1 mu1) D(k2 mu2) D(k3 mu3)`` with the same ``D``, as for a
            single tracer): the pairs are only evaluated once up to the order
            of ``(k1, k2)`` (see `BispectrumNum.Bell_Sugi_factorized`).
        """
        pair = np.atleast_2d(pair)
        if _is_jax(params.get('b1')):
            if ell_for_recon is None:
                ell_for_recon = [0, 2, 4, 6] if not self.real_space else [0]
            return self._jax_bell_sugi(pair, params, ell, de_model, q_tr_lo,
                                       quad_deg, mu12_transform, ell_for_recon,
                                       extra_damping=extra_damping)
        if extra_damping is not None:
            raise NotImplementedError(
                'extra_damping is implemented on the jax path only; pass jax '
                'bias parameters, or drop the extra damping')
        Pdw_eval = self._get_pdw_fn(params, de_model, q_tr_lo, ell_for_recon)
        nmu1, nmu12, nphi = quad_deg
        return self.BispNum.Bell_Sugi(
            pair, Pdw_eval, self.params, ell=ell,
            nmu1=nmu1, nmu12=nmu12, nphi=nphi,
            mu12_transform=mu12_transform)

    def BX_ell_Sugi(self, pair, params, ell=((0, 0, 0), (2, 0, 2)),
                    X_list=None,
                    de_model=None, q_tr_lo=None,
                    quad_deg=(7, 16, 5), mu12_transform='k3',
                    ell_for_recon=None, extra_damping=None):
        """Diagram-resolved companion to `Bell_Sugi` (numerical-projection
        Sugiyama path). Returns ``{(l1,l2,L): {diagram_name: ndarray}}``.

        ``extra_damping`` is as in :meth:`Bell_Sugi`."""
        pair = np.atleast_2d(pair)
        if _is_jax(params.get('b1')):
            if ell_for_recon is None:
                ell_for_recon = [0, 2, 4, 6] if not self.real_space else [0]
            return self._jax_bx_ell_sugi(pair, params, ell, de_model, q_tr_lo,
                                          quad_deg, mu12_transform, ell_for_recon, X_list,
                                          extra_damping=extra_damping)
        if extra_damping is not None:
            raise NotImplementedError(
                'extra_damping is implemented on the jax path only; pass jax '
                'bias parameters, or drop the extra damping')
        Pdw_eval = self._get_pdw_fn(params, de_model, q_tr_lo, ell_for_recon)
        nmu1, nmu12, nphi = quad_deg
        return self.BispNum.BX_ell_Sugi(
            pair, Pdw_eval, self.params, ell=ell,
            nmu1=nmu1, nmu12=nmu12, nphi=nphi,
            mu12_transform=mu12_transform, X_list=X_list)

    def Bell_Scocc(self, tri, params, ell=((0, 0), (2, 0)),
                  de_model=None, q_tr_lo=None, norm='sphharm',
                  quad_deg=(7, 5) , ell_for_recon=None):
        """Scoccimarro bispectrum multipoles via 5D kernel evaluation.

        Internally projects the shared 5D bispectrum kernel onto the
        Scoccimarro (l, m) multipole basis using (mu1, phi) quadrature
        per (k1, k2, k3) triangle.

        Parameters
        ----------
        tri : ndarray, shape (n_tri, 3)
            Triangle wavemodes ``(k1, k2, k3)``.
        params : dict
            COMET parameter dictionary.
        ell : iterable of ``(l, m)`` tuples.
        norm : str
            Normalisation convention for the multipoles. Options are
            'sphharm' (default), which gives the standard spherical harmonic
            normalisation, and 'legendre', which gives the normalisation used
            in Legendre multipoles.
        quad_deg : tuple of ints
            Quadrature degrees for (mu1, phi) integrations.
        """
        tri = np.atleast_2d(tri)
        Pdw_eval = self._get_pdw_fn(params, de_model, q_tr_lo, ell_for_recon)
        nmu, nphi = quad_deg
        return self.BispNum.Bell_Scocc(
            tri, Pdw_eval, self.params, ell=ell, norm=norm, nmu=nmu, nphi=nphi)

    def BX_ell_Scocc(self, tri, params, ell=((0, 0), (2, 0)),
                           X_list=None, de_model=None, q_tr_lo=None, norm='sphharm',
                           quad_deg=(7, 5), ell_for_recon=None):
        """Diagram-resolved companion to `Bell_Scocc`."""
        tri = np.atleast_2d(tri)
        Pdw_eval = self._get_pdw_fn(params, de_model, q_tr_lo, ell_for_recon)
        nmu, nphi = quad_deg
        return self.BispNum.BX_ell_Scocc(
            tri, Pdw_eval, self.params, ell=ell, norm=norm, nmu=nmu, nphi=nphi, X_list=X_list)

    def Avg_covariance(self, l1, l2, k, Pl, sigma_d, avg_los=3):

        def kxx_int(th, ph,l1, l2, k, b, inv_nbar, Pl, sigma_d):

            costh2 = np.sin(th)*np.cos(ph)
            costh1 = np.cos(th)
            sinth1 = np.sin(th)

            f= self.cosmo.growth_rate(self.params["z"])
            beta = f/b

            func = sinth1*(b**2 * (1 + beta*costh1**2) * \
                    (1 + beta*costh2**2) * Pl + inv_nbar * np.exp(
                    -k**2 * ( costh1**2 + costh2**2) * f**2*sigma_d**2/2
                    ))**2 * eval_legendre(l1, costh1) \
                    *eval_legendre(l2, costh2)

            return func

        def kll_int(th,l1, l2, k, b, inv_nbar, Pl, sigma_d):

            sinth1 = np.sin(th)
            costh1 = np.cos(th)

            f= self.cosmo.growth_rate(self.params["z"])
            beta = f/b

            func = 2*np.pi* sinth1 * ( b**2*(1 + beta*costh1**2)**2*Pl \
                    +  inv_nbar )**2 * eval_legendre(l1, costh1)* \
                    eval_legendre(l2,costh1)
            return func

        kxx_l1l2 = np.asarray([ dblquad(kxx_int, 0, 2*np.pi,
            lambda ph: 0,
            lambda th:
            1*np.pi,
            args=(l1,l2, k[i],
                    self.params["b1"],
                    1/self.nbar,
                    Pl[i],
                    sigma_d)
                    )[0]
            for i in range(len(k)) ])

        kll_l1l2  = np.asarray([ quad(kll_int,0, np.pi,
                  args=(l1,
                        l2,
                        k[i],
                        self.params["b1"],
                        1/self.nbar,
                        Pl[i],
                        sigma_d))[0]
                  for i in range(len(k)) ])

        if avg_los==3:
            return (1+2*(kxx_l1l2/kll_l1l2))/3

        elif avg_los==2:
            return (1+(kxx_l1l2/kll_l1l2))/2

    def _Gaussian_covariance(self, l1, l2, k, dk, Pell, volume,
                            Nmodes=None, avg_cov=False, avg_los=3):
        r"""Compute the gaussian covariance of the power spectrum multipoles.

        Returns the gaussian covariance predictions for the specified power
        spectrum multipoles (of order :math:`\ell_1` and :math:`\ell_2`), at
        the specified wavemodes :math:`k`, and for the given volume.

        Parameters
        ----------
        l1: int
            Order of first power spectrum multipole.
        l2: int
            Order of second power spectrum multipole.
        k: numpy.ndarray
            Wavemodes :math:`k` at which to evaluate the gaussian covariance.
        dk: float
            Width of the :math:`k` bins.
        Pell: dict
            Dictionary containing the monopole, quadrupole and hexadecapole
            of the power spectrum.
        volume: float
            Reference volume to be used in the calculation of the gaussian
            covariance.
        Nmodes: numpy.ndarray, optional
            Number of modes contained in each :math:`k` bin. If not provided,
            its calculation is carried out based on the value of :math:`k` and
            :math:`\mathrm{d}k`. Defaults to **None**.

        Returns
        -------
        cov: numpy.ndarray
            Gaussian covariance of the selected power spectrum multipoles.
        """
        if Nmodes is None:
            Nmodes = volume/3.0/(2.0*np.pi**2)*((k+dk/2.0)**3 - (k-dk/2.0)**3)

        if not self.real_space:
            P0 = Pell['ell0']
            P2 = Pell['ell2']
            P4 = Pell['ell4']

            if l1 == l2 == 0:
                cov = P0**2 + 1.0/5.0*P2**2 + 1.0/9.0*P4**2
            elif l1 == 0 and l2 == 2:
                cov = (2.0*P0*P2 + 2.0/7.0*P2**2 + 4.0/7.0*P2*P4 +
                       100.0/693.0*P4**2)
            elif l1 == l2 == 2:
                cov = (5.0*P0**2 + 20.0/7.0*P0*P2 + 20.0/7.0*P0*P4 +
                       15.0/7.0*P2**2 + 120.0/77.0*P2*P4 + 8945.0/9009.0*P4**2)
            elif l1 == 0 and l2 == 4:
                cov = (2.0*P0*P4 + 18.0/35.0*P2**2 + 40.0/77.0*P2*P4 +
                       162.0/1001.0*P4**2)
            elif l1 == 2 and l2 == 4:
                cov = (36.0/7.0*P0*P2 + 200.0/77.0*P0*P4 + 108.0/77.0*P2**2 +
                       3578.0/1001.0*P2*P4 + 900.0/1001.0*P4**2)
            elif l1 == l2 == 4:
                cov = (9.0*P0**2 + 360.0/77.0*P0*P2 + 2916.0/1001.0*P0*P4 +
                       16101.0/5005.0*P2**2 + 3240.0/1001.0*P2*P4 +
                       42849.0/17017.0*P4**2)
        else:
            cov = Pell['ell0']**2

        if avg_cov:
            Pl = self.PL(k,self.params, de_model="lambda")
            sigma_d = np.sqrt(quad(self.PL, np.min(k), np.max(k) ,
                        args=(self.params, "lambda") )[0] / (6*np.pi**2) )
            avg = self.Avg_covariance(l1, l2, k, Pl, sigma_d, avg_los)
        else:
            avg=1.

        cov *= 2.0/Nmodes*avg

        return cov

    def Pell_covariance(self, k, params, ell, dk, de_model=None,
                        q_tr_lo=None, W_damping=None,
                        volume=None, zmin=None, zmax=None,
                        fsky=15000.0/(360.0**2/np.pi), Nmodes=None,
                        volfac=1.0, avg_cov=False, avg_los=3):
        r"""Compute the Gaussian covariance of the power spectrum multipoles.

        Generates the selected power spectrum multipoles for the specified set
        of parameters, and returns their Gaussian covariance predictions at
        the specified wavemodes :math:`k`.

        Parameters
        ----------
        k: float or list or numpy.ndarray
            Wavemodes :math:`k` at which to evaluate the multipoles. If a list
            is passed, it has to match the size of `ell`, and in that case
            each wavemode refer to a given multipole.
        params: dict
            Dictionary containing the list of total model parameters which are
            internally used by the emulator. The keyword/value pairs of the
            dictionary specify the names and the values of the parameters,
            respectively.
        ell: int or list
            pecific multipole order :math:`\ell`.
            Can be chosen from the list [0,2,4,6], whose entries correspond to
            monopole (:math:`\ell=0`), quadrupole (:math:`\ell=2`),
            hexadecapole (:math:`\ell=4`) and octopole (:math:`\ell=6`).
        dk: float
            Width of the :math:`k` bins.
        de_model: str, optional
            String that determines the dark energy equation of state. Can be
            chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`] to work with
            the standard cosmological parameters, or be left undefined to use
            only :math:`\sigma_{12}`. Defaults to **None**.
        q_tr_lo: list or numpy.ndarray, optional
            List containing the user-provided AP parameters, in the form
            :math:`(q_\perp, q_\parallel)`. If provided, prevents
            computation from correct formulas (ratios of angular diameter
            distances and expansion factors wrt to the corresponding quantities
            of the fiducial cosmology). Defaults to **None**.
        W_damping: Callable[[float, float], float], optional
            Function returning the shape of the pairwise velocity generating
            function in the large scale limit, :math:`r\rightarrow\infty`. The
            function accepts two floats as arguments, corresponding to the
            wavemode :math:`k` and the cosinus of the angle between pair
            separation and line of sight :math:`\mu`, and returns a float. This
            function is used only with the **VDG_infty** model. If **None**, it
            uses the free kurtosis distribution defined by **_W_kurt**.
            Defaults to **None**.
        volume: float, optional
            Reference volume to be used in the calculation of the gaussian
            covariance. Defaults to **None**.
        zmin: float, optional
            Minimum redshift of the volume used in the calculation of the
            gaussian covariance. Defaults to **None**.
        zmin: float, optional
            Maximum redshift of the volume used in the calculation of the
            gaussian covariance. Defaults to **None**.
        fsky: float, optional
            Sky fraction of the volume used in the calculation of the gaussian
            covariance (in units of radians). Defaults to
            :math:`15000\mathrm{deg}^2`.
        Nmodes: numpy.ndarray, optional
            Number of fundamental modes per :math:`k-shell. The size of the
            array should match the size of ``k``. Defaults to
            :math:`4\pi/3\,\left[(k+\Delta k/2)^3 - (k-\Delta k/2)^3\right]
            /k_f^3`, where :math:`k_f^3 = (2 \pi)^3/V`.
        volfac: float, optional
            Rescaling volume fraction. Defaults to :math:`1`.

        Returns
        -------
        cov: numpy.ndarray
            Gaussian covariance of the selected power spectrum multipoles.
        """
        ell = [ell] if not isinstance(ell, list) else ell
        if not isinstance(k, list):
            k = [np.array(k)]*len(ell)
        elif isinstance(k, list) and len(k) != len(ell):
            raise ValueError("If 'k' is given as a list, it must match the "
                             "length of 'ell'.")
        else:
            k = [np.array(x) for x in k]

        nbins = [x.shape[0] for x in k]
        cov = np.zeros([sum(nbins), sum(nbins)])

        k_all = np.unique(np.hstack(k))
        ell_for_cov = [0, 2, 4] if not self.real_space else 0
        Pell = self.Pell(k_all, params, ell=ell_for_cov, de_model=de_model,
                         q_tr_lo=q_tr_lo, W_damping=W_damping)
        Pell['ell0'] += 1.0/self.nbar

        if de_model is not None and volume is None:
            Om0 = (self.params['wc']+self.params['wb'])/self.params['h']**2
            H0 = 100.0*self.params['h']
            self.cosmo.update_cosmology(Om0=Om0, H0=H0, Ok0=self.params['Ok'],
                                        de_model=de_model,
                                        w0=self.params['w0'],
                                        wa=self.params['wa'])
            volume = volfac*self.cosmo.comoving_volume(zmin, zmax, fsky)
            if not self.use_Mpc:
                volume *= self.params['h']**3
        elif de_model is None and volume is None:
            raise ValueError("If no dark energy model is specified, a value "
                             "for the volume must be provided.")

        for i, l1 in enumerate(ell):
            for j, l2 in enumerate(ell):
                if j >= i:
                    kij, id1, id2 = np.intersect1d(k[i], k[j],
                                                   return_indices=True)
                    ids_ij = np.intersect1d(k_all, kij, return_indices=True)[1]
                    cov_l1l2 = self._Gaussian_covariance(
                        l1, l2, k_all, dk, Pell, volume, Nmodes,
                        avg_cov=avg_cov, avg_los=avg_los)[ids_ij]
                    cov[sum(nbins[:i]):sum(nbins[:i+1]),
                        sum(nbins[:j]):sum(nbins[:j+1])][id1, id2] = cov_l1l2
                else:
                    cov[sum(nbins[:i]):sum(nbins[:i+1]),
                        sum(nbins[:j]):sum(nbins[:j+1])] = \
                        cov[sum(nbins[:j]):sum(nbins[:j+1]),
                            sum(nbins[:i]):sum(nbins[:i+1])].T

        return cov

    def Bell_covariance(self, tri, params, ell, dk, de_model=None,
                        kfun=None, q_tr_lo=None, W_damping=None,
                        volume=None, zmin=None, zmax=None,
                        fsky=15000.0/(360.0**2/np.pi), Ntri=None,
                        volfac=1.0):
        r"""Compute the Gaussian covariance of the bispectrum multipoles.

        Returns the Gaussian covariance predictions for the specified multipole
        numbers at the given parameters and triangle configurations
        :math:`k_1`, :math:`k_2`, :math:`k_3`.

        Parameters
        ----------
        tri: numpy.ndarray or list of numpy.ndarray
            Wavemodes :math:`k_1`, :math:`k_2`, :math:`k_3` at which to
            evaluate the predictions. If a list is passed, it has to match the
            size of `ell`, and in that case each set of configurations refers
            to a given multipole.
        params: dict
            Dictionary containing the list of total model parameters which are
            internally used by the emulator. The keyword/value pairs of the
            dictionary specify the names and the values of the parameters,
            respectively.
        ell: int or list
            pecific multipole order :math:`\ell`.
            Can be chosen from the list [0,2,4], whose entries correspond to
            monopole (:math:`\ell=0`), quadrupole (:math:`\ell=2`),
            hexadecapole (:math:`\ell=4`) and octopole (:math:`\ell=6`).
        dk: float
            Width of the :math:`k` bins.
        de_model: str, optional
            String that determines the dark energy equation of state. Can be
            chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`] to work with
            the standard cosmological parameters, or be left undefined to use
            only :math:`\sigma_{12}`. Defaults to **None**.
        k_fun: float, optional
            Fundamental frequency of the grid that was used to compute the
            bispectrum measurements. This is useful to specify if the triangle
            configurations are not given in multiples of the fundamental
            frequency, in which case a compression of the unique :math:`k`
            modes is performed. Should not be much larger than the bin width.
            Defaults to :math:`\Delta k`.
        q_tr_lo: list or numpy.ndarray, optional
            List containing the user-provided AP parameters, in the form
            :math:`(q_\perp, q_\parallel)`. If provided, prevents
            computation from correct formulas (ratios of angular diameter
            distances and expansion factors wrt to the corresponding quantities
            of the fiducial cosmology). Defaults to **None**.
        W_damping: Callable[[float, float], float], optional
            Function returning the shape of the pairwise velocity generating
            function in the large scale limit, :math:`r\rightarrow\infty`. The
            function accepts two floats as arguments, corresponding to the
            wavemode :math:`k` and the cosinus of the angle between pair
            separation and line of sight :math:`\mu`, and returns a float. This
            function is used only with the **VDG_infty** model. If **None**, it
            uses the free kurtosis distribution defined by **_W_kurt**.
            Defaults to **None**.
        volume: float, optional
            Reference volume to be used in the calculation of the gaussian
            covariance. Defaults to **None**.
        zmin: float, optional
            Minimum redshift of the volume used in the calculation of the
            gaussian covariance. Defaults to **None**.
        zmin: float, optional
            Maximum redshift of the volume used in the calculation of the
            gaussian covariance. Defaults to **None**.
        fsky: float, optional
            Sky fraction of the volume used in the calculation of the gaussian
            covariance (in units of radians). Defaults to
            :math:`15000\mathrm{deg}^2`.
        Ntri: numpy.ndarray, optional
            Number of fundamental triangles per bin. The size of this array
            should match the size of ``tri``, or the longest array in ``tri`` if
            given as a list. Defaults to :math:`8 \pi^2 k_1\,k_2\,k_3\,\Delta
            k^3\k_f^6`, where :math:`k_f^3 = (2\pi)^3/V`.
        volfac: float, optional
            Rescaling volume fraction. Defaults to :math:`1`.

        Returns
        -------
        cov: numpy.ndarray
            Gaussian covariance of the selected bispectrum multipoles.
        """
        ell = [ell] if not isinstance(ell, list) else ell
        if not isinstance(tri, list):
            tri = [tri]*len(ell)
        elif isinstance(tri, list) and len(tri) != len(ell):
            raise ValueError("If 'k' is given as a list, it must match the "
                             "length of 'ell'.")
        for i in range(len(ell)):
            if tri[i].ndim == 1:
                tri[i] = tri[i][None,:]
            tri_sorted = np.flip(np.sort(tri[i], axis=1), axis=1)
            if np.any(tri[i] != tri_sorted):
                tri[i] = tri_sorted
                print('Warning. Triangle configurations sorted such that '
                      'k1 >= k2 >= k3.')
            if not tri[i].flags['CONTIGUOUS']:
                tri[i] = np.ascontiguousarray(tri[i])

        if not np.all(self.Bisp.tri == max(tri, key=len)):
            if kfun is None:
                kfun = dk
                print('kfun not specified. Using kfun = {}'.format(kfun))
            self.Bisp.set_tri(tri, ell, kfun)

        nbins = [x.shape[0] for x in tri]
        cov = np.zeros([sum(nbins), sum(nbins)])

        ell_for_cov = [0, 2, 4] if not self.real_space else 0
        Pell = self.Pell(self.Bisp.tri_unique, params, ell=ell_for_cov,
                         de_model=de_model, q_tr_lo=q_tr_lo,
                         W_damping=W_damping)
        Pell['ell0'] += 1.0/self.nbar

        if de_model is not None and volume is None:
            Om0 = (self.params['wc']+self.params['wb'])/self.params['h']**2
            H0 = 100.0*self.params['h']
            self.cosmo.update_cosmology(Om0=Om0, H0=H0, Ok0=self.params['Ok'],
                                        de_model=de_model,
                                        w0=self.params['w0'],
                                        wa=self.params['wa'])
            volume = volfac*np.atleast_1d(np.squeeze(
                self.cosmo.comoving_volume(zmin, zmax, fsky)))
            if not self.use_Mpc:
                volume *= self.params['h']**3
        elif de_model is None and volume is None:
            raise ValueError("If no dark energy model is specified, a value "
                             "for the volume must be provided.")

        tri_dtype = {'names':['f{}'.format(i) for i in range(3)],
                     'formats':3 * [self.Bisp.tri.dtype]}

        for i, l1 in enumerate(ell):
            for j, l2 in enumerate(ell):
                if j >= i:
                    tri_ij, id1, id2 = np.intersect1d(tri[i].view(tri_dtype),
                                                      tri[j].view(tri_dtype),
                                                      return_indices=True)
                    ids_ij = np.intersect1d(self.Bisp.tri.view(tri_dtype),
                                            tri_ij, return_indices=True)[1]
                    cov_l1l2 = self.Bisp.Gaussian_covariance(
                        l1, l2, dk, Pell, volume, Ntri)[ids_ij]
                    cov[sum(nbins[:i]):sum(nbins[:i+1]),
                        sum(nbins[:j]):sum(nbins[:j+1])][id1, id2] = cov_l1l2
                else:
                    cov[sum(nbins[:i]):sum(nbins[:i+1]),
                        sum(nbins[:j]):sum(nbins[:j+1])] = \
                        cov[sum(nbins[:j]):sum(nbins[:j+1]),
                            sum(nbins[:i]):sum(nbins[:i+1])].T

        return cov

    # def arrayfactors_marg(self,ctr2_shot):
    #     r"""Compute the correct factors to add to the template for the
    #     analytical marginalization..
    #
    #     Return a matrix (array of array) where every array correspond to a
    #     redshift bin and all the the components to the relative PX_ell template.
    #
    #     Parameters
    #     ----------
    #     ctr2_shot: array of strings like
    #     ctr2_shot=['P1L_b1g21','P1L_g21','Pctr_b1b1cnlo','Pctr_b1cnlo',
    #                'Pctr_cnlo','Pctr_c0', 'Pctr_c2',
    #                'Pctr_c4','Pnoise_NP0','Pnoise_NP20','Pnoise_NP22']
    #     """
    #     hfactor = np.array(self.params['h'])
    #     b1=np.array(self.params['b1'])
    #     b1sq=np.array(self.params['b1'])**2
    #     if self.use_Mpc:
    #         hfactor=hfactor/np.array(self.params['h'])
    #     Nbar = self.nbar
    #     a = []
    #
    #     for n in range(len(hfactor)):
    #         factor = {}
    #         factor['Pctr_b1b1cnlo'] = (hfactor[n] ** 4)/b1sq[n]
    #         factor['Pctr_b1cnlo'] = (hfactor[n] ** 4)/b1[n]
    #         factor['Pctr_cnlo'] = (hfactor[n] ** 4)
    #         factor['P1L_g21'] = 1
    #         factor['P1L_b1g21'] = 1/b1[n]
    #         factor['Pctr_c0'] = (hfactor[n] ** 2)
    #         factor['Pctr_c2'] = (hfactor[n] ** 2)
    #         factor['Pctr_c4'] = (hfactor[n] ** 2)
    #         factor['Pnoise_NP0'] = (hfactor[n] ** 3) * Nbar[n]
    #         factor['Pnoise_NP20'] = (hfactor[n] ** 5) * Nbar[n]
    #         factor['Pnoise_NP22'] = (hfactor[n] ** 5) * Nbar[n]
    #
    #         values = [factor[m] for m in ctr2_shot]
    #         a.append(values)
    #
    #     return np.array(a)

    def _marg_helper_diagrams(self, diagrams):
        r"""Tables required to build the templates of the marginalised params.

        In the PBJ and DESIct counterterm bases, the template of a given
        marginalised parameter is a linear combination of several of the
        Comet tables (e.g. the template of :math:`a_0` involves both
        `Pctr_c0` and `Pctr_c2`). This method returns the tables that are
        needed for such combinations but are not already in `diagrams`.

        Parameters
        ----------
        diagrams: list
            List of tables that must be analytically marginalised.

        Returns
        -------
        helpers: list
            Additional tables to be evaluated, in a fixed order.
        """
        needed = set()
        ctr = ['Pctr_c0', 'Pctr_c2', 'Pctr_c4']
        if self.counterterm_basis == 'DESIct':
            if any(d in diagrams for d in ctr):
                needed.update(ctr + ['Pctr_c6'])
            if 'Pnoise_NP22' in diagrams:
                needed.add('Pnoise_NP20')
        elif self.counterterm_basis == 'PBJ':
            if 'Pctr_c4' in diagrams:
                needed.update(ctr)
            elif 'Pctr_c2' in diagrams:
                needed.update(ctr[:2])
            if 'Pnoise_NP22' in diagrams:
                needed.add('Pnoise_NP20')
        return [d for d in ctr + ['Pctr_c6', 'Pnoise_NP20']
                if d in needed and d not in diagrams]

    def _rescale_marg_tables(self, PX, diagrams):
        r"""Combine the Comet tables into templates for the selected basis.

        Parameters
        ----------
        PX: numpy.ndarray
            Tables of the individual contributions, with the diagrams
            along axis 1, i.e. with shape (nk, n_diagrams) or
            (nk, n_diagrams, N). It must contain every table required by the
            combinations (see **_marg_helper_diagrams**).
        diagrams: list
            Names of the tables along axis 1 of `PX`.

        Returns
        -------
        out: numpy.ndarray
            Copy of `PX` where the columns of the marginalised counterterm
            and noise parameters are replaced by their templates.
        """
        if self.counterterm_basis not in ['PBJ', 'DESIct']:
            return PX

        idx = {d: i for i, d in reversed(list(enumerate(diagrams)))}
        T = lambda d: PX[:, idx[d], ...]
        out = PX.copy()
        f = self.params['f']
        b1 = self.params['b1']
        b1sq = b1**2

        if self.counterterm_basis == 'PBJ':
            if 'Pctr_c2' in idx:
                out[:, idx['Pctr_c2'], ...] = 2.0/3.0 * f * (
                    T('Pctr_c2') + 0.5 * T('Pctr_c0'))
            if 'Pctr_c4' in idx:
                out[:, idx['Pctr_c4'], ...] = 8.0/35.0 * f**2 * (
                    T('Pctr_c4') + 2.5 * T('Pctr_c2')
                    + 7.0/8.0 * T('Pctr_c0'))
            if 'Pnoise_NP22' in idx:
                out[:, idx['Pnoise_NP22'], ...] = 1.0/3.0 * (
                    2.0 * T('Pnoise_NP22') + T('Pnoise_NP20'))
        elif self.counterterm_basis == 'DESIct':
            # Columns of the matrix M in (c0, c2, c4) = M (a0, a2, a4), see
            # the DESIct conversion in _update_params
            if 'Pctr_c0' in idx:
                out[:, idx['Pctr_c0'], ...] = -0.5 * (
                    (b1sq + b1*f/3.0) * T('Pctr_c0')
                    + (2.0/3.0*b1*f) * T('Pctr_c2'))
            if 'Pctr_c2' in idx:
                out[:, idx['Pctr_c2'], ...] = -0.5 * (
                    (b1*f/3.0 + f**2/5.0) * T('Pctr_c0')
                    + (2.0/3.0*b1*f + 4.0*f**2/7.0) * T('Pctr_c2')
                    + (8.0/35.0*f**2) * T('Pctr_c4'))
            if 'Pctr_c4' in idx:
                out[:, idx['Pctr_c4'], ...] = -0.5 * (
                    (b1*f/5.0 + f**2/7.0) * T('Pctr_c0')
                    + (4.0/7.0*b1*f + 10.0*f**2/21.0) * T('Pctr_c2')
                    + (8.0/35.0*b1*f + 24.0*f**2/77.0) * T('Pctr_c4')
                    + (16.0/231.0*f**2) * T('Pctr_c6'))
            # SN22 multiplies k^2 mu^2 = k^2 (L0 + 2 L2)/3
            if 'Pnoise_NP22' in idx:
                out[:, idx['Pnoise_NP22'], ...] = 1.0/3.0 * (
                    2.0 * T('Pnoise_NP22') + T('Pnoise_NP20'))
        return out

    def _chi2_powerspectrum(self, obs_id, params,
                            ell, de_model=None, binning=None,
                            convolve_window=False, q_tr_lo=None,
                            W_damping=None, chi2_decomposition=False,
                            compute_chi2_decomposition=True, AM_priors=None,
                            ell_for_recon=None, use_Jeffreys=False):
        r"""Compute the analytical  marginalization.

        Return a matrix (array of array) where every array correspond to a redshift bin and all the the components to the relative PX_ell template.

        Parameters
        ----------
        params_to_marg: array of parameters to marginalize analytically over like params_to_marg=['c0','c2',..]
        Gpriors : dictionary, mu and sigma for gaussian priors for analytical marginalization, they should be given in the same order as the parameter.
        """
        def atleast_2d_last(x):
            x = np.asarray(x)
            if x.ndim == 0:
                return x.reshape((1, 1))
            elif x.ndim == 1:
                return x[:, np.newaxis]
            else:
                return x

        def atleast_3d_last(x):
            x = np.asarray(x)
            if x.ndim == 0:
                return x.reshape((1, 1, 1))
            elif x.ndim == 1:
                return x[:, np.newaxis, np.newaxis]
            elif x.ndim == 2:
                if len(params_to_marg_all) > 1:
                    return x[..., np.newaxis]
                else:
                    return x[:, np.newaxis, :]
            else:
                return x

        def join_diagrams(PX_ell, p_list, diagrams_to_marg, diagrams_to_marg_all):
            diagrams_to_join = [x for x in self.diagrams_to_marg[p_list[0]][1:]]
            col_to_join = [diagrams_to_marg_all.index(x) for x in diagrams_to_join]
            col_to_keep = np.delete(
                np.arange(len(diagrams_to_marg_all)), col_to_join)
            PX_ell = np.add.reduceat(PX_ell, col_to_keep, axis=1)
            for d in diagrams_to_join:
                diagrams_to_marg_all.remove(d)
            for oi in obs_id:
                if self.data[oi].composition is not None:
                    for spec in self.data[oi].composition:
                        if any([p in params_to_marg[oi][spec] for p in p_list]):
                            diagrams_to_marg[oi][spec] = [
                                x for x in diagrams_to_marg[oi][spec]
                                if x not in diagrams_to_join
                            ]
                else:
                    if any([p in params_to_marg[oi] for p in p_list]):
                        diagrams_to_marg[oi] = [x for x in diagrams_to_marg[oi]
                                                if x not in diagrams_to_join]
            return PX_ell

        ell_joint = np.unique(np.hstack([ell[oi] for oi in obs_id])).tolist()
        bins_kmax = [np.unique(np.hstack([self.data[oi].bins_kmax[i]
                                          for oi in obs_id \
                                          if l in self.data[oi].ell]))
                     for i,l in enumerate(ell_joint)]
        nbins_kmax = [len(bins) for bins in bins_kmax]
        n_obs = len(obs_id)

        do_analytic_marginalisation = {oi:False for oi in obs_id}
        if AM_priors is not None:
            params_to_marg = {}
            diagrams_to_marg = {}
            n_species = []
            for oi in obs_id:
                if self.data[oi].composition is not None:
                    params_to_marg[oi] = {}
                    diagrams_to_marg[oi] = {}
                    for spec in self.data[oi].composition:
                        if spec not in AM_priors[oi]:
                            AM_priors[oi][spec] = {}
                        params_to_marg[oi][spec] = [p for p in
                            AM_priors[oi][spec] if p in self.diagrams_to_marg]
                        diagrams_to_marg[oi][spec] = [
                            d for p in params_to_marg[oi][spec] \
                            if p in self.diagrams_to_marg for d in
                            self.diagrams_to_marg[p]
                        ]
                    if any([len(params_to_marg[oi][spec]) > 0 for spec in
                            params_to_marg[oi]]):
                        do_analytic_marginalisation[oi] = True
                    else:
                        do_analytic_marginalisation[oi] = False
                    n_species.append(len(self.data[oi].composition))
                else:
                    params_to_marg[oi] = [p for p in AM_priors[oi] \
                                          if p in self.diagrams_to_marg]
                    diagrams_to_marg[oi] = [
                        d for p in params_to_marg[oi]
                        if p in self.diagrams_to_marg
                        for d in self.diagrams_to_marg[p]
                    ]
                    if len(params_to_marg[oi]) > 0:
                        do_analytic_marginalisation[oi] = True
                    else:
                        do_analytic_marginalisation[oi] = False
                    n_species.append(1)
            n_species_all = sum(n_species)
            if self.data[oi].composition is not None:
                params_to_marg_all = list(set(
                    [p for oi in obs_id for spec in params_to_marg[oi]
                     for p in params_to_marg[oi][spec]]
                ))
                for oi in obs_id:
                    for spec in params_to_marg[oi]:
                        ids_oi = np.where(params[spec]['z'] == \
                            self.data[oi].composition[spec]['zeff'])
                        for p in params_to_marg[oi][spec]:
                            if p in params[spec]:
                                params[spec][p][ids_oi] = 0.0
            else:
                params_to_marg_all = list(set([p for oi in obs_id for p \
                                               in params_to_marg[oi]]))
                for oi in obs_id:
                    ids_oi = np.where(params['z'] == self.data[oi].zeff)
                    for p in params_to_marg[oi]:
                        if p in params:
                            params[p][ids_oi] = 0.0
            diagrams_to_marg_all = [
                d for p in params_to_marg_all if p in self.diagrams_to_marg
                for d in self.diagrams_to_marg[p]
            ]

        if any(do_analytic_marginalisation.values()):
            chi2_decomposition = False

        chi2 = 0.0
        if not chi2_decomposition:
            convolve_obs_id = obs_id# if convolve_window else None
            Pell = self.Pell(bins_kmax, params, ell_joint,
                             de_model=de_model, binning=binning,
                             obs_id=convolve_obs_id, q_tr_lo=q_tr_lo,
                             W_damping=W_damping, ell_for_recon=ell_for_recon,
                             preserve_param_order=False)

            if any(do_analytic_marginalisation.values()):
                # Tables needed only to build the templates of the
                # marginalised params (PBJ/DESIct) are appended at the end,
                # and dropped once the templates are built
                helpers = self._marg_helper_diagrams(diagrams_to_marg_all)
                diagrams_eval = diagrams_to_marg_all + helpers
                PX_ell = self.PX_ell(bins_kmax, params, ell_joint,
                                     diagrams_eval, binning=binning,
                                     obs_id=convolve_obs_id, de_model=de_model,
                                     q_tr_lo=q_tr_lo, W_damping=W_damping,
                                     ell_for_recon=ell_for_recon,
                                     preserve_param_order=False)
                PX_ell_list = np.concatenate([PX_ell[ell] for ell in PX_ell])
                if len(diagrams_eval) > 1:
                    PX_ell_list = self._rescale_marg_tables(PX_ell_list,
                                                            diagrams_eval)
                    if helpers:
                        PX_ell_list = \
                            PX_ell_list[:, :len(diagrams_to_marg_all), ...]
                bX = self._get_bias_coeff_for_AM(diagrams_to_marg_all)

                PX_ell_list *= bX
                if 'g21' in params_to_marg_all or 'bGam3' in params_to_marg_all or 'btd' in params_to_marg_all:
                    PX_ell_list = join_diagrams(PX_ell_list, ['g21','bGam3','btd'],
                                                diagrams_to_marg,
                                                diagrams_to_marg_all)
                if 'cnlo' in params_to_marg_all:
                    PX_ell_list = join_diagrams(PX_ell_list, ['cnlo'],
                                                diagrams_to_marg,
                                                diagrams_to_marg_all)
                PX_ell_list = atleast_3d_last(PX_ell_list)

                n_samples_all = PX_ell_list.shape[-1]
                n_samples = int(n_samples_all/n_species_all)
                ids_oi = [
                    np.array(
                        [np.arange(n_samples_all)[i:i+n_species[j]] for i in
                         range(sum(n_species[:j]), n_samples_all, n_species_all)
                        ]
                    ).ravel() for j in range(n_obs)
                ]

            for n,oi in enumerate(obs_id):
                ids_k = [np.intersect1d(bins_kmax[i], self.data[oi].bins_kmax[i],
                                        return_indices=True)[1]
                         for i,l in enumerate(ell[oi])]
                Pell_list = np.concatenate(
                        [atleast_2d_last(
                            Pell['ell{}'.format(l)])[ids_k[i],n::n_obs]
                         for i,l in enumerate(ell[oi])]
                )
                if self.data[oi].stat == 'powerspectrum+BAO':
                    if self.data[oi].BAO_kind == 'tr_lo':
                        alphas = np.array(
                            [self.params['alpha_tr'][n::n_obs],
                             self.params['alpha_lo'][n::n_obs]])
                    elif self.data[oi].BAO_kind == 'iso_AP':
                        alphas = np.array(
                            [self.params['alpha_iso'][n::n_obs],
                             self.params['alpha_AP'][n::n_obs]])
                    elif self.data[oi].BAO_kind == 'iso':
                        alphas = np.array(
                            [self.params['alpha_iso'][n::n_obs]])
                    Pell_list = np.concatenate((Pell_list, alphas))

                diff = np.squeeze(Pell_list - self.data[oi].signal_kmax[:,None])

                if do_analytic_marginalisation[oi]:
                    for i,l in enumerate(ell[oi]):
                        ids_k[i] += np.sum([len(bins_kmax[j])
                                            for j,L in enumerate(ell_joint)
                                            if L < l], dtype=int)
                    PX_ell_list_oi = PX_ell_list[np.hstack([*ids_k])][...,
                                                                      ids_oi[n]]
                    if self.data[oi].composition is not None:
                        mu = np.array([AM_priors[oi][spec][p][0] for spec
                                       in self.data[oi].composition for p \
                                       in params_to_marg[oi][spec]])
                        sigma = np.array([AM_priors[oi][spec][p][1] for spec
                                          in self.data[oi].composition for p \
                                          in params_to_marg[oi][spec]])
                        X_marg = np.tile(
                            [diagrams_to_marg_all.index(d) for spec
                             in self.data[oi].composition
                             for d in diagrams_to_marg[oi][spec]], (n_samples, 1)
                        ).T
                        spec_marg = np.r_[
                            tuple(slice(i, PX_ell_list_oi.shape[-1], n_species[n])
                                  for i,spec in enumerate(self.data[oi].composition)
                                  for d in diagrams_to_marg[oi][spec])
                        ].reshape(-1, n_samples)
                        PX_ell_list_oi = PX_ell_list_oi[:, X_marg,
                                                        spec_marg].squeeze()
                    else:
                        mu = np.array([AM_priors[oi][p][0] for p \
                                       in params_to_marg[oi]])
                        sigma = np.array([AM_priors[oi][p][1] for p \
                                          in params_to_marg[oi]])
                        X_marg = [diagrams_to_marg_all.index(d) for d \
                                  in diagrams_to_marg[oi]]
                        PX_ell_list_oi = PX_ell_list_oi[:, X_marg].squeeze()

                Cinv_diff = self.data[oi].inverse_cov_kmax @ diff
                chi2 += np.einsum("a...,a...", diff, Cinv_diff)

                if do_analytic_marginalisation[oi]:
                    if self.data[oi].composition is not None:
                        n_params_to_marg = sum([len(p) for p
                                                in params_to_marg[oi].values()])
                    else:
                        n_params_to_marg = len(params_to_marg[oi])
                    id_stop = (-self.data[oi].n_alpha
                        if self.data[oi].n_alpha > 0 else None)
                    if n_params_to_marg > 1:
                        Aij = np.einsum(
                            "mi...,mj...->ij...", PX_ell_list_oi,
                            np.tensordot(self.data[oi].inverse_cov_kmax[
                            :id_stop, :id_stop], PX_ell_list_oi, axes=1)
                        )
                        Aij += np.diag(
                            1.0 / sigma**2)[(...,)+(np.newaxis,)*(Aij.ndim-2)]
                        Aij_inv = np.linalg.inv(Aij.T).T
                        Bi = -np.einsum("mi...,m...->i...", PX_ell_list_oi,
                            self.data[oi].inverse_cov_kmax[:id_stop, :] @ diff)
                        Bi += (mu / sigma**2)[(...,)+(np.newaxis,)*(Bi.ndim-1)]
                        chi2 += (np.sum((mu/sigma)**2)
                            - np.einsum("a...,ab...,b...", Bi, Aij_inv, Bi))
                        if not use_Jeffreys: chi2 += np.log(np.linalg.det(Aij.T))
                    else:
                        A = np.einsum(
                            "m...,m...", PX_ell_list_oi,
                             self.data[oi].inverse_cov_kmax[:id_stop, :id_stop]
                             @ PX_ell_list_oi
                        )
                        A += 1.0 / sigma**2
                        A_inv = 1.0 / A
                        B = -np.einsum("m...,m...", PX_ell_list_oi,
                            self.data[oi].inverse_cov_kmax[:id_stop, :] @ diff)
                        B += mu / sigma**2
                        chi2 += (mu/sigma)**2 - B**2 / A
                        if not use_Jeffreys: chi2 += np.log(A)
        #TO DO IMPLEMENT AM FOR CHI2DEC
        else:
            if compute_chi2_decomposition:
                convolve_obs_id = obs_id if convolve_window else None
                PX_ell = {}
                for X in self.diagrams_all:
                    PX_ell[X] = self.PX_ell(bins_kmax, params, ell_joint, X,
                                            binning=binning,
                                            obs_id=convolve_obs_id,
                                            de_model=de_model, q_tr_lo=q_tr_lo,
                                            W_damping=W_damping,
                                            ell_for_recon=ell_for_recon)

                n_diagrams = len(self.diagrams_all)
                nparams_poi = int(self.nparams/n_obs)
                self.chi2_decomposition = {}
                self.chi2_decomposition['DD'] = 0.0
                self.chi2_decomposition['XD'] = np.empty((n_diagrams,
                                                          n_obs, nparams_poi))
                self.chi2_decomposition['XX'] = np.empty((n_diagrams,
                                                          n_diagrams,
                                                          n_obs, nparams_poi))
                for n,oi in enumerate(obs_id):
                    ids = [np.intersect1d(bins_kmax[i],
                                          self.data[oi].bins_kmax[i],
                                          return_indices=True)[1]
                           for i,l in enumerate(ell[oi])]
                    if PX_ell['P0L_b1b1']['ell{}'.format(ell[oi][0])].ndim == 1:
                        # ndiag x nk x nell -> ndiag x (ids x nell)
                        PX_ell_list = np.vstack([
                            np.hstack([
                                PX_ell[X]['ell{}'.format(l)][ids[i]]
                                for i,l in enumerate(ell[oi])
                            ]) for X in self.diagrams_all
                        ])
                    else:
                        # ndiag x nk X nell x N -> ndiag x (ids x nell) x N
                        PX_ell_list = np.stack([
                            np.vstack([
                                PX_ell[X]['ell{}'.format(l)][ids[i],
                                                             n::n_obs]
                                for i,l in enumerate(ell[oi])
                            ]) for X in self.diagrams_all
                        ])
                    self.chi2_decomposition['DD'] += self.data[oi].SN_kmax
                    self.chi2_decomposition['XD'][:,n] = \
                        np.einsum("ab...,b->a...", PX_ell_list,
                                  self.data[oi].inverse_cov_kmax \
                                      @ self.data[oi].signal_kmax)
                    self.chi2_decomposition['XX'][:,:,n] = \
                        np.einsum("ab...,bc,dc...->ad...", PX_ell_list,
                                  self.data[oi].inverse_cov_kmax,
                                  PX_ell_list)

            self._update_bias_params(params)
            self.splines_up_to_date = False
            self.dw_spline_up_to_date = False
            self.dwmu_spline_up_to_date = False

            bX = self._get_bias_coeff_for_chi2_decomposition()
            for n in range(n_obs):
                chi2 += np.einsum("ac,abc,bc->c", bX[:,n::n_obs],
                                  self.chi2_decomposition['XX'][:,:,n],
                                  bX[:,n::n_obs])
                chi2 -= 2*np.einsum("ab,ab->b", bX[:,n::n_obs],
                                    self.chi2_decomposition['XD'][:,n])
            chi2 += self.chi2_decomposition['DD']

        return chi2

    def _chi2_BAO(self, obs_id, params, de_model=None, q_tr_lo=None):

        self._update_params(params, de_model=de_model)
        self._update_AP_params(params, de_model=de_model, q_tr_lo=q_tr_lo)

        chi2 = 0.0
        n_obs = len(obs_id)

        for n,oi in enumerate(obs_id):

            if self.data[oi].BAO_kind == 'tr_lo':
                alpha_vec = np.array(
                    [self.params['alpha_lo'][n], self.params['alpha_tr'][n]])
            elif self.data[oi].BAO_kind == 'iso_AP':
                alpha_vec = np.array(
                    [self.params['alpha_iso'][n], self.params['alpha_AP'][n]])
            elif self.data[oi].BAO_kind == 'iso':
                alpha_vec = np.array([self.params['alpha_iso'][n]])
            diff = alpha_vec - self.data[oi].alphas
            Cinv_diff = self.data[oi].inv_BAO_cov @ diff
            chi2 += np.einsum("a...,a...", diff, Cinv_diff)

        return chi2

    def _chi2_bispectrum(self, obs_id, params, ell, de_model=None,
                         binning=None, convolve_window=False, q_tr_lo=None,
                         W_damping=None, chi2_decomposition=False,
                         compute_chi2_decomposition=True, ell_for_recon=None,
                         cnloB_mapping=None):
        ell_joint = np.unique(np.hstack([ell[oi] for oi in obs_id])).tolist()
        bins_kmax = [
            np.unique(
                np.vstack([self.data[oi].bins_kmax[i] for oi in obs_id \
                           if l in self.data[oi].ell]), axis=0
            )
            for i,l in enumerate(ell_joint)
        ]
        kfun = np.amin([self.data[oi].kfun for oi in obs_id])
        n_obs = len(obs_id)

        # for now we will disable chi2_decomposition...
        chi2_decomposition = False

        chi2 = 0.0
        if not chi2_decomposition:
            tri_has_changed, binning_has_changed = \
                self.Bisp.set_tri(bins_kmax, ell_joint, kfun, binning=binning)
            if self.data_tri_id_ell is not None:
                has_all_obs_id = np.all([oi in self.data_tri_id_ell.keys()
                                for oi in obs_id])
                if has_all_obs_id:
                    generate_tri_ids = np.any(
                        [[len(self.data_tri_id_ell[oi][i]) !=
                          len(self.data[oi].bins_kmax[i]) for i in range(len(ell[oi]))] for oi in obs_id]
                    )
                else:
                    generate_tri_ids = True
            if self.data_tri_id_ell is None or tri_has_changed \
                    or generate_tri_ids:
                self.data_tri_id_ell = {}
                tri_dtype = {'names':['f{}'.format(i) for i in range(3)],
                             'formats':3 * [self.Bisp.tri.dtype]}
                for oi in obs_id:
                    self.data_tri_id_ell[oi] = [np.sort(
                        np.intersect1d(
                            bins_kmax[i].view(tri_dtype),
                            np.ascontiguousarray(
                                self.data[oi].bins_kmax[i]).view(tri_dtype),
                            return_indices=True)[1]
                        ) for i,l in enumerate(ell[oi])]
            if binning:
                if de_model is None:
                    print("Bispectrum binning option only supported for "
                          "`de_model = 'lambda'`, `'w0'`, or `'w0wa'`.")
                    return
                tri_unique = self.Bisp.tri_eff_unique
                if len(np.atleast_1d(params['z'])) != self.Bisp.num_fiducials:
                    num_fiducials_has_changed = True
                else:
                    num_fiducials_has_changed = False
                do_binning_computation = tri_has_changed | \
                                         binning_has_changed | \
                                         num_fiducials_has_changed
                if not binning.get('effective', False) \
                        and do_binning_computation:
                    self.Bisp.set_fiducial_cosmology(params)
                    Pdw_eff = self.Pdw(tri_unique, self.Bisp.fiducial_cosmology,
                                       de_model, 0.6, ell_for_recon)
                    self.Bisp.init_Pdw_eff(Pdw_eff)
                    if self.Bisp.generate_discrete_kernels:
                        # print('Recompute (binned) kernels!')
                        Pdw = np.swapaxes(np.array([
                            self.Pdw(self.Bisp.grid.kmu123[:,j],
                                     self.Bisp.fiducial_cosmology,
                                     de_model, 0.6, ell_for_recon)
                            for j in range(3)
                        ]), 0, 1)
                        self.Bisp.init_Pdw(Pdw, ell_joint)
                        self.Bisp.compute_kernels_shell_average(
                            max(ell_joint))
                    else:
                        # print('Load (binned) kernels!')
                        self.Bisp.load_kernels_shell_average()
            else:
                tri_unique = self.Bisp.tri_unique

            Pdw = self.Pdw(tri_unique, params, de_model=de_model, mu=0.6,
                           ell_for_recon=ell_for_recon)
            if self.real_space:
                neff = None
            else:
                neff = np.atleast_2d(
                    np.einsum(
                        "ij,i...->i...", tri_unique[:,None],
                        np.squeeze(
                            self.Pdw_spline.eval_derivative(tri_unique))/Pdw
                    ).T
                ).T
            if binning and self.RSD_model == 'VDG_infty':
                if cnloB_mapping is not None:
                    coeff = cnloB_mapping(np.stack(
                        (self.params['avirB'],self.params['sv']),-1))
                    self.params['cnloB'] = \
                        - (coeff*self.params['avirB']**self.Bisp.pow_ctr \
                           + 0.5*self.params['sv']**self.Bisp.pow_ctr)

            self._update_AP_params(params, de_model=de_model,
                                  q_tr_lo=q_tr_lo)

            Bell = self.Bisp.Bell(Pdw, neff, self.params, ell_joint,  W_damping)

            for n,oi in enumerate(obs_id):
                ids = self.data_tri_id_ell[oi]
                if Bell['ell{}'.format(ell[oi][0])].ndim == 1: # N = 1
                    if self.data[oi].cov_is_block_diagonal:
                        diff = {}
                        for i,l in enumerate(ell[oi]):
                            n1 = sum(self.data[oi].nbins[:i])
                            n2 = sum(self.data[oi].nbins[:i+1])
                            diff[l] = Bell['ell{}'.format(l)][ids[i]] \
                                      - self.data[oi].signal_kmax[n1:n2]
                        Ldiff = np.zeros(sum(self.data[oi].nbins))
                        for i,l1 in enumerate(ell[oi]):
                            n1 = sum(self.data[oi].nbins[:i])
                            n2 = sum(self.data[oi].nbins[:i+1])
                            for j,l2 in enumerate(ell[oi][i:]):
                                key = 'ell{}ell{}'.format(l1,l2)
                                ids_i = self.data[oi].tri_id_ell2_in_ell1[key]
                                ids_j = self.data[oi].tri_id_ell1_in_ell2[key]
                                Ldiff[n1:n2][ids_i] += \
                                    self.data[oi].cholesky_diag[key] \
                                    * diff[l2][ids_j]
                    else:
                        Bell_list = np.hstack([Bell['ell{}'.format(l)][ids[i]]
                                               for i,l in enumerate(ell[oi])])
                        diff = Bell_list - self.data[oi].signal_kmax
                        Ldiff = self.data[oi].inverse_cov_kmax_cholesky @ diff
                else:
                    if self.data[oi].cov_is_block_diagonal:
                        diff = {}
                        for i,l in enumerate(ell[oi]):
                            n1 = sum(self.data[oi].nbins[:i])
                            n2 = sum(self.data[oi].nbins[:i+1])
                            diff[l] = Bell['ell{}'.format(l)][ids[i],n::n_obs] \
                                      - self.data[oi].signal_kmax[n1:n2,None]
                        Ldiff = np.zeros((sum(self.data[oi].nbins),
                                          diff[list(diff.keys())[0]].shape[1]))
                        for i,l1 in enumerate(ell[oi]):
                            n1 = sum(self.data[oi].nbins[:i])
                            n2 = sum(self.data[oi].nbins[:i+1])
                            for j,l2 in enumerate(ell[oi][i:]):
                                key = 'ell{}ell{}'.format(l1,l2)
                                ids_i = self.data[oi].tri_id_ell2_in_ell1[key]
                                ids_j = self.data[oi].tri_id_ell1_in_ell2[key]
                                Ldiff[n1:n2][ids_i] += \
                                    self.data[oi].cholesky_diag[key][:,None] \
                                    * diff[l2][ids_j]
                    else:
                        Bell_list = np.vstack(
                            [Bell['ell{}'.format(l)][ids[i],n::n_obs]
                             for i,l in enumerate(ell[oi])])
                        diff = Bell_list - self.data[oi].signal_kmax[:,None]
                        Ldiff = self.data[oi].inverse_cov_kmax_cholesky @ diff
                chi2 += np.einsum("a...,a...", Ldiff, Ldiff)
        else:
            if compute_chi2_decomposition:
                Pdw = self.Pdw(self.Bisp.tri_unique,
                               params, de_model=de_model,
                               ell_for_recon=ell_for_recon)
                if self.real_space:
                    neff = None
                else:
                    neff = self.Bisp.tri_unique * \
                           self.Pdw_spline.derivative(n=1)(
                               self.Bisp.tri_unique) / Pdw
                BX_ell = self.Bisp.BX_ell(Pdw, neff, self.params,
                                          ell=ell, W_damping=W_damping)
                BX_ell_list = np.zeros([sum(self.data[obs_id].nbins),
                                        len(self.Bisp_diagrams_all)])
                for i, X in enumerate(self.Bisp_diagrams_all):
                    BX_ell_list[:, i] = np.hstack([BX_ell[m][X] for m
                                                   in BX_ell.keys()])

                self.Bisp_chi2_decomposition = {}
                self.Bisp_chi2_decomposition['DD'] = \
                    self.data[obs_id].SN_kmax
                self.Bisp_chi2_decomposition['XD'] = BX_ell_list.T \
                    @ self.data[obs_id].inverse_cov_kmax \
                    @ self.data[obs_id].signal_kmax
                self.Bisp_chi2_decomposition['XX'] = BX_ell_list.T \
                    @ self.data[obs_id].inverse_cov_kmax @ BX_ell_list

            self._update_bias_params(params)
            self.splines_up_to_date = False
            self.dw_spline_up_to_date = False
            self.dwmu_spline_up_to_date = False

            bX = self._get_bias_coeff_for_Bisp_chi2_decomposition()
            chi2 += (bX @ self.Bisp_chi2_decomposition['XX'] @ bX -
                     2*bX @ self.Bisp_chi2_decomposition['XD'] +
                     self.Bisp_chi2_decomposition['DD'])

        return chi2

    def chi2(self, obs_id, params, kmax, de_model=None, binning=None,
             q_tr_lo=None, W_damping=None, chi2_decomposition=False,
             AM_priors=None, ell_for_recon=None, cnloB_mapping=None,
             use_Jeffreys=False):
        r"""Compute the :math:`\chi^2 for the given configurations`.

        Generates the selected power spectrum multipoles for the specified set
        of parameters, and returns the :math:`\chi^2` evaluated with the
        specified :math:`k_\mathrm{max}` for the specified data sample.

        Parameters
        ----------
        obs_id: str
            Identifier of the data sample.
        params: dict
            Dictionary containing the list of total model parameters which are
            internally used by the emulator. The keyword/value pairs of the
            dictionary specify the names and the values of the parameters,
            respectively.
        kmax: float or list
            Maximum wavemode up to which the :math:`\chi^2` is computed. If a
            float is passed, this is used for all the multipoles,
            else each value refers to a given multipoles.
        de_model: str, optional
            String that determines the dark energy equation of state. Can be
            chosen from the list [`"lambda"`, `"w0"`, `"w0wa"`] to work with
            the standard cosmological parameters, or be left undefined to use
            only :math:`\sigma_{12}`. Defaults to **None**.
        binning: dict, optional

        convolve_window: bool, optional

        q_tr_lo: list or numpy.ndarray, optional
            List containing the user-provided AP parameters, in the form
            :math:`(q_\perp, q_\parallel)`. If provided, prevents
            computation from correct formulas (ratios of angular diameter
            distances and expansion factors wrt to the corresponding quantities
            of the fiducial cosmology). Defaults to **None**.
        W_damping: Callable[[float, float], float], optional
            Function returning the shape of the pairwise velocity generating
            function in the large scale limit, :math:`r\rightarrow\infty`. The
            function accepts two floats as arguments, corresponding to the
            wavemode :math:`k` and the cosinus of the angle between pair
            separation and line of sight :math:`\mu`, and returns a float. This
            function is used only with the **VDG_infty** model. If **None**, it
            uses the free kurtosis distribution defined by **_W_kurt**.
            Defaults to **None**.
        chi2_decomposition: bool, optional
            Flag to determine if the :math:`\chi^2` is computed using the fast
            :math:`\chi^2` decomposition (**True**) or not (**False**).
            Defaults to **False**.
        ell_for_recon: list, optional
            List of :math:`\ell` values used for the reconstruction of the
            2d leading-order IR-resummed power spectrum. If **None**, all the
            even multipoles up to :math:`\ell=6` are used in the
            reconstruction. Defaults to **None**.

        Returns
        -------
        chi2: float
            Value of the :math:`\chi^2`.
        """
        obs_id = [obs_id] if not isinstance(obs_id, list) else obs_id

        def stat_group(stat):
            if stat in ['powerspectrum', 'powerspectrum+BAO']:
                return 'powerspectrum'
            return stat

        if not isinstance(kmax, dict):
            kmax_dict = {}
            for oi in obs_id:
                kmax_dict[oi] = kmax
            kmax = kmax_dict

        ell = {}
        for oi in obs_id:
            if (not self.data[oi].kmax_is_set or
                (self.data[oi].kmax != kmax[oi] and self.data[oi].kmax !=
                    [kmax[oi] for i in range(self.data[oi].n_ell)])):
                        self.data[oi].set_kmax(kmax[oi])
                        if self.data[oi].stat in ['powerspectrum',
                                                  'powerspectrum+BAO']:
                            self.chi2_decomposition = None
                        elif self.data[oi].stat == 'bispectrum':
                            self.Bisp_chi2_decomposition = None
            ell[oi] = self.data[oi].ell

        obs_id_stat = {}
        for oi in obs_id:
            stat = stat_group(self.data[oi].stat)
            if stat not in obs_id_stat:
                obs_id_stat[stat] = [oi]
            else:
                obs_id_stat[stat].append(oi)
        for stat in obs_id_stat:
            ordered_obs_id_stat = sorted([oi for oi in obs_id_stat[stat]],
                                         key=lambda x: self.data[x].zeff)
            obs_id_stat[stat] = ordered_obs_id_stat

        if binning is None:
            binning = {stat: None for stat in obs_id_stat}
        elif not isinstance(binning, dict):
            binning = {stat: binning for stat in obs_id_stat}
        else:
            binning_temp = {}
            for stat in obs_id_stat:
                if stat in binning:
                    binning_temp[stat] = binning[stat]
                elif stat == 'powerspectrum' and 'powerspectrum+BAO' in binning:
                    binning_temp[stat] = binning['powerspectrum+BAO']
                elif obs_id_stat[stat][0] in binning:
                    binning_temp[stat] = binning[obs_id_stat[stat][0]]
                else:
                    binning_temp[stat] = None
            binning = binning_temp

        if W_damping is None:
            W_damping = {stat:None for stat in obs_id_stat}
            """ for stat in obs_id_stat:
                if 'VDG_infty' in self.model:
                    if stat == 'powerspectrum':
                        W_damping[stat] = self._W_kurt
                    elif stat == 'bispectrum':
                        W_damping[stat] = self._WB_kurt
                elif 'EFT' in self.model:
                    if stat == 'powerspectrum':
                        W_damping[stat] = lambda k, mu: 1.0
                    elif stat == 'bispectrum':
                        W_damping[stat] = lambda tri, mu1, mu2, mu3: 1.0 """
        elif not isinstance(W_damping, dict):
            W_damping = {stat: W_damping for stat in obs_id_stat}
        else:
            W_damping_temp = {}
            for stat in obs_id_stat:
                if stat in W_damping:
                    W_damping_temp[stat] = W_damping[stat]
                elif stat == 'powerspectrum' and 'powerspectrum+BAO' in W_damping:
                    W_damping_temp[stat] = W_damping['powerspectrum+BAO']
                elif stat == 'powerspectrum' and 'powerspectrum' in W_damping:
                    W_damping_temp[stat] = W_damping['powerspectrum']
                else:
                    W_damping_temp[stat] = None
            W_damping = W_damping_temp

        if all([self.data[oi].mixing_matrix_exists for oi in obs_id]):
            convolve_window = True
        else:
            convolve_window = False

        if chi2_decomposition:
            # check if cosmological + RSD parameters have changed, if so,
            # re-evaluate chi2 decomposition
            if de_model is None and self.use_Mpc:
                check_params = (self.params_list + self.RSD_params_list +
                                self.obs_syst_params_list)
            elif de_model is None and not self.use_Mpc:
                check_params = self.params_list + ['h'] + \
                               self.RSD_params_list + self.obs_syst_params_list
            else:
                check_params = self.params_shape_list + \
                               self.de_model_params_list[de_model] + \
                               self.RSD_params_list + self.obs_syst_params_list
                if 'Ok' not in params:
                    check_params.remove('Ok')

            for p in self.RSD_params_list + self.obs_syst_params_list:
                if p not in params:
                    check_params.remove(p)

            if binning != self.X_binning:
                self.chi2_decomposition = None
                self.X_binning = binning

            if self.chi2_decomposition_convolve_window != convolve_window:
                self.chi2_decomposition = None
                self.chi2_decomposition_convolve_window = convolve_window

            params_changed = True if \
                np.any([params[p] != self.params[p] for p in check_params]) \
                else False
            compute_chi2_decomposition = True if params_changed \
                or self.chi2_decomposition is None else False
            compute_Bisp_chi2_decomposition = True if params_changed \
                or self.Bisp_chi2_decomposition is None else False
        else:
            compute_chi2_decomposition = None
            compute_Bisp_chi2_decomposition = None

        if AM_priors is not None:
            check_obs = [x in obs_id for x in AM_priors]
            if not any(check_obs):
                temp = {}
                for oi in obs_id:
                    temp[oi] = AM_priors
                AM_priors = temp
            else:
                for oi in obs_id:
                    if oi not in AM_priors:
                        AM_priors[oi] = {}
            if 'bispectrum' in obs_id_stat:
                # remove 'NP0' from AM dictionary
                # since NP0 also appears in the bispectrum model
                for oi in AM_priors:
                    if 'NP0' in AM_priors[oi]:
                        AM_priors[oi].pop('NP0')


        # sort params dictionary:
        # - make sure that all redshifts appear corresponding to the redshifts
        #   stored in the data objects for all given obs_ids
        # - make sure that if they appear multiple times (=N) that they all
        #   appear the same number of times
        # - reorder the params arrays such that o1(1),o2(1),...,o1(2),o2(2),...,
        #   o1(N),o2(N),...

        chi2 = np.array([0.0])
        for stat in obs_id_stat:
            # unique_z, counts = np.unique(params['z'], return_counts=True)
            # match_zeff = (unique_z == np.sort([self.data[oi].zeff
            #                                    for oi in obs_id_stat[stat]]))
            # if not np.all(match_zeff) or len(set(counts)) != 1:
            #     raise AssertionError(
            #         "The list of redshifts either does not match the redshifts"
            #         " of the data samples, or not all redshifts have the same"
            #         " number of occurrences.")
            # ids_sorting = np.argsort(params['z'])[
            #     np.arange(len(np.atleast_1d(params['z']))).reshape(
            #         len(obs_id_stat[stat]),counts[0]).flatten(order='F')]
            # nbar = np.tile(
            #     np.hstack([self.data[oi].nbar for oi in obs_id_stat[stat]]),
            #     counts[0])
            # self.define_nbar(nbar)
            # Hfid = np.tile(
            #     np.hstack([self.data[oi].fiducial_cosmology[0]
            #                for oi in obs_id_stat[stat]]),
            #     counts[0])
            # Dmfid = np.tile(
            #     np.hstack([self.data[oi].fiducial_cosmology[1]
            #                for oi in obs_id_stat[stat]]),
            #     counts[0])
            # self.define_fiducial_cosmology(HDm_fid=[Hfid,Dmfid])
            # params_eval = {}
            # for p in params:
            #     params_eval[p] = np.atleast_1d(params[p])[ids_sorting]
            # params_eval = self._order_params_for_obs_id(params, obs_id_stat[stat])
            params = {k: v.copy() for k, v in params.items()}
            if stat == 'powerspectrum' or stat == 'powerspectrum+BAO':
                chi2 += self._chi2_powerspectrum(
                    obs_id_stat[stat], params,
                    {oi:ell[oi] for oi in obs_id_stat[stat]},
                    de_model=de_model, binning=binning[stat],
                    convolve_window=convolve_window,
                    q_tr_lo=q_tr_lo, W_damping=W_damping[stat],
                    chi2_decomposition=chi2_decomposition,
                    compute_chi2_decomposition=compute_chi2_decomposition,
                    AM_priors=AM_priors, ell_for_recon=ell_for_recon,
                    use_Jeffreys=use_Jeffreys
                )
            elif stat == 'bispectrum':
                chi2 += self._chi2_bispectrum(
                    obs_id_stat[stat], params,
                    {oi:ell[oi] for oi in obs_id_stat[stat]},
                    de_model=de_model, binning=binning[stat],
                    convolve_window=convolve_window,
                    q_tr_lo=q_tr_lo, W_damping=W_damping[stat],
                    chi2_decomposition=chi2_decomposition,
                    compute_chi2_decomposition=compute_Bisp_chi2_decomposition,
                    ell_for_recon=ell_for_recon, cnloB_mapping=cnloB_mapping
                )
            else:
                print('Warning! Unrecognised statistic - ignoring '
                      'contribution to chi-square.')

        return chi2

    # currently only applicable for Pell
    def conditional_posterior(self, obs_id, params, kmax, AM_priors,
                              de_model=None, binning=None, q_tr_lo=None,
                              W_damping=None, ell_for_recon=None):
        def atleast_2d_last(x):
            x = np.asarray(x)
            if x.ndim == 0:
                return x.reshape((1, 1))
            elif x.ndim == 1:
                return x[:, np.newaxis]
            else:
                return x

        def atleast_3d_last(x):
            x = np.asarray(x)
            if x.ndim == 0:
                return x.reshape((1, 1, 1))
            elif x.ndim == 1:
                return x[:, np.newaxis, np.newaxis]
            elif x.ndim == 2:
                if len(params_to_marg_all) > 1:
                    return x[..., np.newaxis]
                else:
                    return x[:, np.newaxis, :]
            else:
                return x

        def join_diagrams(PX_ell, p_list, diagrams_to_marg, diagrams_to_marg_all):
            diagrams_to_join = [x for x in self.diagrams_to_marg[p_list[0]][1:]]
            col_to_join = [diagrams_to_marg_all.index(x) for x in diagrams_to_join]
            col_to_keep = np.delete(
                np.arange(len(diagrams_to_marg_all)), col_to_join)
            PX_ell = np.add.reduceat(PX_ell, col_to_keep, axis=1)
            for d in diagrams_to_join:
                diagrams_to_marg_all.remove(d)
            for oi in obs_id:
                if self.data[oi].composition is not None:
                    for spec in self.data[oi].composition:
                        if any([p in params_to_marg[oi][spec] for p in p_list]):
                            diagrams_to_marg[oi][spec] = [
                                x for x in diagrams_to_marg[oi][spec]
                                if x not in diagrams_to_join
                            ]
                else:
                    if any([p in params_to_marg[oi] for p in p_list]):
                        diagrams_to_marg[oi] = [x for x in diagrams_to_marg[oi]
                                                if x not in diagrams_to_join]
            return PX_ell

        obs_id = [obs_id] if not isinstance(obs_id, list) else obs_id
        n_obs = len(obs_id)

        if not isinstance(kmax, dict):
            kmax_dict = {}
            for oi in obs_id:
                kmax_dict[oi] = kmax
            kmax = kmax_dict

        ell = {}
        for oi in obs_id:
            if (not self.data[oi].kmax_is_set or
                (self.data[oi].kmax != kmax[oi] and self.data[oi].kmax !=
                    [kmax[oi] for i in range(self.data[oi].n_ell)])):
                        self.data[oi].set_kmax(kmax[oi])
                        if self.data[oi].stat == 'powerspectrum':
                            self.chi2_decomposition = None
                        elif self.data[oi].stat == 'bispectrum':
                            self.Bisp_chi2_decomposition = None
            ell[oi] = self.data[oi].ell
        ell_joint = np.unique(np.hstack([ell[oi] for oi in obs_id])).tolist()
        bins_kmax = [np.unique(np.hstack([self.data[oi].bins_kmax[i]
                                          for oi in obs_id \
                                          if l in self.data[oi].ell]))
                     for i,l in enumerate(ell_joint)]
        nbins_kmax = [len(bins) for bins in bins_kmax]

        if all([self.data[oi].mixing_matrix_exists for oi in obs_id]):
            convolve_window = True
        else:
            convolve_window = False

        check_obs = [x in obs_id for x in AM_priors]
        if not any(check_obs):
            temp = {}
            for oi in obs_id:
                temp[oi] = AM_priors
            AM_priors = temp
        else:
            for oi in obs_id:
                if oi not in AM_priors:
                    AM_priors[oi] = {}

        params_to_marg = {}
        diagrams_to_marg = {}
        n_species = []
        for oi in obs_id:
            if self.data[oi].composition is not None:
                params_to_marg[oi] = {}
                diagrams_to_marg[oi] = {}
                for spec in self.data[oi].composition:
                    if spec not in AM_priors[oi]:
                        AM_priors[oi][spec] = {}
                    params_to_marg[oi][spec] = [p for p in
                        AM_priors[oi][spec] if p in self.diagrams_to_marg]
                    diagrams_to_marg[oi][spec] = [
                        d for p in params_to_marg[oi][spec] \
                        if p in self.diagrams_to_marg for d in
                        self.diagrams_to_marg[p]
                    ]
                n_species.append(len(self.data[oi].composition))
            else:
                params_to_marg[oi] = [p for p in AM_priors[oi] \
                                        if p in self.diagrams_to_marg]
                diagrams_to_marg[oi] = [
                    d for p in params_to_marg[oi]
                    if p in self.diagrams_to_marg
                    for d in self.diagrams_to_marg[p]
                ]
                n_species.append(1)
        n_species_all = sum(n_species)
        if self.data[oi].composition is not None:
            params_to_marg_all = list(set(
                [p for oi in obs_id for spec in params_to_marg[oi]
                    for p in params_to_marg[oi][spec]]
            ))
            for oi in obs_id:
                for spec in params_to_marg[oi]:
                    ids_oi = np.where(params[spec]['z'] == \
                        self.data[oi].composition[spec]['zeff'])
                    for p in params_to_marg[oi][spec]:
                        if p in params[spec]:
                            params[spec][p][ids_oi] = 0.0
        else:
            params_to_marg_all = list(set([p for oi in obs_id for p \
                                            in params_to_marg[oi]]))
            for oi in obs_id:
                ids_oi = np.where(params['z'] == self.data[oi].zeff)
                for p in params_to_marg[oi]:
                    if p in params:
                        params[p][ids_oi] = 0.0
        diagrams_to_marg_all = [
            d for p in params_to_marg_all if p in self.diagrams_to_marg
            for d in self.diagrams_to_marg[p]
        ]

        convolve_obs_id = obs_id if convolve_window else None
        Pell = self.Pell(bins_kmax, params, ell_joint,
                         de_model=de_model, binning=binning,
                         obs_id=convolve_obs_id, q_tr_lo=q_tr_lo,
                         W_damping=W_damping, ell_for_recon=ell_for_recon,
                         preserve_param_order=False)

        PX_ell = self.PX_ell(bins_kmax, params, ell_joint,
                             diagrams_to_marg_all, binning=binning,
                             obs_id=convolve_obs_id, de_model=de_model,
                             q_tr_lo=q_tr_lo, W_damping=W_damping,
                             ell_for_recon=ell_for_recon,
                             preserve_param_order=False)
        bX = self._get_bias_coeff_for_AM(diagrams_to_marg_all)

        PX_ell_list = np.concatenate([PX_ell[ell] for ell in PX_ell])
        PX_ell_list *= bX
        if 'g21' in params_to_marg_all or 'bGam3' in params_to_marg_all:
            PX_ell_list = join_diagrams(PX_ell_list, ['g21','bGam3'],
                                        diagrams_to_marg,
                                        diagrams_to_marg_all)
        if 'cnlo' in params_to_marg_all:
            PX_ell_list = join_diagrams(PX_ell_list, ['cnlo'], diagrams_to_marg,
                                        diagrams_to_marg_all)
        PX_ell_list = atleast_3d_last(PX_ell_list)

        n_samples_all = PX_ell_list.shape[-1]
        n_samples = int(n_samples_all/n_species_all)
        ids_oi = [
            np.array(
                [np.arange(n_samples_all)[i:i+n_species[j]] for i in
                 range(sum(n_species[:j]), n_samples_all, n_species_all)
                ]
            ).ravel() for j in range(n_obs)
        ]

        cpd_mu = {}
        cpd_var = {}

        for n,oi in enumerate(obs_id):
            ids_k = [np.intersect1d(bins_kmax[i], self.data[oi].bins_kmax[i],
                                    return_indices=True)[1]
                        for i,l in enumerate(ell[oi])]
            Pell_list = np.concatenate(
                    [atleast_2d_last(
                        Pell['ell{}'.format(l)])[ids_k[i],n::n_obs]
                        for i,l in enumerate(ell[oi])]
            )
            diff = np.squeeze(Pell_list - self.data[oi].signal_kmax[:,None])

            for i,l in enumerate(ell[oi]):
                ids_k[i] += np.sum([len(bins_kmax[j])
                                    for j,L in enumerate(ell_joint)
                                    if L < l], dtype=int)
            PX_ell_list_oi = PX_ell_list[np.hstack([*ids_k])][..., ids_oi[n]]
            if self.data[oi].composition is not None:
                mu = np.array([AM_priors[oi][spec][p][0] for spec
                                in self.data[oi].composition for p \
                                in params_to_marg[oi][spec]])
                sigma = np.array([AM_priors[oi][spec][p][1] for spec
                                    in self.data[oi].composition for p \
                                    in params_to_marg[oi][spec]])
                X_marg = np.tile(
                    [diagrams_to_marg_all.index(d) for spec
                        in self.data[oi].composition
                        for d in diagrams_to_marg[oi][spec]], (n_samples, 1)
                ).T
                spec_marg = np.r_[
                    tuple(slice(i, PX_ell_list_oi.shape[-1], n_species[n])
                            for i,spec in enumerate(self.data[oi].composition)
                            for d in diagrams_to_marg[oi][spec])
                ].reshape(-1, n_samples)
                PX_ell_list_oi = PX_ell_list_oi[:, X_marg,
                                                spec_marg].squeeze()
            else:
                mu = np.array([AM_priors[oi][p][0] for p \
                                in params_to_marg[oi]])
                sigma = np.array([AM_priors[oi][p][1] for p \
                                    in params_to_marg[oi]])
                X_marg = [diagrams_to_marg_all.index(d) for d \
                            in diagrams_to_marg[oi]]
                PX_ell_list_oi = PX_ell_list_oi[:, X_marg].squeeze()

            Cinv_diff = self.data[oi].inverse_cov_kmax @ diff
            if self.data[oi].composition is not None:
                n_params_to_marg = sum([len(p) for p
                                        in params_to_marg[oi].values()])
            else:
                n_params_to_marg = len(params_to_marg[oi])
            if n_params_to_marg > 1:
                Aij = np.einsum(
                    "mi...,mj...->ij...", PX_ell_list_oi,
                    np.tensordot(self.data[oi].inverse_cov_kmax,
                                    PX_ell_list_oi, axes=1)
                )
                Aij += np.diag(
                    1.0 / sigma**2)[(...,)+(np.newaxis,)*(Aij.ndim-2)]
                Aij_inv = np.linalg.inv(Aij.T).T
                Bi = -np.einsum("mi...,m...->i...", PX_ell_list_oi,
                                Cinv_diff)
                Bi += (mu / sigma**2)[(...,)+(np.newaxis,)*(Bi.ndim-1)]
                cpd_mu[oi] = Aij_inv @ Bi
                cpd_var[oi] = Aij_inv
            else:
                A = np.einsum(
                    "m...,m...", PX_ell_list_oi,
                        self.data[oi].inverse_cov_kmax @ PX_ell_list_oi
                )
                A += 1.0 / sigma**2
                A_inv = 1.0 / A
                B = -np.einsum("m...,m...", PX_ell_list_oi, Cinv_diff)
                B += mu / sigma**2
                cpd_mu[oi] = A_inv * B
                cpd_var[oi] = A_inv

        cpd_dict = {'mean':cpd_mu, 'covariance':cpd_var}
        return cpd_dict
