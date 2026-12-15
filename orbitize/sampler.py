import abc
import multiprocessing as mp
import os
import sys
import time
import warnings

import astropy.constants as consts
import astropy.units as u
import dynesty
import matplotlib.pyplot as plt
import nautilus
import numpy as np
import ptemcee
from astropy.time import Time

import orbitize.kepler
import orbitize.lnlike
import orbitize.marginalizer
import orbitize.priors
import orbitize.results


class Sampler(abc.ABC):
    """
    Abstract base class for sampler objects.
    All sampler objects should inherit from this class.

    Written: Sarah Blunt, 2018
    """

    def __init__(
        self,
        system,
        like="chi2_lnlike",
        custom_lnlike=None,
        chi2_type="standard",
        marginalizers=None,
    ):
        self.system = system

        # check if `like` is a string or a function
        if callable(like):
            self.lnlike = like
        else:
            self.lnlike = getattr(orbitize.lnlike, like)

        self.custom_lnlike = custom_lnlike
        self.chi2_type = chi2_type
        # check if need to handle covariances
        self.has_corr = np.any(~np.isnan(self.system.data_table["quant12_corr"]))

        if marginalizers is None:
            self.marginalizers = []
            start_quants = set(
                np.array(
                    np.unique(self.system.data_table["quant_type"]),
                    dtype=np.dtypes.StringDType,
                )
            )
            params = set(self.system.labels)
            if (
                self.system.num_secondary_bodies == 1
                and len({"radec", "seppa"} & start_quants) > 0
                and self.system.mass_err != 0
                and not (set(orbitize.marginalizer.OFTeI_seppa.MARG_PARAMS) - params)
                and not (set(orbitize.marginalizer.OFTeI_seppa.REQ_PARAMS) - params)
            ):
                # Automatically use OFTeI
                self.system.convert_data_table_radec2seppa()
                self.has_corr = np.any(
                    ~np.isnan(self.system.data_table["quant12_corr"])
                )
                ind = self.system.data_table["quant_type"] == "seppa"
                epochs = self.system.data_table["epoch"][ind]
                sep = self.system.data_table["quant1"][ind]
                pa = self.system.data_table["quant2"][ind]
                sep_err = self.system.data_table["quant1_err"][ind]
                pa_err = self.system.data_table["quant2_err"][ind]
                if self.has_corr:
                    covar = self.system.data_table["quant12_corr"][ind]
                else:
                    covar = np.zeros(len(epochs))
                sma_prior = self.system.sys_priors[self.system.param_idx["sma1"]]
                mass_prior = orbitize.priors.GaussianPrior(
                    self.system.stellar_or_system_mass, self.system.mass_err
                )
                per_prior = self.system.sys_priors[self.system.param_idx["per1"]]
                implicit_mass_prior = orbitize.priors.OFTeIMassPrior(
                    sma_prior.minval,
                    sma_prior.maxval,
                    per_prior.minval,
                    per_prior.maxval,
                )
                reweight_prior = orbitize.priors.OFTeIMassReweightPrior(
                    implicit_mass_prior, mass_prior, self.system.basis
                )
                self.system.reweight_priors.append(reweight_prior)
                marg = orbitize.marginalizer.OFTeI_seppa(
                    epochs,
                    sep,
                    pa,
                    sep_err,
                    pa_err,
                    covar,
                    self.system.tau_ref_epoch,
                )
                self.marginalizers = [marg]
        else:
            self.marginalizers = marginalizers

        # TODO: multiplanet
        marginalized_param_labels_set = {
            label for marg in self.marginalizers for label in marg.MARG_PARAMS
        }
        fitted_param_labels_set = set(system.labels) - marginalized_param_labels_set

        self.gaia_marg = np.any([marg.GAIA for marg in self.marginalizers])

        self.fitted_param_labels = []
        self.marg_param_labels = []
        self.fitted_param_sys_idx = []
        self.marg_param_sys_idx = []
        self.fitted_priors = []
        self.marg_priors = []
        self.fitted_param_idx = {}
        self.marg_param_idx = {}
        fitted_param_counter = 0
        marg_param_counter = 0
        for i, (label, prior) in enumerate(
            zip(self.system.labels, self.system.sys_priors)
        ):
            if label in fitted_param_labels_set:
                self.fitted_priors.append(prior)
                self.fitted_param_labels.append(label)
                self.fitted_param_sys_idx.append(i)
                self.fitted_param_idx[label] = fitted_param_counter
                fitted_param_counter += 1
            else:
                self.marg_priors.append(prior)
                self.marg_param_labels.append(label)
                self.marg_param_sys_idx.append(i)
                self.marg_param_idx[label] = marg_param_counter
                marg_param_counter += 1
        self.total_param_num = len(self.system.sys_priors)
        quants = set(
            np.array(
                np.unique(self.system.data_table["quant_type"]),
                dtype=np.dtypes.StringDType,
            )
        )
        marg_quants = {
            quant_type for marg in self.marginalizers for quant_type in marg.QUANT_TYPES
        }
        self.blob_labels = ["lnlike"] + self.marg_param_labels

        # Quantity types which will not be evaluated during marginalization (i.e. rv for seppa OFTeI)
        self.non_marg_quants = list(quants - marg_quants)
        # Instead of performing marginalization, draw the marginalized parameters
        # directly from their priors so they are guaranteed to be within prior domain
        self.force_valid_marg = False

        if not orbitize.marginalizer.compatible_params(
            self.marginalizers, self.fitted_param_labels, quants
        ):
            raise ValueError("Marginalizers and basis or data are incompatible")

    @abc.abstractmethod
    def run_sampler(self, total_orbits):
        pass

    def _logl(self, fitted_params):
        """
        log likelihood function that interfaces with the orbitize objects
        Comptues the sum of the log likelihoods of the data given the input model

        Args:
            params (np.array of float): RxM array
                of fitting parameters, where R is the number of
                parameters being fit, and M is the number of orbits
                we need model predictions for. Must be in the same order
                documented in System() above. If M=1, this can be a 1d array.

        Returns:
            float: sum of all log probablities of the data given input model and marginalized parameters
            float: sum of all loglikelihoods of the data and sampled marginalized parameters given input model
            *floats: sampled marginalized parameters

        """
        input_shape = fitted_params.shape
        if len(input_shape) == 1:
            num_orbits = 1
            params = np.full((self.total_param_num,), np.nan)
        else:
            num_orbits = input_shape[1]
            params = np.full((self.total_param_num, num_orbits), np.nan)
        params[self.fitted_param_sys_idx] = fitted_params

        total_lnlike = 0
        total_lnprob = 0
        all_calculated_values = {}
        if self.force_valid_marg:
            samples = [
                (
                    np.squeeze(prior.draw_samples(num_orbits))
                    if hasattr(prior, "draw_samples")
                    else np.squeeze(np.ones(num_orbits) * prior)
                )
                for prior in self.marg_priors
            ]
            params[self.marg_param_sys_idx] = samples

        else:
            for marg in self.marginalizers:
                req_param_idx = [
                    self.system.param_idx[label] for label in marg.REQ_PARAMS
                ]
                marg_param_idx = [
                    self.system.param_idx[label] for label in marg.MARG_PARAMS
                ]
                req_params = params[req_param_idx]
                partial_lnprob, partial_lnlike, marg_params, calculated_values = (
                    marg.apply(req_params, all_calculated_values)
                )
                if np.isscalar(marg_params):
                    if hasattr(
                        self.system.sys_priors[marg_param_idx[0]], "compute_lnprob"
                    ):
                        partial_lnprob += (
                            self.system.sys_priors[marg_param_idx[0]]
                            .compute_lnprob(np.array([marg_params]))
                            .item()
                        )
                else:
                    for i, param in zip(marg_param_idx, marg_params):
                        if hasattr(self.system.sys_priors[i], "compute_lnprob"):
                            partial_lnprob += (
                                self.system.sys_priors[i].compute_lnprob(
                                    np.array([param])
                                )
                            ).item()
                if np.isneginf(partial_lnprob):
                    return -np.inf, -np.inf, *params[self.marg_param_sys_idx]
                total_lnprob += partial_lnprob
                total_lnlike += partial_lnlike
                params[marg_param_idx] = marg_params
                all_calculated_values.update(
                    calculated_values
                )  # i.e. astr_tanom, rv_eanom

            for reweight_prior in self.system.reweight_priors:
                total_lnprob += reweight_prior.compute_lnprob(params).item()

            if np.isneginf(total_lnprob):
                return -np.inf, -np.inf, *params[self.marg_param_sys_idx]

        lnlikes_sum = 0
        if self.force_valid_marg or len(self.non_marg_quants) > 0:
            # compute the model based on system params
            model, jitter = self.system.compute_model(params)

            # fold data/errors to match model output shape. In particualr, quant1/quant2 are interleaved
            data = np.array(
                [self.system.data_table["quant1"], self.system.data_table["quant2"]]
            ).T

            # errors below required for lnlike function below
            errs = np.array(
                [
                    self.system.data_table["quant1_err"],
                    self.system.data_table["quant2_err"],
                ]
            ).T
            # covariances/correlations, if applicable
            # we're doing this check now because the likelihood computation is much faster if we can skip it.
            if self.has_corr:
                corrs = self.system.data_table["quant12_corr"]
            else:
                corrs = None

            # grab all seppa indices
            if "seppa" in self.non_marg_quants:
                seppa_indices = self.system.all_seppa
            else:
                seppa_indices = ()
            if self.force_valid_marg:
                non_marg_data = data
                non_marg_errs = errs
                non_marg_corrs = corrs
                non_marg_model = model
                non_marg_jitter = jitter
            else:
                non_marg_mask = np.isin(
                    np.astype(self.system.data_table["quant_type"], str),
                    self.non_marg_quants,
                )
                non_marg_data = data[non_marg_mask]
                non_marg_errs = errs[non_marg_mask]
                if corrs is not None:
                    non_marg_corrs = corrs[non_marg_mask]
                else:
                    non_marg_corrs = None
                non_marg_model = model[non_marg_mask]
                non_marg_jitter = jitter[non_marg_mask]

            # compute lnlike
            lnlikes = self.lnlike(
                non_marg_data,
                non_marg_errs,
                non_marg_corrs,
                non_marg_model,
                non_marg_jitter,
                seppa_indices,
                chi2_type=self.chi2_type,
            )

            # return sum of lnlikes (aka product of likeliehoods)
            lnlikes_sum += np.nansum(lnlikes, axis=(0, 1))

        if self.custom_lnlike is not None:
            lnlikes_sum += self.custom_lnlike(params)

        if self.system.hipparcos_IAD is not None:
            # compute Ra/Dec predictions at the Hipparcos IAD epochs
            raoff_model, deoff_model, _, _ = self.system.compute_all_orbits(
                params, epochs=self.system.hipparcos_IAD.epochs_mjd
            )

            (raoff_model_hip_epoch, deoff_model_hip_epoch, _, _) = (
                self.system.compute_all_orbits(
                    params,
                    epochs=Time(
                        [self.system.hipparcos_IAD.alphadec0_epoch],
                        format="jyear",
                    ).mjd,
                )
            )

            # subtract off position of star at reference Hipparcos epoch
            raoff_model[:, 0, :] -= raoff_model_hip_epoch[:, 0, :]
            deoff_model[:, 0, :] -= deoff_model_hip_epoch[:, 0, :]

            # select body 0 raoff/deoff predictions & feed into Hip IAD lnlike fn
            lnlikes_sum += self.system.hipparcos_IAD.compute_lnlike(
                raoff_model[:, 0, :],
                deoff_model[:, 0, :],
                params,
                self.system.param_idx,
            )

        if self.system.gaia is not None and (
            not self.gaia_marg or self.force_valid_marg
        ):
            if hasattr(self.system.gaia, "epochs_mjd"):
                # DR4 readers already provide MJD(TCB); do not reinterpret as UTC.
                gaiahip_epochs = self.system.gaia.epochs_mjd
            else:
                gaiahip_epochs = np.append(
                    self.system.gaia.hipparcos_epoch.mjd,
                    self.system.gaia.gaia_epoch.mjd,
                )

            # System handles conversion from the active fitting basis.
            raoff_model, deoff_model, _, _ = self.system.compute_all_orbits(
                params,
                epochs=gaiahip_epochs,
                params_basis="fitting",
            )

            # select body 0 raoff/deoff predictions & feed into Gaia module lnlike fn
            lnlikes_sum += self.system.gaia.compute_lnlike(
                raoff_model[:, 0, :],
                deoff_model[:, 0, :],
                params,
                self.system.param_idx,
            )
        total_lnprob += lnlikes_sum
        total_lnlike += lnlikes_sum

        marg_params = params[self.marg_param_sys_idx]

        return total_lnprob, total_lnlike, *marg_params


class OFTI(
    Sampler,
):
    """
    OFTI Sampler

    Args:
        system (system.System): ``system.System`` object
        like (string): name of likelihood function in ``lnlike.py``
        custom_lnlike (func): ability to include an addition custom likelihood
            function in the fit. The function looks like
            ``clnlikes = custon_lnlike(params)`` where ``params`` is a RxM array
            of fitting parameters, where R is the number of orbital paramters
            (can be passed in system.compute_model()),
            and M is the number of orbits we need model predictions for.
            It returns ``clnlikes`` which is an array of
            length M, or it can be a single float if M = 1.

    Written: Isabel Angelo, Sarah Blunt, Logan Pearce, 2018
    """

    def __init__(
        self, system, like="chi2_lnlike", custom_lnlike=None, chi2_type="standard"
    ):
        super().__init__(
            system,
            like=like,
            chi2_type=chi2_type,
            custom_lnlike=custom_lnlike,
            marginalizers=[],
        )

        warnings.warn(
            "OFTI is depracated. Please use MCMC with OFTeI marginalization for faster and more accurate results."
        )

        if (self.system.hipparcos_IAD is not None) or (len(self.system.rv[0] > 0)):
            raise NotImplementedError(
                """
                You can only use OFTI with relative astrometry measurements 
                (no Hipparcos IAD or RVs... yet). Use MCMC, you overachiever, and
                settle in for a nice long orbit-fit. (But seriously, if you want 
                this functionality, let us know!)
                """
            )

        # compute priors and columns containing ra/dec and sep/pa
        self.priors = self.system.sys_priors

        # convert RA/Dec rows to sep/PA
        convert_warning_print = False
        for body_num in np.arange(self.system.num_secondary_bodies) + 1:
            if len(self.system.radec[body_num]) > 0:
                # only print the warning once.
                if not convert_warning_print:
                    print(
                        "Converting ra/dec data points in data_table to sep/pa. Original data are stored in input_table."
                    )
                    convert_warning_print = True
                self.system.convert_data_table_radec2seppa(body_num=body_num)
        if "radec" in self.non_marg_quants:
            self.non_marg_quants.remove("radec")
            if "seppa" not in self.non_marg_quants:
                self.non_marg_quants.append("seppa")

        # these are of type astropy.table.column
        self.sep_observed = self.system.data_table[
            np.where(self.system.data_table["quant_type"] == "seppa")
        ]["quant1"].copy()
        self.pa_observed = self.system.data_table[
            np.where(self.system.data_table["quant_type"] == "seppa")
        ]["quant2"].copy()
        self.sep_err = self.system.data_table[
            np.where(self.system.data_table["quant_type"] == "seppa")
        ]["quant1_err"].copy()
        self.pa_err = self.system.data_table[
            np.where(self.system.data_table["quant_type"] == "seppa")
        ]["quant2_err"].copy()
        self.meas_object = self.system.data_table[
            np.where(self.system.data_table["quant_type"] == "seppa")
        ]["object"].copy()

        # this is OK, ONLY IF we are only using self.epochs for computing RA/Dec from Keplerian elements
        self.epochs = (
            np.array(self.system.data_table["epoch"]) - self.system.tau_ref_epoch
        )

        # distinguishing all epochs from sep/pa epochs
        self.epochs_seppa = (
            np.array(
                self.system.data_table[
                    np.where(self.system.data_table["quant_type"] == "seppa")
                ]["epoch"]
            )
            - self.system.tau_ref_epoch
        )

        self.epochs_rv = (
            np.array(
                self.system.data_table[
                    np.where(self.system.data_table["quant_type"] == "rv")
                ]["epoch"]
            )
            - self.system.tau_ref_epoch
        )

        # choose scale-and-rotate epoch
        # for multiplanet support, this is now a list.
        # For each planet, we find the measurment for it that corresponds to the smallest astrometric error
        self.epoch_idx = []
        min_sep_indices = np.argsort(
            self.sep_err
        )  # indices of sep err sorted from smallest to higheset
        min_sep_indices_body = self.meas_object[
            min_sep_indices
        ]  # the corresponding body_num that these sorted measurements correspond to
        for i in range(self.system.num_secondary_bodies):
            body_num = i + 1
            this_object_meas = np.where(min_sep_indices_body == body_num)[0]
            if np.size(this_object_meas) == 0:
                # no data, no scaling
                self.epoch_idx.append(None)
                continue
            # get the smallest measurement belonging to this body
            best_epoch = min_sep_indices[this_object_meas][
                0
            ]  # already sorted by argsort
            self.epoch_idx.append(best_epoch)

        if (
            len(self.system.rv[0]) > 0 and self.system.fit_secondary_mass
        ):  # checking for RV data
            self.rv_observed = self.system.data_table[
                np.where(self.system.data_table["quant_type"] == "rv")
            ]["quant1"].copy()
            self.rv_err = self.system.data_table[
                np.where(self.system.data_table["quant_type"] == "rv")
            ]["quant1_err"].copy()

            self.epoch_rv_idx = [
                np.argmin(self.rv_observed),
                np.argmax(self.rv_observed),
            ]

        # create an empty results object
        self.results = orbitize.results.Results(
            self.system,
            sampler_name=self.__class__.__name__,
            post=None,
            lnlike=None,
            version_number=orbitize.__version__,
        )

    def prepare_samples(self, num_samples):
        """
        Prepare some orbits for rejection sampling. This draws random orbits
        from priors, and performs scale & rotate.

        Args:
            num_samples (int): number of orbits to draw and scale & rotate for
                OFTI to run rejection sampling on

        Return:
            np.array: array of prepared samples. The first dimension has size of
            num_samples. This should be passed into ``OFTI.reject()``
        """

        # generate sample orbits
        samples = np.empty([len(self.priors), num_samples])
        for i in range(len(self.priors)):
            if hasattr(self.priors[i], "draw_samples"):
                samples[i, :] = self.priors[i].draw_samples(num_samples)
            else:  # param is fixed & has no prior
                samples[i, :] = self.priors[i] * np.ones(num_samples)

        # Make Converison to Standard Basis:
        samples = self.system.basis.to_standard_basis(samples)

        for body_num in np.arange(self.system.num_secondary_bodies) + 1:
            sma = samples[self.system.basis.standard_basis_idx[f"sma{body_num}"], :]
            ecc = samples[self.system.basis.standard_basis_idx[f"ecc{body_num}"], :]
            inc = samples[self.system.basis.standard_basis_idx[f"inc{body_num}"], :]
            argp = samples[self.system.basis.standard_basis_idx[f"aop{body_num}"], :]
            lan = samples[self.system.basis.standard_basis_idx[f"pan{body_num}"], :]
            tau = samples[self.system.basis.standard_basis_idx[f"tau{body_num}"], :]
            plx = samples[self.system.basis.standard_basis_idx["plx"], :]
            if self.system.fit_secondary_mass:
                m0 = samples[self.system.basis.standard_basis_idx["m0"], :]
                m1 = samples[self.system.basis.standard_basis_idx[f"m{body_num}"], :]
                mtot = m0 + m1
            else:
                mtot = samples[self.system.basis.standard_basis_idx["mtot"], :]
                m1 = None

            min_epoch = self.epoch_idx[body_num - 1]
            if min_epoch is None:
                # Don't need to rotate and scale if no astrometric measurments for this body. Brute force rejection sampling
                continue

            period_prescale = np.sqrt(
                4 * np.pi**2 * (sma * u.AU) ** 3 / (consts.G * (mtot * u.Msun))
            )
            period_prescale = period_prescale.to(u.day).value
            meananno = self.epochs[min_epoch] / period_prescale - tau

            # compute sep/PA of generated orbits
            ra, dec, _, _ = orbitize.kepler.calc_orbit(
                self.epochs[min_epoch],
                sma,
                ecc,
                inc,
                argp,
                lan,
                tau,
                plx,
                mtot,
                tau_ref_epoch=0,
                mass_for_Kamp=m1,
            )
            sep, pa = orbitize.system.radec2seppa(ra, dec)  # sep[mas], PA[deg]

            # generate Gaussian offsets from observational uncertainties
            sep_offset = np.random.normal(0, self.sep_err[min_epoch], size=num_samples)
            pa_offset = np.random.normal(0, self.pa_err[min_epoch], size=num_samples)

            # calculate correction factors
            sma_corr = (sep_offset + self.sep_observed[min_epoch]) / sep
            lan_corr = pa_offset + self.pa_observed[min_epoch] - pa

            # perform scale-and-rotate
            sma *= sma_corr  # [AU]
            lan += np.radians(lan_corr)  # [rad]
            lan = (lan + 2 * np.pi) % (2 * np.pi)

            if self.system.restrict_angle_ranges:
                argp[lan >= np.pi] += np.pi
                argp = argp % (2 * np.pi)
                lan[lan >= np.pi] -= np.pi

            period_new = np.sqrt(
                4 * np.pi**2 * (sma * u.AU) ** 3 / (consts.G * (mtot * u.Msun))
            )
            period_new = period_new.to(u.day).value

            tau = (self.epochs[min_epoch] / period_new - meananno) % 1

            # updates samples with new values of sma, pan, tau
            samples[self.system.basis.standard_basis_idx[f"sma{body_num}"], :] = sma
            samples[self.system.basis.standard_basis_idx[f"aop{body_num}"], :] = argp
            samples[self.system.basis.standard_basis_idx[f"pan{body_num}"], :] = lan
            samples[self.system.basis.standard_basis_idx[f"tau{body_num}"], :] = tau

        return samples

    def reject(self, samples):
        """
        Runs rejection sampling on some prepared samples.

        Args:
            samples (np.array): array of prepared samples. The first dimension \
                has size ``num_samples``. This should be the output of \
                ``prepare_samples()``.

        Return:
            tuple:

                np.array: a subset of ``samples`` that are accepted based on the
                data.

                np.array: the log likelihood values of the accepted orbits.

        """

        lnp, *_ = self._logl(samples)

        # we just want the chi2 term for rejection, so compute the Gaussian normalization term and remove it
        errs = np.array(
            [self.system.data_table["quant1_err"], self.system.data_table["quant2_err"]]
        ).T

        if self.has_corr:
            corrs = self.system.data_table["quant12_corr"]
        else:
            corrs = None
        lnp_scaled = lnp - orbitize.lnlike.chi2_norm_term(errs, corrs)

        # account for user-set priors on PAN that were destroyed by scale-and-rotate
        for body_num in np.arange(self.system.num_secondary_bodies) + 1:
            pan_idx = self.system.basis.standard_basis_idx[f"pan{body_num}"]

            pan_prior = self.system.sys_priors[pan_idx]
            if pan_prior is not orbitize.priors.UniformPrior:
                # apply PAN prior
                lnp_scaled += pan_prior.compute_lnprob(samples[pan_idx, :])

            # prior is uniform but with different bounds that OFTI expects
            elif (pan_prior.minval != 0) or (
                (pan_prior.maxval != np.pi) or (pan_prior.maxval != 2 * np.pi)
            ):
                samples_outside_pan_prior = np.where(
                    (samples[pan_idx, :] < pan_prior.minval)
                    or (samples[pan_idx, :] > pan_prior.maxval)
                )[0]

                lnp_scaled[samples_outside_pan_prior] = -np.inf

        # reject orbits with probability less than a uniform random number
        random_samples = np.log(np.random.random(len(lnp)))
        saved_orbit_idx = np.where(lnp_scaled > random_samples)[0]
        saved_orbits = np.array([samples[:, i] for i in saved_orbit_idx])
        lnlikes = np.array([lnp[i] for i in saved_orbit_idx])

        return saved_orbits, lnlikes

    def _sampler_process(
        self, output, total_orbits, num_samples=10000, Value=0, lock=None, seed=None
    ):
        """
        Runs OFTI until it finds the number of total accepted orbits desired.
        Meant to be called by run_sampler.

        Args:
            output (manager.Queue): manager.Queue object to store results
            total_orbits (int): total number of accepted orbits desired by user
            num_samples (int): number of orbits to prepare for OFTI to run
                rejection sampling on
            Value (mp.Value(int)): global counter for the orbits generated
            lock: mp.lock object to prevent issues caused by access to shared
                  memory by multiple processes
            seed (int): integer to initiate the random seed from, used for testing
                (default: None)
        Returns:
            tuple:

                output_orbits (np.array): array of accepted orbits,
                    size: total_orbits

                output_lnlikes (np.array): array of log probabilities,
                    size: total_orbits

        """

        if seed is not None:
            np.random.seed(seed)
        else:
            np.random.seed()

        n_orbits_saved = 0
        output_orbits = np.empty((total_orbits, len(self.priors)))
        output_lnlikes = np.empty(total_orbits)

        # add orbits to `output_orbits` until `total_orbits` are saved
        while n_orbits_saved < total_orbits:
            samples = self.prepare_samples(num_samples)
            accepted_orbits, lnlikes = self.reject(samples)

            if len(accepted_orbits) == 0:
                pass
            else:
                n_accepted = len(accepted_orbits)
                maxindex2save = np.min([n_accepted, total_orbits - n_orbits_saved])
                output_orbits[n_orbits_saved : n_orbits_saved + n_accepted] = (
                    accepted_orbits[0:maxindex2save]
                )
                output_lnlikes[n_orbits_saved : n_orbits_saved + n_accepted] = lnlikes[
                    0:maxindex2save
                ]
                n_orbits_saved += maxindex2save

                # add to the value of the global variable
                with lock:
                    Value.value += maxindex2save

        output.put((np.array(output_orbits), output_lnlikes))
        return (np.array(output_orbits), output_lnlikes)

    def run_sampler(
        self,
        total_orbits,
        num_samples=10000,
        num_cores=None,
        OFTI_warning=60.0,
        seed=None,
    ):
        """
        Runs OFTI in parallel on multiple cores until we get the number of total accepted orbits we want.

        Args:
            total_orbits (int): total number of accepted orbits desired by user
            num_samples (int): number of orbits to prepare for OFTI to run
                rejection sampling on. Defaults to 10000.
            num_cores (int): the number of cores to run OFTI on. Defaults to
                number of cores availabe.
            OFTI_warning (float): if OFTI doesn't accept a single orbit before
                this amount of time (in seconds), print a warning suggesting to
                try MCMC. If None, don't print a warning.
            seed (int): integer seed to initialize sampler process,
                used for testing (Default: None)
        Return:
            np.array: array of accepted orbits. Size: total_orbits.

        Written by: Vighnesh Nagpal(2019)

        """

        start_time = time.time()

        if num_cores != 1:
            if num_cores is None:
                num_cores = mp.cpu_count()

            results = []
            # orbits_saved is a global counter for the number of orbits generated
            orbits_saved = mp.Value("i", 0)

            manager = mp.Manager()
            output = manager.Queue()

            # setup the processes
            lock = mp.Lock()
            nrun_per_core = int(np.ceil(float(total_orbits) / float(num_cores)))

            processes = [
                mp.Process(
                    target=self._sampler_process,
                    args=(output, nrun_per_core, num_samples, orbits_saved, lock, seed),
                )
                for x in range(num_cores)
            ]

            # start the processes
            for p in processes:
                p.start()

            # print out the number of orbits generated every second
            while orbits_saved.value < total_orbits:
                if OFTI_warning is not None and orbits_saved.value == 0:
                    check_time = time.time() - start_time
                    if check_time > OFTI_warning:
                        print(
                            "Warning! OFTI is taking a while, and you may want to consider MCMC, check out the MCMC vs OFTI tutorial.",
                            end="\n",
                        )
                        OFTI_warning = None
                print(
                    str(orbits_saved.value) + "/" + str(total_orbits) + " orbits found",
                    end="\r",
                )
                time.sleep(0.1)

            print(
                str(total_orbits) + "/" + str(total_orbits) + " orbits found", end="\r"
            )

            # join the processes
            for p in processes:
                p.join()
            # get the results of each process from the queue
            for p in processes:
                results.append(output.get())

            # filling up the output_orbits array
            output_orbits = np.zeros((total_orbits, len(self.priors)))
            output_lnlikes = np.empty(total_orbits)
            pos = 0

            for p in results:
                num_to_fill = np.min([len(p[0]), total_orbits - pos])
                output_orbits[pos : pos + num_to_fill] = p[0][0:num_to_fill]
                output_lnlikes[pos : pos + num_to_fill] = p[1][0:num_to_fill]
                pos += num_to_fill

            self.results.add_samples(np.array(output_orbits), output_lnlikes)
            return output_orbits

        else:
            # this block is executed if num_cores=1
            n_orbits_saved = 0
            output_orbits = np.empty((total_orbits, len(self.priors)))
            output_lnlikes = np.empty(total_orbits)

            # add orbits to `output_orbits` until `total_orbits` are saved
            while n_orbits_saved < total_orbits:
                samples = self.prepare_samples(num_samples)
                accepted_orbits, lnlikes = self.reject(samples)

                if len(accepted_orbits) == 0:
                    check_time = time.time() - start_time
                    if OFTI_warning is not None and check_time > OFTI_warning:
                        print(
                            "Warning! OFTI is taking a while, and you may want to consider MCMC, check out the MCMC vs OFTI tutorial.",
                            end="\n",
                        )
                        OFTI_warning = None
                else:
                    n_accepted = len(accepted_orbits)
                    maxindex2save = np.min([n_accepted, total_orbits - n_orbits_saved])

                    output_orbits[n_orbits_saved : n_orbits_saved + n_accepted] = (
                        accepted_orbits[0:maxindex2save]
                    )
                    output_lnlikes[n_orbits_saved : n_orbits_saved + n_accepted] = (
                        lnlikes[0:maxindex2save]
                    )
                    n_orbits_saved += maxindex2save

                # print progress statement
                print(
                    str(n_orbits_saved) + "/" + str(total_orbits) + " orbits found",
                    end="\r",
                )
            self.results.add_samples(np.array(output_orbits), output_lnlikes)

            return output_orbits


class MCMC(Sampler):
    """
    MCMC sampler. Supports either parallel tempering or just regular MCMC. Parallel tempering will
    be run if ``num_temps`` > 1 using ptemcee, a fork of the emcee Affine-infariant sampler.

    .. Warning:: may not work well for multi-modal distributions

    Args:
        system (system.System): system.System object
        num_temps (int): number of temperatures to run the sampler at.
            Parallel tempering will be used if num_temps > 1 (default=20)
        num_walkers (int): number of walkers at each temperature (default=1000)
        num_threads (int): number of threads to use for parallelization (default=1)
        chi2_type (str, optional): either  "standard", or "log"
        like (str): name of likelihood function in ``lnlike.py``
        custom_lnlike (func): ability to include an addition custom likelihood
            function in the fit. The function looks like
            ``clnlikes = custon_lnlike(params)`` where ``params`` is a RxM array
            of fitting parameters, where R is the number of orbital paramters
            (can be passed in system.compute_model()), and M is the number of
            orbits we need model predictions for. It returns ``clnlikes``
            which is an array of length M, or it can be a single float if M = 1.
        prev_result_filename (str): if passed a filename to an HDF5 file
            containing a orbitize.Result data, MCMC will restart from where it
            left off.
        marginalizers (list of orbitize.marginalizer.Marginalizer): list of marginalizers
            to apply in order when fitting. If None, will attempt to automatically select
            marginalizers (default: None). Disable marginalization by setting to an empty list [].

    Written: Jason Wang, Henry Ngo, 2018
    """

    def __init__(
        self,
        system,
        num_temps=20,
        num_walkers=1000,
        num_threads=1,
        chi2_type="standard",
        like="chi2_lnlike",
        custom_lnlike=None,
        prev_result_filename=None,
        marginalizers=None,
    ):
        super().__init__(
            system,
            like=like,
            chi2_type=chi2_type,
            custom_lnlike=custom_lnlike,
            marginalizers=marginalizers,
        )

        self.num_temps = num_temps
        self.num_walkers = num_walkers
        self.num_threads = num_threads
        self.prev_result_filename = prev_result_filename

        self.results = None

        # get priors from the system class. need to remove and record fixed priors
        self.priors = []
        self.fixed_params = []

        self.sampled_param_idx = {}
        sampled_param_counter = 0
        for i, prior in enumerate(self.fitted_priors):
            # check for fixed parameters
            if not hasattr(prior, "draw_samples"):
                self.fixed_params.append((i, prior))
            else:
                self.priors.append(prior)
                self.sampled_param_idx[self.system.labels[i]] = sampled_param_counter
                sampled_param_counter += 1

        # initialize walkers initial postions
        self.num_params = len(self.priors)

        if prev_result_filename is None:
            # initialize walkers initial postions

            init_positions = []
            for prior in self.priors:
                # draw them uniformly becase we don't know any better right now
                # TODO: be smarter in the future
                random_init = prior.draw_samples(num_walkers * self.num_temps)
                if self.num_temps > 1:
                    random_init = random_init.reshape([self.num_temps, num_walkers])

                init_positions.append(random_init)

            # save this as the current position for the walkers
            # make this an numpy array, but combine the parameters into a shape of (ntemps, nwalkers, nparams)
            # we currently have a list of [ntemps, nwalkers] with nparam arrays. We need to make nparams the third dimension
            self.curr_pos = np.dstack(init_positions)

        else:
            # create an empty results object
            self.results = orbitize.results.Results(
                self.system,
                sampler_name=self.__class__.__name__,
                post=None,
                lnlike=None,
                version_number=orbitize.__version__,
            )
            # restart from previous walker positions
            self.results.load_results(prev_result_filename, append=True)

            prev_pos = self.results.curr_pos

            # check previous positions has the correct dimensions as we need given how this sampler was created.
            expected_shape = (self.num_temps,) + (self.num_walkers, len(self.priors))
            if prev_pos.shape != expected_shape:
                raise ValueError(
                    f"Unable to restart chain. Saved walker positions has shape {prev_pos.shape}, while current sampler needs {expected_shape}"
                )

            self.curr_pos = prev_pos
            self.results = None  # Clear variable

    def warm_start_dr4(self, rv_results, rng=None, max_delta_logl=None):
        """Seed RV+DR4 walkers from a completed SemiAmp RV-only MCMC fit.

        Both fits must have the same companions and phase reference epoch.
        Draw one RV chain row uniformly per walker and initialize the Gaia position
        offsets and proper motions by weighted least squares. Inclinations,
        nodes, and Gaia jitter retain their starting values. Priors are unchanged.

        Args:
            rv_results (orbitize.results.Results): Results from the RV-only MCMC fit.
            rng (numpy.random.Generator or int, optional): Generator or seed.
            max_delta_logl (float, optional): Keep RV draws within this nonnegative
                log-likelihood difference from the best finite draw. None uses all draws.
        """
        system = self.system
        dr4 = system.gaia
        rv_system = rv_results.system
        rv_post = rv_results.post
        if (
            system.fitting_basis != "SemiAmp"
            or rv_system.fitting_basis != "SemiAmp"
            or system.num_secondary_bodies != rv_system.num_secondary_bodies
            or system.tau_ref_epoch != rv_system.tau_ref_epoch
        ):
            raise ValueError(
                "The fits must use SemiAmp with the same companion count and tau_ref_epoch."
            )

        if max_delta_logl is not None:
            logl = np.asarray(rv_results.lnlike)
            finite = np.isfinite(logl)
            rv_post = rv_post[finite & (logl >= logl[finite].max() - max_delta_logl)]

        sampled_idx = self.sampled_param_idx
        positions = self.curr_pos.reshape(-1, self.num_params).copy()
        shared = [
            name
            for name in sampled_idx
            if name in rv_results.param_idx and not name.startswith(("inc", "pan"))
        ]
        draws = np.random.default_rng(rng).integers(len(rv_post), size=len(positions))
        positions[:, [sampled_idx[name] for name in shared]] = rv_post[draws][
            :, [rv_results.param_idx[name] for name in shared]
        ]

        full_positions = self._fill_in_fixed_params(positions)
        ra, dec, *_ = system.compute_all_orbits(
            full_positions.T, epochs=dr4.epochs_mjd, params_basis="fitting"
        )
        idx = system.param_idx
        linear_columns = [
            sampled_idx[name] for name in ("alpha0", "delta0", "pm_ra", "pm_dec")
        ]
        for walker, params in enumerate(full_positions):
            jitter = params[idx["dr4_jitter"]] if dr4.fit_jitter else dr4.jitter
            positions[walker, linear_columns] = dr4.guess_initial_astrometry(
                ra[:, 0, walker], dec[:, 0, walker], params[idx["plx"]], jitter
            )

        self.curr_pos = positions.reshape(self.curr_pos.shape)
        self.check_prior_support()

    def _fill_in_fixed_params(self, sampled_params):
        """
        Fills in the missing parameters from the chain that aren't being sampled

        Args:
            sampled_params (np.array): either 1-D array of size = number of
                sampled params, or 2-D array of shape (num_models, num_params)

        Returns:
            np.array: same number of dimensions as sampled_params,
                but with num_params including the fixed parameters
        """
        if len(self.fixed_params) == 0:
            # nothing to add
            return sampled_params

        # check if 1-D or 2-D
        twodim = np.ndim(sampled_params) == 2

        # insert in params
        for index, value in self.fixed_params:
            if twodim:
                sampled_params = np.insert(sampled_params, index, value, axis=1)
            else:
                sampled_params = np.insert(sampled_params, index, value)

        return sampled_params

    def _logl(self, params, include_logp=False):
        """
        log likelihood function that interfaces with the orbitize objects
        Comptues the sum of the log likelihoods of the data given the input model

        Args:
            params (np.array of float): 1d array of fitting parameters,
                with the length being the number of fitted non-fixed parameters.
                Must be in the same order documented in System() above
            include_logp (bool): if True, also include log prior in this function

        Returns:
            lnlikes (float): sum of all log likelihoods of the data given input model

        """
        if params.ndim != 1:
            raise ValueError(
                f"MCMC._logl only accepts a single set of parameters \
                             but received {params.shape=}. \
                             Please use super(MCMC, self)._logl to evaluate likelihood."
            )
        if params.shape[0] != self.num_params:
            raise ValueError(
                f"MCMC._logl expects only the non-fixed fitted parameters ({self.num_params}) but received input {params.shape=}"
            )

        if include_logp:
            if np.ndim(params) == 1:
                logp = orbitize.priors.all_lnpriors(params, self.priors)
                # escape if logp == -np.inf
                if np.isinf(logp):
                    return -np.inf, *[0.0 for i in range(len(self.blob_labels))]
            else:
                logp = np.array(
                    [orbitize.priors.all_lnpriors(pset, self.priors) for pset in params]
                )
        else:
            logp = 0  # don't include prior

        full_params = self._fill_in_fixed_params(params)

        logprob, loglike, *marg_params = super()._logl(full_params)
        return logprob + logp, loglike, *marg_params

    def _update_chains_from_sampler(self, sampler, num_steps=None):
        """
        Updates fitted_post and self.lnlike from the MCMC sampler

        Args:
            sampler (ptemcee.Sampler): sampler object.
            num_steps (int): if not None, only stores the first num_steps number of steps
        """
        if num_steps is None:
            # use all the steps, grab total number of steps from dimension of chains
            num_steps = sampler.chain.shape[-2]

        num_params = sampler.chain.shape[-1]

        # chain has shape Ntemp x Nwalkers x Nsteps x Nparams
        fitted_post = sampler.chain[0, :, :num_steps].reshape(
            -1, num_params
        )  # the reshaping flattens the chain
        # pick out the lowest temperature loglikelihoods
        self.lnlikes = sampler.loglikelihood[0, :, :num_steps].flatten()
        # lnlikes_alltemps = sampler.loglikelihood[:, :, :num_steps]

        # include fixed parameters in posterior
        fitted_post = self._fill_in_fixed_params(fitted_post)

        # Ntemp x Nwalkers x Nsteps x Nblobs
        blobs = sampler.blobs[0, :, :num_steps, :].reshape(-1, len(self.blob_labels))
        self.lnlikes = blobs[:, 0]
        marginalized_param_blobs = blobs[:, 1:]
        num_orbits = fitted_post.shape[0]
        self.full_post = np.full((num_orbits, self.total_param_num), np.nan)
        self.full_post[:, self.fitted_param_sys_idx] = fitted_post
        self.full_post[:, self.marg_param_sys_idx] = marginalized_param_blobs

    def validate_xyz_positions(self):
        """
        If using the XYZ basis, walkers might be initialized in an invalid
        region of parameter space. This function fixes that by replacing invalid
        positions by new randomly generated positions until all are valid.
        """
        if self.system.fitting_basis == "XYZ":
            all_valid = False
            while not all_valid:
                total_invalids = 0
                for temp in range(self.num_temps):
                    to_stand = self.system.basis.to_standard_basis(
                        self.curr_pos[temp, :, :].T.copy()
                    ).T

                    # Get invalids by checking ecc values for each companion
                    indices = [
                        ((i * 6) + 1) for i in range(self.system.num_secondary_bodies)
                    ]
                    invalids = np.where(
                        (to_stand[:, indices] < 0.0) | (to_stand[:, indices] >= 1.0)
                    )[0]

                    # Redraw samples for the invalid ones
                    if len(invalids) > 0:
                        newpos = []
                        for prior in self.priors:
                            randompos = prior.draw_samples(len(invalids))
                            newpos.append(randompos)
                        self.curr_pos[temp, invalids, :] = np.stack(newpos).T
                        total_invalids += len(invalids)
                if total_invalids == 0:
                    all_valid = True
                    print("All walker positions validated.")

    def run_sampler(
        self,
        total_orbits,
        burn_steps=0,
        thin=1,
        examine_chains=False,
        output_filename=None,
        periodic_save_freq=None,
    ):
        """
        Runs PT MCMC sampler. Results are stored in ``self.lnlikes``.
        Results also added to ``orbitize.results.Results`` object (``self.results``)

        .. Note:: Can be run multiple times if you want to pause and inspect things.
            Each call will continue from the end state of the last execution.

        Args:
            total_orbits (int): total number of accepted possible
                orbits that are desired. This equals
                ``num_steps_per_walker`` x ``num_walkers``
            burn_steps (int): optional paramter to tell sampler
                to discard certain number of steps at the beginning
            thin (int): factor to thin the steps of each walker
                by to remove correlations in the walker steps
            examine_chains (boolean): Displays plots of walkers at each step by
                running `examine_chains` after `total_orbits` sampled.
            output_filename (str): Optional filepath for where results file can be saved.
            periodic_save_freq (int): Optionally, save the current results into ``output_filename``
                every nth step while running, where n is value passed into this variable.

        Returns:
            ``ptemcee.sampler`` object: the sampler used to run the MCMC
        """

        if periodic_save_freq is not None and output_filename is None:
            raise ValueError(
                "output_filename must be defined for periodic saving of the chains"
            )
        if periodic_save_freq is not None and not isinstance(periodic_save_freq, int):
            raise TypeError("periodic_save_freq must be an integer")

        if output_filename is not None:
            if output_filename.endswith(".hdf5"):
                output_filename = output_filename.split(".hdf5")[0]
            if output_filename.endswith(".h5"):
                output_filename = output_filename.split(".h5")[0]

        if (
            self.prev_result_filename is not None
            and periodic_save_freq is not None
            and output_filename is not None
            and self.prev_result_filename.endswith(".hdf5")
            and self.prev_result_filename.startswith(output_filename)
        ):
            raise ValueError(
                f"Output file {output_filename} may overwrite previous results {self.prev_result_filename} "
            )

        nsteps = int(np.ceil(total_orbits / self.num_walkers))
        if nsteps <= 0:
            raise ValueError("Total_orbits must be greater than num_walkers.")

        using_unsaved_results = self.results is not None
        if using_unsaved_results:
            warnings.warn(
                "Calling `run_sampler` multiple times with the same MCMC sampler forces orbitize! to keep a large Results object in memory."
                " The fit will run much faster if you reinitialize the sampler and use the `prev_result_filename` kwarg to load the previous results.",
                stacklevel=2,
            )
        else:
            # Initialize results object to save curr_pos
            self.results = orbitize.results.Results(
                self.system,
                sampler_name=self.__class__.__name__,
                post=None,
                lnlike=None,
                version_number=orbitize.__version__,
            )

        with mp.Pool(processes=self.num_threads) as pool:
            sampler = ptemcee.Sampler(
                self.num_walkers,
                self.num_params,
                self._logl,
                orbitize.priors.all_lnpriors,
                ntemps=self.num_temps,
                logpargs=[
                    self.priors,
                ],
                pool=pool,
                nblobs=len(self.blob_labels),
            )

            self.force_valid_marg = True
            print("Starting Burn in")
            for i, state in enumerate(
                sampler.sample(self.curr_pos, iterations=burn_steps, thin=thin)
            ):
                self.curr_pos = state[0]
                self.force_valid_marg = False

                if (i + 1) % 5 == 0:
                    print(
                        str(i + 1)
                        + "/"
                        + str(burn_steps)
                        + " steps of burn-in complete",
                        end="\r",
                    )

                if periodic_save_freq is not None and (i + 1) % periodic_save_freq == 0:
                    # we've completed i+1 steps
                    self.results.curr_pos = self.curr_pos
                    new_file = f"{output_filename}_{i + 1}burnsteps.hdf5"
                    self.results.save_results(new_file)
                    if not os.path.exists(new_file):
                        raise OSError(f"Failed to save results to {new_file}")
                    prev_file = (
                        f"{output_filename}_{i + 1 - periodic_save_freq}burnsteps.hdf5"
                    )
                    if os.path.exists(prev_file):
                        os.remove(prev_file)
            sampler.reset()
            print()
            print("Burn in complete. Sampling posterior now.")
            self.force_valid_marg = True

            saved_upto = 0
            for i, state in enumerate(
                sampler.sample(self.curr_pos, iterations=nsteps, thin=thin)
            ):
                self.curr_pos = state[0]
                self.force_valid_marg = False

                # print progress statement
                if (i + 1) % 5 == 0:
                    print(str(i + 1) + "/" + str(nsteps) + " steps completed", end="\r")

                if periodic_save_freq is not None and (i + 1) % periodic_save_freq == 0:
                    # we've completed i+1 steps
                    self._update_chains_from_sampler(sampler, num_steps=i + 1)
                    if using_unsaved_results:
                        # figure out what is the new chunk of the chain and corresponding lnlikes that have been computed before last save
                        # grab the current posterior and lnlikes and reshape them to have the Nwalkers x Nsteps dimension again
                        post_shape = self.full_post.shape
                        curr_chain_shape = (
                            self.num_walkers,
                            post_shape[0] // self.num_walkers,
                            post_shape[-1],
                        )
                        curr_chain = self.full_post.reshape(curr_chain_shape)
                        curr_lnlike_chain = self.lnlikes.reshape(curr_chain_shape[:2])
                        # use the reshaped arrays and find the new steps we computed
                        curr_chunk = curr_chain[:, saved_upto : i + 1]
                        curr_chunk = curr_chunk.reshape(
                            -1, curr_chunk.shape[-1]
                        )  # flatten nwalkers x nsteps dim
                        curr_lnlike_chunk = curr_lnlike_chain[
                            :, saved_upto : i + 1
                        ].flatten()

                        # add this current chunk to the results object (which already has all the previous chunks saved)
                        self.results.add_samples(
                            curr_chunk, curr_lnlike_chunk, curr_pos=self.curr_pos
                        )
                        saved_upto = i + 1
                    elif self.prev_result_filename is None:
                        self.results = orbitize.results.Results(
                            self.system,
                            sampler_name=self.__class__.__name__,
                            post=self.full_post,
                            lnlike=self.lnlikes,
                            curr_pos=self.curr_pos,
                            version_number=orbitize.__version__,
                        )
                    else:
                        self.results = orbitize.results.Results(
                            self.system,
                            sampler_name=self.__class__.__name__,
                            post=None,
                            lnlike=None,
                            version_number=orbitize.__version__,
                        )
                        self.results.load_results(
                            self.prev_result_filename, append=True
                        )
                        self.results.add_samples(
                            self.full_post, self.lnlikes, curr_pos=self.curr_pos
                        )
                    new_file = f"{output_filename}_{i + 1}steps.hdf5"
                    self.results.save_results(new_file)
                    if not os.path.exists(new_file):
                        raise OSError(f"Failed to save results to {new_file}")
                    prev_file = (
                        f"{output_filename}_{i + 1 - periodic_save_freq}steps.hdf5"
                    )
                    if os.path.exists(prev_file):
                        os.remove(prev_file)
                    self.full_post = self.lnlikes = None  # Clear large variables
                    if not using_unsaved_results:
                        self.results = None

            print()
            self._update_chains_from_sampler(sampler)

            if using_unsaved_results:
                if periodic_save_freq is None:
                    # need to save everything
                    self.results.add_samples(
                        self.full_post, self.lnlikes, curr_pos=self.curr_pos
                    )
                elif saved_upto < nsteps:
                    # just need to save the last few
                    # same code as above except we just need to grab the last few
                    post_shape = self.full_post.shape
                    curr_chain_shape = (
                        self.num_walkers,
                        post_shape[0] // self.num_walkers,
                        post_shape[-1],
                    )
                    curr_chain = self.full_post.reshape(curr_chain_shape)
                    curr_lnlike_chain = self.lnlikes.reshape(curr_chain_shape[:2])
                    curr_chunk = curr_chain[:, saved_upto:]
                    curr_chunk = curr_chunk.reshape(
                        -1, curr_chunk.shape[-1]
                    )  # flatten nwalkers x nsteps dim
                    curr_lnlike_chunk = curr_lnlike_chain[:, saved_upto:].flatten()

                    self.results.add_samples(
                        curr_chunk, curr_lnlike_chunk, curr_pos=self.curr_pos
                    )

            else:
                self.results = orbitize.results.Results(
                    self.system,
                    sampler_name=self.__class__.__name__,
                    post=None,
                    lnlike=None,
                    version_number=orbitize.__version__,
                )
                if self.prev_result_filename is not None:
                    self.results.load_results(self.prev_result_filename, append=True)
                self.results.add_samples(
                    self.full_post, self.lnlikes, curr_pos=self.curr_pos
                )

            if output_filename is not None:
                self.results.save_results(f"{output_filename}.hdf5")

            print("Run complete")

        if examine_chains:
            self.examine_chains()

        return sampler

    def examine_chains(
        self,
        param_list=None,
        walker_list=None,
        n_walkers=None,
        step_range=None,
        transparency=1,
    ):
        """
        Plots position of walkers at each step from Results object. Returns list of figures, one per parameter
        Args:
            param_list: List of strings of parameters to plot (e.g. "sma1")
                If None (default), all parameters are plotted
            walker_list: List or array of walker numbers to plot
                If None (default), all walkers are plotted
            n_walkers (int): Randomly select `n_walkers` to plot
                Overrides walker_list if this is set
                If None (default), walkers selected as per `walker_list`
            step_range (array or tuple): Start and end values of step numbers to plot
                If None (default), all the steps are plotted
            transparency (int or float): Determines visibility of the plotted function
                If 1 (default) results plot at 100% opacity

        Returns:
            List of ``matplotlib.pyplot.Figure`` objects:
                Walker position plot for each parameter selected

        (written): Henry Ngo, 2019
        """

        # Get the flattened chain from Results object (nwalkers*nsteps, nparams)
        flatchain = np.copy(self.results.post)
        total_samples, n_params = flatchain.shape
        n_steps = int(total_samples / self.num_walkers)
        # Reshape it to (nwalkers, nsteps, nparams)
        chn = flatchain.reshape((self.num_walkers, n_steps, n_params))

        # Get list of walkers to use
        if (
            n_walkers is not None
        ):  # If n_walkers defined, randomly choose that many walkers
            walkers_to_plot = np.random.choice(
                self.num_walkers, size=n_walkers, replace=False
            )
        elif walker_list is not None:  # if walker_list is given, use that list
            walkers_to_plot = np.array(walker_list)
        else:  # both n_walkers and walker_list are none, so use all walkers
            walkers_to_plot = np.arange(self.num_walkers)

        # Get list of parameters to use
        if param_list is None:
            params_to_plot = np.arange(n_params)
        else:  # build list from user input strings
            params_plot_list = []
            for i in param_list:
                if i in self.system.basis.param_idx:
                    params_plot_list.append(self.system.basis.param_idx[i])
                else:
                    raise ValueError(
                        f"Invalid param name: {i}. See system.basis.param_idx."
                    )
            params_to_plot = np.array(params_plot_list)

        # Loop through each parameter and make plot
        output_figs = []
        for pp in params_to_plot:
            fig, ax = plt.subplots()
            for ww in walkers_to_plot:
                ax.plot(chn[ww, :, pp], "k-", alpha=transparency)
            ax.set_xlabel("Step")
            if step_range is not None:  # Limit range shown if step_range is set
                ax.set_xlim(step_range)
            output_figs.append(fig)

        # Return
        return output_figs

    def chop_chains(self, burn, trim=0):
        """
        Permanently removes steps from beginning (and/or end) of chains from the
        Results object. Also updates `curr_pos` if steps are removed from the
        end of the chain.

        Args:
            burn (int): The number of steps to remove from the beginning of the chains
            trim (int): The number of steps to remove from the end of the chians (optional)

        .. Warning:: Does not update bookkeeping arrays within `MCMC` sampler object.

        (written): Henry Ngo, 2019
        """

        # Retrieve information from results object
        flatchain = np.copy(self.results.post)
        total_samples, n_params = flatchain.shape
        n_steps = int(total_samples / self.num_walkers)
        flatlnlikes = np.copy(self.results.lnlike)

        # Reshape chain to (nwalkers, nsteps, nparams)
        chn = flatchain.reshape((self.num_walkers, n_steps, n_params))
        # Reshape lnlike to (nwalkers, nsteps)
        lnlikes = flatlnlikes.reshape((self.num_walkers, n_steps))

        # Find beginning and end indices for steps to keep
        keep_start = burn
        keep_end = n_steps - trim
        n_chopped_steps = n_steps - trim - burn

        # Update arrays in `sampler`: chain, lnlikes, lnlikes_alltemps (if PT), post
        chopped_chain = chn[:, keep_start:keep_end, :]
        chopped_lnlikes = lnlikes[:, keep_start:keep_end]

        # Update current position if trimmed from edge
        if trim > 0:
            self.curr_pos = chopped_chain[:, -1, :]

        # Flatten likelihoods and samples
        flat_chopped_chain = chopped_chain.reshape(
            self.num_walkers * n_chopped_steps, n_params
        )
        flat_chopped_lnlikes = chopped_lnlikes.reshape(
            self.num_walkers * n_chopped_steps
        )

        # Update results object associated with this sampler
        self.results = orbitize.results.Results(
            self.system,
            sampler_name=self.__class__.__name__,
            post=flat_chopped_chain,
            lnlike=flat_chopped_lnlikes,
            version_number=orbitize.__version__,
            curr_pos=self.curr_pos,
        )

        # Print a confirmation
        print("Chains successfully chopped. Results object updated.")

    def check_prior_support(self):
        """
        Review the positions of all MCMC walkers, to verify that they are supported by the prior space.
        This function will raise a descriptive ValueError if any positions lie outside prior support.
        Otherwise, it will return nothing.

        (written): Adam Smith, 2021
        """

        # Flatten the walker/temperature positions for ease of manipulation.
        all_positions = self.curr_pos.reshape(
            self.num_walkers * self.num_temps, self.num_params
        )

        # Placeholder list to track any bad parameters that come up.
        bad_parameters = []

        # If there are no covarient priors, loop on each variable to locate any out-of-place parameters. (this is why we transpose the walkers)
        if not np.any([prior.is_correlated for prior in self.priors]):
            for i, x in enumerate(all_positions.T):
                # Any issues with this parameter?
                lnprob = self.priors[i].compute_lnprob(np.array(x))
                supported = np.isfinite(lnprob).all()

                if not supported:
                    # Problem detected. Take note and continue the loop - we want to catch all the problem parameters.
                    bad_parameters.append(str(i))

            # Throw our ValueError if necessary,
            if len(bad_parameters) > 0:
                raise ValueError(
                    "Attempting to start with walkers outside of prior support: check parameter(s) "
                    + ", ".join(bad_parameters)
                )

        # We're not done yet, however. There may be errors in covariant priors; run a check for that.
        else:
            for y in all_positions:
                lnprob = orbitize.priors.all_lnpriors(y, self.priors)
                if not np.isfinite(lnprob).all():
                    raise ValueError(
                        "Attempting to start with walkers outside of prior support: covariant prior failure."
                    )

        # otherwise exit the function and continue.


class BaseNestedSampler(Sampler):
    def ptform(self, u):
        """
        Prior transform function.

        Args:
            u (np.array of floats): RxM array of uniform
                samples with values 0 < u < 1,
                where R is the number of parameters
                and M is the number of orbits

        Returns:
            numpy RxM array of floats: u samples transformed to
                a chosen Prior Class distribution.
        """
        utform = np.zeros(u.shape)
        for i in range(u.shape[0]):
            if hasattr(self.system.sys_priors[i], "transform_samples"):
                utform[i] = self.system.sys_priors[i].transform_samples(u[i])
            else:
                # prior is a fixed number
                utform[i] = self.system.sys_priors[i]
        return utform


class NestedSampler(BaseNestedSampler):
    """
    Implements nested sampling using the Dynesty package.

    Args:
        system (system.System): system.System object
        chi2_type (str, optional): either  "standard", or "log"
        like (str): name of likelihood function in ``lnlike.py``
        custom_lnlike (func): ability to include an addition custom likelihood
            function in the fit. The function looks like
            ``clnlikes = custon_lnlike(params)`` where ``params`` is a RxM array
            of fitting parameters, where R is the number of orbital paramters
            (can be passed in system.compute_model()), and M is the number of
            orbits we need model predictions for. It returns ``clnlikes``
            which is an array of length M, or it can be a single float if M = 1.

    Thea McKenna, Sarah Blunt, & Lea Hirsch 2024
    """

    def __init__(
        self,
        system,
        chi2_type="standard",
        like="chi2_lnlike",
        custom_lnlike=None,
    ):
        super().__init__(
            system,
            like=like,
            chi2_type=chi2_type,
            custom_lnlike=custom_lnlike,
            marginalizers=[],
        )

        # create an empty results object
        self.results = orbitize.results.Results(
            self.system,
            sampler_name=self.__class__.__name__,
            post=None,
            lnlike=None,
            version_number=orbitize.__version__,
        )
        self.start = time.time()
        self.dynesty_sampler = None

    def _logl(self, params):
        lnlike, *blobs = super()._logl(params)
        return lnlike, blobs

    def run_sampler(
        self,
        nlive=500,
        static=False,
        bound="multi",
        pfrac=1.0,
        num_threads=1,
        start_method="fork",
        run_nested_kwargs=None,
    ):
        """Runs the nested sampler from the Dynesty package.

        Args:
            nlive (int): Number of live points. A larger numbers results
                in a more finely sampled posterior and a more accurate
                evidence, but also a larger number of iterations is
                required to converge (default: 500). The value is only
                used by the static sampler (i.e. with static=True).
            static (bool): True if using static nested sampling,
                False if using dynamic.
            bound (str): Method used to approximately bound the prior
                using the current set of live points. Conditions the
                sampling methods used to propose new live points. See
                https://dynesty.readthedocs.io/en/latest/quickstart.html#bounding-options
                for complete list of options.
            pfrac (float): posterior weight, between 0 and 1. Can only be
                altered for the Dynamic nested sampler, otherwise this
                keyword is unused.
            num_threads (int): number of threads to use for parallelization
                (default=1)
            start_method (str): multiprocessing start method. Default "fork," which
                won't work on all OS. Change to "spawn" if you get an error,
                and make sure you run your orbitize! script inside an
                if __name__=='__main__' condition to protect entry points.
            run_nested_kwargs (dict): dictionary of keywords to be passed into dynesty.Sampler.run_nested()

        Returns:
            tuple:

                numpy.array of float: posterior samples

                int: number of iterations it took to converge
        """

        if run_nested_kwargs is None:
            run_nested_kwargs = {}

        mp.set_start_method(start_method, force=True)

        if not static:
            run_nested_kwargs["wt_kwargs"] = {"pfrac": pfrac}

        if num_threads > 1:
            with dynesty.pool.Pool(num_threads, self._logl, self.ptform) as pool:
                if static:
                    self.dynesty_sampler = dynesty.NestedSampler(
                        pool.loglike,
                        pool.prior_transform,
                        len(self.system.sys_priors),
                        pool=pool,
                        bound=bound,
                        bootstrap=False,
                        nlive=nlive,
                        blob=True,
                    )
                else:
                    self.dynesty_sampler = dynesty.DynamicNestedSampler(
                        pool.loglike,
                        pool.prior_transform,
                        len(self.system.sys_priors),
                        pool=pool,
                        bound=bound,
                        bootstrap=False,
                        nlive=nlive,
                        blob=True,
                    )
                self.dynesty_sampler.run_nested(**run_nested_kwargs)

        else:
            if static:
                self.dynesty_sampler = dynesty.NestedSampler(
                    self._logl,
                    self.ptform,
                    len(self.system.sys_priors),
                    bound=bound,
                    nlive=nlive,
                    blob=True,
                )
            else:
                self.dynesty_sampler = dynesty.DynamicNestedSampler(
                    self._logl,
                    self.ptform,
                    len(self.system.sys_priors),
                    bound=bound,
                    nlive=nlive,
                    blob=True,
                )
            self.dynesty_sampler.run_nested(**run_nested_kwargs)

        blobs = self.dynesty_sampler.results["blob"]
        samples = self.dynesty_sampler.results["samples"]
        marginalized_params = blobs[:, 1:]
        logl = self.dynesty_sampler.results["logl"]
        num_orbits = len(logl)
        full_post = np.full((num_orbits, self.total_param_num), np.nan)
        full_post[:, self.fitted_param_sys_idx] = samples
        full_post[:, self.marg_param_sys_idx] = marginalized_params

        self.results.add_samples(full_post, logl)

        self.results.ln_evidence = self.dynesty_sampler.results["logz"][-1]
        self.results.ln_evidence_err = self.dynesty_sampler.results["logzerr"][-1]

        return self.dynesty_sampler.results["samples"], self.dynesty_sampler.results[
            "niter"
        ]


class MultiNest(Sampler):
    """
    Implements nested sampling using the (Py)MultiNest package. In order
    to use this sampler, MultiNest should be `manually compiled
    <https://johannesbuchner.github.io/PyMultiNest/install.html#building-the-libraries>`_.
    The sampler supports multiprocessing with MPI, which requires the
    installation of mpi4py (e.g. as "pip install mpi4py").

    Args:
        system (system.System): system.System object
        chi2_type (str, optional): either  "standard", or "log"
        like (str): name of likelihood function in ``lnlike.py``
        custom_lnlike (func): ability to include an addition custom likelihood
            function in the fit. The function looks like
            ``clnlikes = custon_lnlike(params)`` where ``params`` is a RxM array
            of fitting parameters, where R is the number of orbital paramters
            (can be passed in system.compute_model()), and M is the number of
            orbits we need model predictions for. It returns ``clnlikes``
            which is an array of length M, or it can be a single float if M = 1.

    Tomas Stolker 2024
    """

    def __init__(
        self,
        system,
        chi2_type="standard",
        like="chi2_lnlike",
        custom_lnlike=None,
    ):
        super().__init__(
            system,
            like=like,
            chi2_type=chi2_type,
            custom_lnlike=custom_lnlike,
            marginalizers=[],
        )

        # create an empty results object
        self.results = orbitize.results.Results(
            self.system,
            sampler_name=self.__class__.__name__,
            post=None,
            lnlike=None,
            version_number=orbitize.__version__,
        )

    def run_sampler(
        self,
        n_live_points=500,
        output_basename="./multinest",
        hdf5_file=None,
        multinest_kwargs=None,
    ):
        """Runs the nested sampler from the (Py)MultiNest package.

        Args:
            n_live_points (int): Number of live points. A larger numbers results
                in a more finely sampled posterior and a more accurate
                evidence, but also a larger number of iterations is
                required to converge (default: 500).
            output_basename (str): Basename for the MultiNest output.
                Can be a folder and/or prefix for the filenames. Any
                (sub)folder should first be manually created.
            hdf5_file (str): HDF5 filename in which the results are stored.
                Setting the argument will store the results by calling the
                save_results method of the Results objects. This parameter
                was implemented because calling save_results separately
                after the sampling has finished, may cause an error when
                using MPI because only one process should write the results.
                The results are not stored if the argument is set to None.
            multinest_kwargs (dict): dictionary of keywords that will be
                passed to pymultinest.run().

        Returns:
            numpy.array of float: posterior samples
        """

        # Import here because it will otherwise give a warning
        # if the compiled MultiNest library is not found
        # when importing orbitize
        import pymultinest

        # Number of parameters to fit
        n_parameters = len(self.system.labels)

        # Create empty dictionary if needed

        if multinest_kwargs is None:
            multinest_kwargs = {}

        # Add the resume parameter

        if "resume" not in multinest_kwargs:
            multinest_kwargs["resume"] = False

        # Check multinest_kwargs keywords

        if "n_live_points" in multinest_kwargs:
            warnings.warn(
                "Please specify the number of live points "
                "as argument of 'n_live_points' instead "
                "of using 'multinest_kwargs'."
            )

            del multinest_kwargs["n_live_points"]

        if "outputfiles_basename" in multinest_kwargs:
            warnings.warn(
                "Please use the 'output_basename' "
                "parameter instead of setting the "
                "value of 'outputfiles_basename' "
                "in 'multinest_kwargs'."
            )

            del multinest_kwargs["outputfiles_basename"]

        def _logprior_multinest(param_cube, n_dim, n_param):
            """
            Parameters
            ----------
            param_cube : LP_c_double
                Unit cube.
            n_dim : int
                Number of dimensions. This parameter is mandatory.
            n_param : int
                Number of parameters. This parameter is mandatory.

            Returns
            -------
            LP_c_double
                Parameter cube.
            """

            for i in range(n_param):
                if hasattr(self.system.sys_priors[i], "transform_samples"):
                    param_cube[i] = self.system.sys_priors[i].transform_samples(
                        param_cube[i]
                    )
                else:
                    # The prior is a fixed number
                    param_cube[i] = self.system.sys_priors[i]

            return param_cube

        def _loglike_multinest(param_cube, n_dim, n_param):
            """
            Parameters
            ----------
            param_cube : LP_c_double
                Parameter cube.
            n_dim : int
                Number of dimensions. This parameter is mandatory.
            n_param : int
                Number of parameters. This parameter is mandatory.

            Returns
            -------
            float
                Log-likelihood.
            """

            # Convert LP_c_double to np.float64
            param_array = np.zeros(n_param)
            for i in range(n_param):
                param_array[i] = param_cube[i]

            return self._logl(param_array)

        pymultinest.run(
            _loglike_multinest,
            _logprior_multinest,
            n_parameters,
            outputfiles_basename=output_basename,
            n_live_points=n_live_points,
            **multinest_kwargs,
        )

        analyzer = pymultinest.analyse.Analyzer(
            n_parameters,
            outputfiles_basename=output_basename,
            verbose=False,
        )

        sampling_stats = analyzer.get_stats()
        post_samples = analyzer.get_equal_weighted_posterior()

        # The log-likelihood is stored in the last column
        self.results.add_samples(post_samples[:, :-1], post_samples[:, -1])
        self.results.ln_evidence = sampling_stats["nested sampling global log-evidence"]
        self.results.ln_evidence_err = sampling_stats[
            "nested sampling global log-evidence error"
        ]

        # Get the MPI rank of the process
        try:
            from mpi4py import MPI

            mpi_rank = MPI.COMM_WORLD.Get_rank()
        except ModuleNotFoundError:
            mpi_rank = 0

        if hdf5_file is not None and mpi_rank == 0:
            # Only a single process should write to the HDF5 file
            self.results.save_results(filename=hdf5_file)

        return post_samples[:, :-1]


class NautilusSampler(BaseNestedSampler):
    """
    Implements nested sampling using the Nautilus-Sampler package.

    Args:
        system (system.System): system.System object
        chi2_type (str, optional): either  "standard", or "log"
        like (str): name of likelihood function in ``lnlike.py``
        custom_lnlike (func): ability to include an addition custom likelihood
            function in the fit. The function looks like
            ``clnlikes = custon_lnlike(params)`` where ``params`` is a RxM array
            of fitting parameters, where R is the number of orbital paramters
            (can be passed in system.compute_model()), and M is the number of
            orbits we need model predictions for. It returns ``clnlikes``
            which is an array of length M, or it can be a single float if M = 1.

    Eshel Dror, Quinton Blackston, Aniruddh Chalagulla, & Niklas Naworal 2026
    """

    def __init__(
        self,
        system,
        chi2_type="standard",
        like="chi2_lnlike",
        custom_lnlike=None,
    ):
        super().__init__(
            system,
            like=like,
            chi2_type=chi2_type,
            custom_lnlike=custom_lnlike,
            marginalizers=[],
        )

        # create an empty results object
        self.results = orbitize.results.Results(
            self.system,
            sampler_name=self.__class__.__name__,
            post=None,
            lnlike=None,
            version_number=orbitize.__version__,
        )
        self.start = time.time()

    def nautilus_ptform(self, u):
        return self.ptform(u.T).T

    def nautilus_logl(self, u: np.ndarray):
        lnlike, *blobs = self._logl(u.T)
        return lnlike, *blobs

    def run_sampler(
        self,
        n_live=2000,
        n_update=None,
        verbose=False,
        num_threads=1,
        savefile=None,
        sampler_kwargs=None,
        run_kwargs=None,
    ):
        """Runs the nested sampler from the Nautilus package.

        Args:
            n_live (int): Number of live points. A larger numbers results
                in a more finely sampled posterior and a more accurate
                evidence, but also a larger number of iterations is
                required to converge (default: 2000).
            n_update (int): Number of points added to the live set before
                creating a new shell. When None defaults to `n_live` (default: None).
            verbose (bool): Print progress when running sampler (default: False).
            num_threads (int, tuple, pool): number of threads to use for parallelization.
                If a tuple of two integers, the number of threads for
                likelihood evaluations and sampler calculations respectively. If a thread
                pool, the pool used for parallelization (default=1).
            savefile (str): File used by Nautilus to save progress.
                If file already exists, resumes from saved progress.
            sampler_kwargs (dict): dictionary of keywords to be passed into nautilus.Sampler,
                such as `periodic`
            run_kwargs (dict): dictionary of keywords to be passed into nautilus.Sampler.run,
                such as `n_eff`


        Returns:
            numpy.array of float: equal-weighted posterior samples
        """
        if sampler_kwargs is None:
            sampler_kwargs = {}
        if run_kwargs is None:
            run_kwargs = {}
        if (
            sys.version_info < (3, 9, 0)
            and isinstance(num_threads, int)
            and num_threads > 1
        ):
            with mp.Pool(processes=num_threads) as pool:
                self.naut_sampler = nautilus.Sampler(
                    prior=self.nautilus_ptform,
                    likelihood=self.nautilus_logl,
                    n_dim=len(self.system.sys_priors),
                    vectorized=True,
                    n_live=n_live,
                    n_update=n_update,
                    pool=pool,
                    filepath=savefile,
                    **sampler_kwargs,
                )

                _ = self.naut_sampler.run(verbose=verbose, **run_kwargs)
        else:
            self.naut_sampler = nautilus.Sampler(
                prior=self.nautilus_ptform,
                likelihood=self.nautilus_logl,
                n_dim=len(self.system.sys_priors),
                vectorized=True,
                n_live=n_live,
                n_update=n_update,
                pool=num_threads,
                filepath=savefile,
                **sampler_kwargs,
            )

            _ = self.naut_sampler.run(verbose=verbose, **run_kwargs)
        points, _, log_l = self.naut_sampler.posterior(equal_weight=True)
        weighted_points, log_w, weighted_log_l = self.naut_sampler.posterior()

        self.results.add_samples(
            points,
            log_l,
            weighted_post=weighted_points,
            weighted_lnlike=weighted_log_l,
            lnweight=log_w,
        )

        return points
