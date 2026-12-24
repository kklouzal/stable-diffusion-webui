import functools
import math

import torch
import tqdm
import k_diffusion.sampling


def _denoise_terminal(model, x, sigma, extra_args, callback):
    denoised = model(x, sigma * x.new_ones([x.shape[0]]), **({} if extra_args is None else extra_args))
    if callback is not None:
        callback({'x': x, 'i': 0, 'sigma': sigma, 'sigma_hat': sigma, 'denoised': denoised})
    return denoised


def _terminal_step_denoises(sampler):
    """Run a schedule whose only transition ends at sigma 0 as the plain denoising step x = denoised.

    k-diffusion's DPM++ 2M SDE and 3M SDE assign `h` only on steps that do not end at sigma 0 but read it after every
    step, so such a schedule (one-step txt2img, img2img or hires fix with t_enc 0) raises UnboundLocalError. Longer
    schedules run the original sampler unchanged."""

    @functools.wraps(sampler)
    @torch.no_grad()
    def sample(model, x, sigmas, extra_args=None, callback=None, disable=None, **kwargs):
        if len(sigmas) != 2 or sigmas[1] != 0:
            return sampler(model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable, **kwargs)

        if not torch.isfinite(sigmas[0]) or sigmas[0] <= 0:
            raise ValueError("Terminal denoising requires a positive finite starting sigma")

        return _denoise_terminal(model, x, sigmas[0], extra_args, callback)

    sample.openclaw_terminal_step_denoises = True
    return sample


for _name in ('sample_dpmpp_2m_sde', 'sample_dpmpp_3m_sde'):
    if not getattr(getattr(k_diffusion.sampling, _name), 'openclaw_terminal_step_denoises', False):
        setattr(k_diffusion.sampling, _name, _terminal_step_denoises(getattr(k_diffusion.sampling, _name)))


@torch.no_grad()
def _sample_dpm_interval(solver, model, x, sigmas, extra_args, callback, disable, **options):
    # The solver integrates in log(sigma). A flat stage has no positive interval to integrate,
    # but an explicit trailing zero still requires a denoiser evaluation.
    terminal = bool(sigmas[-1] == 0)
    sigma_min = float(sigmas[-2] if terminal else sigmas[-1])
    sigma_max = float(sigmas[0])
    if not math.isfinite(sigma_max) or sigma_max <= 0:
        raise ValueError("DPM interval requires a positive finite starting sigma")
    if not math.isfinite(sigma_min) or sigma_min <= 0:
        raise ValueError("DPM interval requires a positive finite ending sigma")
    if sigma_min == sigma_max:
        return _denoise_terminal(model, x, sigmas[0], extra_args, callback) if terminal else x

    return solver(model, x, sigma_min, sigma_max, extra_args=extra_args, callback=callback, disable=disable, **options)


def sample_dpm_fast(model, x, sigmas, extra_args=None, callback=None, disable=None, *, n, eta=0., s_noise=1.):
    return _sample_dpm_interval(k_diffusion.sampling.sample_dpm_fast, model, x, sigmas, extra_args, callback, disable,
                                n=n, eta=eta, s_noise=s_noise)


def sample_dpm_adaptive(model, x, sigmas, extra_args=None, callback=None, disable=None, eta=0., s_noise=1.):
    return _sample_dpm_interval(k_diffusion.sampling.sample_dpm_adaptive, model, x, sigmas, extra_args, callback,
                                disable, eta=eta, s_noise=s_noise)


@torch.no_grad()
def restart_sampler(model, x, sigmas, extra_args=None, callback=None, disable=None, s_noise=1., restart_list=None):
    """Implements restart sampling in Restart Sampling for Improving Generative Processes (2023)
    Restart_list format: {min_sigma: [ restart_steps, restart_times, max_sigma]}
    If restart_list is None: will choose restart_list automatically, otherwise will use the given restart_list
    """
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    step_id = 0
    from k_diffusion.sampling import to_d, get_sigmas_karras

    def heun_step(x, old_sigma, new_sigma, second_order=True):
        nonlocal step_id
        denoised = model(x, old_sigma * s_in, **extra_args)
        d = to_d(x, old_sigma, denoised)
        if callback is not None:
            callback({'x': x, 'i': step_id, 'sigma': new_sigma, 'sigma_hat': old_sigma, 'denoised': denoised})
        dt = new_sigma - old_sigma
        if new_sigma == 0 or not second_order:
            # Euler method
            x = x + d * dt
        else:
            # Heun's method
            x_2 = x + d * dt
            denoised_2 = model(x_2, new_sigma * s_in, **extra_args)
            d_2 = to_d(x_2, new_sigma, denoised_2)
            d_prime = (d + d_2) / 2
            x = x + d_prime * dt
        step_id += 1
        return x

    steps = sigmas.shape[0] - 1
    if restart_list is None:
        restart_list = {}
        if steps >= 20:
            restart_steps = 9
            restart_times = 1
            if steps >= 36:
                restart_steps = steps // 4
                restart_times = 2
            main_steps = steps - restart_steps * restart_times
            if sigmas[-1] > 0:  # a multi-sampler stage that hands over at this sigma: end there, not at 0
                main_sigmas = get_sigmas_karras(main_steps + 1, sigmas[-1].item(), sigmas[0].item(), device=sigmas.device)[:-1]
                restarts = int(torch.argmin(abs(main_sigmas - 2))) < main_steps
            else:
                main_sigmas = get_sigmas_karras(main_steps, sigmas[-2].item(), sigmas[0].item(), device=sigmas.device)
                restarts = True
            if restarts:  # a stage that hands over before the restart interval keeps the steps it was given
                sigmas = main_sigmas
                restart_list = {0.1: [restart_steps + 1, restart_times, 2]}

    restart_list = {int(torch.argmin(abs(sigmas - key), dim=0)): value for key, value in restart_list.items()}

    step_list = []
    for i in range(len(sigmas) - 1):
        step_list.append((sigmas[i], sigmas[i + 1]))
        if i + 1 in restart_list:
            restart_steps, restart_times, restart_max = restart_list[i + 1]
            min_idx = i + 1
            max_idx = int(torch.argmin(abs(sigmas - restart_max), dim=0))
            if max_idx < min_idx:
                sigma_restart = get_sigmas_karras(restart_steps, sigmas[min_idx].item(), sigmas[max_idx].item(), device=sigmas.device)[:-1]
                while restart_times > 0:
                    restart_times -= 1
                    step_list.extend(zip(sigma_restart[:-1], sigma_restart[1:]))

    last_sigma = None
    for old_sigma, new_sigma in tqdm.tqdm(step_list, disable=disable):
        if last_sigma is None:
            last_sigma = old_sigma
        elif last_sigma < old_sigma:
            x = x + k_diffusion.sampling.torch.randn_like(x) * s_noise * (old_sigma ** 2 - last_sigma ** 2) ** 0.5
        x = heun_step(x, old_sigma, new_sigma)
        last_sigma = new_sigma

    return x
