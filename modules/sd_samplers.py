from __future__ import annotations

import functools
import logging
from modules import sd_samplers_kdiffusion, sd_samplers_timesteps, sd_samplers_lcm, shared, sd_samplers_common, sd_schedulers

# imports for functions that previously were here and are used by other modules
samples_to_image_grid = sd_samplers_common.samples_to_image_grid
sample_to_image = sd_samplers_common.sample_to_image

all_samplers = [
    *sd_samplers_kdiffusion.samplers_data_k_diffusion,
    *sd_samplers_timesteps.samplers_data_timesteps,
    *sd_samplers_lcm.samplers_data_lcm,
]
all_samplers_map = {x.name: x for x in all_samplers}

samplers: list[sd_samplers_common.SamplerData] = []
samplers_for_img2img: list[sd_samplers_common.SamplerData] = []
samplers_map = {}
samplers_hidden = {}


def find_sampler_config(name):
    if name is not None:
        config = all_samplers_map.get(name, None)
    else:
        config = all_samplers[0]

    return config


def create_sampler(name, model):
    config = find_sampler_config(name)

    assert config is not None, f'bad sampler name: {name}'

    if model.is_sdxl and config.options.get("no_sdxl", False):
        raise Exception(f"Sampler {config.name} is not supported for SDXL")

    sampler = config.constructor(model)
    sampler.config = config

    return sampler


# Bumped by set_samplers: sampler-name lookups are cached per registry generation (see get_sampler_and_scheduler).
_registry_generation = 0


def set_samplers():
    """Publish the lookups derived from all_samplers.

    Requests resolve sampler names while this runs (the multi-sampler re-registers its chains from an API call that
    does not wait for queue_lock), so a name that stays registered is never missing from samplers_map: it is updated
    in place and only names that are gone are removed afterwards. A lookup cached from the previous registry is keyed
    to the previous generation and is never served again."""
    global samplers, samplers_for_img2img, samplers_hidden, _registry_generation

    names = {}
    for sampler in all_samplers:
        names[sampler.name.lower()] = sampler.name
        for alias in sampler.aliases:
            names[alias.lower()] = sampler.name

    samplers_hidden = set(shared.opts.hide_samplers)
    samplers = all_samplers
    samplers_for_img2img = all_samplers
    samplers_map.update(names)
    for stale in samplers_map.keys() - names.keys():
        samplers_map.pop(stale, None)

    _registry_generation += 1
    _resolve_sampler_and_scheduler.cache_clear()


def visible_samplers():
    return [x for x in samplers if x.name not in samplers_hidden]


def get_sampler_from_infotext(d: dict):
    return get_sampler_and_scheduler(d.get("Sampler"), d.get("Schedule type"))[0]


def get_scheduler_from_infotext(d: dict):
    return get_sampler_and_scheduler(d.get("Sampler"), d.get("Schedule type"))[1]


def get_hr_sampler_and_scheduler(d: dict):
    hr_sampler = d.get("Hires sampler", "Use same sampler")
    sampler = d.get("Sampler") if hr_sampler == "Use same sampler" else hr_sampler

    hr_scheduler = d.get("Hires schedule type", "Use same scheduler")
    scheduler = d.get("Schedule type") if hr_scheduler == "Use same scheduler" else hr_scheduler

    sampler, scheduler = get_sampler_and_scheduler(sampler, scheduler)

    # None: the hires pass uses the first pass's sampler. The scheduler is always named, because the first pass's
    # field may read "Automatic" for its sampler's own default, which is another schedule under a different sampler.
    return (sampler if sampler != d.get("Sampler") else None), scheduler


def get_hr_sampler_from_infotext(d: dict):
    return get_hr_sampler_and_scheduler(d)[0]


def get_hr_scheduler_from_infotext(d: dict):
    return get_hr_sampler_and_scheduler(d)[1]


def get_sampler_and_scheduler(sampler_name, scheduler_name, *, convert_automatic=True, strict=False):
    """Split an optional scheduler suffix off sampler_name and resolve both names.

    Unknown sampler names resolve to the default sampler unless strict is set, in which case they raise ValueError so
    API callers are not silently given a different sampler than they asked for.
    """
    return _resolve_sampler_and_scheduler(sampler_name, scheduler_name, convert_automatic, strict, _registry_generation)


# Bounded: the key includes request strings, and API callers can send any number of distinct names.
@functools.lru_cache(maxsize=256)
def _resolve_sampler_and_scheduler(sampler_name, scheduler_name, convert_automatic, strict, _generation):
    default_sampler = samplers[0]
    if strict and scheduler_name and scheduler_name not in sd_schedulers.schedulers_map:
        raise ValueError(f"Scheduler not found: {scheduler_name}")
    found_scheduler = sd_schedulers.schedulers_map.get(scheduler_name, sd_schedulers.schedulers[0])

    name = sampler_name or default_sampler.name

    for scheduler in sd_schedulers.schedulers if name not in all_samplers_map else ():
        name_options = [scheduler.label, scheduler.name, *(scheduler.aliases or [])]

        for name_option in name_options:
            if name.endswith(" " + name_option):
                found_scheduler = scheduler
                name = name[0:-(len(name_option) + 1)]
                break

    sampler = all_samplers_map.get(name)
    if sampler is None and strict and name.lower() in samplers_map:
        sampler = all_samplers_map.get(samplers_map[name.lower()])
    if sampler is None:
        if strict:
            raise ValueError(f"Sampler not found: {sampler_name}")
        sampler = default_sampler

    # revert back to Automatic if it's the default scheduler for the selected sampler
    if convert_automatic and sampler.options.get('scheduler', None) == found_scheduler.name:
        found_scheduler = sd_schedulers.schedulers[0]

    return sampler.name, found_scheduler.label


def fix_p_invalid_sampler_and_scheduler(p):
    i_sampler_name, i_scheduler = p.sampler_name, p.scheduler
    p.sampler_name, p.scheduler = get_sampler_and_scheduler(p.sampler_name, p.scheduler, convert_automatic=False)
    if p.sampler_name != i_sampler_name or i_scheduler != p.scheduler:
        message = f'Sampler Scheduler autocorrection: "{i_sampler_name}" -> "{p.sampler_name}", "{i_scheduler}" -> "{p.scheduler}"'
        filled_default_scheduler = p.sampler_name == i_sampler_name and str(i_scheduler or "").strip().lower() in {"", "none"} and p.scheduler == "Automatic"
        if filled_default_scheduler:
            logging.debug(message)
        else:
            logging.warning(message)


set_samplers()
