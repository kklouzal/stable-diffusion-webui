import json
import os
import re
import logging
from collections import defaultdict

from modules import errors

extra_network_registry = {}
extra_network_aliases = {}


def initialize():
    extra_network_registry.clear()
    extra_network_aliases.clear()


def register_extra_network(extra_network):
    extra_network_registry[extra_network.name] = extra_network


def register_extra_network_alias(extra_network, alias):
    extra_network_aliases[alias] = extra_network


def register_default_extra_networks():
    from modules.extra_networks_hypernet import ExtraNetworkHypernet
    register_extra_network(ExtraNetworkHypernet())


class ExtraNetworkParams:
    def __init__(self, items=None):
        self.items = items or []
        self.positional = []
        self.named = {}

        for item in self.items:
            parts = item.split('=', 2) if isinstance(item, str) else [item]
            if len(parts) == 2:
                self.named[parts[0]] = parts[1]
            else:
                self.positional.append(item)

    def __eq__(self, other):
        return self.items == other.items


class ExtraNetwork:
    def __init__(self, name):
        self.name = name

    def activate(self, p, params_list):
        """
        Called by processing on every run. Whatever the extra network is meant to do should be activated here.
        Passes arguments related to this extra network in params_list.
        User passes arguments by specifying this in his prompt:

        <name:arg1:arg2:arg3>

        Where name matches the name of this ExtraNetwork object, and arg1:arg2:arg3 are any natural number of text arguments
        separated by colon.

        Even if the user does not mention this ExtraNetwork in his prompt, the call will still be made, with empty params_list -
        in this case, all effects of this extra networks should be disabled.

        Can be called multiple times before deactivate() - each new call should override the previous call completely.

        For example, if this ExtraNetwork's name is 'hypernet' and user's prompt is:

        > "1girl, <hypernet:agm:1.1> <extrasupernet:master:12:13:14> <hypernet:ray>"

        params_list will be:

        [
            ExtraNetworkParams(items=["agm", "1.1"]),
            ExtraNetworkParams(items=["ray"])
        ]

        """
        raise NotImplementedError

    def deactivate(self, p):
        """Optional per-request housekeeping hook."""
        pass


def _registered_network(name):
    network = extra_network_registry.get(name)
    return extra_network_aliases.get(name) if network is None else network


def lookup_extra_networks(extra_network_data):
    """returns a dict mapping ExtraNetwork objects to lists of arguments for those extra networks.

    Example input:
    {
        'lora': [<modules.extra_networks.ExtraNetworkParams object at 0x0000020690D58310>],
        'lyco': [<modules.extra_networks.ExtraNetworkParams object at 0x0000020690D58F70>],
        'hypernet': [<modules.extra_networks.ExtraNetworkParams object at 0x0000020690D5A800>]
    }

    Example output:

    {
        <extra_networks_lora.ExtraNetworkLora object at 0x0000020581BEECE0>: [<modules.extra_networks.ExtraNetworkParams object at 0x0000020690D58310>, <modules.extra_networks.ExtraNetworkParams object at 0x0000020690D58F70>],
        <modules.extra_networks_hypernet.ExtraNetworkHypernet object at 0x0000020581BEEE60>: [<modules.extra_networks.ExtraNetworkParams object at 0x0000020690D5A800>]
    }
    """

    res = {}

    for extra_network_name, extra_network_args in list(extra_network_data.items()):
        extra_network = _registered_network(extra_network_name)

        if extra_network is None:
            logging.info(f"Skipping unknown extra network: {extra_network_name}")
            continue

        res.setdefault(extra_network, []).extend(extra_network_args)

    return res


def record_default_network_tag(p, tag):
    # Record the implicit tag in the active batch only. Hires precomputes its conditioning before is_hr_pass is set.
    prompts = p.all_hr_prompts if getattr(p, "_active_extra_network_hires", False) else p.all_prompts
    start = p.iteration * p.batch_size
    end = start + p.batch_size
    prompts[start:end] = [prompt if tag in prompt else f"{prompt}{tag}" for prompt in prompts[start:end]]


def activate(p, extra_network_data, *, for_hires=False):
    """call activate for extra networks in extra_network_data in specified order, then call
    activate for all remaining registered networks with an empty argument list

    An exception from either pass propagates and fails the request: catching it generated the image without the
    requested network (the reset pass below re-activated that network with an empty list), or with a reset that did
    not happen while infotext still named the network. processing.process_images still runs deactivate() for the
    request."""

    disabled = getattr(p, "disable_extra_networks", False)
    if disabled:
        extra_network_data = {}
    # Record the effective stage before activation can fail partway through.
    p._active_extra_network_data = extra_network_data
    p._active_extra_network_hires = for_hires

    activated = []
    for extra_network, extra_network_args in lookup_extra_networks(extra_network_data).items():
        extra_network.activate(p, extra_network_args)
        activated.append(extra_network)

    for extra_network in extra_network_registry.values():
        if extra_network in activated:
            continue

        extra_network.activate(p, [])

    if not disabled and p.scripts is not None:
        p.scripts.after_extra_networks_activate(p, batch_number=p.iteration, prompts=p.prompts, seeds=p.seeds, subseeds=p.subseeds, extra_network_data=extra_network_data)


def deactivate(p, extra_network_data):
    """Run cleanup for named networks first, then all other registered networks.

    Complete the other callbacks when one raises so a failed request cannot leave their cleanup unattempted.
    """
    data = lookup_extra_networks(extra_network_data)
    failures = []
    for extra_network in data:
        try:
            extra_network.deactivate(p)
        except Exception as e:
            e.add_note(f"deactivating extra network {extra_network.name}")
            failures.append(e)

    for extra_network_name, extra_network in extra_network_registry.items():
        if extra_network in data:
            continue
        try:
            extra_network.deactivate(p)
        except Exception as e:
            e.add_note(f"deactivating unmentioned extra network {extra_network_name}")
            failures.append(e)

    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise ExceptionGroup("extra network deactivation failed", failures)


re_extra_net = re.compile(r"<(\w+):([^>]+)>")


def parse_prompt(prompt):
    res = defaultdict(list)

    def found(m):
        name = m.group(1)
        args = m.group(2)

        # Group equivalent spellings before their lexical order is lost.
        network = _registered_network(name)
        if network is not None and extra_network_registry.get(network.name) is network:
            name = network.name
        res[name].append(ExtraNetworkParams(items=args.split(":")))

        return ""

    prompt = re.sub(re_extra_net, found, prompt)

    return prompt, res


def extra_data_equal(a, b):
    return dict(a or {}) == dict(b or {})


def parse_prompts(prompts):
    res = []
    extra_data = None

    for index, prompt in enumerate(prompts):
        updated_prompt, parsed_extra_data = parse_prompt(prompt)

        if extra_data is None:
            extra_data = parsed_extra_data
        elif not extra_data_equal(extra_data, parsed_extra_data):
            raise ValueError(
                "Different extra networks in the same batch are not supported; "
                "use batch size 1 or keep LoRA/extra-network tags identical across batched prompts "
                f"(first mismatch at prompt index {index})."
            )

        res.append(updated_prompt)

    return res, extra_data


def get_user_metadata(filename, lister=None):
    if filename is None:
        return {}

    basename, ext = os.path.splitext(filename)
    metadata_filename = basename + '.json'

    metadata = {}
    try:
        exists = lister.exists(metadata_filename) if lister else os.path.exists(metadata_filename)
        if exists:
            with open(metadata_filename, "r", encoding="utf8") as file:
                metadata = json.load(file)
    except Exception as e:
        errors.display(e, f"reading extra network user metadata from {metadata_filename}")

    return metadata
