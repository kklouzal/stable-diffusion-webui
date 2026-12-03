from modules import extra_networks, shared
from modules.hypernetworks import hypernetwork


class ExtraNetworkHypernet(extra_networks.ExtraNetwork):
    def __init__(self):
        super().__init__('hypernet')

    def activate(self, p, params_list):
        if getattr(p, "disable_extra_networks", False):
            # Training previews explicitly own the one in-memory hypernetwork being trained.
            training_hypernetwork = getattr(p, "_training_preview_hypernetwork", None)
            shared.loaded_hypernetworks[:] = [training_hypernetwork] if training_hypernetwork is not None else []
            return

        additional = shared.opts.sd_hypernetwork

        if additional != "None" and additional in shared.hypernetworks and not any(x for x in params_list if x.items[0] == additional):
            hypernet_prompt_text = f"<hypernet:{additional}:{shared.opts.extra_networks_default_multiplier}>"
            extra_networks.record_default_network_tag(p, hypernet_prompt_text)
            params_list.append(extra_networks.ExtraNetworkParams(items=[additional, shared.opts.extra_networks_default_multiplier]))

        names = []
        multipliers = []
        for params in params_list:
            assert params.items

            names.append(params.items[0])
            multipliers.append(float(params.items[1]) if len(params.items) > 1 else 1.0)

        hypernetwork.load_hypernetworks(names, multipliers)
