from modules import headless_ui as gr
from modules import scripts, shared, ui_components, ui_settings, infotext_utils, errors


class ExtraOptionsSection(scripts.Script):
    section = "extra_options"

    def __init__(self):
        self.setting_names = None

    def title(self):
        return "Extra options"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        components = []
        self.setting_names = []
        self.infotext_fields = []
        extra_options = shared.opts.extra_options_img2img if is_img2img else shared.opts.extra_options_txt2img
        infotext_names = {
            setting_name: infotext_name
            for infotext_name, setting_name in infotext_utils.infotext_setting_name_mapping()
        }

        # Headless script controls provide metadata and defaults in setting order.
        for setting_name in extra_options:
            try:
                component = ui_settings.create_setting_component(setting_name)
            except KeyError:
                errors.report(f"Can't add extra options for {setting_name} in ui")
                continue

            components.append(component)
            self.setting_names.append(setting_name)
            infotext_name = infotext_names.get(setting_name)
            if infotext_name is not None:
                self.infotext_fields.append((component, infotext_name))

        return components

    def before_process(self, p, *args):
        for name, value in zip(self.setting_names, args):
            if name not in p.override_settings:
                p.override_settings[name] = value


shared.options_templates.update(shared.options_section(('settings_in_ui', "Settings in UI", "ui"), {
    "settings_in_ui": shared.OptionHTML("""
This page allows you to add some settings to the main interface of txt2img and img2img tabs.
"""),
    "extra_options_txt2img": shared.OptionInfo([], "Settings for txt2img", ui_components.DropdownMulti, lambda: {"choices": list(shared.opts.data_labels.keys())}).js("info", "settingsHintsShowQuicksettings").info("setting entries that also appear in txt2img interfaces").needs_reload_ui(),
    "extra_options_img2img": shared.OptionInfo([], "Settings for img2img", ui_components.DropdownMulti, lambda: {"choices": list(shared.opts.data_labels.keys())}).js("info", "settingsHintsShowQuicksettings").info("setting entries that also appear in img2img interfaces").needs_reload_ui(),
    "extra_options_cols": shared.OptionInfo(1, "Number of columns for added settings", gr.Slider, {"step": 1, "minimum": 1, "maximum": 20}).info("displayed amount will depend on the actual browser window width").needs_reload_ui(),
    "extra_options_accordion": shared.OptionInfo(False, "Place added settings into an accordion").needs_reload_ui()
}))


